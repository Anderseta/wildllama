package llm

import (
	"bytes"
	"io"
	"log/slog"

	"github.com/ollama/ollama/envconfig"
)

const nativeGraphLogPrefix = "sched_graph_realloc: graph reallocation:"

// nativeLogFilter removes a known repetitive diagnostic before downstream
// parsing and disk output. It never buffers lines: an incomplete prefix is
// forwarded intact, so even a process exiting mid-line cannot hide an error.
// stdout/stderr share this writer and os/exec serializes Write calls.
type nativeLogFilter struct {
	inner        io.Writer
	continuation bool
	discard      bool
}

func newNativeLogFilter(out io.Writer) io.Writer {
	if envconfig.LogLevel() <= slog.LevelDebug {
		return out
	}
	return &nativeLogFilter{inner: out}
}

func (w *nativeLogFilter) Write(b []byte) (int, error) {
	// Pass contiguous ranges through in one write. Splitting every line
	// forces the memory ledger to lock and rebuild after every MoE tensor.
	start := 0
	continuing := w.continuation
	flush := func(end int) (int, error) {
		if end == start {
			return end, nil
		}
		n, err := w.inner.Write(b[start:end])
		if err == nil && n != end-start {
			err = io.ErrShortWrite
		}
		if err != nil {
			// Only bytes actually consumed can affect the next line boundary.
			if n == 0 {
				w.continuation = start == 0 && continuing
			} else {
				w.continuation = b[start+n-1] != '\n'
			}
			w.discard = false
		}
		return start + n, err
	}
	for at := 0; at < len(b); {
		if !w.continuation && bytes.HasPrefix(b[at:], []byte(nativeGraphLogPrefix)) {
			if n, err := flush(at); err != nil {
				return n, err
			}
			w.discard = true
		}
		i := bytes.IndexByte(b[at:], '\n')
		if i < 0 {
			w.continuation = true
			if w.discard {
				return len(b), nil
			}
			break
		}
		at += i + 1
		if w.discard {
			start = at
		}
		w.continuation, w.discard = false, false
	}
	return flush(len(b))
}
