package llm

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

// The runner may inspect a matching preparation without consuming it. Always
// include the full wire body for older runners, evictions and exact validation.
func (s *llamaServerRunner) checkpointPromptTokens(ctx context.Context, wire nativeChatWire, key string) ([]int, error) {
	req, err := s.newChatPost(ctx, "/apply-template", wire)
	if err != nil {
		return nil, err
	}
	req.Header.Set("X-WildLlama-Checkpoint-Tokens", "1")
	if key != "" {
		req.Header.Set(preparedChatHeader, key)
	}
	response, err := s.doNative(req)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("checkpoint tokenization returned %d", response.StatusCode)
	}
	batch, err := readNativeBatch(response)
	if err != nil {
		return nil, err
	}
	defer batch.release()
	if reply, ok := compactNativeTokens(batch.body, false); ok {
		return reply.ids, nil
	}
	var rendered struct {
		Error  *nativeReplyError `json:"error"`
		Tokens nativeTokenIDs
		Prompt *string
	}
	if err := batch.decode(&rendered, "checkpoint tokens"); err != nil {
		return nil, err
	}
	if rendered.Tokens != nil {
		return rendered.Tokens, nil
	}
	if rendered.Prompt == nil {
		return nil, errors.New("checkpoint tokenization unavailable")
	}
	return s.tokenize(ctx, *rendered.Prompt, true)
}

const checkpointProbeBytes = 4096

// On a long hit, double the read window up to the size of a delta record.
// Keep the first probe small for unrelated branches. Short reads (including
// unaligned delta spans) still go through bufio's normal word assembly.
type checkpointWindow struct {
	src  io.Reader
	buf  *bufio.Reader
	left int64
	step int
}

var checkpointWindows sync.Pool

func acquireCheckpointWindow(src io.Reader) *checkpointWindow {
	w, _ := checkpointWindows.Get().(*checkpointWindow)
	if w == nil {
		w = new(checkpointWindow)
		w.buf = bufio.NewReaderSize(w, 64<<10)
	}
	w.src, w.step, w.left = src, checkpointProbeBytes, -1
	return w
}

func (w *checkpointWindow) Read(p []byte) (int, error) {
	if w.left < 0 { // header or encoded delta stream, not yet comparing IDs
		return w.src.Read(p[:min(len(p), checkpointProbeBytes)])
	}
	if w.left == 0 {
		return 0, io.EOF
	}
	n, err := w.src.Read(p[:min(int64(len(p)), int64(w.step), w.left)])
	w.left -= int64(n)
	if n == w.step && w.step < w.buf.Size() {
		w.step *= 2
	}
	return n, err
}

func (w *checkpointWindow) release() {
	w.src = nil
	w.buf.Reset(w)
	checkpointWindows.Put(w)
}

// Inspect only the serialized token prefix. Comparing token IDs directly avoids
// collisions and needs no persistent index or additional user data on disk.
// The native loader still validates and restores every selected state.
func checkpointMatch(input io.Reader, prompt []int, saved *uint32) (int, bool, error) {
	w := acquireCheckpointWindow(input)
	defer w.release()
	return w.match(prompt, saved)
}

func (w *checkpointWindow) match(prompt []int, saved *uint32) (int, bool, error) {
	r := w.buf
	word := func() (uint32, error) {
		b, err := r.Peek(4)
		if err != nil {
			return 0, err
		}
		v := binary.LittleEndian.Uint32(b)
		_, err = r.Discard(4)
		return v, err
	}
	magic, err := word()
	if err != nil {
		return 0, false, err
	}
	version, err := word()
	if err != nil {
		return 0, false, err
	}
	if magic != 0x67677371 || version != 4 {
		return 0, false, errUnknownCheckpointLayout
	}
	packed, err := word()
	if err != nil || packed == 0 {
		return 0, false, io.ErrUnexpectedEOF
	}
	first, err := word()
	if err != nil {
		return 0, false, err
	}
	count, matched := packed, 0
	if first == 0xffffffff {
		format, err := word()
		if err != nil {
			return 0, false, err
		}
		if format != 1 {
			return 0, false, errUnknownCheckpointLayout
		}
		count, err = word()
		if err != nil || packed < 4 || count != packed-4 {
			return 0, false, fmt.Errorf("invalid text checkpoint prefix")
		}
	} else {
		if len(prompt) == 0 || int32(first) < 0 || int(first) != prompt[0] {
			return 0, false, nil
		}
		matched = 1
	}
	if saved != nil {
		*saved = count
	}
	limit := int(min(uint64(count), uint64(len(prompt))))
	// Never grow into the KV payload or beyond the prompt being compared.
	w.left = max(0, int64(limit-matched)*4-int64(r.Buffered()))
	for matched < limit {
		_, err := r.Peek(4)
		if err != nil {
			return 0, false, err
		}
		// Compare complete words already in the buffer. Requesting a full
		// block up front would turn an early mismatch into an EOF error.
		n := min(r.Buffered()/4, limit-matched)
		block, _ := r.Peek(4 * n)
		for i, expected := range prompt[matched : matched+n] {
			tok := int32(binary.LittleEndian.Uint32(block[4*i:]))
			if tok < 0 || int(tok) != expected {
				_, _ = r.Discard(4 * (i + 1))
				return matched + i, false, nil
			}
		}
		matched += n
		_, _ = r.Discard(4 * n)
	}
	return matched, uint64(matched) == uint64(count), nil
}

var errUnknownCheckpointLayout = errors.New("unknown checkpoint token layout")

func (c *chatCheckpoint) match(f checkpointFile, tokens []int, saved *uint32) (int, bool, error) {
	path := filepath.Join(c.directory, f.name)
	src, err := os.Open(path)
	if err != nil {
		return 0, false, err
	}
	defer src.Close()
	w := acquireCheckpointWindow(src)
	defer w.release()
	r := w.buf
	header, err := r.Peek(72)
	if err != nil && err != io.EOF {
		return 0, false, err
	}
	digest, err := checkpointBaseDigest(header)
	if err != nil {
		return 0, false, err
	}
	if digest == "" {
		return w.match(tokens, saved)
	}
	basePath := filepath.Join(c.directory, c.prefix()+digest+".slot")
	info, err := os.Lstat(basePath)
	if err != nil {
		return 0, false, err
	}
	if !info.Mode().IsRegular() || info.Size() > c.maxFile {
		return 0, false, fmt.Errorf("invalid base for checkpoint prefix")
	}
	base, err := os.Open(basePath)
	if err != nil {
		return 0, false, err
	}
	defer base.Close()
	_, _ = r.Discard(72) // a delta digest requires the complete header
	return checkpointMatch(readCheckpointRecords(r, base, info.Size(), c.maxFile), tokens, saved)
}

func (c *chatCheckpoint) restoreCandidates(all []checkpointFile, prompt func() ([]int, error)) []checkpointFile {
	var files []checkpointFile
	for _, f := range all {
		if strings.HasPrefix(f.name, c.prefix()) && f.size > 0 && f.size <= c.maxFile {
			files = append(files, f)
		}
	}
	if len(files) == 0 || prompt == nil {
		return files
	}
	tokens, err := prompt()
	if err != nil {
		// Older template endpoints may lack text tokenization.
		return files
	}
	type candidate struct {
		file     checkpointFile
		matched  int
		complete bool
		saved    uint32
	}
	ranked := make([]candidate, 0, len(files))
	// A few shared template tokens rarely justify loading an entire state.
	const minReusableTokens = 256
	for _, f := range files {
		var saved uint32
		matched, complete, err := c.match(f, tokens, &saved)
		if errors.Is(err, errUnknownCheckpointLayout) || (err == nil && matched >= minReusableTokens) {
			ranked = append(ranked, candidate{f, matched, complete, saved})
		}
	}
	sort.SliceStable(ranked, func(i, j int) bool {
		if ranked[i].matched != ranked[j].matched {
			return ranked[i].matched > ranked[j].matched
		}
		if ranked[i].complete != ranked[j].complete {
			return ranked[i].complete
		}
		// A closer branch is cheaper to read and more likely to have its
		// tail rewind point just before the edit. Compare decoded token counts,
		// not file sizes: a long delta may be smaller than a short full slot.
		return ranked[i].saved < ranked[j].saved
	})
	files = files[:0]
	for _, r := range ranked {
		files = append(files, r.file)
	}
	return files
}
