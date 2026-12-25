package llm

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
)

func newStreamScanner(body io.Reader) *bufio.Scanner {
	s := bufio.NewScanner(body)
	s.Buffer(make([]byte, 0, llamaServerStreamInitialBufferSize), llamaServerStreamMaxBufferSize)
	s.Split(func(data []byte, atEOF bool) (int, []byte, error) {
		// ScanLines treats every read error as EOF. Only a clean EOF can
		// delimit an unterminated event, even if it looks like valid JSON.
		// Keep any complete lines returned alongside a transport error.
		if atEOF && s.Err() != nil && bytes.IndexByte(data, '\n') < 0 {
			return 0, nil, nil
		}
		return bufio.ScanLines(data, atEOF)
	})
	return s
}

// Native runners can send raw JSON lines or SSE. Keep the event type through
// comments and metadata until the blank line delimiting an SSE event.
func (d *streamEventDecoder) payload(line []byte) ([]byte, bool) {
	if len(line) == 0 {
		d.errorEvent = false
		return nil, false
	}
	if line[0] == ':' {
		return nil, false
	}
	if payload, ok := bytes.CutPrefix(line, []byte("data:")); ok {
		line = payload
	} else if kind, ok := bytes.CutPrefix(line, []byte("event:")); ok {
		d.errorEvent = bytes.Equal(bytes.TrimSpace(kind), []byte("error"))
		return nil, false
	} else if bytes.HasPrefix(line, []byte("id:")) || bytes.HasPrefix(line, []byte("retry:")) {
		return nil, false
	}
	return bytes.TrimSpace(line), d.errorEvent
}

// A request reuses the JSON scanner, decode state and read buffer across its
// ordinary token events. Large events decode directly from the SSE scanner.
type streamEventDecoder struct {
	reader     bytes.Reader
	decoder    *json.Decoder
	errorEvent bool
}

func (d *streamEventDecoder) decode(event []byte, dst any) error {
	if len(event) == 0 || len(event) > llamaServerStreamInitialBufferSize || event[len(event)-1] != '}' {
		return json.Unmarshal(event, dst)
	}
	d.reader.Reset(event)
	if d.decoder == nil {
		d.decoder = json.NewDecoder(&d.reader)
	}
	// Decode accepts consecutive JSON values. An SSE event must contain only
	// one, even when the first one is a valid terminal frame.
	start := d.decoder.InputOffset()
	if err := d.decoder.Decode(dst); err == nil && d.decoder.InputOffset()-start == int64(len(event)) {
		return nil
	}
	d.decoder = nil
	return json.Unmarshal(event, dst)
}
