package llm

import (
	"bytes"
	"encoding/json"
)

// Native runners can send raw JSON lines or SSE. The space after "data:"
// is optional. Ignore empty heartbeats without touching spaces inside JSON.
func nativeStreamPayload(line []byte) []byte {
	if len(line) == 0 || line[0] == ':' {
		return nil
	}
	if payload, ok := bytes.CutPrefix(line, []byte("data:")); ok {
		line = payload
	}
	return bytes.TrimSpace(line)
}

// A request reuses the JSON scanner, decode state and read buffer across its
// ordinary token events. Large events decode directly from the SSE scanner.
type streamEventDecoder struct {
	reader  bytes.Reader
	decoder *json.Decoder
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
