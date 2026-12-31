package streamio

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
)

// Native runners can send raw JSON lines or SSE. Keep the event type through
// comments and metadata until the blank line delimiting an SSE event.
func (d *EventDecoder) payload(line []byte) ([]byte, bool) {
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

// EventDecoder reuses the JSON scanner, decode state and read buffer across
// ordinary token events. Large events decode directly from the SSE scanner.
type EventDecoder struct {
	reader     bytes.Reader
	decoder    *json.Decoder
	errorEvent bool
}

// A destination may recognize a complete, common single-line JSON frame.
// It must leave itself untouched on a miss so the normal decoder can handle
// alternate layouts, syntax errors and continuations.
type compactEventDecoder interface {
	DecodeCompactEvent([]byte) bool
}

// Read decodes the current line, joining only unfinished SSE data fields.
// The returned bytes are valid until the next Scan. The bool marks an
// explicit error event. The caller must also check the scanner's final error.
func (d *EventDecoder) Read(ctx context.Context, scanner *bufio.Scanner, dst any, limit int) ([]byte, bool, error) {
	line := scanner.Bytes()
	event, failed := d.payload(line)
	if len(event) == 0 || bytes.Equal(event, []byte("[DONE]")) {
		return event, failed, nil
	}
	if failed {
		// Keep native diagnostics in their original envelope.
		dst = &struct{}{}
	} else if compact, ok := dst.(compactEventDecoder); ok && compact.DecodeCompactEvent(event) {
		return event, false, nil
	}
	err := d.Decode(event, dst)
	syntax, ok := err.(*json.SyntaxError)
	if !ok || syntax.Offset != int64(len(event)) || event[0] != '{' || !bytes.HasPrefix(line, []byte("data:")) {
		return event, failed, err
	}
	event = bytes.Clone(event)
	for ctx.Err() == nil {
		if !scanner.Scan() {
			if scanner.Err() != nil {
				// Let the caller report the interrupted stream with its
				// native diagnostics, just as for a single-line event.
				return nil, false, nil
			}
			break
		}
		line := scanner.Bytes()
		if len(line) == 0 {
			d.errorEvent = false
			break
		}
		part, _ := d.payload(line)
		failed = failed || d.errorEvent
		if !bytes.HasPrefix(line, []byte("data:")) {
			if len(part) != 0 {
				return nil, false, err
			}
			continue
		}
		if len(event)+1+len(part) > limit {
			return nil, false, fmt.Errorf("stream event exceeded %d MB limit", limit/(1000*1000))
		}
		event = append(event, '\n')
		event = append(event, part...)
	}
	if ctx.Err() != nil {
		return nil, false, ctx.Err()
	}
	if failed {
		return event, true, nil
	}
	return event, false, d.Decode(event, dst)
}

// Decode reads one complete JSON event, retaining at most a small decoder.
func (d *EventDecoder) Decode(event []byte, dst any) error {
	if len(event) == 0 || len(event) > 4<<10 || event[len(event)-1] != '}' {
		return json.Unmarshal(event, dst)
	}
	d.reader.Reset(event)
	if d.decoder == nil {
		d.decoder = json.NewDecoder(&d.reader)
	}
	// Decode accepts consecutive JSON values. An SSE event must contain only
	// one, even when the first one is a valid terminal frame.
	start := d.decoder.InputOffset()
	if err := d.decoder.Decode(dst); d.decoder.InputOffset()-start == int64(len(event)) {
		// A complete value may have failed a type or custom unmarshal
		// check. Replaying it would call the same decoder twice.
		return err
	}
	d.decoder = nil
	return json.Unmarshal(event, dst)
}
