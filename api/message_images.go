package api

import (
	"bytes"
	"encoding/base64"

	"github.com/ollama/ollama/internal/jsontext"
)

// The outer decoder has already scanned the entire request. Decode inline
// images directly for the compact native and sorted user-turn layouts. Leave
// other layouts, escaped base64 and extensions to the regular Message decoder.
func imageTurn(b []byte) (Message, bool) {
	const (
		native = `{"role":"user","content":"`
		sorted = `{"content":"`
		start  = `","images":["`
	)
	if len(b) < len(native)+len(start)+len(`"]}`) {
		return Message{}, false
	}
	switch {
	case bytes.HasPrefix(b, []byte(native)) && bytes.HasSuffix(b, []byte(`"]}`)):
		b = b[len(native) : len(b)-len(`"]}`)]
	case bytes.HasPrefix(b, []byte(sorted)) && bytes.HasSuffix(b, []byte(`"],"role":"user"}`)):
		b = b[len(sorted) : len(b)-len(`"],"role":"user"}`)]
	default:
		return Message{}, false
	}
	end := replayStringEnd(b, 0)
	if end < 0 || !bytes.HasPrefix(b[end:], []byte(start)) {
		return Message{}, false
	}
	payload := b[end+len(start):]
	// Never parse an extension or duplicate field as part of the image list.
	// CR/LF are accepted by base64 but not as literal JSON string bytes.
	var images []ImageData
	for part := range bytes.SplitSeq(payload, []byte(`","`)) {
		if len(part)%4 != 0 || bytes.IndexByte(part, '"') >= 0 || bytes.IndexByte(part, '\\') >= 0 ||
			bytes.IndexByte(part, '\r') >= 0 || bytes.IndexByte(part, '\n') >= 0 {
			return Message{}, false
		}
		data, err := base64.StdEncoding.AppendDecode(ImageData{}, part)
		if err != nil {
			return Message{}, false
		}
		images = append(images, data)
	}
	text, err := jsontext.Unescape(b[:end])
	if err != nil {
		return Message{}, false
	}
	return Message{Role: "user", Content: text, Images: images}, true
}
