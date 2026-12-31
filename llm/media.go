package llm

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
)

var numberedMediaTag = regexp.MustCompile(`\[img--?[0-9]+\]`)

// Native markers are positional, while Go templates reference attachment IDs.
// For example, a template can prepend [img-1] ahead of an explicit [img-0].
func completionMediaPrompt(prompt, marker string, media []MediaData) (llamaServerMultimodalPrompt, error) {
	result := llamaServerMultimodalPrompt{PromptString: prompt, MultimodalData: make([][]byte, len(media))}
	for i, attachment := range media {
		data, err := llamaServerMediaBytes(attachment.Data)
		if err != nil {
			return llamaServerMultimodalPrompt{}, err
		}
		result.MultimodalData[i] = data
	}
	if len(media) == 0 || !strings.Contains(prompt, "[img-") {
		return result, nil
	}
	tag := func(id int) string { return "[img-" + strconv.Itoa(id) + "]" }
	if len(media) == 1 {
		result.PromptString = strings.Replace(prompt, tag(media[0].ID), marker, 1)
		return result, nil
	}

	type binding struct {
		offset, width int
		data          []byte
	}
	slots := make([]binding, len(media))
	pending := make(map[string][]int, len(media))
	for i, attachment := range media {
		slots[i] = binding{offset: len(prompt), data: result.MultimodalData[i]}
		key := tag(attachment.ID)
		pending[key] = append(pending[key], i)
	}
	size := len(prompt)
	for start := 0; len(pending) > 0; {
		match := numberedMediaTag.FindStringIndex(prompt[start:])
		if match == nil {
			break
		}
		offset, end := start+match[0], start+match[1]
		start = end
		key := prompt[offset:end]
		if ids := pending[key]; len(ids) != 0 {
			slots[ids[0]].offset, slots[ids[0]].width = offset, len(key)
			size += len(marker) - len(key)
			if len(ids) == 1 {
				delete(pending, key)
			} else {
				pending[key] = ids[1:]
			}
		}
	}

	// Keep unnumbered native markers in arrival order, including mixed raw
	// and rendered prompts. Extra payloads remain visible to runner validation.
	native := 0
	for i := range slots {
		if slots[i].width == 0 {
			if offset := strings.Index(prompt[native:], marker); offset >= 0 {
				slots[i].offset = native + offset
				native = slots[i].offset + len(marker)
			} else {
				break
			}
		}
	}
	slices.SortStableFunc(slots, func(a, b binding) int { return a.offset - b.offset })
	var out strings.Builder
	start := 0
	for i, slot := range slots {
		result.MultimodalData[i] = slot.data
		if slot.width > 0 {
			if start == 0 {
				out.Grow(size)
			}
			out.WriteString(prompt[start:slot.offset])
			out.WriteString(marker)
			start = slot.offset + slot.width
		}
	}
	if start > 0 {
		out.WriteString(prompt[start:])
		result.PromptString = out.String()
	}
	return result, nil
}

// The same attachment can be sent to /apply-template several times and
// finally to /chat/completions. Convert WebP once for that request only.
// Count both the original byte key and the PNG buffer's full capacity.
const maxNativeMediaReuse = 4 << 20

type nativeMediaReuse struct {
	mu     sync.Mutex
	images map[string][]byte
	size   int
}

// EnableMediaReuse lets sizing and submission share converted attachments
// without changing the caller's messages or the projector's token estimates.
func (req *ChatRequest) EnableMediaReuse() {
	req.mediaReuse = &nativeMediaReuse{}
}

func (c *nativeMediaReuse) imageBytes(data []byte) ([]byte, error) {
	if c == nil || len(data) >= maxNativeMediaReuse || len(data) < 12 ||
		!bytes.Equal(data[:4], []byte("RIFF")) || http.DetectContentType(data) != "image/webp" {
		return llamaServerMediaBytes(data)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if png, ok := c.images[string(data)]; ok {
		return png, nil
	}
	png, err := llamaServerMediaBytes(data)
	if err == nil && len(c.images) < 8 && len(data)+cap(png) <= maxNativeMediaReuse-c.size {
		if c.images == nil {
			c.images = make(map[string][]byte)
		}
		c.images[string(data)] = png
		c.size += len(data) + cap(png)
	}
	return png, err
}

// Completion and embedding prompts carry a single array of base64 strings.
// Leave a null placeholder for large arrays so encoding/json never grows a
// scratch buffer for their contents. Only change the local prompt copy.
func splitNativeMedia(prompt any) (any, [][]byte) {
	if p, ok := prompt.(llamaServerMultimodalPrompt); ok {
		size := 0
		for _, data := range p.MultimodalData {
			size += len(data)
			// Avoid copying a much longer text prompt for a small attachment.
			if size >= 4096 && size >= len(p.PromptString) {
				media := p.MultimodalData
				p.MultimodalData = nil
				return p, media
			}
		}
	}
	return prompt, nil
}

func encodeNativeMedia(header []byte, media [][]byte) ([]byte, error) {
	// Only escaped prompt text and typed options can precede this field.
	// In particular a raw completion schema always follows it.
	const key = `,"multimodal_data":`
	head, tail, ok := bytes.Cut(header, []byte(key+"null"))
	if !ok {
		return nil, errors.New("missing native multimodal data field")
	}
	size := len(header) - len("null") + len("[]") + len(media) - 1 // commas
	for _, data := range media {
		if data == nil {
			size += len("null")
		} else {
			size += 2 + base64.StdEncoding.EncodedLen(len(data))
		}
	}
	wire := make([]byte, 0, size)
	wire = append(wire, head...)
	wire = append(wire, key...)
	wire = append(wire, '[')
	for i, data := range media {
		if i != 0 {
			wire = append(wire, ',')
		}
		if data == nil {
			wire = append(wire, "null"...)
			continue
		}
		wire = append(wire, '"')
		wire = base64.StdEncoding.AppendEncode(wire, data)
		wire = append(wire, '"')
	}
	wire = append(wire, ']')
	return append(wire, tail...), nil
}

// Encode large images directly into the final wire body. The JSON encoder
// handles all text and MIME prefixes, but need not copy or escape base64.
type nativeImageHistory struct {
	messages []nativeChatMessage[any]
	images   [][]byte
}

func (h *nativeImageHistory) MarshalJSON() ([]byte, error) {
	header, err := json.Marshal(h.messages)
	if err != nil {
		return nil, err
	}
	return h.withImages(header)
}

func (h *nativeImageHistory) withImages(header []byte) ([]byte, error) {
	size := len(header)
	for _, data := range h.images {
		size += 1 + base64.StdEncoding.EncodedLen(len(data))
	}
	wire := make([]byte, 0, size)
	// Only deferred URLs omit the comma. The raw closing quotes and keys
	// cannot occur inside escaped text or tool arguments. Arbitrary JSON
	// (schema and tool definitions) always follows the typed message list.
	const marker = `;base64"},"type":"image_url"}`
	for _, data := range h.images {
		pos := bytes.Index(header, []byte(marker))
		if pos < 0 {
			return nil, errors.New("missing native chat image URL")
		}
		pos += len(";base64")
		wire = append(wire, header[:pos]...)
		wire = append(wire, ',')
		wire = base64.StdEncoding.AppendEncode(wire, data)
		header = header[pos:]
	}
	return append(wire, header...), nil
}

// Write the prefix and encoded image into the same string allocation.
func imageDataURL(mime string, data []byte) string {
	var url strings.Builder
	url.Grow(len("data:;base64,") + len(mime) + base64.StdEncoding.EncodedLen(len(data)))
	url.WriteString("data:")
	url.WriteString(mime)
	url.WriteString(";base64,")
	enc := base64.NewEncoder(base64.StdEncoding, &url)
	// strings.Builder writes always succeed. Close flushes the final 1–2 bytes.
	_, _ = enc.Write(data)
	_ = enc.Close()
	return url.String()
}

func NewMediaData(id int, data []byte) MediaData {
	return MediaData{
		Data: data,
		ID:   id,
		Kind: DetectMediaKind(data),
	}
}

func DetectMediaKind(data []byte) MediaKind {
	if _, ok := AudioFormat(data); ok {
		return MediaKindAudio
	}
	if strings.HasPrefix(http.DetectContentType(data), "image/") {
		return MediaKindImage
	}
	return MediaKindUnknown
}

func AudioFormat(data []byte) (string, bool) {
	if len(data) >= 12 && bytes.Equal(data[:4], []byte("RIFF")) && bytes.Equal(data[8:12], []byte("WAVE")) {
		return "wav", true
	}
	if len(data) >= 3 && bytes.Equal(data[:3], []byte("ID3")) {
		return "mp3", true
	}
	if len(data) >= 2 && data[0] == 0xff && data[1]&0xe0 == 0xe0 {
		return "mp3", true
	}
	return "", false
}
