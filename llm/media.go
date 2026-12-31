package llm

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"hash/maphash"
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
// finally to /chat/completions. Reuse WebP conversions for that request only.
// Count both the original byte key and the PNG buffer's full capacity.
const (
	maxNativeMediaReuse   = 4 << 20
	maxNativeMediaEntries = 8
)

var mediaAdmissionSeed = maphash.MakeSeed()

type nativeMediaReuse struct {
	mu     sync.Mutex
	images map[string][]byte
	size   int
	order  []string // oldest first, shares the map's owned keys
	recent [maxNativeMediaEntries]uint64
	next   int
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
	slot := c.next
	c.next = (slot + 1) % len(c.recent)
	if png, ok := c.images[string(data)]; ok {
		c.recent[slot] = 0
		if len(c.order) <= 1 {
			return png, nil
		}
		for i, key := range c.order {
			if key == string(data) {
				copy(c.order[i:], c.order[i+1:])
				c.order[len(c.order)-1] = key
				break
			}
		}
		return png, nil
	}
	png, err := llamaServerMediaBytes(data)
	size := len(data) + len(png)
	if err != nil || size > maxNativeMediaReuse {
		c.recent[slot] = 0
		return png, err
	}
	// A full-history scan should not displace the whole cache. When a
	// smaller window repeats, admit its overflow and retire older turns.
	// Hashes only guide admission. Lookups always compare the full bytes.
	if len(c.images) >= maxNativeMediaEntries || size > maxNativeMediaReuse-c.size {
		tag := maphash.Bytes(mediaAdmissionSeed, data) | 1
		repeated := slices.Contains(c.recent[:], tag)
		c.recent[slot] = tag
		if !repeated || len(c.order) == 0 {
			return png, nil
		}
		for len(c.images) >= maxNativeMediaEntries || size > maxNativeMediaReuse-c.size {
			old := c.order[0]
			c.order = slices.Delete(c.order, 0, 1)
			c.size -= len(old) + cap(c.images[old])
			delete(c.images, old)
		}
	}
	c.recent[slot] = 0
	if len(data)+cap(png) > maxNativeMediaReuse-c.size {
		// Drop the encoder buffer's spare capacity if only the payload fits.
		compact := make([]byte, len(png))
		copy(compact, png)
		png = compact
	}
	if c.images == nil {
		c.images = make(map[string][]byte)
		c.order = make([]string, 0, maxNativeMediaEntries)
	}
	key := string(data)
	c.images[key] = png
	c.order = append(c.order, key)
	c.size += len(data) + cap(png)
	return png, nil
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
			if size >= deferredMediaSize && size >= len(p.PromptString) {
				media := p.MultimodalData
				p.MultimodalData = nil
				return p, media
			}
		}
	}
	return prompt, nil
}

const deferredMediaSize = 4096

// During one encoding, repeated attachments can copy an earlier base64
// span from the same wire buffer. Keep only a few source views and offsets.
// Every occurrence still gets its own bytes and its own position on the wire.
type nativeMediaEncoder struct {
	recent [4]struct {
		source []byte
		offset int
	}
	next int
}

func (e *nativeMediaEncoder) appendBase64(wire, data []byte) []byte {
	if len(data) >= deferredMediaSize {
		for _, prev := range e.recent {
			if bytes.Equal(data, prev.source) {
				end := prev.offset + base64.StdEncoding.EncodedLen(len(data))
				return append(wire, wire[prev.offset:end]...)
			}
		}
		e.recent[e.next].source = data
		e.recent[e.next].offset = len(wire)
		e.next = (e.next + 1) % len(e.recent)
	}
	return base64.StdEncoding.AppendEncode(wire, data)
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
	var enc nativeMediaEncoder
	for i, data := range media {
		if i != 0 {
			wire = append(wire, ',')
		}
		if data == nil {
			wire = append(wire, "null"...)
			continue
		}
		wire = append(wire, '"')
		wire = enc.appendBase64(wire, data)
		wire = append(wire, '"')
	}
	wire = append(wire, ']')
	return append(wire, tail...), nil
}

type nativeChatAttachment struct {
	data  []byte
	audio bool
}

// Encode large attachments directly into the final wire body. The JSON
// encoder handles text, audio formats and image MIME prefixes.
type nativeMediaHistory struct {
	messages []nativeChatMessage[any]
	media    []nativeChatAttachment
}

func (h *nativeMediaHistory) MarshalJSON() ([]byte, error) {
	header, err := json.Marshal(h.messages)
	if err != nil {
		return nil, err
	}
	return h.withMedia(header)
}

func (h *nativeMediaHistory) withMedia(header []byte) ([]byte, error) {
	size := len(header)
	for _, part := range h.media {
		size += base64.StdEncoding.EncodedLen(len(part.data))
		if part.audio {
			size += 2 - len("null") // quoted data replaces null
		} else {
			size++ // comma in the data URL
		}
	}
	wire := make([]byte, 0, size)
	// Only deferred media has a null audio payload or a data URL without
	// its comma. Escaped text and tool arguments cannot contain these raw
	// keys. Arbitrary JSON schemas always follow the typed message list.
	const marker = `;base64"},"type":"image_url"}`
	const audio = `"input_audio":{"data":`
	var enc nativeMediaEncoder
	for _, part := range h.media {
		if part.audio {
			head, tail, ok := bytes.Cut(header, []byte(audio+"null"))
			if !ok {
				return nil, errors.New("missing native chat audio data")
			}
			wire = append(wire, head...)
			wire = append(wire, audio...)
			wire = append(wire, '"')
			wire = enc.appendBase64(wire, part.data)
			wire = append(wire, '"')
			header = tail
			continue
		}
		pos := bytes.Index(header, []byte(marker))
		if pos < 0 {
			return nil, errors.New("missing native chat image URL")
		}
		pos += len(";base64")
		wire = append(wire, header[:pos]...)
		wire = append(wire, ',')
		wire = enc.appendBase64(wire, part.data)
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
