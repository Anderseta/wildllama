package renderers

import (
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// renderContentWithImageTags preserves the legacy server-side placeholder
// semantics for explicit [img] tokens: replace placeholders in order, and
// only prepend tags for any remaining images without placeholders.
func renderContentWithImageTags(content string, imageCount int, imageOffset int) (string, int) {
	if imageCount == 0 {
		return content, imageOffset
	}

	if strings.Contains(content, "[img-") {
		return content, imageOffset + imageCount
	}

	return NumberImagePlaceholders(content, imageOffset, imageCount, true), imageOffset + imageCount
}

// NumberImagePlaceholders replaces [img] in order and prepends tags for any
// remaining images. Some templates separate these prefix tags from the text.
func NumberImagePlaceholders(content string, firstID, count int, spaceAfterPrefix bool) string {
	if count <= 0 {
		return content
	}
	const marker = "[img]"
	rest := content
	placed := 0
	for placed < count {
		_, tail, found := strings.Cut(rest, marker)
		if !found {
			break
		}
		rest = tail
		placed++
	}

	var out strings.Builder
	var digits [20]byte
	tagSize := len("[img-]") + len(strconv.AppendInt(digits[:0], int64(firstID+count-1), 10))
	size := len(content) - len(marker)*placed + tagSize*count
	space := false
	if placed < count && spaceAfterPrefix && content != "" {
		r, _ := utf8.DecodeRuneInString(content)
		space = r != utf8.RuneError && !unicode.IsSpace(r)
		if space {
			size++
		}
	}
	out.Grow(size)
	writeTag := func(id int) {
		out.WriteString("[img-")
		out.Write(strconv.AppendInt(digits[:0], int64(id), 10))
		out.WriteByte(']')
	}
	for i := placed; i < count; i++ {
		writeTag(firstID + i)
	}
	if space {
		out.WriteByte(' ')
	}
	rest = content
	for i := 0; i < placed; i++ {
		head, tail, _ := strings.Cut(rest, marker)
		out.WriteString(head)
		writeTag(firstID + i)
		rest = tail
	}
	out.WriteString(rest)
	return out.String()
}
