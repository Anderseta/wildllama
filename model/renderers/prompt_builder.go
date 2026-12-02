package renderers

import "strings"

// promptBuilder packs delimiters and short text into the embedded builder.
// Large immutable message strings are copied directly into the final prompt,
// instead of being copied again every time the builder grows.
type promptBuilder struct {
	strings.Builder
	spans []promptSpan
}

type promptSpan struct {
	prefixEnd int
	content   string
}

const promptSpanThreshold = 1024

// Only reserve space for content that will enter the inline buffer.
func inlinePromptBytes(content string) int {
	if len(content) < promptSpanThreshold {
		return len(content)
	}
	return 0
}

func (b *promptBuilder) writeContent(s string) {
	if len(s) < promptSpanThreshold {
		b.WriteString(s)
		return
	}
	b.spans = append(b.spans, promptSpan{b.Len(), s})
}

func (b *promptBuilder) String() string {
	prefixes := b.Builder.String()
	if len(b.spans) == 0 {
		return prefixes
	}

	size := len(prefixes)
	for _, span := range b.spans {
		size += len(span.content)
	}
	var result strings.Builder
	result.Grow(size)
	start := 0
	for _, span := range b.spans {
		result.WriteString(prefixes[start:span.prefixEnd])
		result.WriteString(span.content)
		start = span.prefixEnd
	}
	result.WriteString(prefixes[start:])
	return result.String()
}
