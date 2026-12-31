package thinking

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

type thinkingState int

const (
	// We're looking for the opening tag, but we haven't seen any non-whitespace
	// characters yet
	thinkingState_LookingForOpening thinkingState = iota
	// We've seen the opening tag, but we haven't seen any non-whitespace
	// characters yet (we want to eat any whitespace between the opening tag and
	// the thinking content)
	thinkingState_ThinkingStartedEatingWhitespace
	// We've seen non-whitespace characters after the opening tag, but we haven't
	// seen the closing tag yet
	thinkingState_Thinking
	// We've seen the closing tag, but we haven't seen any non-whitespace
	// characters after the closing tag yet (we want to eat any whitespace between
	// the closing tag and the content)
	thinkingState_ThinkingDoneEatingWhitespace
	// We've seen the closing tag and seen at least one non-whitespace character
	// after it
	thinkingState_ThinkingDone
)

func (s thinkingState) String() string {
	switch s {
	case thinkingState_LookingForOpening:
		return "LookingForOpening"
	case thinkingState_ThinkingStartedEatingWhitespace:
		return "ThinkingStartedEatingWhitespace"
	case thinkingState_Thinking:
		return "Thinking"
	case thinkingState_ThinkingDoneEatingWhitespace:
		return "ThinkingDoneEatingWhitespace"
	case thinkingState_ThinkingDone:
		return "ThinkingDone"
	default:
		return "Unknown"
	}
}

type Parser struct {
	state      thinkingState
	OpeningTag string
	ClosingTag string

	// A possible delimiter can straddle chunks. Leading whitespace must also
	// be retained until we know whether the stream starts with an opening tag.
	pending           strings.Builder
	leadingSpaceBytes int
}

// AddContent returns the reasoning and visible text that are unambiguous after this chunk.
func (s *Parser) AddContent(content string) (string, string) {
	if s.state == thinkingState_ThinkingDone {
		return "", content
	}

	buffered := s.pending.Len() != 0
	if buffered {
		s.pending.WriteString(content)
		content = s.pending.String()
	}
	if s.state == thinkingState_LookingForOpening {
		trimmed := strings.TrimLeftFunc(content[s.leadingSpaceBytes:], unicode.IsSpace)
		if strings.HasPrefix(trimmed, s.OpeningTag) {
			_, content, _ = cutTag(trimmed, s.OpeningTag)
			s.state = thinkingState_ThinkingStartedEatingWhitespace
		} else if strings.HasPrefix(s.OpeningTag, trimmed) {
			if !buffered {
				s.pending.WriteString(content)
			}
			s.leadingSpaceBytes = len(content) - len(trimmed)
			return "", ""
		} else {
			s.pending.Reset()
			s.state = thinkingState_ThinkingDone
			return "", content
		}
	}
	s.pending.Reset()

	if s.state == thinkingState_ThinkingStartedEatingWhitespace || s.state == thinkingState_ThinkingDoneEatingWhitespace {
		content = strings.TrimLeftFunc(content, unicode.IsSpace)
		if content == "" {
			return "", ""
		}
		if s.state == thinkingState_ThinkingDoneEatingWhitespace {
			s.state = thinkingState_ThinkingDone
			return "", content
		}
		s.state = thinkingState_Thinking
	}

	// Ordinary reasoning chunks rarely contain even the first byte of a
	// delimiter. Without it, neither a complete nor a split tag can start.
	if s.ClosingTag != "" && strings.IndexByte(content, s.ClosingTag[0]) < 0 {
		return content, ""
	}
	if before, after, found := cutTag(content, s.ClosingTag); found {
		after = strings.TrimLeftFunc(after, unicode.IsSpace)
		s.state = thinkingState_ThinkingDone
		if after == "" {
			s.state = thinkingState_ThinkingDoneEatingWhitespace
		}
		return before, after
	}

	// Copy only an ambiguous suffix into the next round. A tiny fragment
	// should not keep an entire generation chunk alive in the parser.
	k := overlap(content, s.ClosingTag)
	if k > 0 {
		s.pending.WriteString(content[len(content)-k:])
	}
	return content[:len(content)-k], ""
}

// AddChunk finishes any pending delimiter when the stream ends. A partial
// opening tag is visible text. A partial closing tag belongs to reasoning.
func (s *Parser) AddChunk(content string, done bool) (string, string) {
	thought, answer := s.AddContent(content)
	if done && s.pending.Len() != 0 {
		if s.state == thinkingState_LookingForOpening {
			answer += s.pending.String()
		} else {
			thought += s.pending.String()
		}
		s.pending.Reset()
		s.leadingSpaceBytes = 0
	}
	return thought, answer
}

// An empty separator historically splits on UTF-8 rune boundaries.
func cutTag(content, tag string) (string, string, bool) {
	if tag != "" {
		return strings.Cut(content, tag)
	}
	_, size := utf8.DecodeRuneInString(content)
	return content[:size], content[size:], true
}

// longest overlap between suffix of s and prefix of delim
func overlap(s, delim string) int {
	max := min(len(delim), len(s))
	for i := max; i > 0; i-- {
		if strings.HasSuffix(s, delim[:i]) {
			return i
		}
	}
	return 0
}
