package parsers

import (
	"context"
	"log/slog"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

type qwen35ParserState int

const (
	qwen35ParserStateCollectingThinking qwen35ParserState = iota
	qwen35ParserStateThinkingDoneEatingWhitespace
	qwen35ParserStateCollectingContent
)

const (
	qwen35ThinkingOpenTag  = "<think>"
	qwen35ThinkingCloseTag = "</think>"
	qwen35ToolCallOpenTag  = "<tool_call>"
)

// Qwen35Parser handles qwen3.5 reasoning extraction and delegates post-thinking
// content (including XML tool calls) to Qwen3CoderParser.
type Qwen35Parser struct {
	toolParser Qwen3CoderParser

	state    qwen35ParserState
	buffer   strings.Builder
	utf8Tail streamUTF8Tail
	// Some checkpoints may emit an explicit leading <think> even when the
	// prompt already opened thinking. Strip at most one such tag.
	allowLeadingThinkOpenTag bool
	trimLeadingThinkingSpace bool
}

func (p *Qwen35Parser) HasToolSupport() bool {
	return true
}

func (p *Qwen35Parser) HasThinkingSupport() bool {
	return true
}

func (p *Qwen35Parser) ThinkingClose() []string {
	if p.state == qwen35ParserStateCollectingThinking {
		return []string{qwen35ThinkingCloseTag}
	}
	return nil
}

func (p *Qwen35Parser) PreservedTokens() []string {
	return []string{
		qwen35ThinkingOpenTag,
		qwen35ThinkingCloseTag,
		toolOpenTag,
		toolCloseTag,
	}
}

func (p *Qwen35Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.buffer.Reset()
	p.utf8Tail = ""
	p.toolParser = Qwen3CoderParser{}
	p.toolParser.Init(tools, nil, nil)

	thinkingEnabled := thinkValue != nil && thinkValue.Bool()
	if thinkValue == nil {
		thinkingEnabled = true
	}

	assistantPrefill := lastMessage != nil && lastMessage.Role == "assistant" && lastMessage.Content != ""
	if thinkingEnabled && !assistantPrefill {
		p.state = qwen35ParserStateCollectingThinking
		p.allowLeadingThinkOpenTag = true
		p.trimLeadingThinkingSpace = false
	} else {
		p.state = qwen35ParserStateCollectingContent
		p.allowLeadingThinkOpenTag = false
		p.trimLeadingThinkingSpace = false
	}

	return tools
}

func (p *Qwen35Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	// Once thinking ends, the tool parser owns all remaining deltas,
	// including the empty terminal chunk that drains its buffered content.
	if p.state == qwen35ParserStateCollectingContent {
		return p.toolParser.Add(s, done)
	}
	if p.state == qwen35ParserStateCollectingThinking && !p.allowLeadingThinkOpenTag && !p.trimLeadingThinkingSpace {
		if text, ok := splitQwenTextDelta(&p.buffer, s, done, qwen35ThinkingCloseTag, qwen35ToolCallOpenTag); ok {
			return "", text, nil, nil
		}
	}

	// A delta can cross from reasoning to content only once. Borrow its
	// slices directly and keep only the suffix still open to interpretation.
	if p.buffer.Len() > 0 {
		p.buffer.WriteString(s)
		s = p.buffer.String()
	}
	thinking, rest, pending := p.splitThinking(s, done)
	keepParserSuffix(&p.buffer, pending)
	if logutil.TraceEnabled(context.Background()) {
		logutil.Trace("qwen3.5 delta parsed", "thinking", thinking, "content", rest, "state", p.state, "buffer", pending)
	}
	if rest == "" {
		return "", thinking, nil, nil
	}
	content, _, calls, err = p.toolParser.Add(rest, done)
	if err != nil {
		slog.Warn("qwen3.5 tool call parsing failed", "error", err)
		return "", "", nil, err
	}
	return content, thinking, calls, nil
}

func (p *Qwen35Parser) splitThinking(s string, done bool) (thinking, content, pending string) {
	if p.state == qwen35ParserStateCollectingThinking {
		if p.allowLeadingThinkOpenTag {
			trimmed := strings.TrimLeftFunc(s, unicode.IsSpace)
			if text, ok := strings.CutPrefix(trimmed, qwen35ThinkingOpenTag); ok {
				s = text
				p.trimLeadingThinkingSpace = true
			} else if !done && strings.HasPrefix(qwen35ThinkingOpenTag, trimmed) {
				// If the opening tag turns out to be literal text, preserve
				// its original leading whitespace too.
				return "", "", s
			}
			p.allowLeadingThinkOpenTag = false
		}
		if p.trimLeadingThinkingSpace {
			s = strings.TrimLeftFunc(s, unicode.IsSpace)
			if s == "" {
				return "", "", ""
			}
			p.trimLeadingThinkingSpace = false
		}

		// A tool can start without </think>. Any later thinking tags
		// belong to its payload, and a truncated call retains the opener.
		before, after, closed := strings.Cut(s, qwen35ThinkingCloseTag)
		if tool := strings.Index(before, qwen35ToolCallOpenTag); tool >= 0 {
			p.state = qwen35ParserStateCollectingContent
			return strings.TrimRightFunc(before[:tool], unicode.IsSpace), s[tool:], ""
		}
		if !closed {
			if done {
				return s, "", ""
			}
			end := len(s) - max(overlap(s, qwen35ThinkingCloseTag), overlap(s, qwen35ToolCallOpenTag))
			end -= trailingWhitespaceLen(s[:end])
			return s[:end], "", s[end:]
		}
		thinking = strings.TrimRightFunc(before, unicode.IsSpace)
		p.state = qwen35ParserStateThinkingDoneEatingWhitespace
		s = after
	}

	content = strings.TrimLeftFunc(s, unicode.IsSpace)
	if content != "" {
		p.state = qwen35ParserStateCollectingContent
	}
	return thinking, content, ""
}
