package parsers

import (
	"strings"

	"github.com/ollama/ollama/api"
)

// AddWithLimit gives the parser a chance to distinguish a token limit from
// a normal stop. Only at the limit do we need to examine the state *after*
// consuming the last bytes, but *before* an EOF drain can turn a partial
// command into ordinary text, a parse error or a best-effort tool call.
// A cut invalidates the entire batch, including calls from earlier deltas.
func AddWithLimit(p Parser, s string, done, atLimit bool) (content, thinking string, calls []api.ToolCall, cut bool, err error) {
	if done && atLimit {
		if pending, ok := p.(interface{ ToolCallOpen() bool }); ok {
			if s != "" {
				content, thinking, calls, err = p.Add(s, false)
				if err != nil {
					return "", "", nil, false, err
				}
			}
			if pending.ToolCallOpen() {
				return content, thinking, nil, true, nil
			}
			tail, thought, more, err := p.Add("", true)
			return content + tail, thinking + thought, append(calls, more...), false, err
		}
	}
	content, thinking, calls, err = p.Add(s, done)
	return content, thinking, calls, false, err
}

func (p *Qwen3CoderParser) ToolCallOpen() bool {
	return p.state == qwenParserState_CollectingToolContent
}

func (p *Qwen35Parser) ToolCallOpen() bool {
	return p.toolParser.ToolCallOpen()
}

func (p *Nemotron3NanoParser) ToolCallOpen() bool {
	return p.toolParser != nil && p.toolParser.ToolCallOpen()
}

func (p *Qwen3Parser) ToolCallOpen() bool {
	return p.state == qwen3ParserStateToolStartedEatingWhitespace || p.state == qwen3ParserStateCollectingToolContent
}

func (p *Qwen3VLParser) ToolCallOpen() bool {
	return p.state == CollectingToolContent
}

func (p *Gemma4Parser) ToolCallOpen() bool {
	return p.state == Gemma4CollectingToolCall
}

func (p *FunctionGemmaParser) ToolCallOpen() bool {
	return p.state == FunctionGemmaCollectingToolCalls
}

func (p *GLM46Parser) ToolCallOpen() bool {
	return p.state == glm46ParserState_ToolStartedEatingWhitespace || p.state == glm46ParserState_CollectingToolContent
}

func (p *CohereParser) ToolCallOpen() bool {
	return p.state == cohereCollectingAction
}

func (p *MinistralParser) ToolCallOpen() bool {
	return p.state == ministralCollectingToolName || p.state == ministralCollectingToolArgs
}

func (p *Olmo3Parser) ToolCallOpen() bool {
	return p.state == olmo3StateToolCalls
}

func (p *CogitoParser) ToolCallOpen() bool {
	return p.state == CogitoCollectingToolCalls
}

func (p *DeepSeek3Parser) ToolCallOpen() bool {
	return p.state == DeepSeekCollectingToolCalls
}

func (p *GlimmerParser) ToolCallOpen() bool {
	// Glimmer can end immediately after a complete ATEM wrapper. Only a
	// declared recipient or an unambiguous wrapper in content is a call.
	body := p.buffer.String()
	if p.state != glimmerParserTool && !(p.holdContent(body) && strings.HasPrefix(strings.TrimSpace(body), glimmerATEMCallsOpen)) {
		return false
	}
	scan := p.toolScan
	return scan.closeIndex(body, glimmerATEMParamOpen, glimmerATEMParamClose, glimmerATEMCallsClose) < 0
}
