package renderers

import (
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

type GlmOcrRenderer struct {
	useImgTags bool
}

func (r *GlmOcrRenderer) LeadingBOS() string {
	return ""
}

func (r *GlmOcrRenderer) renderContent(message api.Message, imageOffset int) (string, int) {
	if r.useImgTags {
		return renderContentWithImageTags(message.Content, len(message.Images), imageOffset)
	}

	return message.Content, imageOffset
}

func (r *GlmOcrRenderer) Render(messages []api.Message, tools []api.Tool, thinkValue *api.ThinkValue) (string, error) {
	var sb promptBuilder

	sb.WriteString("[gMASK]<sop>")

	writeGLMToolHeader(&sb, tools)

	enableThinking := false
	thinkingExplicitlySet := false
	if thinkValue != nil {
		enableThinking = thinkValue.Bool()
		thinkingExplicitlySet = true
	}

	imageOffset := 0
	for i, message := range messages {
		switch message.Role {
		case "user":
			sb.WriteString("<|user|>\n")
			content, nextOffset := r.renderContent(message, imageOffset)
			imageOffset = nextOffset
			sb.writeContent(content)
			if thinkingExplicitlySet && !enableThinking && !strings.HasSuffix(message.Content, "/nothink") {
				sb.WriteString("/nothink")
			}
		case "assistant":
			sb.WriteString("<|assistant|>\n")
			if message.Thinking != "" {
				sb.WriteString("<think>")
				sb.writeContent(strings.TrimSpace(message.Thinking))
				sb.WriteString("</think>")
			} else {
				sb.WriteString("<think></think>")
			}
			if message.Content != "" {
				sb.WriteString("\n")
				sb.writeContent(strings.TrimSpace(message.Content))
			}
			if len(message.ToolCalls) > 0 {
				for _, toolCall := range message.ToolCalls {
					sb.WriteString("\n<tool_call>" + toolCall.Function.Name)
					writeGLMToolArguments(&sb, toolCall.Function.Arguments)
					sb.WriteString("</tool_call>")
				}
			}
			sb.WriteString("\n")
		case "tool":
			if i == 0 || messages[i-1].Role != "tool" {
				sb.WriteString("<|observation|>")
			}
			content, nextOffset := r.renderContent(message, imageOffset)
			imageOffset = nextOffset
			sb.WriteString("\n<tool_response>\n")
			sb.writeContent(content)
			sb.WriteString("\n</tool_response>\n")
		case "system":
			sb.WriteString("<|system|>\n")
			sb.writeContent(message.Content)
			sb.WriteString("\n")
		}
	}

	sb.WriteString("<|assistant|>\n")
	if thinkingExplicitlySet && !enableThinking {
		sb.WriteString("<think></think>\n")
	}

	return sb.String(), nil
}

func (r *GlmOcrRenderer) Thinking() *model.Thinking {
	return &model.Thinking{Values: []any{false}, Default: false}
}
