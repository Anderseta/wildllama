package renderers

import (
	"encoding/json"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

type Qwen3VLRenderer struct {
	isThinking bool

	emitEmptyThinkOnNoThink bool
	useImgTags              bool
}

func (r *Qwen3VLRenderer) LeadingBOS() string {
	return ""
}

func (r *Qwen3VLRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	system, messages, err := qwenRenderHistory(messages, false)
	if err != nil {
		return "", err
	}
	if len(messages) > 0 && messages[0].Role == "system" {
		system = qwenInstructionPrefix{messages[0].Content}
	}
	var sb promptBuilder

	isThinking := r.isThinking
	if think != nil {
		isThinking = think.Bool()
	}

	historySize := qwenHistoryBytes(messages, false)
	if len(tools) > 0 {
		sb.WriteString(imStartTag + "system\n")
		if system != nil {
			system.writeTo(&sb)
			sb.WriteString("\n\n")
		}
		sb.WriteString("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>")
		writeQwenToolSchemas(&sb, tools)
		sb.WriteString("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
		sb.Grow(historySize)
	} else if system != nil {
		sb.Grow(historySize + len(imStartTag+"system\n"+imEndTag+"\n") + system.inlineBytes())
		sb.WriteString("<|im_start|>system\n")
		system.writeTo(&sb)
		sb.WriteString("<|im_end|>\n")
	} else {
		sb.Grow(historySize)
	}
	lastQueryIndex := len(messages) - 1 // so this is the last user message

	for i := len(messages) - 1; i >= 0; i-- {
		message := &messages[i]
		if message.Role == "user" {
			// Check if content starts with <tool_response> and ends with </tool_response>
			content, _ := qwenVisionContent(message, 0, r.useImgTags)
			if !(strings.HasPrefix(content, "<tool_response>") && strings.HasSuffix(content, "</tool_response>")) {
				lastQueryIndex = i
				break
			}
		}
	}

	var toolArgs *json.Encoder
	imageOffset := 0
	for i := range messages {
		message := &messages[i]
		content, nextImageOffset := qwenVisionContent(message, imageOffset, r.useImgTags)
		imageOffset = nextImageOffset

		lastMessage := i == len(messages)-1
		prefill := lastMessage && message.Role == "assistant"

		if message.Role == "user" || message.Role == "system" && i != 0 {
			sb.WriteString(imStartTag + message.Role + "\n")
			sb.writeContent(content)
			sb.WriteString(imEndTag + "\n")
		} else if message.Role == "assistant" {
			sb.WriteString(imStartTag + "assistant\n")
			if isThinking && i > lastQueryIndex && (lastMessage || message.Thinking != "") {
				sb.WriteString("<think>\n")
				sb.writeContent(strings.Trim(message.Thinking, "\n"))
				// Only a final thinking-only prefill can leave the block open.
				if !prefill || content != "" || len(message.ToolCalls) > 0 {
					sb.WriteString("\n</think>\n\n")
					sb.writeContent(strings.TrimLeft(content, "\n"))
				}
			} else {
				sb.writeContent(content)
			}

			if len(message.ToolCalls) > 0 {
				if toolArgs == nil {
					toolArgs = json.NewEncoder(&spacedPromptWriter{dst: &sb})
				}
				for j, toolCall := range message.ToolCalls {
					if j > 0 || content != "" {
						sb.WriteString("\n")
					}

					sb.WriteString("<tool_call>\n{\"name\": \"")
					sb.WriteString(toolCall.Function.Name)
					sb.WriteString("\", \"arguments\": ")
					_ = toolArgs.Encode(toolCall.Function.Arguments)
					sb.WriteString("}\n</tool_call>")
				}
			}

			if !prefill {
				sb.WriteString("<|im_end|>\n")
			}
		} else if message.Role == "tool" {
			if i == 0 || messages[i-1].Role != "tool" {
				sb.WriteString("<|im_start|>user")
			}
			sb.WriteString("\n<tool_response>\n")
			sb.writeContent(content)
			sb.WriteString("\n</tool_response>")
			if i == len(messages)-1 || messages[i+1].Role != "tool" {
				sb.WriteString("<|im_end|>\n")
			}
		}

		// prefill at the end
		if lastMessage && !prefill {
			sb.WriteString("<|im_start|>assistant\n")
			if isThinking {
				sb.WriteString("<think>\n")
			} else if r.emitEmptyThinkOnNoThink {
				sb.WriteString("<think>\n\n</think>\n\n")
			}
		}
	}

	return sb.String(), nil
}

func (r *Qwen3VLRenderer) Thinking() *model.Thinking {
	values := []any{false}
	if r.isThinking {
		values = append(values, true)
	}
	return &model.Thinking{Values: values, Default: r.isThinking}
}
