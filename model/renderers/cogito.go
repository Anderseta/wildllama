package renderers

import (
	"encoding/json"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

type CogitoRenderer struct {
	isThinking bool
}

func (r *CogitoRenderer) LeadingBOS() string {
	return "<｜begin▁of▁sentence｜>"
}

func (r *CogitoRenderer) Render(messages []api.Message, tools []api.Tool, thinkValue *api.ThinkValue) (string, error) {
	var sb promptBuilder

	const defaultPrompt = "You are Cogito, an AI assistant created by Deep Cogito, which is an AI research lab based in San Francisco."

	// thinking is enabled: model must support it AND user must request it (true)
	enableThinking := r.isThinking && (thinkValue != nil && thinkValue.Bool())

	var systemPrompt string
	var conversationMessages []api.Message

	if len(messages) > 0 && messages[0].Role == "system" {
		systemPrompt = messages[0].Content
		conversationMessages = messages[1:]
	} else {
		conversationMessages = messages
	}

	sb.WriteString(r.LeadingBOS())
	if enableThinking {
		sb.WriteString("Enable deep thinking subroutine.\n\n")
	}
	sb.WriteString(defaultPrompt)
	if systemPrompt != "" {
		sb.WriteString("\n\n")
		sb.writeContent(systemPrompt)
		if enableThinking {
			sb.WriteString("\n\n")
		}
	}

	if len(tools) > 0 {
		sb.WriteString("\nYou have the following functions available:\n")
		enc := json.NewEncoder(&sb)
		enc.SetIndent("", "    ")
		for i := range tools {
			sb.WriteString("```json\n")
			// Encode supplies the newline. Preserve an empty block on error.
			if err := enc.Encode(&tools[i]); err != nil {
				sb.WriteByte('\n')
			}
			sb.WriteString("```\n")
		}
	}

	outputsOpen := false
	isLastUser := false

	for i, message := range conversationMessages {
		switch message.Role {
		case "user":
			isLastUser = true
			sb.WriteString("<｜User｜>")
			sb.writeContent(message.Content)
			sb.WriteString("<｜Assistant｜>")

		case "assistant":
			isLastUser = false

			if len(message.ToolCalls) > 0 {
				sb.writeContent(message.Content)

				sb.WriteString("<｜tool▁calls▁begin｜>")

				for j, toolCall := range message.ToolCalls {
					sb.WriteString("<｜tool▁call▁begin｜>function<｜tool▁sep｜>" + toolCall.Function.Name)

					argsJSON, _ := json.Marshal(toolCall.Function.Arguments)
					sb.WriteString("\n```json\n")
					sb.Write(argsJSON)
					sb.WriteString("\n```")
					sb.WriteString("<｜tool▁call▁end｜>")

					if j < len(message.ToolCalls)-1 {
						sb.WriteString("\n")
					}
				}

				sb.WriteString("<｜tool▁calls▁end｜><｜end▁of▁sentence｜>")
			} else {
				sb.writeContent(message.Content)
				sb.WriteString("<｜end▁of▁sentence｜>")
			}

		case "tool":
			isLastUser = false

			if !outputsOpen {
				sb.WriteString("<｜tool▁outputs▁begin｜>")
				outputsOpen = true
			}

			sb.WriteString("<｜tool▁output▁begin｜>")
			sb.writeContent(message.Content)
			sb.WriteString("<｜tool▁output▁end｜>")

			hasNextTool := i+1 < len(conversationMessages) && conversationMessages[i+1].Role == "tool"
			if hasNextTool {
				sb.WriteString("\n")
			} else {
				sb.WriteString("<｜tool▁outputs▁end｜>")
				outputsOpen = false
			}
		}
	}

	if outputsOpen {
		sb.WriteString("<｜tool▁outputs▁end｜>")
	}

	if !isLastUser {
		sb.WriteString("<｜Assistant｜>")
	}

	if enableThinking {
		sb.WriteString("<think>\n")
	}

	return sb.String(), nil
}

func (r *CogitoRenderer) Thinking() *model.Thinking {
	values := []any{false}
	if r.isThinking {
		values = append(values, true)
	}
	return &model.Thinking{Values: values, Default: false}
}
