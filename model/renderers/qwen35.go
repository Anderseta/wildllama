package renderers

import (
	"fmt"
	"log/slog"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

const (
	qwen35ThinkOpenTag  = "<think>"
	qwen35ThinkCloseTag = "</think>"

	qwen38XHighReasoningInstructions = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
	qwen38LowReasoningInstructions   = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."

	qwen35ToolPostamble = `
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>`
)

type qwen35RendererVariant int

const (
	qwen35RendererDefault qwen35RendererVariant = iota
	qwen35Renderer38
)

type Qwen35Renderer struct {
	isThinking bool
	variant    qwen35RendererVariant

	alwaysRenderAssistantThinkBlock bool
	emitEmptyThinkOnNoThink         bool
	useImgTags                      bool
}

func newQwen38Renderer() *Qwen35Renderer {
	return &Qwen35Renderer{
		isThinking:                      true,
		variant:                         qwen35Renderer38,
		alwaysRenderAssistantThinkBlock: true,
		emitEmptyThinkOnNoThink:         true,
		useImgTags:                      RenderImgTags,
	}
}

func (r *Qwen35Renderer) LeadingBOS() string {
	return ""
}

func qwenVisionContent(message *api.Message, offset int, useImgTags bool) (string, int) {
	if len(message.Images) == 0 {
		return message.Content, offset
	}
	if useImgTags {
		return renderContentWithImageTags(message.Content, len(message.Images), offset)
	}
	const vision = "<|vision_start|><|image_pad|><|vision_end|>"
	var content strings.Builder
	content.Grow(len(message.Content) + len(vision)*len(message.Images))
	for range message.Images {
		content.WriteString(vision)
	}
	content.WriteString(message.Content)
	return content.String(), offset
}

// Histories of short turns otherwise repeatedly grow and copy the inline
// buffer. Long payloads already have their own spans in promptBuilder.
func qwenHistoryBytes(messages []api.Message, alwaysThinkBlock bool) int {
	if len(messages) <= 2 {
		return 0
	}
	size := len(imStartTag + "assistant\n<think>\n\n</think>\n\n")
	for i := range messages {
		m := &messages[i]
		if i == 0 && m.Role == "system" {
			continue // already written
		}
		switch m.Role {
		case "user", "assistant", "system":
			size += len(imStartTag) + len(m.Role) + len(imEndTag) + 2
			if m.Role == "assistant" {
				if alwaysThinkBlock {
					size += len("<think>\n\n</think>\n\n") + inlinePromptBytes(m.Thinking)
				}
				// Count the tags without walking the argument map or encoding
				// nested values twice. VL uses a similar JSON envelope.
				for j := range m.ToolCalls {
					fn := &m.ToolCalls[j].Function
					size += len("<tool_call>\n<function=>\n</function>\n</tool_call>\n") + len(fn.Name)
					size += len("<parameter=argument>\nargument\n</parameter>\n") * fn.Arguments.Len()
				}
			}
		case "tool":
			size += len("\n<tool_response>\n\n</tool_response>")
			if i == 0 || messages[i-1].Role != "tool" {
				size += len(imStartTag + "user" + imEndTag + "\n")
			}
		default:
			continue
		}
		size += inlinePromptBytes(m.Content)
	}
	return size
}

func splitQwen35ReasoningContent(content, messageThinking string, isThinking, extractTaggedReasoning bool) (reasoning string, remaining string) {
	if isThinking && messageThinking != "" {
		return strings.TrimSpace(messageThinking), content
	}

	if !extractTaggedReasoning {
		return "", content
	}

	if idx := strings.Index(content, qwen35ThinkCloseTag); idx != -1 {
		before := content[:idx]
		if open := strings.LastIndex(before, qwen35ThinkOpenTag); open != -1 {
			reasoning = before[open+len(qwen35ThinkOpenTag):]
		} else {
			reasoning = before
		}
		content = strings.TrimLeft(content[idx+len(qwen35ThinkCloseTag):], "\n")
	}

	return strings.TrimSpace(reasoning), content
}

func qwen38ReasoningInstructions(think *api.ThinkValue) (string, error) {
	if think == nil || think.Value == nil {
		return qwen38XHighReasoningInstructions, nil
	}
	if !think.IsValid() {
		return "", fmt.Errorf("invalid thinking value %v", think.Value)
	}
	if !think.Bool() {
		return "", nil
	}

	switch think.String() {
	case "low":
		return qwen38LowReasoningInstructions, nil
	case "medium":
		return "", nil
	case "xhigh":
		return qwen38XHighReasoningInstructions, nil
	default:
		return qwen38XHighReasoningInstructions, nil
	}
}

// NormalizeQwenInstructionMessages adapts history to Qwen templates that accept one leading system turn.
// Fold instruction messages from the effective history into that turn while
// preserving instruction order and the order of all conversation messages.
func NormalizeQwenInstructionMessages(messages []api.Message) ([]api.Message, error) {
	system, turns, err := qwenRenderHistory(messages, true)
	if err != nil || system == nil {
		return turns, err
	}
	normalized := make([]api.Message, 1+len(turns))
	normalized[0] = api.Message{Role: "system", Content: strings.Join(system, "\n\n")}
	copy(normalized[1:], turns)
	return normalized, nil
}

// A nil prefix means the returned history can be rendered as-is. A non-nil
// prefix replaces a leading group of system/developer turns, even if all
// their contents were blank.
type qwenInstructionPrefix []string

func (p qwenInstructionPrefix) inlineBytes() int {
	size := 0
	for i, s := range p {
		if i != 0 {
			size += len("\n\n")
		}
		size += inlinePromptBytes(s)
	}
	return size
}

func (p qwenInstructionPrefix) writeTo(sb *promptBuilder) {
	for i, part := range p {
		if i != 0 {
			sb.WriteString("\n\n")
		}
		sb.writeContent(part)
	}
}

// Qwen3.5 and VL accept interleaved system turns unless a developer turn
// requires folding. Qwen3.8 always normalizes. For leading instructions,
// borrow the rest of the history and write the pieces without joining them.
func qwenRenderHistory(messages []api.Message, foldSystem bool) (qwenInstructionPrefix, []api.Message, error) {
	count := 0
	interleaved := false
	var imageRole string
	for i := range messages {
		role := messages[i].Role
		if role != "system" && role != "developer" {
			continue
		}
		foldSystem = foldSystem || role == "developer"
		interleaved = interleaved || i != count
		if len(messages[i].Images) != 0 && imageRole == "" {
			imageRole = role
		}
		count++
	}
	if !foldSystem || count == 0 {
		return nil, messages, nil
	}
	if imageRole != "" {
		return nil, nil, fmt.Errorf("%s message cannot contain images", imageRole)
	}
	if count == 1 && messages[0].Role == "system" {
		return nil, messages, nil
	}
	parts := make(qwenInstructionPrefix, 0, count)
	// Interleaved instructions must be removed to preserve tool groups and
	// final prefills. Keep a system turn for instruction-only requests too,
	// since it affects the reply prefix and last-query validation.
	instructions, turns := messages[:count], messages[count:]
	materialize := interleaved || count == len(messages)
	if materialize {
		instructions = messages
		turns = make([]api.Message, 1, 1+len(messages)-count)
	}
	for i := range instructions {
		m := &instructions[i]
		if m.Role != "system" && m.Role != "developer" {
			turns = append(turns, *m)
		} else if text := strings.TrimSpace(m.Content); text != "" {
			parts = append(parts, text)
		}
	}
	if materialize {
		turns[0] = api.Message{Role: "system", Content: strings.Join(parts, "\n\n")}
		return nil, turns, nil
	}
	return parts, turns, nil
}

func (r *Qwen35Renderer) lastQueryIndex(messages []api.Message) (int, error) {
	if r.variant == qwen35Renderer38 && len(messages) == 0 {
		return 0, fmt.Errorf("no messages provided")
	}
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != "user" {
			continue
		}
		content, _ := qwenVisionContent(&messages[i], 0, r.useImgTags)
		content = strings.TrimSpace(content)
		if !(strings.HasPrefix(content, "<tool_response>") && strings.HasSuffix(content, "</tool_response>")) {
			return i, nil
		}
	}
	if r.variant == qwen35Renderer38 {
		return 0, fmt.Errorf("no user query found in messages")
	}
	return len(messages) - 1, nil
}

func (r *Qwen35Renderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	system, messages, err := qwenRenderHistory(messages, r.variant == qwen35Renderer38)
	if err != nil {
		return "", err
	}
	lastQueryIndex, err := r.lastQueryIndex(messages)
	if err != nil {
		return "", err
	}

	var sb promptBuilder

	isThinking := r.isThinking
	if think != nil && think.Value != nil {
		isThinking = think.Bool()
	}
	reasoningInstructions := ""
	if r.variant == qwen35Renderer38 {
		var err error
		reasoningInstructions, err = qwen38ReasoningInstructions(think)
		if err != nil {
			return "", err
		}
	}

	replyPrefix := ""
	if len(messages) > 0 && messages[len(messages)-1].Role != "assistant" {
		switch {
		case isThinking:
			replyPrefix = imStartTag + "assistant\n<think>\n"
		case r.emitEmptyThinkOnNoThink:
			replyPrefix = imStartTag + "assistant\n<think>\n\n</think>\n\n"
		default:
			replyPrefix = imStartTag + "assistant\n"
		}
	}

	if len(messages) > 0 && messages[0].Role == "system" {
		content, _ := qwenVisionContent(&messages[0], 0, r.useImgTags)
		system = qwenInstructionPrefix{strings.TrimSpace(content)}
		if system[0] == "" {
			system = system[:0]
		}
	}
	// Reserve the history together with the leading instructions. With
	// tools, wait until the variable-size schema has been written.
	historySize := qwenHistoryBytes(messages, r.alwaysRenderAssistantThinkBlock)
	if len(tools) > 0 {
		sb.Grow(len(qwen35ToolPostamble) + len(reasoningInstructions) + len(replyPrefix))
		sb.WriteString(imStartTag + "system\n")
		if reasoningInstructions != "" {
			sb.WriteString(reasoningInstructions + "\n\n")
		}
		sb.WriteString("# Tools\n\nYou have access to the following functions:\n\n<tools>")
		writeQwenToolSchemas(&sb, tools)
		sb.WriteString(qwen35ToolPostamble)
		if len(system) != 0 {
			sb.WriteString("\n\n")
			system.writeTo(&sb)
		}
		sb.WriteString(imEndTag + "\n")
		sb.Grow(historySize)
	} else if reasoningInstructions != "" || (system != nil && (r.variant != qwen35Renderer38 || len(system) != 0)) {
		size := len(imStartTag+"system\n"+imEndTag+"\n") + len(reasoningInstructions) + system.inlineBytes() + historySize
		if reasoningInstructions != "" && len(system) != 0 {
			size += len("\n\n")
		}
		if len(messages) <= 2 {
			size += len(replyPrefix)
			if len(messages) != 0 && messages[len(messages)-1].Role == "user" {
				size += len(imStartTag+"user\n"+imEndTag+"\n") + inlinePromptBytes(messages[len(messages)-1].Content)
			}
		}
		sb.Grow(size)
		sb.WriteString(imStartTag + "system\n")
		if reasoningInstructions != "" {
			sb.WriteString(reasoningInstructions)
			if len(system) != 0 {
				sb.WriteString("\n\n")
			}
		}
		system.writeTo(&sb)
		sb.WriteString(imEndTag + "\n")
	} else if len(messages) > 0 && len(messages) <= 2 && messages[0].Role == "user" {
		sb.Grow(len(imStartTag+"user\n"+imEndTag+"\n") + inlinePromptBytes(messages[0].Content) + len(replyPrefix))
	} else {
		sb.Grow(historySize)
	}

	imageOffset := 0
	for i := range messages {
		message := &messages[i]
		content, nextImageOffset := qwenVisionContent(message, imageOffset, r.useImgTags)
		imageOffset = nextImageOffset
		content = strings.TrimSpace(content)

		lastMessage := i == len(messages)-1
		prefill := lastMessage && message.Role == "assistant"

		if message.Role == "user" || (message.Role == "system" && i != 0) {
			if r.variant == qwen35Renderer38 && message.Role == "system" {
				slog.Warn("non-leading system message", "renderer", "qwen3.8")
			}
			sb.WriteString(imStartTag + message.Role + "\n")
			sb.writeContent(content)
			sb.WriteString(imEndTag + "\n")
		} else if message.Role == "assistant" {
			renderAssistantThinkBlock := r.alwaysRenderAssistantThinkBlock || (isThinking && i > lastQueryIndex)
			contentReasoning, content := splitQwen35ReasoningContent(
				content,
				message.Thinking,
				renderAssistantThinkBlock,
				r.variant != qwen35Renderer38,
			)

			sb.WriteString(imStartTag + "assistant\n")
			if renderAssistantThinkBlock {
				sb.WriteString("<think>\n")
				sb.writeContent(contentReasoning)
				sb.WriteString("\n</think>\n\n")
			}
			sb.writeContent(content)

			if len(message.ToolCalls) > 0 {
				for j := range message.ToolCalls {
					if j == 0 {
						if strings.TrimSpace(content) != "" {
							sb.WriteString("\n\n")
						}
					} else {
						sb.WriteString("\n")
					}

					writeQwenXMLToolCall(&sb, &message.ToolCalls[j].Function)
				}
			}

			if !prefill {
				sb.WriteString(imEndTag + "\n")
			}
		} else if message.Role == "tool" {
			if i == 0 || messages[i-1].Role != "tool" {
				sb.WriteString(imStartTag + "user")
			}
			sb.WriteString("\n<tool_response>\n")
			sb.writeContent(content)
			sb.WriteString("\n</tool_response>")
			if i == len(messages)-1 || messages[i+1].Role != "tool" {
				sb.WriteString(imEndTag + "\n")
			}
		} else if r.variant == qwen35Renderer38 && message.Role != "system" {
			slog.Warn("unexpected message role", "renderer", "qwen3.8", "role", message.Role)
			sb.WriteString(imStartTag + message.Role + "\n")
			sb.writeContent(content)
			sb.WriteString(imEndTag + "\n")
		}

	}

	sb.WriteString(replyPrefix)
	return sb.String(), nil
}

func (r *Qwen35Renderer) Thinking() *model.Thinking {
	if r.variant == qwen35Renderer38 {
		return &model.Thinking{Values: []any{false, "low", "medium", "xhigh"}, Default: "xhigh"}
	}
	return &model.Thinking{Values: []any{false, true}, Default: r.isThinking}
}
