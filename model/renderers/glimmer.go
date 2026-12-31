package renderers

import (
	"fmt"
	"reflect"
	"strings"
	"time"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

const (
	glimmerBOS             = "<|begin_of_text|>"
	glimmerStart           = "<|start|>"
	glimmerMessage         = "<|message|>"
	glimmerEndMessage      = "<|eom|>"
	glimmerEndTurn         = "<|eot|>"
	glimmerDefaultSystem   = "You are a helpful AI assistant."
	glimmerKnowledgeCutoff = "2026-01-04"
)

const glimmerToolDefinitionsPrefix = `In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
`

const glimmerToolDefinitionsSuffix = `

Here's an example of how to call a function in the tool set:
(If the tool namespace is not specified, invoke the function directly as ` + "`example_function_name`" + ` rather than ` + "`example_tool_name.example_function_name`" + `)

to=example_tool_name.example_function_name

<atem:function_calls>
<atem:invoke name="example_tool_name.example_function_name">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
</atem:invoke>
</atem:function_calls>`

type GlimmerRenderer struct {
	useImgTags  bool
	currentDate string
}

func (r *GlimmerRenderer) LeadingBOS() string {
	return glimmerBOS
}

func glimmerReasoningStrength(think *api.ThinkValue) string {
	if think == nil {
		return "high"
	}
	if !think.Bool() {
		return "none"
	}
	if think.IsString() {
		return think.String()
	}
	return "high"
}

var glimmerSystemReasoningReplacer = strings.NewReplacer(
	"Reasoning effort", "Reasoning strength",
	"Reasoning Effort", "Reasoning Strength",
	"reasoning effort", "reasoning strength",
	"REASONING EFFORT", "REASONING STRENGTH",
)

func glimmerNormalizeSystemReasoning(content string) string {
	// The general replacer builds a copy even when none of its rules apply.
	if !strings.Contains(content, " effort") && !strings.Contains(content, " Effort") && !strings.Contains(content, " EFFORT") {
		return content
	}
	return glimmerSystemReasoningReplacer.Replace(content)
}

func glimmerHasSystemReasoning(content string) bool {
	// Match the template's lowercase substring check without allocating a
	// lowercase copy of the whole system prompt. EqualFold differs for e.g. İ.
	const marker = "reasoning strength"
	for start, r := range content {
		if r != 'r' && r != 'R' {
			continue
		}
		i := 1
		for _, next := range content[start+1:] {
			if unicode.ToLower(next) != rune(marker[i]) {
				break
			}
			i++
			if i == len(marker) {
				return true
			}
		}
	}
	return false
}

func glimmerNamespace(name string) string {
	if namespace, _, ok := strings.Cut(name, "."); ok {
		return namespace
	}
	return name
}

func glimmerNamespaces(tools []api.Tool) []string {
	seen := make(map[string]bool)
	var namespaces []string
	for i := range tools {
		namespace := glimmerNamespace(tools[i].Function.Name)
		if !seen[namespace] {
			seen[namespace] = true
			namespaces = append(namespaces, namespace)
		}
	}
	return namespaces
}

func writeGlimmerToolDefinitions(sb *promptBuilder, tools []api.Tool, namespaces []string) error {
	// The template includes empty descriptions, unlike api.ToolFunction.
	type definition struct {
		Name        string                      `json:"name"`
		Description string                      `json:"description"`
		Parameters  *api.ToolFunctionParameters `json:"parameters,omitempty"`
	}
	sb.WriteString(glimmerToolDefinitionsPrefix)
	encoder := newToJSONEncoder(sb)
	for _, namespace := range namespaces {
		if err := encoder.Encode(definition{Name: namespace}); err != nil {
			return err
		}
		sb.WriteByte('\n')
	}

	sb.WriteString("// Function schemas")
	for i := range tools {
		fn := &tools[i].Function
		sb.WriteByte('\n')
		if err := encoder.Encode(definition{fn.Name, fn.Description, &fn.Parameters}); err != nil {
			return err
		}
	}
	sb.WriteString(glimmerToolDefinitionsSuffix)
	return nil
}

func writeGlimmerSystemMeta(sb *promptBuilder, namespaces []string) {
	sb.WriteString(`# Valid recipients: "self"`)
	for _, namespace := range namespaces {
		sb.WriteString(`, "`)
		sb.WriteString(namespace)
		sb.WriteString(`.*"`)
	}
	sb.WriteString(`, "user".`)
}

func writeGlimmerSystem(sb *promptBuilder, content string, tools []api.Tool, strength, currentDate string, defaultSystem bool) error {
	if !defaultSystem {
		content = glimmerNormalizeSystemReasoning(content)
	}

	writeGlimmerMessageStart(sb, "system")
	sb.writeContent(content)
	if defaultSystem {
		sb.WriteString("\nKnowledge cutoff: ")
		sb.WriteString(glimmerKnowledgeCutoff)
		sb.WriteByte('.')
		sb.WriteString("\nCurrent date: ")
		sb.WriteString(currentDate)
		sb.WriteByte('.')
	}
	if defaultSystem || !glimmerHasSystemReasoning(content) {
		sb.WriteString("\n\nReasoning strength: ")
		sb.WriteString(strength)
		sb.WriteByte('.')
	}
	namespaces := glimmerNamespaces(tools)
	if len(tools) > 0 {
		sb.WriteString("\n\n")
		if err := writeGlimmerToolDefinitions(sb, tools, namespaces); err != nil {
			return err
		}
	}
	sb.WriteString("\n\n")
	writeGlimmerSystemMeta(sb, namespaces)
	sb.WriteString(glimmerEndTurn)
	return nil
}

func writeGlimmerMessageStart(sb *promptBuilder, header string) {
	sb.WriteString(glimmerStart)
	sb.WriteString(header)
	sb.WriteString(glimmerMessage)
}

func writeGlimmerMessage(sb *promptBuilder, header, content, end string) {
	writeGlimmerMessageStart(sb, header)
	sb.writeContent(content)
	sb.WriteString(end)
}

// Reserve space for the inline parts of the prompt and index only unnamed
// tool results. Jinja searches the entire history for each result and the
// last matching call wins, even if it occurs later.
func glimmerHistory(messages []api.Message) (hasSystem bool, toolNames map[string]string, inlineSize int) {
	inlineSize = 256 // BOS, default system block, and assistant prefix
	for i := range messages {
		m := &messages[i]
		switch m.Role {
		case "system":
			hasSystem = true
		case "user":
		case "assistant":
			inlineSize += inlinePromptBytes(m.Thinking)
			for j := range m.ToolCalls {
				fn := &m.ToolCalls[j].Function
				// Approximate ATEM delimiters without walking argument values.
				inlineSize += 96 + 2*len(fn.Name) + 48*fn.Arguments.Len()
			}
		case "tool":
			inlineSize += len(` <tool_output name=""></tool_output>`) + 2*len(m.ToolName)
			if m.ToolName == "" && m.ToolCallID != "" {
				if toolNames == nil {
					toolNames = make(map[string]string)
				}
				toolNames[m.ToolCallID] = m.ToolCallID
			}
		default:
			continue
		}
		inlineSize += len(glimmerStart+glimmerMessage+glimmerEndTurn) + len(m.Role)
		if m.Role != "assistant" || len(m.ToolCalls) == 0 {
			inlineSize += inlinePromptBytes(m.Content)
		}
	}
	if toolNames != nil {
		for i := range messages {
			for _, call := range messages[i].ToolCalls {
				if _, needed := toolNames[call.ID]; needed {
					toolNames[call.ID] = call.Function.Name
				}
			}
		}
	}
	return hasSystem, toolNames, inlineSize
}

func glimmerCompositeValue(v any) bool {
	if v == nil {
		return false
	}
	switch reflect.TypeOf(v).Kind() {
	case reflect.Array, reflect.Map, reflect.Slice:
		return true
	default:
		return false
	}
}

func writeGlimmerATEM(sb *promptBuilder, call api.ToolCall) error {
	sb.WriteString("<atem:function_calls>\n<atem:invoke name=\"")
	sb.WriteString(call.Function.Name)
	sb.WriteString("\">\n")
	for name, value := range call.Function.Arguments.All() {
		sb.WriteString("<atem:parameter name=\"")
		sb.WriteString(name)
		sb.WriteString("\">")
		switch v := value.(type) {
		case nil:
			sb.WriteString("null")
		case string:
			sb.writeContent(v)
		default:
			if glimmerCompositeValue(value) {
				if err := newToJSONEncoder(sb).Encode(value); err != nil {
					return err
				}
			} else {
				fmt.Fprint(sb, value)
			}
		}
		sb.WriteString("</atem:parameter>\n")
	}
	sb.WriteString("</atem:invoke>\n</atem:function_calls>")
	return nil
}

func (r *GlimmerRenderer) renderContent(message api.Message, imageOffset int) (string, int) {
	if len(message.Images) == 0 {
		return message.Content, imageOffset
	}
	if r.useImgTags {
		return renderContentWithImageTags(message.Content, len(message.Images), imageOffset)
	}

	var sb strings.Builder
	sb.Grow(len(message.Content) + len(message.Images)*len("<|patch|>"))
	for range message.Images {
		sb.WriteString("<|patch|>")
	}
	sb.WriteString(message.Content)
	return sb.String(), imageOffset + len(message.Images)
}

func (r *GlimmerRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	hasSystem, toolNames, inlineSize := glimmerHistory(messages)
	if len(tools) != 0 {
		inlineSize += len(glimmerToolDefinitionsPrefix) + len(glimmerToolDefinitionsSuffix)
		for i := range tools {
			fn := &tools[i].Function
			inlineSize += len(fn.Name) + len(fn.Description) + len(`{"name": "", "description": "", "parameters": {}}`)
		}
	}
	var sb promptBuilder
	sb.Grow(inlineSize)
	sb.WriteString(glimmerBOS)

	strength := glimmerReasoningStrength(think)
	if !hasSystem {
		currentDate := r.currentDate
		if currentDate == "" {
			currentDate = time.Now().Format(time.DateOnly)
		}
		if err := writeGlimmerSystem(&sb, glimmerDefaultSystem, tools, strength, currentDate, true); err != nil {
			return "", err
		}
	}

	imageOffset := 0
	for i, message := range messages {
		content, nextImageOffset := r.renderContent(message, imageOffset)
		imageOffset = nextImageOffset

		endToken := glimmerEndTurn
		if i+1 < len(messages) && messages[i+1].Role == message.Role {
			endToken = glimmerEndMessage
		}

		switch message.Role {
		case "system":
			if err := writeGlimmerSystem(&sb, content, tools, strength, "", false); err != nil {
				return "", err
			}
		case "user":
			writeGlimmerMessage(&sb, "user", content, glimmerEndTurn)
		case "tool":
			name := message.ToolName
			if name == "" {
				name = toolNames[message.ToolCallID]
			}
			writeGlimmerMessageStart(&sb, "tool "+name)
			sb.WriteString(`<tool_output name="`)
			sb.WriteString(name)
			sb.WriteString("\">\n")
			sb.writeContent(content)
			sb.WriteString("\n</tool_output>")
			sb.WriteString(glimmerEndTurn)
		case "assistant":
			if message.Thinking != "" {
				writeGlimmerMessage(&sb, "assistant to=self", message.Thinking, glimmerEndMessage)
			}
			// A final thinking-only message is the server's unfinished self
			// segment, represented by recipient=self and end_turn=false in Jinja.
			if len(message.ToolCalls) > 0 {
				for j, call := range message.ToolCalls {
					writeGlimmerMessageStart(&sb, "assistant to="+call.Function.Name)
					if err := writeGlimmerATEM(&sb, call); err != nil {
						return "", err
					}
					if j+1 == len(message.ToolCalls) {
						sb.WriteString(endToken)
					} else {
						sb.WriteString(glimmerEndMessage)
					}
				}
			} else if content != "" || message.Thinking == "" {
				writeGlimmerMessage(&sb, "assistant to=user", content, glimmerEndTurn)
			}
		}
	}

	sb.WriteString(glimmerStart)
	sb.WriteString("assistant")
	return sb.String(), nil
}

func (r *GlimmerRenderer) Thinking() *model.Thinking {
	return &model.Thinking{Values: []any{false, "low", "medium", "high", "max"}, Default: "high"}
}
