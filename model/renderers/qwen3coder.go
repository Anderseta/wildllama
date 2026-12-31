package renderers

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

var (
	imStartTag = "<|im_start|>"
	imEndTag   = "<|im_end|>"
)

func (r *Qwen3CoderRenderer) LeadingBOS() string {
	return ""
}

// Encode only the fields emitted as XML, in the order declared by the API.
// Stage them together so a failed encoding still omits all extra fields
// of that object, as when marshaling the entire schema.
type coderSchemaFields struct {
	strings.Builder
	failed bool
}

func (f *coderSchemaFields) add(key string, value any) {
	if f.failed || value == nil {
		return
	}
	data, err := json.Marshal(value)
	if err != nil {
		f.failed = true
		return
	}
	if string(data) == "null" {
		return
	}
	f.WriteString("\n<" + key + ">")
	if data[0] == '"' {
		// String-valued items and definitions are raw text in this template.
		var s string
		if err := json.Unmarshal(data, &s); err != nil {
			f.failed = true
			return
		}
		f.WriteString(s)
	} else {
		f.Write(data)
	}
	f.WriteString("</" + key + ">")
}

func (f *coderSchemaFields) writeTo(dst *promptBuilder, required []string) bool {
	if f.failed {
		return false
	}
	if f.Len() > 0 {
		dst.writeContent(f.String())
	}
	// Both schema levels end with a string list. This cannot fail to
	// encode and is often the only extra field, so write it directly.
	if len(required) > 0 {
		data, _ := json.Marshal(required)
		dst.WriteString("\n<required>")
		dst.Write(data)
		dst.WriteString("</required>")
	}
	return true
}

type Qwen3CoderRenderer struct{}

func (r *Qwen3CoderRenderer) Render(messages []api.Message, tools []api.Tool, _ *api.ThinkValue) (string, error) {
	var sb promptBuilder

	// The first nonempty system message supplies the system prompt.
	var systemMessage string
	for i := range messages {
		if messages[i].Role == "system" && messages[i].Content != "" {
			systemMessage = messages[i].Content
			break
		}
	}

	if systemMessage != "" || len(tools) > 0 {
		sb.WriteString(imStartTag + "system\n")

		// if we have tools but no system message, match the reference implementation by providing a default system message
		if systemMessage == "" {
			systemMessage = "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks."
		}

		sb.writeContent(systemMessage)

		if len(tools) > 0 {
			sb.WriteString("\n\n# Tools\n\nYou have access to the following functions:\n\n")
			sb.WriteString("<tools>")
			for _, tool := range tools {
				sb.WriteString("\n")
				sb.WriteString("<function>\n")
				sb.WriteString("<name>" + tool.Function.Name + "</name>")
				if tool.Function.Description != "" {
					sb.WriteString("\n<description>")
					sb.writeContent(tool.Function.Description)
					sb.WriteString("</description>")
				}
				sb.WriteString("\n<parameters>")

				params := tool.Function.Parameters
				validProperties := true
				for name, prop := range params.Properties.All() {
					sb.WriteString("\n<parameter>")
					sb.WriteString("\n<name>" + name + "</name>")

					if len(prop.Type) > 0 {
						sb.WriteString("\n<type>" + formatToolDefinitionType(prop.Type) + "</type>")
					}

					if prop.Description != "" {
						sb.WriteString("\n<description>")
						sb.writeContent(prop.Description)
						sb.WriteString("</description>")
					}

					var fields coderSchemaFields
					if len(prop.AnyOf) > 0 {
						fields.add("anyOf", prop.AnyOf)
					}
					fields.add("items", prop.Items)
					if len(prop.Enum) > 0 {
						fields.add("enum", prop.Enum)
					}
					if prop.Properties != nil {
						fields.add("properties", prop.Properties)
					}
					if !fields.writeTo(&sb, prop.Required) {
						validProperties = false
					}

					sb.WriteString("\n</parameter>")
				}

				// A bad property also prevented the enclosing parameters from
				// encoding. Otherwise we can skip re-encoding all properties.
				if validProperties {
					var fields coderSchemaFields
					fields.add("$defs", params.Defs)
					fields.add("items", params.Items)
					fields.writeTo(&sb, params.Required)
				}

				sb.WriteString("\n</parameters>")
				sb.WriteString("\n</function>")
			}
			sb.WriteString("\n</tools>")
			sb.WriteString("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")
		}

		sb.WriteString(imEndTag + "\n")
	}

	sb.Grow(qwenHistoryBytes(messages, false))
	previousTool := false
	for i := 0; i < len(messages); {
		message := &messages[i]
		i++
		if message.Role == "system" {
			continue
		}
		// Look past system turns so tool grouping and assistant prefill use
		// the next message that will actually appear in the prompt.
		for i < len(messages) && messages[i].Role == "system" {
			i++
		}
		lastMessage := i == len(messages)
		prefill := lastMessage && message.Role == "assistant"
		switch message.Role {
		case "assistant":
			if len(message.ToolCalls) > 0 {
				sb.WriteString(imStartTag + "assistant\n")
				if message.Content != "" {
					sb.writeContent(message.Content)
					sb.WriteByte('\n')
				}
				for j := range message.ToolCalls {
					sb.WriteByte('\n')
					writeQwenXMLToolCall(&sb, &message.ToolCalls[j].Function)
				}
				sb.WriteString("<|im_end|>\n")
			} else {
				sb.WriteString(imStartTag + "assistant\n")
				sb.writeContent(message.Content)
				if !prefill {
					sb.WriteString(imEndTag + "\n")
				}
			}
		case "tool":
			// consecutive tool responses should share a single `<im_start>user`, but
			// have their own <tool_response> tags

			// only start a new user block if this is the first tool response
			if !previousTool {
				sb.WriteString(imStartTag + "user")
			}

			sb.WriteString("\n<tool_response>\n")
			sb.writeContent(message.Content)
			sb.WriteString("\n</tool_response>")

			// close the user block only if this is the last tool response
			if lastMessage || messages[i].Role != "tool" {
				sb.WriteString(imEndTag + "\n")
			}
		default:
			sb.WriteString(imStartTag + message.Role + "\n")
			sb.writeContent(message.Content)
			sb.WriteString(imEndTag + "\n")
		}

		previousTool = message.Role == "tool"
		if lastMessage && !prefill {
			sb.WriteString(imStartTag + "assistant\n")
		}
	}

	return sb.String(), nil
}

// Qwen3 Coder and Qwen3.5/3.8 share the call body, but differ in how
// they separate calls from the assistant's text.
func writeQwenXMLToolCall(sb *promptBuilder, fn *api.ToolCallFunction) {
	sb.WriteString("<tool_call>\n<function=")
	sb.WriteString(fn.Name)
	sb.WriteString(">\n")
	for name, value := range fn.Arguments.All() {
		sb.WriteString("<parameter=")
		sb.WriteString(name)
		sb.WriteString(">\n")
		if number, ok := value.(float64); ok {
			// Most JSON numbers arrive as float64. Preserve fmt's %v notation
			// without allocating a temporary string for each parameter.
			var buf [32]byte
			sb.Write(strconv.AppendFloat(buf[:0], number, 'g', -1, 64))
		} else {
			sb.writeContent(formatToolCallArgument(value))
		}
		sb.WriteString("\n</parameter>\n")
	}
	sb.WriteString("</function>\n</tool_call>")
}

func formatToolCallArgument(value any) string {
	switch v := value.(type) {
	case nil:
		return "null"
	case string:
		return v
	case []byte:
		return string(v)
	case bool:
		return strconv.FormatBool(v)
	case int:
		return strconv.Itoa(v)
	case json.Number:
		return string(v)
	}

	switch reflect.TypeOf(value).Kind() {
	case reflect.Map, reflect.Slice, reflect.Array:
		if marshalled, err := json.Marshal(value); err == nil {
			return string(marshalled)
		}
	}

	return fmt.Sprintf("%v", value)
}

func formatToolDefinitionType(tp api.PropertyType) string {
	if len(tp) == 0 {
		return "[]"
	}

	if len(tp) == 1 {
		return tp[0]
	}

	// TODO(drifkin): it would be nice to format the JSON here similarly to
	// python's default json.dumps behavior (spaces after commas and colons).
	// This would let us be byte-for-byte compatible with the reference
	// implementation for most common inputs
	jsonBytes, err := json.Marshal(tp)
	if err != nil {
		return "[]"
	}

	return string(jsonBytes)
}

func (r *Qwen3CoderRenderer) Thinking() *model.Thinking {
	return &model.Thinking{Values: []any{false}, Default: false}
}
