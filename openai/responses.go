package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/buger/jsonparser"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/jsontext"
	"github.com/ollama/ollama/types/model"
)

// ResponsesContent is a discriminated union for input content types.
// Concrete types: ResponsesTextContent, ResponsesImageContent,
// ResponsesOutputTextContent, ResponsesFileContent.
type ResponsesContent interface {
	responsesContent() // unexported marker method
}

type ResponsesTextContent struct {
	Type string `json:"type"` // always "input_text"
	Text string `json:"text"`
}

func (ResponsesTextContent) responsesContent() {}

type ResponsesImageContent struct {
	Type string `json:"type"` // always "input_image"
	// TODO(drifkin): is this really required? that seems verbose and a default is specified in the docs
	Detail   string `json:"detail"`              // required
	FileID   string `json:"file_id,omitempty"`   // optional
	ImageURL string `json:"image_url,omitempty"` // optional
}

func (ResponsesImageContent) responsesContent() {}

// ResponsesOutputTextContent represents output text from a previous assistant response
// that is being passed back as part of the conversation history.
type ResponsesOutputTextContent struct {
	Type string `json:"type"` // always "output_text"
	Text string `json:"text"`
}

func (ResponsesOutputTextContent) responsesContent() {}

type ResponsesFileContent struct {
	Type     string `json:"type"` // always "input_file"
	FileData string `json:"file_data,omitempty"`
	FileID   string `json:"file_id,omitempty"`
	FileURL  string `json:"file_url,omitempty"`
	Filename string `json:"filename,omitempty"`
}

func (ResponsesFileContent) responsesContent() {}

// ResponsesEncryptedContent is content a provider labeled as encrypted; for
// Ollama-native conversations the value is plain text, which we accept as-is.
type ResponsesEncryptedContent struct {
	Type             string `json:"type"` // always "encrypted_content"
	EncryptedContent string `json:"encrypted_content"`
}

func (ResponsesEncryptedContent) responsesContent() {}

type ResponsesInputMessage struct {
	Type    string             `json:"type"` // always "message"
	Role    string             `json:"role"` // one of `user`, `system`, `developer`
	Content []ResponsesContent `json:"content,omitempty"`
}

// Keep the wire structs anonymous in encoding/json type errors.
type responsesMessageFields = struct {
	Type    string          `json:"type"`
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

func (m *ResponsesInputMessage) UnmarshalJSON(data []byte) error {
	var aux responsesMessageFields
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	return m.decode(aux)
}

func (m *ResponsesInputMessage) decode(aux responsesMessageFields) error {
	next := ResponsesInputMessage{Type: aux.Type, Role: aux.Role}
	switch {
	case len(aux.Content) == 0:
	case aux.Content[0] == '[':
		content, err := decodeResponsesArray(aux.Content, "content", unmarshalResponsesContent)
		if err != nil {
			return err
		}
		next.Content = content
	default:
		var text string
		if err := jsontext.DecodeString(aux.Content, &text); err != nil {
			return fmt.Errorf("content must be a string or array: %w", err)
		}
		next.Content = []ResponsesContent{ResponsesTextContent{Type: "input_text", Text: text}}
	}
	*m = next
	return nil
}

func unmarshalResponsesContent(data []byte) (ResponsesContent, error) {
	// Decode the two common text cases in one pass. For other variants we
	// only use the discriminator and decode the corresponding fields below.
	var text ResponsesTextContent
	if err := json.Unmarshal(data, &text); err != nil {
		// Other variants may have unrelated provider metadata named "text".
		var header struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(data, &header) != nil || header.Type == "input_text" || header.Type == "output_text" {
			return nil, err
		}
		text.Type = header.Type
	}
	switch text.Type {
	case "input_text":
		return text, nil
	case "input_image":
		var content ResponsesImageContent
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		return content, nil
	case "output_text":
		return ResponsesOutputTextContent(text), nil
	case "input_file":
		var content ResponsesFileContent
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		return content, nil
	case "encrypted_content":
		var content ResponsesEncryptedContent
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		return content, nil
	default:
		return nil, fmt.Errorf("unknown content type: %s", text.Type)
	}
}

type ResponsesOutputMessage struct{}

// ResponsesInputItem is a discriminated union for input items.
// Concrete types: ResponsesInputMessage (more to come)
type ResponsesInputItem interface {
	responsesInputItem() // unexported marker method
}

func (ResponsesInputMessage) responsesInputItem() {}

// ResponsesFunctionCall represents an assistant's function call in conversation history.
type ResponsesFunctionCall struct {
	ID        string `json:"id,omitempty"` // item ID
	Type      string `json:"type"`         // always "function_call"
	CallID    string `json:"call_id"`      // the tool call ID
	Name      string `json:"name"`         // function name
	Namespace string `json:"namespace,omitempty"`
	Arguments string `json:"arguments"` // JSON arguments string
}

func (ResponsesFunctionCall) responsesInputItem() {}

// ResponsesFunctionCallOutput represents a paired result or standalone named
// output from the client.
type ResponsesFunctionCallOutput struct {
	ID        string `json:"id,omitempty"`
	Type      string `json:"type"`              // always "function_call_output"
	CallID    string `json:"call_id,omitempty"` // links to the original function call, if any
	Name      string `json:"name,omitempty"`
	Namespace string `json:"namespace,omitempty"`
	Output    string `json:"output"`

	// OutputItems is populated when output is provided as Responses content
	// items instead of the string shorthand.
	OutputItems []ResponsesContent `json:"-"`
}

type responsesOutputFields = struct {
	ID        string          `json:"id"`
	Type      string          `json:"type"`
	CallID    *string         `json:"call_id"`
	Name      string          `json:"name"`
	Namespace string          `json:"namespace"`
	Output    json.RawMessage `json:"output"`
}

func (o *ResponsesFunctionCallOutput) UnmarshalJSON(data []byte) error {
	var aux responsesOutputFields
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	return o.decode(aux)
}

func (o *ResponsesFunctionCallOutput) decode(aux responsesOutputFields) error {
	if aux.Type == "custom_tool_call_output" {
		if aux.CallID == nil || strings.TrimSpace(*aux.CallID) == "" {
			return errors.New("custom tool output requires a non-empty call_id")
		}
		if len(aux.Output) == 0 || string(aux.Output) == "null" {
			return errors.New("custom tool output requires output")
		}
	}

	if aux.CallID != nil && strings.TrimSpace(*aux.CallID) == "" {
		return errors.New("function output call_id must not be empty")
	}
	if aux.CallID == nil && strings.TrimSpace(aux.Name) == "" {
		return errors.New("standalone function output is missing name")
	}
	next := ResponsesFunctionCallOutput{ID: aux.ID, Type: aux.Type, Name: aux.Name, Namespace: aux.Namespace}
	if aux.CallID != nil {
		next.CallID = *aux.CallID
	}

	if len(aux.Output) == 0 {
		*o = next
		return nil
	}

	if aux.Output[0] != '[' {
		if err := jsontext.DecodeString(aux.Output, &next.Output); err != nil {
			return fmt.Errorf("output must be a string or array: %w", err)
		}
		*o = next
		return nil
	}

	items, err := decodeResponsesArray(aux.Output, "output", unmarshalResponsesContent)
	if err != nil {
		return err
	}
	next.OutputItems = items
	var short [8]string
	texts := short[:0]
	for _, content := range items {
		switch v := content.(type) {
		case ResponsesTextContent:
			texts = append(texts, v.Text)
		case ResponsesOutputTextContent:
			texts = append(texts, v.Text)
		}
	}
	next.Output = strings.Join(texts, "")
	*o = next
	return nil
}

func (ResponsesFunctionCallOutput) responsesInputItem() {}

// ResponsesToolSearchCall is a tool_search_call input item.
type ResponsesToolSearchCall struct {
	ID        string                        `json:"id,omitempty"`
	Type      string                        `json:"type"` // always "tool_search_call"
	CallID    string                        `json:"call_id"`
	Execution string                        `json:"execution"` // always "client"
	Status    string                        `json:"status,omitempty"`
	Arguments api.ToolCallFunctionArguments `json:"arguments"`
}

func (ResponsesToolSearchCall) responsesInputItem() {}

// ResponsesToolSearchOutput is a tool_search_output input item.
type ResponsesToolSearchOutput struct {
	ID        string            `json:"id,omitempty"`
	Type      string            `json:"type"` // always "tool_search_output"
	CallID    string            `json:"call_id"`
	Execution string            `json:"execution"` // always "client"
	Status    string            `json:"status,omitempty"`
	Tools     []json.RawMessage `json:"tools"`
}

func (ResponsesToolSearchOutput) responsesInputItem() {}

// ResponsesReasoningInput represents a reasoning item passed back as input.
// This is used when the client sends previous reasoning back for context.
type ResponsesReasoningInput struct {
	ID               string                      `json:"id,omitempty"`
	Type             string                      `json:"type"` // always "reasoning"
	Summary          []ResponsesReasoningSummary `json:"summary,omitempty"`
	EncryptedContent string                      `json:"encrypted_content,omitempty"`
}

func (ResponsesReasoningInput) responsesInputItem() {}

// AgentMessageEnvelopeFormat is the routing prefix for converted agent
// messages; internal/proxy uses the same text (cross-pinned by tests).
const AgentMessageEnvelopeFormat = "Agent message from %q to %q:\n"

func agentMessageContent(author, recipient, content string) string {
	if author == "" && recipient == "" {
		return content
	}
	return fmt.Sprintf(AgentMessageEnvelopeFormat+"%s", author, recipient, content)
}

// ResponsesAgentMessageInput is a message passed between Codex agents in the
// multi-agent collaboration flow.
type ResponsesAgentMessageInput struct {
	ID        string             `json:"id,omitempty"`
	Type      string             `json:"type"` // always "agent_message"
	Author    string             `json:"author"`
	Recipient string             `json:"recipient"`
	Content   []ResponsesContent `json:"content"`
}

func (ResponsesAgentMessageInput) responsesInputItem() {}

func (m *ResponsesAgentMessageInput) UnmarshalJSON(data []byte) error {
	var aux struct {
		ID        string            `json:"id"`
		Type      string            `json:"type"`
		Author    string            `json:"author"`
		Recipient string            `json:"recipient"`
		Content   []json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	content := make([]ResponsesContent, len(aux.Content))
	for i, raw := range aux.Content {
		part, err := unmarshalResponsesContent(raw)
		if err != nil {
			return fmt.Errorf("content[%d]: %w", i, err)
		}
		content[i] = part
	}
	*m = ResponsesAgentMessageInput{ID: aux.ID, Type: aux.Type, Author: aux.Author, Recipient: aux.Recipient, Content: content}
	return nil
}

// unmarshalResponsesInputItem unmarshals a single input item from JSON.
func unmarshalResponsesInputItem(data []byte) (ResponsesInputItem, error) {
	var typeField struct {
		Type string `json:"type"`
		Role string `json:"role"`
	}
	if err := json.Unmarshal(data, &typeField); err != nil {
		return nil, err
	}

	// Handle shorthand message format: {"role": "...", "content": "..."}
	// When type is empty but role is present, treat as a message
	itemType := typeField.Type
	if itemType == "" && typeField.Role != "" {
		itemType = "message"
	}

	switch itemType {
	case "message":
		var msg ResponsesInputMessage
		if err := msg.UnmarshalJSON(data); err != nil {
			return nil, err
		}
		return msg, nil
	case "function_call_output", "custom_tool_call_output":
		var output ResponsesFunctionCallOutput
		if err := output.UnmarshalJSON(data); err != nil {
			return nil, err
		}
		output.Type = "function_call_output"
		return output, nil
	default:
		return unmarshalOtherResponsesItem(data, itemType)
	}
}

func unmarshalOtherResponsesItem(data []byte, itemType string) (ResponsesInputItem, error) {
	switch itemType {
	case "function_call":
		var fc ResponsesFunctionCall
		if err := json.Unmarshal(data, &fc); err != nil {
			return nil, err
		}
		return fc, nil
	case "custom_tool_call":
		var call struct {
			ResponsesFunctionCall
			Input *string `json:"input"`
		}
		if err := json.Unmarshal(data, &call); err != nil {
			return nil, err
		}
		if strings.TrimSpace(call.CallID) == "" {
			return nil, errors.New("custom tool call requires a non-empty call_id")
		}
		if strings.TrimSpace(call.Name) == "" {
			return nil, errors.New("custom tool call requires a non-empty name")
		}
		if call.Input == nil {
			return nil, errors.New("custom tool call requires input")
		}
		arguments, err := json.Marshal(map[string]string{"input": *call.Input})
		if err != nil {
			return nil, err
		}
		call.Type = "function_call"
		call.Arguments = string(arguments)
		return call.ResponsesFunctionCall, nil
	case "tool_search_call":
		var call ResponsesToolSearchCall
		if err := json.Unmarshal(data, &call); err != nil {
			return nil, err
		}
		return call, nil
	case "tool_search_output":
		var output ResponsesToolSearchOutput
		if err := json.Unmarshal(data, &output); err != nil {
			return nil, err
		}
		return output, nil
	case "reasoning":
		var reasoning ResponsesReasoningInput
		if err := json.Unmarshal(data, &reasoning); err != nil {
			return nil, err
		}
		return reasoning, nil
	case "web_search_call":
		var call ResponsesWebSearchCall
		if err := json.Unmarshal(data, &call); err != nil {
			return nil, err
		}
		return call, nil
	case "agent_message":
		var agentMessage ResponsesAgentMessageInput
		if err := json.Unmarshal(data, &agentMessage); err != nil {
			return nil, err
		}
		return agentMessage, nil
	case "compaction":
		var compaction ResponsesCompactionItem
		if err := json.Unmarshal(data, &compaction); err != nil {
			return nil, err
		}
		return compaction, nil
	case "compaction_trigger":
		var trigger ResponsesCompactionTrigger
		if err := json.Unmarshal(data, &trigger); err != nil {
			return nil, err
		}
		return trigger, nil
	default:
		if itemType == "" {
			return nil, fmt.Errorf("input item missing required 'type' field")
		}
		return nil, fmt.Errorf("unknown input item type: %q", itemType)
	}
}

// ResponsesInput can be either:
// - a string (equivalent to a text input with the user role)
// - an array of input items (see ResponsesInputItem)
type ResponsesInput struct {
	Text  string               // set if input was a plain string
	Items []ResponsesInputItem // set if input was an array
}

func (r *ResponsesInput) UnmarshalJSON(data []byte) error {
	data = bytes.Trim(data, " \t\r\n")
	if len(data) > 0 && (data[0] == '"' || data[0] == 'n') {
		var text string
		if err := json.Unmarshal(data, &text); err != nil {
			return err
		}
		*r = ResponsesInput{Text: text}
		return nil
	}

	if len(data) == 0 || data[0] != '[' || !json.Valid(data) {
		return errors.New("input must be a string or array")
	}
	items, err := decodeResponsesArray(data, "input", decodeResponsesHistoryItem)
	if err != nil {
		return err
	}
	*r = ResponsesInput{Items: items}
	return nil
}

// The enclosing array has already passed json.Valid. Read the discriminator
// alongside the message or tool fields so large payloads need neither a
// second object decode nor a temporary RawMessage copy. Borrowed fields
// are consumed synchronously. Only decoded values leave this function.
func decodeResponsesHistoryItem(data []byte) (ResponsesInputItem, error) {
	var typ, role, id, name, namespace, callID, content, output, arguments []byte
	err := jsonparser.ObjectEach(data, func(key, value []byte, kind jsonparser.ValueType, end int) error {
		raw := value
		if kind == jsonparser.String {
			// ObjectEach omits the surrounding quotes.
			raw = data[end-len(value)-2 : end]
		}
		var field *[]byte
		switch {
		case bytes.EqualFold(key, []byte("type")):
			field = &typ
		case bytes.EqualFold(key, []byte("role")):
			field = &role
		case bytes.EqualFold(key, []byte("id")):
			field = &id
		case bytes.EqualFold(key, []byte("name")):
			field = &name
		case bytes.EqualFold(key, []byte("namespace")):
			field = &namespace
		case bytes.EqualFold(key, []byte("call_id")):
			field = &callID
		case bytes.EqualFold(key, []byte("arguments")):
			if kind != jsonparser.String {
				return jsonparser.UnknownValueTypeError
			}
			arguments = raw
			return nil
		case bytes.EqualFold(key, []byte("content")):
			content = raw
			return nil
		case bytes.EqualFold(key, []byte("output")):
			output = raw
			return nil
		default:
			return nil
		}
		// Leave nulls, escapes, invalid UTF-8 and variant-specific metadata
		// to encoding/json, including its duplicate field semantics.
		if kind != jsonparser.String || bytes.IndexByte(value, '\\') >= 0 || !utf8.Valid(value) {
			return jsonparser.UnknownValueTypeError
		}
		*field = value
		return nil
	})
	if err != nil {
		return unmarshalResponsesInputItem(data)
	}
	itemType := string(typ)
	switch {
	case itemType == "function_call":
		call := ResponsesFunctionCall{ID: string(id), Type: itemType, CallID: string(callID), Name: string(name), Namespace: string(namespace)}
		if arguments != nil {
			if err := jsontext.DecodeString(arguments, &call.Arguments); err != nil {
				return nil, err
			}
		}
		return call, nil
	case itemType == "message" || (itemType == "" && len(role) != 0):
		msg := responsesMessageFields{Type: itemType, Role: string(role), Content: content}
		var item ResponsesInputMessage
		if err := item.decode(msg); err != nil {
			return nil, err
		}
		return item, nil
	case itemType == "function_call_output" || itemType == "custom_tool_call_output":
		out := responsesOutputFields{ID: string(id), Type: itemType, Name: string(name), Namespace: string(namespace), Output: output}
		if callID != nil {
			value := string(callID)
			out.CallID = &value
		}
		var item ResponsesFunctionCallOutput
		if err := item.decode(out); err != nil {
			return nil, err
		}
		item.Type = "function_call_output"
		return item, nil
	default:
		return unmarshalOtherResponsesItem(data, itemType)
	}
}

// data is a validated JSON array. Decode each object while its source bytes
// are in scope. The returned strings and RawMessages own their storage.
func decodeResponsesArray[T any](data []byte, field string, decode func([]byte) (T, error)) ([]T, error) {
	items := make([]T, 0)
	var itemErr error
	_, err := jsonparser.ArrayEach(data, func(raw []byte, kind jsonparser.ValueType, _ int, _ error) {
		if itemErr != nil {
			return
		}
		if kind != jsonparser.Object {
			itemErr = fmt.Errorf("%s[%d]: expected a JSON object", field, len(items))
			return
		}
		item, err := decode(raw)
		if err != nil {
			itemErr = fmt.Errorf("%s[%d]: %w", field, len(items), err)
			return
		}
		items = append(items, item)
	})
	if itemErr != nil {
		return nil, itemErr
	}
	if err != nil {
		return nil, fmt.Errorf("%s: %w", field, err)
	}
	return items, nil
}

type ResponsesReasoning struct {
	// originally: optional, default is per-model
	Effort string `json:"effort,omitempty"`

	// originally: deprecated, use `summary` instead. One of `auto`, `concise`, `detailed`
	GenerateSummary string `json:"generate_summary,omitempty"`

	// originally: optional, one of `auto`, `concise`, `detailed`
	Summary string `json:"summary,omitempty"`
}

type ResponsesTextFormat struct {
	Type   string          `json:"type"`             // "text", "json_schema"
	Name   string          `json:"name,omitempty"`   // for json_schema
	Schema json.RawMessage `json:"schema,omitempty"` // for json_schema
	Strict *bool           `json:"strict,omitempty"` // for json_schema
}

type ResponsesText struct {
	Format *ResponsesTextFormat `json:"format,omitempty"`
}

// ResponsesTool represents a tool in the Responses API format.
// Note: This differs from api.Tool which nests fields under "function".
type ResponsesTool struct {
	Type         string         `json:"type"` // "function", "namespace", "tool_search", or "web_search"
	Name         string         `json:"name,omitempty"`
	Description  *string        `json:"description,omitempty"`
	Strict       *bool          `json:"strict,omitempty"`
	Parameters   map[string]any `json:"parameters,omitempty"`
	Execution    string         `json:"execution,omitempty"`
	DeferLoading *bool          `json:"defer_loading,omitempty"`

	// Tools carries a "namespace" declaration's member functions. The
	// Responses API groups related tools by domain under a namespace tool
	// whose nested tools array holds the real function definitions.
	Tools []ResponsesTool `json:"tools,omitempty"`
}

type ResponsesRequest struct {
	Model string `json:"model"`

	// originally: optional, default is false
	// for us: not supported
	Background bool `json:"background"`

	// originally: optional `string | {id: string}`
	// for us: not supported
	Conversation json.RawMessage `json:"conversation"`

	// originally: string[]
	// for us: ignored
	Include []string `json:"include"`

	Input ResponsesInput `json:"input"`

	// optional, inserts a system message at the start of the conversation
	Instructions string `json:"instructions,omitempty"`

	// optional, maps to num_predict
	MaxOutputTokens *int `json:"max_output_tokens,omitempty"`

	Reasoning ResponsesReasoning `json:"reasoning"`

	// Think is an Ollama extension used when a model's native thinking control
	// cannot be represented exactly by OpenAI's string-valued reasoning effort.
	Think *api.ThinkValue `json:"think,omitempty"`

	// optional, default is 1.0
	Temperature *float64 `json:"temperature"`

	// optional, controls output format (e.g. json_schema)
	Text *ResponsesText `json:"text,omitempty"`

	// optional, default is 1.0
	TopP *float64 `json:"top_p"`

	// optional, default is `"disabled"`
	Truncation *string `json:"truncation"`

	Tools []ResponsesTool `json:"tools,omitempty"`

	// TODO(drifkin): tool_choice is not supported. We could support "none" by not
	// passing tools, but the other controls like `"required"` cannot be generally
	// supported.

	// optional, default is false
	Stream *bool `json:"stream,omitempty"`
}

// Estimate the transcript size without reserving a full message for each
// parallel tool call, reasoning summary or web search metadata item. Note
// whether there are search results while we already have each item's type.
func responsesHistorySize(r ResponsesRequest) (count int, discovered bool) {
	if r.Instructions != "" {
		count++
	}
	if r.Input.Text != "" {
		count++
	}
	assistant := false
	for _, item := range r.Input.Items {
		switch v := item.(type) {
		case ResponsesFunctionCall, ResponsesToolSearchCall:
			if !assistant {
				count++
			}
			assistant = true
		case ResponsesInputMessage:
			assistant = v.Role == "assistant"
			count++
		case ResponsesToolSearchOutput:
			discovered = true
			assistant = false
			count++
		case ResponsesAgentMessageInput, ResponsesFunctionCallOutput:
			assistant = false
			count++
		}
	}
	return count, discovered
}

// Only look ahead at the first call in a group. Reserve a bounded number
// of adjacent parallel calls and let append handle interleaved items.
func parallelCallCapacity(items []ResponsesInputItem) int {
	n := 1
	for n < len(items) && n < 256 {
		switch items[n].(type) {
		case ResponsesFunctionCall, ResponsesToolSearchCall:
			n++
		default:
			return n
		}
	}
	return n
}

// FromResponsesRequest converts a ResponsesRequest to api.ChatRequest.
// An optional thinking descriptor preserves model-defined effort names for rendering.
func FromResponsesRequest(r ResponsesRequest, thinking ...*model.Thinking) (*api.ChatRequest, error) {
	var messages []api.Message
	count, discovered := responsesHistorySize(r)
	if count > 0 {
		messages = make([]api.Message, 0, count)
	}
	availableTools := r.Tools

	// Add instructions as system message if present
	if r.Instructions != "" {
		messages = append(messages, api.Message{
			Role:    "system",
			Content: r.Instructions,
		})
	}

	// Handle simple string input
	if r.Input.Text != "" {
		messages = append(messages, api.Message{
			Role:    "user",
			Content: r.Input.Text,
		})
	}

	// Parallel calls can share a single assistant message. Keep the summary
	// parts until its boundary so each text byte is joined just once.
	var short [8]string
	reasoning := short[:0]
	attached := 0 // leading parts belonging to the last message; the rest are pending
	finishThinking := func() {
		if attached == 0 {
			return
		}
		messages[len(messages)-1].Thinking = strings.Join(reasoning[:attached], "\n")
		remaining := copy(reasoning, reasoning[attached:])
		reasoning = reasoning[:remaining]
		attached = 0
	}
	appendMessage := func(msg api.Message) {
		finishThinking()
		messages = append(messages, msg)
		attached = len(reasoning)
	}
	appendToolCall := func(i int, call api.ToolCall) {
		if len(messages) == 0 || messages[len(messages)-1].Role != "assistant" {
			appendMessage(api.Message{Role: "assistant"})
		}
		last := &messages[len(messages)-1]
		if last.ToolCalls == nil {
			last.ToolCalls = make([]api.ToolCall, 0, parallelCallCapacity(r.Input.Items[i:]))
		}
		last.ToolCalls = append(last.ToolCalls, call)
		attached = len(reasoning)
	}
	flushThinking := func() {
		if len(reasoning) == attached {
			return
		}
		if len(messages) > 0 && messages[len(messages)-1].Role == "assistant" && len(messages[len(messages)-1].ToolCalls) > 0 {
			attached = len(reasoning)
		} else {
			appendMessage(api.Message{Role: "assistant"})
		}
	}

	for i, item := range r.Input.Items {
		switch v := item.(type) {
		case ResponsesInputMessage:
			if v.Role != "assistant" {
				flushThinking()
			}
		case ResponsesReasoningInput, ResponsesWebSearchCall, ResponsesFunctionCall, ResponsesToolSearchCall:
			// These items can carry the preceding reasoning.
		default:
			flushThinking()
		}
		switch v := item.(type) {
		case ResponsesReasoningInput:
			// Ollama writes the same text to summary and encrypted_content. Only
			// the summary is portable; another provider's ciphertext is opaque.
			// Even two empty parts contribute their internal newline.
			if len(v.Summary) > 1 || (len(v.Summary) == 1 && v.Summary[0].Text != "") {
				for _, part := range v.Summary {
					reasoning = append(reasoning, part.Text)
				}
			}
		case ResponsesAgentMessageInput:
			msg, err := convertAgentMessage(v)
			if err != nil {
				return nil, err
			}
			appendMessage(msg)
		case ResponsesInputMessage:
			msg, err := convertInputMessage(v)
			if err != nil {
				return nil, err
			}
			// Responses may replay an assistant message between a function_call and
			// its function_call_output. Keep those items in one Chat assistant message
			// so the tool result immediately follows the call it answers.
			var outputCallID string
			if i+1 < len(r.Input.Items) {
				if output, ok := r.Input.Items[i+1].(ResponsesFunctionCallOutput); ok {
					outputCallID = output.CallID
				}
			}
			if msg.Role == "assistant" && outputCallID != "" && len(messages) > 0 {
				lastMsg := &messages[len(messages)-1]
				if lastMsg.Role == "assistant" && len(lastMsg.ToolCalls) > 0 {
					merged := false
					for _, call := range lastMsg.ToolCalls {
						if call.ID != outputCallID {
							continue
						}
						if lastMsg.Content == "" {
							lastMsg.Content = msg.Content
						} else if msg.Content != "" {
							lastMsg.Content = lastMsg.Content + "\n" + msg.Content
						}
						lastMsg.Images = append(lastMsg.Images, msg.Images...)
						attached = len(reasoning)
						merged = true
						break
					}
					if merged {
						continue
					}
				}
			}
			appendMessage(msg)
		case ResponsesFunctionCall:
			// Convert function call to assistant message with tool calls
			var args api.ToolCallFunctionArguments
			if v.Arguments != "" {
				if err := json.Unmarshal([]byte(v.Arguments), &args); err != nil {
					return nil, fmt.Errorf("failed to parse function call arguments: %w", err)
				}
			}
			namespace, name := v.Namespace, v.Name
			if namespace == "" && (discovered || len(availableTools) != 0) && replayNameNeedsCatalog(name) {
				if discovered {
					availableTools = responsesRequestTools(r)
					discovered = false
				}
				if matchedNamespace, matchedName := responsesToolCallName(availableTools, name); matchedNamespace != "" {
					namespace, name = matchedNamespace, matchedName
				}
			}
			toolCall := api.ToolCall{
				ID: v.CallID,
				Function: api.ToolCallFunction{
					Name:      qualifyNamespaceToolName(namespace, name),
					Arguments: args,
				},
			}

			appendToolCall(i, toolCall)
		case ResponsesFunctionCallOutput:
			content := v.Output
			var images []api.ImageData
			if len(v.OutputItems) > 0 {
				var err error
				content, images, err = convertResponsesContent(v.OutputItems)
				if err != nil {
					return nil, err
				}
			}
			message := api.Message{
				Role:       "tool",
				Content:    content,
				Images:     images,
				ToolCallID: v.CallID,
			}
			if v.CallID == "" {
				message.ToolName = qualifyNamespaceToolName(v.Namespace, v.Name)
			}
			appendMessage(message)
		case ResponsesToolSearchCall:
			appendToolCall(i, api.ToolCall{
				ID: v.CallID,
				Function: api.ToolCallFunction{
					Name:      "tool_search",
					Arguments: v.Arguments,
				},
			})
		case ResponsesToolSearchOutput:
			tools := v.Tools
			if tools == nil {
				tools = []json.RawMessage{}
			}
			tools, err := modelToolSearchTools(tools)
			if err != nil {
				return nil, err
			}
			content, err := json.Marshal(tools)
			if err != nil {
				return nil, fmt.Errorf("failed to encode tool search output: %w", err)
			}
			appendMessage(api.Message{
				Role:       "tool",
				Content:    string(content),
				ToolName:   "tool_search",
				ToolCallID: v.CallID,
			})
		case ResponsesWebSearchCall:
			// Built-in tool calls are history metadata. The assistant message
			// that follows carries the model-visible result of the prior search.
		case ResponsesCompactionItem:
			return nil, errors.New("compaction items must be expanded before Responses conversion")
		case ResponsesCompactionTrigger:
			return nil, errors.New("compaction_trigger must be handled before Responses conversion")
		}
	}

	flushThinking()
	finishThinking()

	options := make(map[string]any)

	if r.Temperature != nil {
		options["temperature"] = *r.Temperature
	} else {
		options["temperature"] = 1.0
	}

	// Leave the model's own top_p default intact when the caller omits it.
	if r.TopP != nil {
		options["top_p"] = *r.TopP
	}

	if r.MaxOutputTokens != nil {
		if *r.MaxOutputTokens <= 0 {
			return nil, errors.New("max_output_tokens must be greater than zero")
		}
		options["num_predict"] = *r.MaxOutputTokens
	}

	think := r.Think
	if think != nil {
		if !think.IsValid() {
			return nil, fmt.Errorf("invalid think value")
		}
		if len(thinking) == 0 || !thinking[0].Valid() {
			if err := api.ValidateLegacyThinking(think); err != nil {
				return nil, err
			}
		}
	} else {
		converted, err := ThinkingFromReasoningEffort(r.Reasoning.Effort, thinking...)
		if err != nil {
			return nil, err
		}
		think = converted
	}

	// Convert tools from Responses API format to api.Tool format
	var tools []api.Tool
	hasWebSearch := HasWebSearchTool(r.Tools)
	hasToolSearch := HasToolSearchTool(r.Tools)
	for _, t := range r.Tools {
		if isWebSearchTool(t) {
			tools = append(tools, WebSearchFunctionTool())
			continue
		}
		if isToolSearchTool(t) {
			if t.Execution != "" && t.Execution != "client" {
				return nil, fmt.Errorf("tool_search execution %q is not supported; use client execution", t.Execution)
			}
			tool, err := ToolSearchFunctionTool(t)
			if err != nil {
				return nil, err
			}
			tools = append(tools, tool)
			continue
		}
		expanded, err := convertTools(t)
		if err != nil {
			return nil, err
		}
		for _, tool := range expanded {
			// The built-in tool owns this name. Keeping a user-declared function
			// with the same name makes a model call ambiguous.
			if (hasWebSearch && tool.Function.Name == "web_search") ||
				(hasToolSearch && tool.Function.Name == "tool_search") {
				continue
			}
			tools = append(tools, tool)
		}
	}

	// Handle text format (e.g. json_schema)
	var format json.RawMessage
	if r.Text != nil && r.Text.Format != nil {
		switch r.Text.Format.Type {
		case "json_schema":
			if r.Text.Format.Schema != nil {
				format = r.Text.Format.Schema
			}
		}
	}

	return &api.ChatRequest{
		Model:    r.Model,
		Messages: messages,
		Options:  options,
		Tools:    tools,
		Format:   format,
		Think:    think,
	}, nil
}

func isWebSearchTool(t ResponsesTool) bool { return t.Type == "web_search" }

func isToolSearchTool(t ResponsesTool) bool { return t.Type == "tool_search" }

// HasWebSearchTool reports whether a request declares the built-in Responses
// web-search tool.
func HasWebSearchTool(tools []ResponsesTool) bool {
	for _, tool := range tools {
		if isWebSearchTool(tool) {
			return true
		}
	}
	return false
}

// HasToolSearchTool reports whether tools include tool_search.
func HasToolSearchTool(tools []ResponsesTool) bool {
	for _, tool := range tools {
		if isToolSearchTool(tool) {
			return true
		}
	}
	return false
}

// ToolSearchFunctionTool converts a tool_search declaration to an api.Tool.
func ToolSearchFunctionTool(t ResponsesTool) (api.Tool, error) {
	t.Type = "function"
	t.Name = "tool_search"
	return convertTool(t)
}

// WebSearchFunctionTool returns the web search function declaration.
func WebSearchFunctionTool() api.Tool {
	properties := api.NewToolPropertiesMap()
	properties.Set("query", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "The search query."})
	return api.Tool{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "web_search",
			Description: "Search the web for current information.",
			Parameters: api.ToolFunctionParameters{
				Type:       "object",
				Required:   []string{"query"},
				Properties: properties,
			},
		},
	}
}

// convertTools converts one Responses API tool declaration to api.Tools.
func convertTools(t ResponsesTool) ([]api.Tool, error) {
	if t.Type != "namespace" {
		tool, err := convertTool(t)
		if err != nil {
			return nil, err
		}
		return []api.Tool{tool}, nil
	}

	var tools []api.Tool
	for _, member := range t.Tools {
		expanded, err := convertTools(member)
		if err != nil {
			return nil, err
		}
		for i := range expanded {
			expanded[i].Function.Name = qualifyNamespaceToolName(t.Name, expanded[i].Function.Name)
		}
		tools = append(tools, expanded...)
	}
	return tools, nil
}

func qualifyNamespaceToolName(namespace, member string) string {
	if namespace == "" || member == "" {
		return member
	}
	if strings.HasPrefix(member, namespace+".") || strings.HasPrefix(member, namespace+"_") {
		return member
	}
	if strings.HasPrefix(member, "_") {
		return namespace + member
	}
	return namespace + "." + member
}

// A replay needs only the native name. An exact native alias already
// round-trips by definition. Only the explicit "." and ":" forms can
// change it. Skip loading all deferred tool schemas for ordinary names.
func replayNameNeedsCatalog(name string) bool {
	if strings.IndexByte(name, ':') >= 0 {
		return true
	}
	ns, member, dotted := strings.Cut(name, ".")
	if !dotted {
		return false
	}
	// Multiple splits can match overlapping namespaces. A single split
	// changes spelling for an empty, underscored or prequalified member.
	return member == "" || member[0] == '_' || strings.IndexByte(member, '.') >= 0 || strings.HasPrefix(member, ns+"_")
}

func responsesToolCallName(tools []ResponsesTool, qualified string) (namespace, name string) {
	for i := range tools {
		tool := &tools[i]
		if tool.Type != "namespace" || tool.Name == "" {
			continue
		}
		suffix, prefixed := strings.CutPrefix(qualified, tool.Name)
		// An empty member's native name is empty even inside a namespace.
		if !prefixed && qualified != "" {
			continue
		}
		explicit := len(suffix) > 0 && (suffix[0] == '.' || suffix[0] == ':')
		for j := range tool.Tools {
			member := &tool.Tools[j]
			if member.Type == "namespace" {
				continue
			}
			if explicit && member.Name == suffix[1:] {
				return tool.Name, member.Name
			}
			// A native alias can also be prequalified or start with an
			// underscore. Only construct it for a matching candidate.
			if (member.Name == qualified || member.Name == suffix) && qualifyNamespaceToolName(tool.Name, member.Name) == qualified {
				return tool.Name, member.Name
			}
		}
	}
	return "", qualified
}

// modelToolSearchTools flattens namespace members.
func modelToolSearchTools(tools []json.RawMessage) ([]json.RawMessage, error) {
	flattened := make([]json.RawMessage, 0, len(tools))
	for _, raw := range tools {
		var tool struct {
			Type  string            `json:"type"`
			Name  string            `json:"name"`
			Tools []json.RawMessage `json:"tools"`
		}
		if err := json.Unmarshal(raw, &tool); err != nil {
			return nil, fmt.Errorf("failed to decode tool search result: %w", err)
		}
		if tool.Type != "namespace" {
			flattened = append(flattened, raw)
			continue
		}
		if tool.Name == "" {
			return nil, fmt.Errorf("tool search namespace is missing a name")
		}

		for _, rawMember := range tool.Tools {
			var member map[string]json.RawMessage
			if err := json.Unmarshal(rawMember, &member); err != nil {
				return nil, fmt.Errorf("failed to decode tool search namespace %q member: %w", tool.Name, err)
			}
			var name string
			if err := json.Unmarshal(member["name"], &name); err != nil || name == "" {
				return nil, fmt.Errorf("tool search namespace %q has a member without a name", tool.Name)
			}
			qualifiedName, err := json.Marshal(tool.Name + "." + name)
			if err != nil {
				return nil, fmt.Errorf("failed to encode tool search namespace %q member name: %w", tool.Name, err)
			}
			member["name"] = qualifiedName
			encoded, err := json.Marshal(member)
			if err != nil {
				return nil, fmt.Errorf("failed to encode tool search namespace %q member: %w", tool.Name, err)
			}
			flattened = append(flattened, encoded)
		}
	}
	return flattened, nil
}

// ReleaseInputMessages drops history after the chat request has been converted.
// Response writers still need tool search outputs to resolve namespace names.
func (r *ResponsesRequest) ReleaseInputMessages() {
	var toolOutputs []ResponsesInputItem
	for _, item := range r.Input.Items {
		if _, ok := item.(ResponsesToolSearchOutput); ok {
			toolOutputs = append(toolOutputs, item)
		}
	}
	r.Input = ResponsesInput{Items: toolOutputs}
}

func responsesRequestTools(r ResponsesRequest) []ResponsesTool {
	// Consumers read the catalog. Appending a dynamic definition must give it
	// separate storage even if the caller reserved capacity for more tools.
	tools := r.Tools[:len(r.Tools):len(r.Tools)]
	// A non-nil result distinguishes an empty catalog from a pending lookup.
	// Otherwise a history with no tool declarations is rescanned per call.
	if tools == nil {
		tools = []ResponsesTool{}
	}
	for _, item := range r.Input.Items {
		output, ok := item.(ResponsesToolSearchOutput)
		if !ok {
			continue
		}
		for _, raw := range output.Tools {
			var tool ResponsesTool
			if err := json.Unmarshal(raw, &tool); err != nil || tool.Type != "namespace" || tool.Name == "" {
				continue
			}
			// Only namespace and member names participate in alias resolution.
			// Validate the full declaration as before, but don't keep its schemas.
			for i, member := range tool.Tools {
				tool.Tools[i] = ResponsesTool{Type: member.Type, Name: member.Name}
			}
			tools = append(tools, ResponsesTool{Type: tool.Type, Name: tool.Name, Tools: tool.Tools})
		}
	}
	return tools
}

func convertTool(t ResponsesTool) (api.Tool, error) {
	// Convert parameters from map[string]any to api.ToolFunctionParameters
	var params api.ToolFunctionParameters
	if t.Parameters != nil {
		// Marshal and unmarshal to convert
		b, err := json.Marshal(t.Parameters)
		if err != nil {
			return api.Tool{}, fmt.Errorf("failed to marshal tool parameters: %w", err)
		}
		if err := json.Unmarshal(b, &params); err != nil {
			return api.Tool{}, fmt.Errorf("failed to unmarshal tool parameters: %w", err)
		}
	}

	var description string
	if t.Description != nil {
		description = *t.Description
	}

	return api.Tool{
		Type: t.Type,
		Function: api.ToolFunction{
			Name:        t.Name,
			Description: description,
			Parameters:  params,
		},
	}, nil
}

func convertAgentMessage(m ResponsesAgentMessageInput) (api.Message, error) {
	msg, err := convertInputMessage(ResponsesInputMessage{Role: "user", Content: m.Content})
	if err != nil {
		return api.Message{}, err
	}
	msg.Content = agentMessageContent(m.Author, m.Recipient, msg.Content)
	return msg, nil
}

func convertInputMessage(m ResponsesInputMessage) (api.Message, error) {
	content, images, err := convertResponsesContent(m.Content)
	if err != nil {
		return api.Message{}, err
	}

	return api.Message{
		Role:    m.Role,
		Content: content,
		Images:  images,
	}, nil
}

func convertResponsesContent(contents []ResponsesContent) (string, []api.ImageData, error) {
	var short [8]string
	parts := short[:0]
	var images []api.ImageData

	for _, c := range contents {
		switch v := c.(type) {
		case ResponsesTextContent:
			parts = append(parts, v.Text)
		case ResponsesOutputTextContent:
			parts = append(parts, v.Text)
		case ResponsesEncryptedContent:
			parts = append(parts, v.EncryptedContent)
		case ResponsesImageContent:
			if v.FileID != "" {
				return "", nil, errors.New("file_id image inputs are not supported")
			}
			if v.ImageURL == "" {
				if v.Type == "" {
					continue
				} // Ignore a zero-value placeholder supplied by an internal caller.
				return "", nil, errors.New("image input is missing image_url")
			}
			img, err := decodeImageURL(v.ImageURL)
			if err != nil {
				return "", nil, err
			}
			images = append(images, img)
		case ResponsesFileContent:
			// TODO(drifkin): support inlining text-only file_data when it is safe
			// to decode and of a reasonable size
			return "", nil, fmt.Errorf("file inputs are not currently supported")
		}
	}

	return strings.Join(parts, ""), images, nil
}

// Response types for the Responses API

// ResponsesTextField represents the text output configuration in the response.
type ResponsesTextField struct {
	Format ResponsesTextFormat `json:"format"`
}

// ResponsesReasoningOutput represents reasoning configuration in the response.
type ResponsesReasoningOutput struct {
	Effort  *string `json:"effort,omitempty"`
	Summary *string `json:"summary,omitempty"`
}

// ResponsesError represents an error in the response.
type ResponsesError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// ResponsesIncompleteDetails represents details about why a response was incomplete.
type ResponsesIncompleteDetails struct {
	Reason string `json:"reason"`
}

type ResponsesResponse struct {
	ID                 string                      `json:"id"`
	Object             string                      `json:"object"`
	CreatedAt          int64                       `json:"created_at"`
	CompletedAt        *int64                      `json:"completed_at"`
	Status             string                      `json:"status"`
	IncompleteDetails  *ResponsesIncompleteDetails `json:"incomplete_details"`
	Model              string                      `json:"model"`
	PreviousResponseID *string                     `json:"previous_response_id"`
	Instructions       *string                     `json:"instructions"`
	Output             []ResponsesOutputItem       `json:"output"`
	Error              *ResponsesError             `json:"error"`
	Tools              []ResponsesTool             `json:"tools"`
	ToolChoice         any                         `json:"tool_choice"`
	Truncation         string                      `json:"truncation"`
	ParallelToolCalls  bool                        `json:"parallel_tool_calls"`
	Text               ResponsesTextField          `json:"text"`
	TopP               float64                     `json:"top_p"`
	PresencePenalty    float64                     `json:"presence_penalty"`
	FrequencyPenalty   float64                     `json:"frequency_penalty"`
	TopLogprobs        int                         `json:"top_logprobs"`
	Temperature        float64                     `json:"temperature"`
	Reasoning          *ResponsesReasoningOutput   `json:"reasoning"`
	Usage              *ResponsesUsage             `json:"usage"`
	MaxOutputTokens    *int                        `json:"max_output_tokens"`
	MaxToolCalls       *int                        `json:"max_tool_calls"`
	Store              bool                        `json:"store"`
	Background         bool                        `json:"background"`
	ServiceTier        string                      `json:"service_tier"`
	Metadata           map[string]any              `json:"metadata"`
	SafetyIdentifier   *string                     `json:"safety_identifier"`
	PromptCacheKey     *string                     `json:"prompt_cache_key"`
}

type ResponsesOutputItem struct {
	ID        string                    `json:"id"`
	Type      string                    `json:"type"` // "message", "function_call", "tool_search_call", or "reasoning"
	Status    string                    `json:"status,omitempty"`
	Role      string                    `json:"role,omitempty"`      // for message
	Content   []ResponsesOutputContent  `json:"content,omitempty"`   // for message
	CallID    string                    `json:"call_id,omitempty"`   // for function_call or tool_search_call
	Name      string                    `json:"name,omitempty"`      // for function_call
	Namespace string                    `json:"namespace,omitempty"` // for namespaced function_call
	Execution string                    `json:"execution,omitempty"` // for tool_search_call
	Arguments any                       `json:"arguments,omitempty"` // string for function_call, object for tool_search_call
	Action    *ResponsesWebSearchAction `json:"action,omitempty"`    // for web_search_call

	// Reasoning fields
	Summary          []ResponsesReasoningSummary `json:"summary,omitempty"`           // for reasoning
	EncryptedContent string                      `json:"encrypted_content,omitempty"` // for reasoning
}

// ResponsesWebSearchCall is the native output item emitted for an executed
// built-in web search. It is intentionally separate from function calls: the
// internal web_search function is never exposed through the Responses API.
type ResponsesWebSearchCall struct {
	ID     string                    `json:"id"`
	Type   string                    `json:"type"` // always "web_search_call"
	Status string                    `json:"status"`
	Action *ResponsesWebSearchAction `json:"action,omitempty"`
}

func (ResponsesWebSearchCall) responsesInputItem() {}

type ResponsesWebSearchAction struct {
	Type  string `json:"type"` // always "search"
	Query string `json:"query"`
}

// WebSearchCallOutputItem converts a web search call into the generic output
// item used by non-streaming Responses responses.
func WebSearchCallOutputItem(call ResponsesWebSearchCall) ResponsesOutputItem {
	return ResponsesOutputItem{
		ID:     call.ID,
		Type:   call.Type,
		Status: call.Status,
		Action: call.Action,
	}
}

type ResponsesReasoningSummary struct {
	Type string `json:"type"` // "summary_text"
	Text string `json:"text"`
}

type ResponsesOutputContent struct {
	Type        string `json:"type"` // "output_text"
	Text        string `json:"text"`
	Annotations []any  `json:"annotations"`
	Logprobs    []any  `json:"logprobs"`
}

type ResponsesInputTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type ResponsesOutputTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens"`
}

type ResponsesUsage struct {
	InputTokens         int                          `json:"input_tokens"`
	OutputTokens        int                          `json:"output_tokens"`
	TotalTokens         int                          `json:"total_tokens"`
	InputTokensDetails  ResponsesInputTokensDetails  `json:"input_tokens_details"`
	OutputTokensDetails ResponsesOutputTokensDetails `json:"output_tokens_details"`
}

// ToResponsesUsage converts cumulative model counters for a Responses terminal event.
func ToResponsesUsage(m api.Metrics) *ResponsesUsage {
	return &ResponsesUsage{
		InputTokens:        m.PromptEvalCount,
		OutputTokens:       m.EvalCount,
		TotalTokens:        m.PromptEvalCount + m.EvalCount,
		InputTokensDetails: ResponsesInputTokensDetails{CachedTokens: intValue(m.PromptEvalCachedCount)},
	}
}

func intValue(v *int) int {
	if v == nil {
		return 0
	}
	return *v
}

// derefFloat64 returns the value of a float64 pointer, or a default if nil.
func derefFloat64(p *float64, def float64) float64 {
	if p != nil {
		return *p
	}
	return def
}

func responsesTerminalStatus(doneReason string) (string, *ResponsesIncompleteDetails) {
	if doneReason == "length" {
		return "incomplete", &ResponsesIncompleteDetails{Reason: "max_output_tokens"}
	}
	return "completed", nil
}

// ResponseOutputItems converts one model turn into ordered Responses API items.
func ResponseOutputItems(responseID, itemID string, msg api.Message, status string, request ResponsesRequest) []ResponsesOutputItem {
	var output []ResponsesOutputItem

	// Add reasoning item if thinking is present
	if msg.Thinking != "" {
		reasoningStatus := status
		if msg.Content != "" || len(msg.ToolCalls) != 0 {
			reasoningStatus = "completed"
		}
		output = append(output, ResponsesOutputItem{
			ID:     fmt.Sprintf("rs_%s", responseID),
			Type:   "reasoning",
			Status: reasoningStatus,
			Summary: []ResponsesReasoningSummary{
				{
					Type: "summary_text",
					Text: msg.Thinking,
				},
			},
			EncryptedContent: msg.Thinking, // Plain text for now
		})
	}

	if msg.Content != "" || (len(msg.ToolCalls) == 0 && msg.Thinking == "") {
		messageStatus := status
		if len(msg.ToolCalls) > 0 {
			// The text accompanying a complete tool call precedes that call.
			messageStatus = "completed"
		}
		output = append(output, ResponsesOutputItem{
			ID:     itemID,
			Type:   "message",
			Status: messageStatus,
			Role:   "assistant",
			Content: []ResponsesOutputContent{
				{
					Type:        "output_text",
					Text:        msg.Content,
					Annotations: []any{},
					Logprobs:    []any{},
				},
			},
		})
	}

	if len(msg.ToolCalls) > 0 {
		toolCalls := ToToolCalls(msg.ToolCalls)
		availableTools := responsesRequestTools(request)
		for i, tc := range toolCalls {
			if tc.Function.Name == "tool_search" && HasToolSearchTool(request.Tools) {
				output = append(output, ResponsesOutputItem{
					ID:        fmt.Sprintf("tsc_%s_%d", responseID, i),
					Type:      "tool_search_call",
					Status:    "completed",
					CallID:    tc.ID,
					Execution: "client",
					Arguments: toolSearchArguments(tc.Function.Arguments),
				})
				continue
			}
			namespace, name := responsesToolCallName(availableTools, tc.Function.Name)
			output = append(output, ResponsesOutputItem{
				ID:        fmt.Sprintf("fc_%s_%d", responseID, i),
				Type:      "function_call",
				Status:    "completed",
				CallID:    tc.ID,
				Namespace: namespace,
				Name:      name,
				Arguments: tc.Function.Arguments,
			})
		}
	}

	return output
}

// ToResponse converts an api.ChatResponse and echoes the request parameters.
func ToResponse(model, responseID, itemID string, chatResponse api.ChatResponse, request ResponsesRequest) ResponsesResponse {
	status, incomplete := responsesTerminalStatus(chatResponse.DoneReason)
	var completedAt *int64
	if incomplete == nil {
		now := time.Now().Unix()
		completedAt = &now
	}
	var instructions *string
	if request.Instructions != "" {
		instructions = &request.Instructions
	}

	// Build truncation with default
	truncation := "disabled"
	if request.Truncation != nil {
		truncation = *request.Truncation
	}

	tools := request.Tools
	if tools == nil {
		tools = []ResponsesTool{}
	}

	text := ResponsesTextField{
		Format: ResponsesTextFormat{Type: "text"},
	}
	if request.Text != nil && request.Text.Format != nil {
		text.Format = *request.Text.Format
	}

	// Build reasoning output from request
	var reasoning *ResponsesReasoningOutput
	if request.Reasoning.Effort != "" || request.Reasoning.Summary != "" {
		reasoning = &ResponsesReasoningOutput{}
		if request.Reasoning.Effort != "" {
			reasoning.Effort = &request.Reasoning.Effort
		}
		if request.Reasoning.Summary != "" {
			reasoning.Summary = &request.Reasoning.Summary
		}
	}

	return ResponsesResponse{
		ID:                 responseID,
		Object:             "response",
		CreatedAt:          chatResponse.CreatedAt.Unix(),
		CompletedAt:        completedAt,
		Status:             status,
		IncompleteDetails:  incomplete,
		Model:              model,
		PreviousResponseID: nil, // Not supported
		Instructions:       instructions,
		Output:             ResponseOutputItems(responseID, itemID, chatResponse.Message, status, request),
		Error:              nil, // Only populated on failure
		Tools:              tools,
		ToolChoice:         "auto", // Default value
		Truncation:         truncation,
		ParallelToolCalls:  true, // Default value
		Text:               text,
		TopP:               derefFloat64(request.TopP, 1.0),
		PresencePenalty:    0, // Default value
		FrequencyPenalty:   0, // Default value
		TopLogprobs:        0, // Default value
		Temperature:        derefFloat64(request.Temperature, 1.0),
		Reasoning:          reasoning,
		Usage:              ToResponsesUsage(chatResponse.Metrics),
		MaxOutputTokens:    request.MaxOutputTokens,
		MaxToolCalls:       nil,   // Not supported
		Store:              false, // We don't store responses
		Background:         request.Background,
		ServiceTier:        "default", // Default value
		Metadata:           map[string]any{},
		SafetyIdentifier:   nil, // Not supported
		PromptCacheKey:     nil, // Not supported
	}
}

func toolSearchArguments(arguments string) json.RawMessage {
	if !json.Valid([]byte(arguments)) {
		return json.RawMessage(`{}`)
	}
	return json.RawMessage(arguments)
}

// Streaming events: <https://platform.openai.com/docs/api-reference/responses-streaming>

// ResponsesStreamEvent represents a single Server-Sent Event for the Responses API.
type ResponsesStreamEvent struct {
	Event string // The event type (e.g., "response.created")
	Data  any    // The event payload (will be JSON-marshaled)
}

// Deltas dominate long streams. Keep the fields in the same order as
// encoding/json's sorted map keys, without allocating and sorting a map for
// every token. The zero-length array encodes as [] even on the first delta.
type responsesTextDelta struct {
	ContentIndex   int    `json:"content_index"`
	Delta          string `json:"delta"`
	ItemID         string `json:"item_id"`
	Logprobs       [0]any `json:"logprobs"`
	OutputIndex    int    `json:"output_index"`
	SequenceNumber int    `json:"sequence_number"`
	Type           string `json:"type"`
}

type responsesReasoningDelta struct {
	Delta          string `json:"delta"`
	ItemID         string `json:"item_id"`
	OutputIndex    int    `json:"output_index"`
	SequenceNumber int    `json:"sequence_number"`
	SummaryIndex   int    `json:"summary_index"`
	Type           string `json:"type"`
}

type deltaEncoding uint8

const (
	mapDeltas deltaEncoding = iota
	wireDeltas
	borrowedWireDeltas
)

// A continuing token usually emits one event. A single input can contain
// both thinking and text, so each payload needs its own storage.
type responsesWireBuffer struct {
	events    [1]ResponsesStreamEvent
	text      responsesTextDelta
	reasoning responsesReasoningDelta
}

// ResponsesStreamConverter converts api.ChatResponse objects to Responses API
// streaming events. It maintains state across multiple calls to handle the
// streaming event sequence correctly.
type ResponsesStreamConverter struct {
	// Configuration. Raw input can be dropped once tool names are resolved.
	responseID string
	itemID     string
	model      string
	request    ResponsesRequest

	// Tool catalog for the remainder of the stream, resolved on demand.
	availableTools []ResponsesTool

	// State tracking (mutated across Process calls)
	firstWrite      bool
	createdAt       int64
	outputIndex     int
	contentIndex    int
	contentStarted  bool
	accumulatedText strings.Builder
	sequenceNumber  int
	terminated      bool
	wire            responsesWireBuffer

	// Reasoning/thinking state
	accumulatedThinking strings.Builder
	reasoningItemID     string
	reasoningStarted    bool

	// Closed items in streamed output-index order.
	completedItems []any

	// A server-side search reserves its output index before execution finishes.
	webSearchCall        *ResponsesWebSearchCall
	webSearchOutputIndex int
}

func (c *ResponsesStreamConverter) nextSequenceNumber() int {
	n := c.sequenceNumber
	c.sequenceNumber++
	return n
}

// newEvent creates a ResponsesStreamEvent with the sequence number included in the data.
func (c *ResponsesStreamConverter) newEvent(eventType string, data map[string]any) ResponsesStreamEvent {
	data["type"] = eventType
	data["sequence_number"] = c.nextSequenceNumber()
	return ResponsesStreamEvent{
		Event: eventType,
		Data:  data,
	}
}

// NewResponsesStreamConverter creates a new converter with the given configuration.
func NewResponsesStreamConverter(responseID, itemID, model string, request ResponsesRequest) *ResponsesStreamConverter {
	return &ResponsesStreamConverter{
		responseID:     responseID,
		itemID:         itemID,
		model:          model,
		request:        request,
		firstWrite:     true,
		completedItems: []any{},
	}
}

// Process takes a ChatResponse and returns the events that should be emitted.
// Events are returned in order. The caller is responsible for serializing
// and sending these events.
func (c *ResponsesStreamConverter) Process(r api.ChatResponse) []ResponsesStreamEvent {
	return c.process(r, mapDeltas)
}

// ProcessForWire produces the same JSON as Process for immediate serialization.
// Callers inspecting the event data as maps should use Process.
func (c *ResponsesStreamConverter) ProcessForWire(r api.ChatResponse) []ResponsesStreamEvent {
	return c.process(r, wireDeltas)
}

// WriteForWire sends events synchronously and reports whether it sent any.
// The writer must not retain the data or reenter the converter. Callers that
// need to keep events should use ProcessForWire instead.
func (c *ResponsesStreamConverter) WriteForWire(r api.ChatResponse, write func(string, any) error) (bool, error) {
	events := c.process(r, borrowedWireDeltas)
	defer func() { c.wire = responsesWireBuffer{} }()
	for i, event := range events {
		if err := write(event.Event, event.Data); err != nil {
			return i > 0, err
		}
	}
	return len(events) != 0, nil
}

func (c *ResponsesStreamConverter) process(r api.ChatResponse, encoding deltaEncoding) []ResponsesStreamEvent {
	if c.terminated {
		return nil
	}
	var events []ResponsesStreamEvent
	if encoding == borrowedWireDeltas {
		events = c.wire.events[:0]
	}

	// First chunk - emit initial events
	if c.firstWrite {
		c.firstWrite = false
		if r.CreatedAt.IsZero() {
			c.createdAt = time.Now().Unix()
		} else {
			c.createdAt = r.CreatedAt.Unix()
		}
		events = append(events, c.createResponseCreatedEvent())
		events = append(events, c.createResponseInProgressEvent())
	}

	if r.Message.Thinking != "" {
		events = c.processThinking(events, r.Message.Thinking, encoding)
	}
	if r.Message.Content != "" {
		events = c.processTextContent(events, r.Message.Content, encoding)
	}
	if len(r.Message.ToolCalls) > 0 {
		events = append(events, c.EmitFunctionCallItems(r.Message.ToolCalls)...)
	}

	// Done - emit closing events
	if r.Done {
		events = append(events, c.processCompletion(r)...)
		c.terminate()
	}

	return events
}

// Terminal events own the final output and echoed settings. Drop the
// converter's references without modifying data still awaiting serialization.
func (c *ResponsesStreamConverter) terminate() {
	c.terminated = true
	c.completedItems = nil
	c.availableTools = nil
	c.request = ResponsesRequest{}
	c.webSearchCall = nil
}

// buildResponseObject creates a full response object with all required fields for streaming events.
func (c *ResponsesStreamConverter) buildResponseObject(status string, output []any, usage map[string]any) map[string]any {
	var instructions any = nil
	if c.request.Instructions != "" {
		instructions = c.request.Instructions
	}

	truncation := "disabled"
	if c.request.Truncation != nil {
		truncation = *c.request.Truncation
	}

	tools := c.request.Tools
	if tools == nil {
		tools = []ResponsesTool{}
	}

	textFormat := map[string]any{"type": "text"}
	if c.request.Text != nil && c.request.Text.Format != nil {
		textFormat = map[string]any{
			"type": c.request.Text.Format.Type,
		}
		if c.request.Text.Format.Name != "" {
			textFormat["name"] = c.request.Text.Format.Name
		}
		if c.request.Text.Format.Schema != nil {
			textFormat["schema"] = c.request.Text.Format.Schema
		}
		if c.request.Text.Format.Strict != nil {
			textFormat["strict"] = *c.request.Text.Format.Strict
		}
	}

	var reasoning any = nil
	if c.request.Reasoning.Effort != "" || c.request.Reasoning.Summary != "" {
		r := map[string]any{}
		if c.request.Reasoning.Effort != "" {
			r["effort"] = c.request.Reasoning.Effort
		} else {
			r["effort"] = nil
		}
		if c.request.Reasoning.Summary != "" {
			r["summary"] = c.request.Reasoning.Summary
		} else {
			r["summary"] = nil
		}
		reasoning = r
	}

	// Build top_p and temperature with defaults
	topP := 1.0
	if c.request.TopP != nil {
		topP = *c.request.TopP
	}
	temperature := 1.0
	if c.request.Temperature != nil {
		temperature = *c.request.Temperature
	}

	return map[string]any{
		"id":                   c.responseID,
		"object":               "response",
		"created_at":           c.createdAt,
		"completed_at":         nil,
		"status":               status,
		"incomplete_details":   nil,
		"model":                c.model,
		"previous_response_id": nil,
		"instructions":         instructions,
		"output":               output,
		"error":                nil,
		"tools":                tools,
		"tool_choice":          "auto",
		"truncation":           truncation,
		"parallel_tool_calls":  true,
		"text":                 map[string]any{"format": textFormat},
		"top_p":                topP,
		"presence_penalty":     0,
		"frequency_penalty":    0,
		"top_logprobs":         0,
		"temperature":          temperature,
		"reasoning":            reasoning,
		"usage":                usage,
		"max_output_tokens":    c.request.MaxOutputTokens,
		"max_tool_calls":       nil,
		"store":                false,
		"background":           c.request.Background,
		"service_tier":         "default",
		"metadata":             map[string]any{},
		"safety_identifier":    nil,
		"prompt_cache_key":     nil,
	}
}

func (c *ResponsesStreamConverter) createResponseCreatedEvent() ResponsesStreamEvent {
	return c.newEvent("response.created", map[string]any{
		"response": c.buildResponseObject("in_progress", []any{}, nil),
	})
}

func (c *ResponsesStreamConverter) createResponseInProgressEvent() ResponsesStreamEvent {
	return c.newEvent("response.in_progress", map[string]any{
		"response": c.buildResponseObject("in_progress", []any{}, nil),
	})
}

func (c *ResponsesStreamConverter) processThinking(events []ResponsesStreamEvent, thinking string, encoding deltaEncoding) []ResponsesStreamEvent {
	// Start reasoning item if not started
	if !c.reasoningStarted {
		events = append(events, c.FinishMessageItem()...)
		c.reasoningStarted = true
		c.reasoningItemID = fmt.Sprintf("rs_%s_%d", c.responseID, c.outputIndex)

		events = append(events, c.newEvent("response.output_item.added", map[string]any{
			"output_index": c.outputIndex,
			"item": map[string]any{
				"id":      c.reasoningItemID,
				"type":    "reasoning",
				"status":  "in_progress",
				"summary": []any{},
			},
		}))
		events = append(events, c.newEvent("response.reasoning_summary_part.added", map[string]any{
			"item_id": c.reasoningItemID, "output_index": c.outputIndex, "summary_index": 0,
			"part": map[string]any{"type": "summary_text", "text": ""},
		}))
	}

	// Accumulate thinking
	c.accumulatedThinking.WriteString(thinking)

	// Emit delta
	const eventType = "response.reasoning_summary_text.delta"
	if encoding != mapDeltas {
		delta := responsesReasoningDelta{
			Delta: thinking, ItemID: c.reasoningItemID, OutputIndex: c.outputIndex,
			SequenceNumber: c.nextSequenceNumber(), Type: eventType,
		}
		if encoding == borrowedWireDeltas {
			c.wire.reasoning = delta
			return append(events, ResponsesStreamEvent{Event: eventType, Data: &c.wire.reasoning})
		}
		return append(events, ResponsesStreamEvent{Event: eventType, Data: delta})
	}
	events = append(events, c.newEvent(eventType, map[string]any{
		"item_id":       c.reasoningItemID,
		"output_index":  c.outputIndex,
		"summary_index": 0,
		"delta":         thinking,
	}))

	// TODO(drifkin): consider adding
	// [`response.reasoning_text.delta`](https://platform.openai.com/docs/api-reference/responses-streaming/response/reasoning_text/delta),
	// but need to do additional research to understand how it's used and how
	// widely supported it is

	return events
}

func (c *ResponsesStreamConverter) finishReasoning(status string) []ResponsesStreamEvent {
	if !c.reasoningStarted {
		return nil
	}

	itemID := c.reasoningItemID
	thinking := c.accumulatedThinking.String()
	outputIndex := c.outputIndex
	part := map[string]any{"type": "summary_text", "text": thinking}
	item := map[string]any{
		"id":                itemID,
		"type":              "reasoning",
		"summary":           []map[string]any{part},
		"status":            status,
		"encrypted_content": thinking,
	}
	c.completedItems = append(c.completedItems, item)
	c.accumulatedThinking.Reset()
	c.reasoningItemID = ""
	c.reasoningStarted = false
	c.outputIndex++

	partDone := map[string]any{"item_id": itemID, "output_index": outputIndex, "summary_index": 0, "part": part}
	if status == "incomplete" {
		partDone["status"] = status
	}
	events := []ResponsesStreamEvent{
		c.newEvent("response.reasoning_summary_text.done", map[string]any{
			"item_id":       itemID,
			"output_index":  outputIndex,
			"summary_index": 0,
			"text":          thinking,
		}),
		c.newEvent("response.reasoning_summary_part.done", partDone),
		c.newEvent("response.output_item.done", map[string]any{
			"output_index": outputIndex,
			"item":         item,
		}),
	}
	return events
}

// EmitFunctionCallItems closes any active item and emits client tool calls in order.
func (c *ResponsesStreamConverter) EmitFunctionCallItems(toolCalls []api.ToolCall) []ResponsesStreamEvent {
	if c.terminated {
		return nil
	}
	events := c.finishReasoning("completed")
	// A preceding text item must close before a tool uses the next output index.
	events = append(events, c.FinishMessageItem()...)
	return append(events, c.emitFunctionCallEvents(toolCalls)...)
}

// emitFunctionCallEvents emits function_call stream events for the given tool
// calls, stores them for the final output, and advances the output index.
func (c *ResponsesStreamConverter) emitFunctionCallEvents(toolCalls []api.ToolCall) []ResponsesStreamEvent {
	var events []ResponsesStreamEvent
	converted := ToToolCalls(toolCalls)

	for i, tc := range converted {
		outputIndex := c.outputIndex + i
		if tc.Function.Name == "tool_search" && HasToolSearchTool(c.request.Tools) {
			itemID := fmt.Sprintf("tsc_%s_%d", c.responseID, outputIndex)
			arguments := toolSearchArguments(tc.Function.Arguments)
			item := map[string]any{
				"id":        itemID,
				"type":      "tool_search_call",
				"status":    "completed",
				"call_id":   tc.ID,
				"execution": "client",
				"arguments": arguments,
			}
			c.completedItems = append(c.completedItems, item)
			events = append(events,
				c.newEvent("response.output_item.added", map[string]any{
					"output_index": outputIndex,
					"item": map[string]any{
						"id":        itemID,
						"type":      "tool_search_call",
						"status":    "in_progress",
						"call_id":   tc.ID,
						"execution": "client",
						"arguments": json.RawMessage(`{}`),
					},
				}),
				c.newEvent("response.output_item.done", map[string]any{
					"output_index": outputIndex,
					"item":         item,
				}),
			)
			continue
		}
		fcItemID := fmt.Sprintf("fc_%s_%d", c.responseID, outputIndex)
		// Each native chunk may carry a separate parallel call. Resolve the
		// same immutable search results once and release their raw JSON.
		if c.availableTools == nil {
			c.availableTools = responsesRequestTools(c.request)
			c.request.Input = ResponsesInput{}
		}
		namespace, name := responsesToolCallName(c.availableTools, tc.Function.Name)

		toolCallItem := map[string]any{
			"id":        fcItemID,
			"type":      "function_call",
			"status":    "completed",
			"call_id":   tc.ID,
			"name":      name,
			"arguments": tc.Function.Arguments,
		}
		if namespace != "" {
			toolCallItem["namespace"] = namespace
		}
		c.completedItems = append(c.completedItems, toolCallItem)

		inProgressItem := map[string]any{
			"id":        fcItemID,
			"type":      "function_call",
			"status":    "in_progress",
			"call_id":   tc.ID,
			"name":      name,
			"arguments": "",
		}
		if namespace != "" {
			inProgressItem["namespace"] = namespace
		}
		events = append(events,
			c.newEvent("response.output_item.added", map[string]any{
				"output_index": outputIndex,
				"item":         inProgressItem,
			}),
			c.newEvent("response.function_call_arguments.delta", map[string]any{
				"item_id":      fcItemID,
				"output_index": outputIndex,
				"delta":        tc.Function.Arguments,
			}),
			c.newEvent("response.function_call_arguments.done", map[string]any{
				"item_id":      fcItemID,
				"output_index": outputIndex,
				"arguments":    tc.Function.Arguments,
			}),
			c.newEvent("response.output_item.done", map[string]any{
				"output_index": outputIndex,
				"item":         toolCallItem,
			}),
		)
	}
	c.outputIndex += len(converted)
	return events
}

// StartWebSearchCall emits the events that precede a server-side search and
// reserves its position in the response output.
func (c *ResponsesStreamConverter) StartWebSearchCall(call ResponsesWebSearchCall) (int, []ResponsesStreamEvent) {
	if c.terminated {
		return -1, nil
	}
	events := c.finishReasoning("completed")
	events = append(events, c.FinishMessageItem()...)
	outputIndex := c.outputIndex
	c.outputIndex++
	c.webSearchCall = &call
	c.webSearchOutputIndex = outputIndex
	item := webSearchCallMap(call)
	item["status"] = "in_progress"
	events = append(events,
		c.newEvent("response.output_item.added", map[string]any{
			"output_index": outputIndex,
			"item":         item,
		}),
		c.newEvent("response.web_search_call.in_progress", map[string]any{
			"item_id": call.ID, "output_index": outputIndex,
		}),
		c.newEvent("response.web_search_call.searching", map[string]any{
			"item_id": call.ID, "output_index": outputIndex,
		}),
	)
	return outputIndex, events
}

// FinishWebSearchCall emits the events that follow a successful server-side search.
func (c *ResponsesStreamConverter) FinishWebSearchCall(call ResponsesWebSearchCall, outputIndex int) []ResponsesStreamEvent {
	if c.terminated || c.webSearchCall == nil || c.webSearchCall.ID != call.ID || c.webSearchOutputIndex != outputIndex {
		return nil
	}
	c.webSearchCall = nil
	item := webSearchCallMap(call)
	c.completedItems = append(c.completedItems, item)
	return []ResponsesStreamEvent{
		c.newEvent("response.web_search_call.completed", map[string]any{
			"item_id": call.ID, "output_index": outputIndex,
		}),
		c.newEvent("response.output_item.done", map[string]any{
			"output_index": outputIndex,
			"item":         item,
		}),
	}
}

// ResponseFailed closes open output items and ends the response, preserving
// partial output and the supplied error/usage metadata. Late failures are ignored.
func (c *ResponsesStreamConverter) ResponseFailed(details map[string]any) []ResponsesStreamEvent {
	if c.terminated {
		return nil
	}
	// A failure can arrive before the first model chunk.
	events := c.Process(api.ChatResponse{})
	events = append(events, c.finishReasoning("incomplete")...)
	events = append(events, c.finishMessageItem("incomplete")...)
	if c.webSearchCall != nil {
		item := webSearchCallMap(*c.webSearchCall)
		item["status"] = "failed"
		c.completedItems = append(c.completedItems, item)
		events = append(events, c.newEvent("response.output_item.done", map[string]any{
			"output_index": c.webSearchOutputIndex,
			"item":         item,
		}))
		c.webSearchCall = nil
	}
	output := c.completedItems
	response := c.buildResponseObject("failed", output, nil)
	for key, value := range details {
		response[key] = value
	}
	response["output"] = output
	c.terminate()
	return append(events, c.newEvent("response.failed", map[string]any{"response": response}))
}

func webSearchCallMap(call ResponsesWebSearchCall) map[string]any {
	item := map[string]any{
		"id": call.ID, "type": "web_search_call", "status": call.Status,
	}
	if call.Action != nil {
		item["action"] = map[string]any{"type": call.Action.Type, "query": call.Action.Query}
	}
	return item
}

// FinishMessageItem closes the current text message item (if one was started)
// and reserves its place in the final output. This allows pre-search content
// to be emitted as a distinct message item before web_search_call events.
func (c *ResponsesStreamConverter) FinishMessageItem() []ResponsesStreamEvent {
	return c.finishMessageItem("completed")
}

func (c *ResponsesStreamConverter) finishMessageItem(status string) []ResponsesStreamEvent {
	if !c.contentStarted {
		return nil
	}

	c.contentStarted = false
	text := c.accumulatedText.String()
	c.accumulatedText.Reset()
	c.contentIndex = 0

	itemID := c.itemID
	item := map[string]any{
		"id":     itemID,
		"type":   "message",
		"status": status,
		"role":   "assistant",
		"content": []map[string]any{{
			"type":        "output_text",
			"text":        text,
			"annotations": []any{},
			"logprobs":    []any{},
		}},
	}
	c.completedItems = append(c.completedItems, item)
	outputIndex := c.outputIndex
	c.outputIndex++
	c.itemID = fmt.Sprintf("msg_%s_%d", strings.TrimPrefix(c.responseID, "resp_"), c.outputIndex)

	return []ResponsesStreamEvent{
		c.newEvent("response.output_text.done", map[string]any{
			"item_id":       itemID,
			"output_index":  outputIndex,
			"content_index": 0,
			"text":          text,
			"logprobs":      []any{},
		}),
		c.newEvent("response.content_part.done", map[string]any{
			"item_id":       itemID,
			"output_index":  outputIndex,
			"content_index": 0,
			"part": map[string]any{
				"type":        "output_text",
				"text":        text,
				"annotations": []any{},
				"logprobs":    []any{},
			},
		}),
		c.newEvent("response.output_item.done", map[string]any{
			"output_index": outputIndex,
			"item":         item,
		}),
	}
}

func (c *ResponsesStreamConverter) processTextContent(events []ResponsesStreamEvent, content string, encoding deltaEncoding) []ResponsesStreamEvent {
	// Finish reasoning first if it was started
	events = append(events, c.finishReasoning("completed")...)

	// Emit output item and content part for first text content
	if !c.contentStarted {
		c.contentStarted = true

		// response.output_item.added
		events = append(events, c.newEvent("response.output_item.added", map[string]any{
			"output_index": c.outputIndex,
			"item": map[string]any{
				"id":      c.itemID,
				"type":    "message",
				"status":  "in_progress",
				"role":    "assistant",
				"content": []any{},
			},
		}))

		// response.content_part.added
		events = append(events, c.newEvent("response.content_part.added", map[string]any{
			"item_id":       c.itemID,
			"output_index":  c.outputIndex,
			"content_index": c.contentIndex,
			"part": map[string]any{
				"type":        "output_text",
				"text":        "",
				"annotations": []any{},
				"logprobs":    []any{},
			},
		}))
	}

	// Accumulate text
	c.accumulatedText.WriteString(content)

	// Emit content delta
	const eventType = "response.output_text.delta"
	if encoding != mapDeltas {
		delta := responsesTextDelta{
			Delta: content, ItemID: c.itemID, OutputIndex: c.outputIndex,
			SequenceNumber: c.nextSequenceNumber(), Type: eventType,
		}
		if encoding == borrowedWireDeltas {
			c.wire.text = delta
			return append(events, ResponsesStreamEvent{Event: eventType, Data: &c.wire.text})
		}
		return append(events, ResponsesStreamEvent{Event: eventType, Data: delta})
	}
	events = append(events, c.newEvent(eventType, map[string]any{
		"item_id":       c.itemID,
		"output_index":  c.outputIndex,
		"content_index": 0,
		"delta":         content,
		"logprobs":      []any{},
	}))

	return events
}

func (c *ResponsesStreamConverter) processCompletion(r api.ChatResponse) []ResponsesStreamEvent {
	var events []ResponsesStreamEvent

	status, incomplete := responsesTerminalStatus(r.DoneReason)
	events = append(events, c.finishReasoning(status)...)
	events = append(events, c.finishMessageItem(status)...)

	usage := map[string]any{
		"input_tokens":  r.PromptEvalCount,
		"output_tokens": r.EvalCount,
		"total_tokens":  r.PromptEvalCount + r.EvalCount,
		"input_tokens_details": map[string]any{
			"cached_tokens": intValue(r.PromptEvalCachedCount),
		},
		"output_tokens_details": map[string]any{
			"reasoning_tokens": 0,
		},
	}
	response := c.buildResponseObject(status, c.completedItems, usage)
	if incomplete != nil {
		response["incomplete_details"] = incomplete
	} else {
		response["completed_at"] = time.Now().Unix()
	}
	events = append(events, c.newEvent("response."+status, map[string]any{
		"response": response,
	}))

	return events
}
