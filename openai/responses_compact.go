package openai

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/buger/jsonparser"
	"github.com/ollama/ollama/api"
)

const (
	OllamaCompactionPayloadType    = "ollama_compaction"
	OllamaCompactionPayloadVersion = 1
	CreateSummaryToolName          = "create_summary"
	compactionSummaryToolName      = "ollama_compaction_summary"
	compactionOmissionNotice       = "Compaction warning: %d older transcript items were omitted before summarization because the model's context limit was exceeded."
)

// ResponsesCompactionTrigger is the terminal input item sent by current Codex
// clients when they request remote compaction through POST /v1/responses.
type ResponsesCompactionTrigger struct {
	Type string `json:"type"`
}

func (ResponsesCompactionTrigger) responsesInputItem() {}

// ResponsesCompactionItem is the opaque continuation item understood by Codex.
// Ollama stores a versioned JSON payload in EncryptedContent; the payload is not
// encrypted and must be consumed by Ollama before another model request.
type ResponsesCompactionItem struct {
	Type             string `json:"type"`
	EncryptedContent string `json:"encrypted_content"`
}

func (ResponsesCompactionItem) responsesInputItem() {}

// OllamaCompactionPayload is Ollama's stateless continuation format.
type OllamaCompactionPayload compactionPayload[api.Message]

type compactionPayload[T any] struct {
	Type     string `json:"type"`
	Version  int    `json:"version"`
	Summary  string `json:"summary"`
	Retained []T    `json:"retained"`
	// StandaloneNames preserves Responses identities by retained-message index.
	// Qualified native names alone cannot distinguish every namespace/member pair.
	StandaloneNames map[int]compactionFunctionName `json:"standalone_names,omitempty"`
}

// Keep extra identity on the retained message. Version 1 readers reject
// unknown payload fields but ignore unknown fields within api.Message.
type retainedMessage struct {
	api.Message
	FunctionName *compactionFunctionName `json:"function_name,omitempty"`
}

func (m *retainedMessage) UnmarshalJSON(data []byte) error {
	// Avoid promoting Message.UnmarshalJSON, which discards function_name.
	type fields api.Message
	var wire struct {
		fields
		FunctionName *compactionFunctionName `json:"function_name"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	wire.Role = strings.ToLower(wire.Role)
	*m = retainedMessage{Message: api.Message(wire.fields), FunctionName: wire.FunctionName}
	return nil
}

type wireCompactionPayload = compactionPayload[retainedMessage]

type compactionFunctionName struct {
	Name      string `json:"name"`
	Namespace string `json:"namespace,omitempty"`
}

// CompactionTranscriptItem is one ordered input item shown to the compaction
// model. Ref is request-local and is the only value the model may select.
type CompactionTranscriptItem struct {
	Ref            string                  `json:"ref"`
	Type           string                  `json:"type"`
	Message        api.Message             `json:"message"`
	StandaloneName *compactionFunctionName `json:"standalone_name,omitempty"`
	functionName   *compactionFunctionName
}

type compactionToolMetadata struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
}

type compactionTranscriptItemWire struct {
	Ref            string                  `json:"ref"`
	Type           string                  `json:"type"`
	Message        api.Message             `json:"message"`
	StandaloneName *compactionFunctionName `json:"standalone_name,omitempty"`
	ImageCount     int                     `json:"image_count,omitempty"`
}

type compactionToolGroup struct {
	CallRef      string
	ResultRef    string
	PriorSummary bool
}

// ResponsesCompactionPlan contains the validated, ordered state required to
// make and verify a compaction-model request.
type ResponsesCompactionPlan struct {
	Model  string
	Stream bool

	items        []CompactionTranscriptItem
	tools        []compactionToolMetadata
	groups       []compactionToolGroup
	forcedRefs   map[string]struct{}
	omittedItems int
}

// ResponsesCompactionResult is the validated result of a compaction-model call.
type ResponsesCompactionResult struct {
	Item  ResponsesCompactionItem
	Usage *ResponsesUsage
}

// The tool argument decoder rejects duplicate keys. Otherwise a second
// retain_item_ids could silently replace an earlier selection on replay.
func summaryArguments(raw string) (string, []string, error) {
	var args api.ToolCallFunctionArguments
	if err := json.Unmarshal([]byte(raw), &args); err != nil {
		return "", nil, err
	}
	text, _ := args.Get("summary")
	summary, _ := text.(string)
	summary = strings.TrimSpace(summary)
	if summary == "" {
		return "", nil, errors.New("create_summary returned an empty summary")
	}
	v, ok := args.Get("retain_item_ids")
	if !ok || args.Len() != 2 {
		return "", nil, errors.New("expected only summary and retain_item_ids")
	}
	if v == nil {
		return summary, nil, nil
	} // Older providers serialize an empty list as null.
	refs, ok := v.([]any)
	if !ok {
		return "", nil, errors.New("retain_item_ids must be an array")
	}
	ids := make([]string, len(refs))
	for i, ref := range refs {
		id, ok := ref.(string)
		if !ok {
			return "", nil, fmt.Errorf("retain_item_ids[%d] must be a string", i)
		}
		ids[i] = id
	}
	return summary, ids, nil
}

type rawResponsesRequest struct {
	Model  string                     `json:"model"`
	Input  json.RawMessage            `json:"input"`
	Stream *bool                      `json:"stream,omitempty"`
	Tools  []ResponsesTool            `json:"tools,omitempty"`
	Fields map[string]json.RawMessage `json:"-"`
}

// DispatchResponsesCompaction returns a summary plan for a terminal trigger,
// a replacement body for continuation state, or two nil values for passthrough.
func DispatchResponsesCompaction(body []byte) (*ResponsesCompactionPlan, []byte, error) {
	req, items, err := decodeRawResponsesRequest(body, false)
	if err != nil {
		return nil, nil, err
	}
	if plan, requested, err := prepareTriggeredCompaction(req, items); requested || err != nil {
		return plan, nil, err
	}
	rewritten, changed, err := expandResponsesCompactionInput(req, items, body)
	if !changed || err != nil {
		return nil, nil, err
	}
	return nil, rewritten, nil
}

// PrepareTriggeredCompaction recognizes the Codex v2 terminal trigger. It
// returns requested=false without changing ordinary Responses requests.
func PrepareTriggeredCompaction(body []byte) (*ResponsesCompactionPlan, bool, error) {
	req, items, err := decodeRawResponsesRequest(body, false)
	if err != nil {
		return nil, false, err
	}
	return prepareTriggeredCompaction(req, items)
}

func prepareTriggeredCompaction(req rawResponsesRequest, items []json.RawMessage) (*ResponsesCompactionPlan, bool, error) {
	if len(items) == 0 || rawInputItemType(items[len(items)-1]) != "compaction_trigger" {
		return nil, false, nil
	}
	if req.Stream == nil || !*req.Stream {
		return nil, true, errors.New("compaction_trigger requires stream=true")
	}

	items, _, err := expandOllamaCompactionItems(items[:len(items)-1])
	if err != nil {
		return nil, true, err
	}
	plan, err := newResponsesCompactionPlan(req, items)
	return plan, true, err
}

// PrepareStandaloneCompaction validates a POST /v1/responses/compact body.
func PrepareStandaloneCompaction(body []byte) (*ResponsesCompactionPlan, error) {
	req, items, err := decodeRawResponsesRequest(body, true)
	if err != nil {
		return nil, err
	}
	for _, item := range items {
		if rawInputItemType(item) == "compaction_trigger" {
			return nil, errors.New("compaction_trigger is only valid on POST /v1/responses")
		}
	}
	items, _, err = expandOllamaCompactionItems(items)
	if err != nil {
		return nil, err
	}
	return newResponsesCompactionPlan(req, items)
}

// ExpandResponsesCompactionInput omits foreign compaction state and replaces the
// newest Ollama compaction item with its summary and retained messages. Other
// input items remain in their original order.
func ExpandResponsesCompactionInput(body []byte) ([]byte, bool, error) {
	req, items, err := decodeRawResponsesRequest(body, false)
	if err != nil {
		return nil, false, err
	}
	return expandResponsesCompactionInput(req, items, body)
}

func expandResponsesCompactionInput(req rawResponsesRequest, items []json.RawMessage, body []byte) ([]byte, bool, error) {
	items, changed, err := expandOllamaCompactionItems(items)
	if err != nil || !changed {
		return body, changed, err
	}

	input, err := marshalCompactionInput(items)
	if err != nil {
		return nil, false, err
	}
	req.Fields["input"] = input
	rewritten, err := marshalCompactionInput(req.Fields)
	return rewritten, true, err
}

// Compaction dispatch reads fields synchronously. Borrow large values such as
// tool output and inline images until we decide whether to rewrite the body.
// No borrowed slice is stored in a compaction plan.
func responsesRequestFields(body []byte) (map[string]json.RawMessage, error) {
	if len(body) >= 4096 && json.Valid(body) {
		data := bytes.TrimSpace(body)
		if data[0] == '{' {
			fields := make(map[string]json.RawMessage)
			err := jsonparser.ObjectEach(data, func(key, value []byte, kind jsonparser.ValueType, end int) error {
				// The protocol's field names are ASCII. For extension keys
				// let encoding/json handle invalid UTF-8 and unpaired UTF-16
				// escapes exactly as it does in smaller requests.
				for _, c := range key {
					if c >= utf8.RuneSelf {
						return jsonparser.MalformedStringEscapeError
					}
				}
				if kind == jsonparser.String {
					// ObjectEach strips only the surrounding quotes.
					value = data[end-len(value)-2 : end]
				}
				fields[string(key)] = value[:len(value):len(value)]
				return nil
			})
			if err == nil {
				return fields, nil
			}
		}
	}
	// Preserve encoding/json errors and its treatment of unpaired surrogates.
	// Use a fresh map so decoding cannot write into the borrowed slices.
	var fields map[string]json.RawMessage
	err := json.Unmarshal(body, &fields)
	return fields, err
}

func decodeRawResponsesRequest(body []byte, standalone bool) (rawResponsesRequest, []json.RawMessage, error) {
	fields, err := responsesRequestFields(body)
	if err != nil {
		return rawResponsesRequest{}, nil, fmt.Errorf("invalid Responses request: %w", err)
	}

	var req rawResponsesRequest
	if raw, ok := fields["model"]; !ok || json.Unmarshal(raw, &req.Model) != nil || strings.TrimSpace(req.Model) == "" {
		return rawResponsesRequest{}, nil, errors.New("model is required")
	}
	req.Model = strings.TrimSpace(req.Model)
	req.Fields = fields
	req.Input = fields["input"]
	if raw := fields["stream"]; len(raw) > 0 {
		if err := json.Unmarshal(raw, &req.Stream); err != nil {
			return rawResponsesRequest{}, nil, fmt.Errorf("invalid stream value: %w", err)
		}
	}
	if raw := fields["tools"]; len(raw) > 0 {
		if err := json.Unmarshal(raw, &req.Tools); err != nil {
			return rawResponsesRequest{}, nil, fmt.Errorf("invalid tools: %w", err)
		}
	}

	// The enclosing request has already been validated. String input
	// cannot carry a control item. In arrays the discriminator values contain
	// literal "compaction" unless one of its lowercase ASCII letters is
	// escaped. Escapes for HTML in tool output, such as \u003c, cannot
	// conceal that prefix. Escaped keys do not affect this value check.
	if !standalone && len(req.Input) > 0 {
		switch req.Input[0] {
		case '"':
			return req, nil, nil
		case '[':
			if !bytes.Contains(req.Input, []byte(`"compaction`)) &&
				!bytes.Contains(req.Input, []byte(`\u006`)) && !bytes.Contains(req.Input, []byte(`\u007`)) {
				return req, nil, nil
			}
		}
	}

	items, err := decodeRawResponsesInput(req.Input)
	if err != nil {
		return rawResponsesRequest{}, nil, err
	}
	return req, items, nil
}

func decodeRawResponsesInput(input json.RawMessage) ([]json.RawMessage, error) {
	if len(input) == 0 || bytes.Equal(bytes.TrimSpace(input), []byte("null")) {
		return nil, errors.New("input is required")
	}

	if input[0] == '"' {
		var text string
		if err := json.Unmarshal(input, &text); err != nil {
			return nil, err
		}
		item, err := json.Marshal(map[string]any{
			"type": "message", "role": "user", "content": text,
		})
		if err != nil {
			return nil, err
		}
		return []json.RawMessage{item}, nil
	}

	var items []json.RawMessage
	if err := json.Unmarshal(input, &items); err != nil {
		return nil, fmt.Errorf("input must be a string or array: %w", err)
	}
	if items == nil {
		return nil, errors.New("input must be a string or array")
	}
	return items, nil
}

func rawInputItemType(item json.RawMessage) string {
	var header struct {
		Type string `json:"type"`
		Role string `json:"role"`
	}
	if json.Unmarshal(item, &header) != nil {
		return ""
	}
	if header.Type == "" && header.Role != "" {
		return "message"
	}
	return header.Type
}

func expandOllamaCompactionItems(items []json.RawMessage) ([]json.RawMessage, bool, error) {
	// Older histories can contain large tool outputs. Scan each discriminator
	// once and only allocate a replacement slice at the first control item.
	boundary := -1
	var retained []json.RawMessage
	var payload wireCompactionPayload
	for i, item := range items {
		switch rawInputItemType(item) {
		case "compaction_trigger":
			return nil, false, errors.New("compaction_trigger must be the final and only compaction trigger")
		case "compaction":
			if retained == nil {
				retained = make([]json.RawMessage, 0, len(items))
				retained = append(retained, items[:i]...)
			}
			var wire ResponsesCompactionItem
			if err := json.Unmarshal(item, &wire); err != nil {
				return nil, false, fmt.Errorf("invalid compaction item: %w", err)
			}
			if isForeignCompactionItem(wire) {
				continue
			}
			var err error
			payload, err = decodeOllamaCompactionItem(item)
			if err != nil {
				return nil, false, err
			}
			// The newest Ollama summary supersedes earlier Ollama summaries.
			boundary = len(retained)
			continue
		}
		if retained != nil {
			retained = append(retained, item)
		}
	}
	if retained == nil {
		return items, false, nil
	}
	if boundary < 0 {
		if len(retained) == 0 {
			return nil, false, errors.New("input contains no items after removing foreign compaction state; resend conversation history")
		}
		return retained, true, nil
	}

	expanded, err := payloadToResponsesItems(payload)
	if err != nil {
		return nil, false, err
	}
	rewritten := make([]json.RawMessage, 0, len(retained)+len(expanded))
	rewritten = append(rewritten, retained[:boundary]...)
	rewritten = append(rewritten, expanded...)
	rewritten = append(rewritten, retained[boundary:]...)
	return rewritten, true, nil
}

// Only a successfully parsed discriminator identifies native state. Its version
// and fields are validated by decodeOllamaCompactionItem.
func isForeignCompactionItem(item ResponsesCompactionItem) bool {
	var payload struct {
		Type string `json:"type"`
	}
	return json.Unmarshal([]byte(item.EncryptedContent), &payload) != nil || payload.Type != OllamaCompactionPayloadType
}

// Preserve literal HTML-sensitive characters in client input and other fields
// when rewriting a request for local conversion or cloud forwarding.
func marshalCompactionInput(value any) ([]byte, error) {
	var buf bytes.Buffer
	encoder := json.NewEncoder(&buf)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

func decodeOllamaCompactionItem(item json.RawMessage) (wireCompactionPayload, error) {
	var wire ResponsesCompactionItem
	if err := json.Unmarshal(item, &wire); err != nil {
		return wireCompactionPayload{}, fmt.Errorf("invalid compaction item: %w", err)
	}
	if wire.Type != "compaction" || wire.EncryptedContent == "" {
		return wireCompactionPayload{}, errors.New("invalid compaction item")
	}

	var payload wireCompactionPayload
	decoder := json.NewDecoder(strings.NewReader(wire.EncryptedContent))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&payload); err != nil {
		return wireCompactionPayload{}, errors.New("unsupported compaction item: encrypted_content is not an Ollama payload")
	}
	if payload.Type != OllamaCompactionPayloadType || payload.Version != OllamaCompactionPayloadVersion {
		return wireCompactionPayload{}, fmt.Errorf("unsupported Ollama compaction payload type or version")
	}
	if strings.TrimSpace(payload.Summary) == "" {
		return wireCompactionPayload{}, errors.New("Ollama compaction payload has an empty summary")
	}
	if err := decoder.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return wireCompactionPayload{}, errors.New("unsupported compaction item: encrypted_content contains more than one JSON value")
	}
	return payload, nil
}

func payloadToResponsesItems(payload wireCompactionPayload) ([]json.RawMessage, error) {
	for index, name := range payload.StandaloneNames {
		if index < 0 || index >= len(payload.Retained) {
			return nil, fmt.Errorf("standalone name refers to invalid retained-message index %d", index)
		}
		message := payload.Retained[index]
		if message.Role != "tool" || message.ToolCallID != "" || strings.TrimSpace(name.Name) == "" || qualifyNamespaceToolName(name.Namespace, name.Name) != message.ToolName {
			return nil, fmt.Errorf("standalone name does not match retained message %d", index)
		}
	}
	b, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	hash := sha256.Sum256(b)
	callID := "call_ollama_compaction_" + hex.EncodeToString(hash[:6])
	args, _ := json.Marshal(map[string]any{"version": payload.Version})

	items := make([]json.RawMessage, 0, 2+len(payload.Retained))
	call, err := json.Marshal(map[string]any{
		"type": "function_call", "call_id": callID, "name": compactionSummaryToolName, "arguments": string(args),
	})
	if err != nil {
		return nil, err
	}
	result, err := json.Marshal(map[string]any{
		"type": "function_call_output", "call_id": callID, "output": payload.Summary,
	})
	if err != nil {
		return nil, err
	}
	items = append(items, call, result)
	for i, message := range payload.Retained {
		converted, err := messageToResponsesItems(message, payload.StandaloneNames[i])
		if err != nil {
			return nil, fmt.Errorf("invalid retained message: %w", err)
		}
		items = append(items, converted...)
	}
	return items, nil
}

func messageToResponsesItems(message retainedMessage, standaloneName compactionFunctionName) ([]json.RawMessage, error) {
	functionName := message.FunctionName
	if functionName != nil && (message.Role != "assistant" || len(message.ToolCalls) != 1 || strings.TrimSpace(functionName.Name) == "" ||
		qualifyNamespaceToolName(functionName.Namespace, functionName.Name) != message.ToolCalls[0].Function.Name) {
		return nil, errors.New("function name does not match retained call")
	}
	var values []any
	if message.Thinking != "" {
		values = append(values, map[string]any{
			"type":    "reasoning",
			"summary": []map[string]string{{"type": "summary_text", "text": message.Thinking}},
		})
	}
	if message.Role == "tool" {
		if message.ToolCallID == "" {
			if strings.TrimSpace(standaloneName.Name) == "" {
				return nil, errors.New("retained tool message is missing tool_call_id or standalone name")
			}
			output, err := responsesContentValue(message.Content, message.Images)
			if err != nil {
				return nil, err
			}
			value := map[string]any{"type": "function_call_output", "name": standaloneName.Name, "output": output}
			if standaloneName.Namespace != "" {
				value["namespace"] = standaloneName.Namespace
			}
			values = append(values, value)
		} else if message.ToolName == "tool_search" {
			if len(message.Images) > 0 {
				return nil, errors.New("retained tool search output cannot contain images")
			}
			var tools []json.RawMessage
			if err := json.Unmarshal([]byte(message.Content), &tools); err != nil {
				return nil, fmt.Errorf("retained tool search output is invalid: %w", err)
			}
			values = append(values, map[string]any{
				"type": "tool_search_output", "call_id": message.ToolCallID,
				"execution": "client", "status": "completed", "tools": tools,
			})
		} else {
			output, err := responsesContentValue(message.Content, message.Images)
			if err != nil {
				return nil, err
			}
			values = append(values, map[string]any{
				"type": "function_call_output", "call_id": message.ToolCallID, "output": output,
			})
		}
	} else if message.Content != "" || len(message.Images) > 0 || (len(message.ToolCalls) == 0 && message.Thinking == "") {
		// A reasoning-only item belongs to the following answer or tool call.
		// Emitting an empty assistant turn here would detach it during replay.
		content, err := responsesContentValue(message.Content, message.Images)
		if err != nil {
			return nil, err
		}
		values = append(values, map[string]any{
			"type": "message", "role": message.Role, "content": content,
		})
	}
	for _, call := range message.ToolCalls {
		if call.ID == "" || call.Function.Name == "" {
			return nil, errors.New("retained function call is missing call_id or name")
		}
		if call.Function.Name == "tool_search" && functionName == nil {
			values = append(values, map[string]any{
				"type": "tool_search_call", "call_id": call.ID,
				"execution": "client", "status": "completed", "arguments": call.Function.Arguments,
			})
		} else {
			arguments, err := json.Marshal(call.Function.Arguments)
			if err != nil {
				return nil, err
			}
			value := map[string]any{
				"type": "function_call", "call_id": call.ID, "name": call.Function.Name, "arguments": string(arguments),
			}
			if functionName != nil {
				value["name"] = functionName.Name
				if functionName.Namespace != "" {
					value["namespace"] = functionName.Namespace
				}
			}
			values = append(values, value)
		}
	}

	items := make([]json.RawMessage, 0, len(values))
	for _, value := range values {
		item, err := json.Marshal(value)
		if err != nil {
			return nil, err
		}
		items = append(items, item)
	}
	return items, nil
}

func responsesContentValue(text string, images []api.ImageData) (any, error) {
	if len(images) == 0 {
		return text, nil
	}

	content := make([]ResponsesContent, 0, len(images)+1)
	if text != "" {
		content = append(content, ResponsesTextContent{Type: "input_text", Text: text})
	}
	for _, image := range images {
		block, err := responsesImageContent(image)
		if err != nil {
			return nil, err
		}
		content = append(content, block)
	}
	return content, nil
}

func responsesImageContent(image api.ImageData) (ResponsesImageContent, error) {
	if len(image) == 0 {
		return ResponsesImageContent{}, errors.New("retained image is empty")
	}
	mimeType := http.DetectContentType(image)
	switch mimeType {
	case "image/jpeg", "image/png", "image/webp":
	default:
		return ResponsesImageContent{}, fmt.Errorf("retained image has unsupported content type %q", mimeType)
	}
	// Encode directly into the final URL to avoid two full image-size copies.
	prefix := "data:" + mimeType + ";base64,"
	var url strings.Builder
	url.Grow(len(prefix) + base64.StdEncoding.EncodedLen(len(image)))
	url.WriteString(prefix)
	enc := base64.NewEncoder(base64.StdEncoding, &url)
	if _, err := enc.Write(image); err != nil {
		return ResponsesImageContent{}, err
	}
	if err := enc.Close(); err != nil {
		return ResponsesImageContent{}, err
	}
	return ResponsesImageContent{Type: "input_image", Detail: "auto", ImageURL: url.String()}, nil
}

func newResponsesCompactionPlan(req rawResponsesRequest, rawItems []json.RawMessage) (*ResponsesCompactionPlan, error) {
	if len(rawItems) == 0 {
		return nil, errors.New("compaction input is empty")
	}

	items := make([]CompactionTranscriptItem, 0, len(rawItems))
	for i, raw := range rawItems {
		item, err := unmarshalResponsesInputItem(raw)
		if err != nil {
			return nil, fmt.Errorf("input[%d]: %w", i, err)
		}
		message, kind, err := compactionMessage(item)
		if err != nil {
			return nil, fmt.Errorf("input[%d]: %w", i, err)
		}
		entry := CompactionTranscriptItem{
			Ref: fmt.Sprintf("item_%06d", i+1), Type: kind, Message: message,
		}
		if output, ok := item.(ResponsesFunctionCallOutput); ok && output.CallID == "" {
			entry.StandaloneName = &compactionFunctionName{Name: output.Name, Namespace: output.Namespace}
		}
		if call, ok := item.(ResponsesFunctionCall); ok && (call.Namespace != "" || call.Name == "tool_search") {
			entry.functionName = &compactionFunctionName{Name: call.Name, Namespace: call.Namespace}
		}
		items = append(items, entry)
	}

	groups, forced, err := analyzeCompactionToolState(items)
	if err != nil {
		return nil, err
	}
	stream := req.Stream != nil && *req.Stream
	return &ResponsesCompactionPlan{
		Model: req.Model, Stream: stream, items: items, tools: collectCompactionToolMetadata(req.Tools), groups: groups, forcedRefs: forced,
	}, nil
}

func compactionMessage(item ResponsesInputItem) (api.Message, string, error) {
	switch value := item.(type) {
	case ResponsesInputMessage:
		message, err := convertInputMessage(value)
		return message, "message", err
	case ResponsesFunctionCall:
		var arguments api.ToolCallFunctionArguments
		if value.Arguments != "" {
			if err := json.Unmarshal([]byte(value.Arguments), &arguments); err != nil {
				return api.Message{}, "", fmt.Errorf("invalid function arguments: %w", err)
			}
		}
		name := qualifyNamespaceToolName(value.Namespace, value.Name)
		return api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{
			ID: value.CallID, Function: api.ToolCallFunction{Name: name, Arguments: arguments},
		}}}, "function_call", nil
	case ResponsesFunctionCallOutput:
		content := value.Output
		var images []api.ImageData
		if len(value.OutputItems) > 0 {
			var err error
			content, images, err = convertResponsesContent(value.OutputItems)
			if err != nil {
				return api.Message{}, "", err
			}
		}
		message := api.Message{Role: "tool", Content: content, Images: images, ToolCallID: value.CallID}
		if value.CallID == "" {
			message.ToolName = qualifyNamespaceToolName(value.Namespace, value.Name)
		}
		return message, "function_call_output", nil
	case ResponsesToolSearchCall:
		return api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{
			ID: value.CallID, Function: api.ToolCallFunction{Name: "tool_search", Arguments: value.Arguments},
		}}}, "function_call", nil
	case ResponsesToolSearchOutput:
		tools, err := json.Marshal(value.Tools)
		if err != nil {
			return api.Message{}, "", fmt.Errorf("invalid tool search output: %w", err)
		}
		return api.Message{
			Role: "tool", Content: string(tools), ToolName: "tool_search", ToolCallID: value.CallID,
		}, "function_call_output", nil
	case ResponsesWebSearchCall:
		content := "Web search completed."
		if value.Action != nil && strings.TrimSpace(value.Action.Query) != "" {
			content = "Web search: " + value.Action.Query
		}
		return api.Message{Role: "assistant", Content: content}, "web_search_call", nil
	case ResponsesReasoningInput:
		var summary strings.Builder
		for i, part := range value.Summary {
			if i > 0 {
				summary.WriteByte('\n')
			}
			summary.WriteString(part.Text)
		}
		thinking := summary.String()
		if thinking == "" && value.EncryptedContent != "" {
			thinking = "[opaque reasoning state omitted during Ollama compaction]"
		}
		return api.Message{Role: "assistant", Thinking: thinking}, "reasoning", nil
	case ResponsesAgentMessageInput:
		message, err := convertAgentMessage(value)
		return message, "message", err
	case ResponsesCompactionItem, ResponsesCompactionTrigger:
		return api.Message{}, "", errors.New("unexpected compaction control item")
	default:
		return api.Message{}, "", fmt.Errorf("unsupported compaction input type %T", item)
	}
}

func analyzeCompactionToolState(items []CompactionTranscriptItem) ([]compactionToolGroup, map[string]struct{}, error) {
	type pendingGroup struct {
		resultIndex int
		group       compactionToolGroup
	}
	byCallID := make(map[string]*pendingGroup)
	forced := make(map[string]struct{})
	var ordered []*pendingGroup

	// A result is active until a later assistant turn. Track the last turn
	// once instead of rescanning the tail for every parallel tool result.
	lastAssistant := -1
	for i, item := range items {
		if item.Type == "reasoning" || item.Type == "function_call" || (item.Type == "message" && item.Message.Role == "assistant") {
			lastAssistant = i
		}
		switch item.Type {
		case "function_call":
			call := item.Message.ToolCalls[0]
			if call.ID == "" {
				return nil, nil, fmt.Errorf("%s: function call is missing call_id", item.Ref)
			}
			if _, exists := byCallID[call.ID]; exists {
				return nil, nil, fmt.Errorf("%s: duplicate function call_id %q", item.Ref, call.ID)
			}
			priorSummary := call.Function.Name == compactionSummaryToolName && strings.HasPrefix(call.ID, "call_ollama_compaction_")
			group := &pendingGroup{resultIndex: -1, group: compactionToolGroup{CallRef: item.Ref, PriorSummary: priorSummary}}
			byCallID[call.ID] = group
			ordered = append(ordered, group)
		case "function_call_output":
			callID := item.Message.ToolCallID
			if callID == "" && item.StandaloneName != nil {
				// Standalone outputs can carry the task instructions. Retain them
				// without inventing a call or relying on the summary to repeat them.
				forced[item.Ref] = struct{}{}
				continue
			}
			group := byCallID[callID]
			if group == nil {
				return nil, nil, fmt.Errorf("%s: function output has no matching call %q", item.Ref, callID)
			}
			if group.resultIndex >= 0 {
				return nil, nil, fmt.Errorf("%s: duplicate function output for call %q", item.Ref, callID)
			}
			group.resultIndex = i
			group.group.ResultRef = item.Ref
		}
	}

	groups := make([]compactionToolGroup, 0, len(ordered))
	for _, candidate := range ordered {
		groups = append(groups, candidate.group)
		// A prior summary is superseded unless explicitly selected. Keep
		// its group so selecting either half still retains a replayable pair.
		if !candidate.group.PriorSummary && (candidate.resultIndex < 0 || candidate.resultIndex > lastAssistant) {
			forced[candidate.group.CallRef] = struct{}{}
			if candidate.group.ResultRef != "" {
				forced[candidate.group.ResultRef] = struct{}{}
			}
		}
	}
	return groups, forced, nil
}

func collectCompactionToolMetadata(tools []ResponsesTool) []compactionToolMetadata {
	var metadata []compactionToolMetadata
	var add func(prefix string, tools []ResponsesTool)
	add = func(prefix string, tools []ResponsesTool) {
		for _, tool := range tools {
			name := strings.TrimSpace(tool.Name)
			if name == "" && (tool.Type == "tool_search" || tool.Type == "web_search") {
				name = tool.Type
			}
			name = qualifyNamespaceToolName(prefix, name)
			if tool.Type == "namespace" {
				add(name, tool.Tools)
				continue
			}
			if name == "" {
				continue
			}
			description := ""
			if tool.Description != nil {
				description = *tool.Description
			}
			metadata = append(metadata, compactionToolMetadata{Name: name, Description: description})
		}
	}
	add("", tools)
	return metadata
}

// TrimForContextLimit removes the oldest removable items, targeting 20% of
// serialized transcript text. This is a fallback estimate, not a token budget.
// User and instruction messages, prior summaries, the latest item, and active
// tool state are preserved. Completed tool calls and results are removed together.
// It returns the number of removed items, or zero when no progress is possible.
func (p *ResponsesCompactionPlan) TrimForContextLimit() int {
	if len(p.items) == 0 {
		return 0
	}

	sizes := make(map[string]int, len(p.items))
	var total int
	for _, item := range p.items {
		message := item.Message
		message.Images = nil
		metadata, err := json.Marshal(compactionTranscriptItemWire{
			Ref: item.Ref, Type: item.Type, Message: message, StandaloneName: item.StandaloneName, ImageCount: len(item.Message.Images),
		})
		if err != nil {
			return 0
		}
		sizes[item.Ref] = len(metadata)
		total += len(metadata)
	}

	protected := make(map[string]bool, len(p.forcedRefs)+1)
	for ref := range p.forcedRefs {
		protected[ref] = true
	}
	protected[p.items[len(p.items)-1].Ref] = true
	peers := make(map[string]string, len(p.groups)*2)
	for _, group := range p.groups {
		if group.ResultRef != "" && !group.PriorSummary {
			peers[group.CallRef] = group.ResultRef
			peers[group.ResultRef] = group.CallRef
		}
	}

	removed := make(map[string]bool)
	var removedBytes int
	for _, item := range p.items {
		if removedBytes >= (total+4)/5 {
			break
		}
		if protected[item.Ref] || removed[item.Ref] {
			continue
		}
		peer := peers[item.Ref]
		if item.Type == "function_call" || item.Type == "function_call_output" {
			// Prior summaries have no removable peer.
			if peer == "" || protected[peer] {
				continue
			}
		} else if item.Message.Role != "assistant" {
			continue
		}
		removed[item.Ref] = true
		removedBytes += sizes[item.Ref]
		if peer != "" {
			removed[peer] = true
			removedBytes += sizes[peer]
		}
	}
	if len(removed) == 0 {
		return 0
	}
	p.items = slices.DeleteFunc(p.items, func(item CompactionTranscriptItem) bool { return removed[item.Ref] })
	p.groups = slices.DeleteFunc(p.groups, func(group compactionToolGroup) bool { return removed[group.CallRef] })
	p.omittedItems += len(removed)
	return len(removed)
}

// SummaryRequest returns an ordinary non-streaming Responses request. A repair
// request includes the validation error from the first model response.
func (p *ResponsesCompactionPlan) SummaryRequest(repairError string) ([]byte, error) {
	// TODO(compaction): enforce the 40% retained-context target after the
	// selected model's prompt renderer and token budget are available here.
	prompt := `Summarize the conversation for another coding agent. Preserve the goal, decisions, constraints, repository state, changed files, test results, failures, active work, and next actions. After optional tool metadata, each following user message is one ordered transcript item: its JSON input_text describes the source item, and its input_image blocks belong to that item. Use retain_item_ids for exact source items, including images, that cannot safely be paraphrased. Tool calls and results are execution state; do not invent or edit them. Call create_summary exactly once.`
	if p.omittedItems > 0 {
		prompt += " " + fmt.Sprintf(compactionOmissionNotice, p.omittedItems)
	}
	if repairError != "" {
		prompt += " Your previous create_summary call was invalid: " + repairError + ". Return one corrected create_summary call."
	}

	description := "Return the compact summary and the exact input item references that must remain verbatim."
	strict := true
	input, err := p.summaryTranscriptMessages(prompt)
	if err != nil {
		return nil, err
	}
	request := map[string]any{
		"model": p.Model,
		"input": input,
		"tools": []ResponsesTool{{
			Type: "function", Name: CreateSummaryToolName, Description: &description, Strict: &strict,
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"summary":         map[string]any{"type": "string"},
					"retain_item_ids": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
				},
				"required":             []string{"summary", "retain_item_ids"},
				"additionalProperties": false,
			},
		}},
		"tool_choice":         map[string]any{"type": "function", "name": CreateSummaryToolName},
		"parallel_tool_calls": false,
		"store":               false,
		"stream":              false,
	}
	return json.Marshal(request)
}

type summaryMessage struct {
	Type    string `json:"type"`
	Role    string `json:"role"`
	Content any    `json:"content"`
}

func (p *ResponsesCompactionPlan) summaryTranscriptMessages(prompt string) ([]summaryMessage, error) {
	messages := make([]summaryMessage, 0, len(p.items)+2)
	messages = append(messages, summaryMessage{Type: "message", Role: "system", Content: prompt})
	if len(p.tools) > 0 {
		metadata, err := json.Marshal(struct {
			Tools []compactionToolMetadata `json:"tools"`
		}{Tools: p.tools})
		if err != nil {
			return nil, err
		}
		messages = append(messages, summaryMessage{Type: "message", Role: "user", Content: string(metadata)})
	}

	for _, item := range p.items {
		message := item.Message
		images := message.Images
		message.Images = nil
		metadata, err := json.Marshal(compactionTranscriptItemWire{
			Ref: item.Ref, Type: item.Type, Message: message, StandaloneName: item.StandaloneName, ImageCount: len(images),
		})
		if err != nil {
			return nil, err
		}
		content := make([]ResponsesContent, 1, len(images)+1)
		content[0] = ResponsesTextContent{Type: "input_text", Text: string(metadata)}
		for _, image := range images {
			block, err := responsesImageContent(image)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", item.Ref, err)
			}
			content = append(content, block)
		}
		messages = append(messages, summaryMessage{Type: "message", Role: "user", Content: content})
	}
	return messages, nil
}

// Complete validates create_summary and builds the stateless continuation.
func (p *ResponsesCompactionPlan) Complete(body []byte) (ResponsesCompactionResult, error) {
	var response ResponsesResponse
	if err := json.Unmarshal(body, &response); err != nil {
		return ResponsesCompactionResult{}, fmt.Errorf("invalid summary response: %w", err)
	}
	// A well-formed tool call can still be part of a truncated response.
	// Keep accepting legacy responses that omit status entirely.
	if response.Error != nil || response.IncompleteDetails != nil || (response.Status != "" && response.Status != "completed") {
		return ResponsesCompactionResult{}, errors.New("summary response did not complete successfully")
	}

	var calls []ResponsesOutputItem
	for _, item := range response.Output {
		if item.Type == "function_call" {
			if item.Name != CreateSummaryToolName {
				return ResponsesCompactionResult{}, fmt.Errorf("expected one %s call, received another tool", CreateSummaryToolName)
			}
			calls = append(calls, item)
		}
	}
	if len(calls) != 1 {
		return ResponsesCompactionResult{}, fmt.Errorf("expected one %s call, got %d", CreateSummaryToolName, len(calls))
	}
	if calls[0].Status != "" && calls[0].Status != "completed" {
		return ResponsesCompactionResult{}, fmt.Errorf("%s call did not complete successfully", CreateSummaryToolName)
	}

	arguments, ok := calls[0].Arguments.(string)
	if !ok {
		return ResponsesCompactionResult{}, fmt.Errorf("invalid %s arguments: expected a JSON string", CreateSummaryToolName)
	}
	summary, refs, err := summaryArguments(arguments)
	if err != nil {
		return ResponsesCompactionResult{}, fmt.Errorf("invalid %s arguments: %w", CreateSummaryToolName, err)
	}

	known := make(map[string]struct{}, len(p.items))
	for _, item := range p.items {
		known[item.Ref] = struct{}{}
	}
	selected := make(map[string]struct{}, len(refs)+len(p.forcedRefs))
	for _, ref := range refs {
		if _, ok := known[ref]; !ok {
			return ResponsesCompactionResult{}, fmt.Errorf("create_summary selected unknown item %q", ref)
		}
		if _, duplicate := selected[ref]; duplicate {
			return ResponsesCompactionResult{}, fmt.Errorf("create_summary selected duplicate item %q", ref)
		}
		selected[ref] = struct{}{}
	}
	for ref := range p.forcedRefs {
		selected[ref] = struct{}{}
	}
	for _, group := range p.groups {
		_, callSelected := selected[group.CallRef]
		_, resultSelected := selected[group.ResultRef]
		if callSelected || resultSelected {
			selected[group.CallRef] = struct{}{}
			if group.ResultRef != "" {
				selected[group.ResultRef] = struct{}{}
			}
		}
	}

	retained := make([]retainedMessage, 0, len(selected))
	var standaloneNames map[int]compactionFunctionName
	for _, item := range p.items {
		if _, ok := selected[item.Ref]; ok {
			if item.StandaloneName != nil {
				if standaloneNames == nil {
					standaloneNames = make(map[int]compactionFunctionName)
				}
				standaloneNames[len(retained)] = *item.StandaloneName
			}
			retained = append(retained, retainedMessage{Message: item.Message, FunctionName: item.functionName})
		}
	}
	payload := wireCompactionPayload{
		Type: OllamaCompactionPayloadType, Version: OllamaCompactionPayloadVersion, Summary: summary, Retained: retained,
		StandaloneNames: standaloneNames,
	}
	if p.omittedItems > 0 {
		payload.Summary = fmt.Sprintf(compactionOmissionNotice, p.omittedItems) + "\n\n" + payload.Summary
	}
	payloadJSON, err := json.Marshal(payload)
	if err != nil {
		return ResponsesCompactionResult{}, err
	}
	return ResponsesCompactionResult{
		Item: ResponsesCompactionItem{Type: "compaction", EncryptedContent: string(payloadJSON)}, Usage: response.Usage,
	}, nil
}

// ResponsesCompactedResponse is returned by POST /v1/responses/compact.
type ResponsesCompactedResponse struct {
	ID        string                    `json:"id"`
	Object    string                    `json:"object"`
	CreatedAt int64                     `json:"created_at"`
	Output    []ResponsesCompactionItem `json:"output"`
	Usage     *ResponsesUsage           `json:"usage"`
}

// NewResponsesCompactedResponse builds the standalone compact response.
func NewResponsesCompactedResponse(id string, result ResponsesCompactionResult) ResponsesCompactedResponse {
	return ResponsesCompactedResponse{
		ID: id, Object: "response.compaction", CreatedAt: time.Now().Unix(), Output: []ResponsesCompactionItem{result.Item}, Usage: result.Usage,
	}
}

// NewResponsesCompactionStreamEvents builds the Codex v2 stream. Codex uses
// output_item.done and requires exactly one compaction item before completed.
func NewResponsesCompactionStreamEvents(id, model string, result ResponsesCompactionResult) []ResponsesStreamEvent {
	converter := NewResponsesStreamConverter(id, "", model, ResponsesRequest{Model: model})
	events := converter.Process(api.ChatResponse{})
	completedUsage := map[string]any(nil)
	if result.Usage != nil {
		completedUsage = map[string]any{
			"input_tokens":          result.Usage.InputTokens,
			"output_tokens":         result.Usage.OutputTokens,
			"total_tokens":          result.Usage.TotalTokens,
			"input_tokens_details":  result.Usage.InputTokensDetails,
			"output_tokens_details": result.Usage.OutputTokensDetails,
		}
	}
	completed := converter.buildResponseObject("completed", []any{result.Item}, completedUsage)
	completed["completed_at"] = time.Now().Unix()

	return append(events,
		converter.newEvent("response.output_item.added", map[string]any{"output_index": 0, "item": result.Item}),
		converter.newEvent("response.output_item.done", map[string]any{"output_index": 0, "item": result.Item}),
		converter.newEvent("response.completed", map[string]any{"response": completed}),
	)
}
