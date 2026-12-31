// openai package provides core transformation logic for partial compatibility with the OpenAI REST API
package openai

import (
	"cmp"
	"crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"
	"unsafe"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

type Error struct {
	Message string  `json:"message"`
	Type    string  `json:"type"`
	Param   any     `json:"param"`
	Code    *string `json:"code"`
}

type ErrorResponse struct {
	Error Error `json:"error"`
}

type Message struct {
	Role       string     `json:"role"`
	Content    any        `json:"content"`
	Reasoning  string     `json:"reasoning,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	Name       string     `json:"name,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

// Delta is used in streaming chunk responses. All fields use omitempty so
// that a finish chunk produces a truly empty delta `{}` matching the OpenAI spec.
type Delta struct {
	Role      string     `json:"role,omitempty"`
	Content   any        `json:"content,omitempty"`
	Reasoning string     `json:"reasoning,omitempty"`
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
}

type ChoiceLogprobs struct {
	Content []api.Logprob `json:"content"`
}

type Choice struct {
	Index        int             `json:"index"`
	Message      Message         `json:"message"`
	FinishReason *string         `json:"finish_reason"`
	Logprobs     *ChoiceLogprobs `json:"logprobs,omitempty"`
}

type ChunkChoice struct {
	Index        int             `json:"index"`
	Delta        Delta           `json:"delta"`
	FinishReason *string         `json:"finish_reason"`
	Logprobs     *ChoiceLogprobs `json:"logprobs,omitempty"`
}

type CompleteChunkChoice struct {
	Text         string              `json:"text"`
	Index        int                 `json:"index"`
	FinishReason *string             `json:"finish_reason"`
	Logprobs     *CompletionLogprobs `json:"logprobs,omitempty"`
}

// Text completions use parallel arrays, unlike chat completion logprobs.
type CompletionLogprobs struct {
	Tokens        []string             `json:"tokens"`
	TokenLogprobs []float64            `json:"token_logprobs"`
	TopLogprobs   []map[string]float64 `json:"top_logprobs"`
	TextOffset    []int                `json:"text_offset"`
}

type PromptTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type Usage struct {
	PromptTokens        int                  `json:"prompt_tokens"`
	PromptTokensDetails *PromptTokensDetails `json:"prompt_tokens_details,omitempty"`
	CompletionTokens    int                  `json:"completion_tokens"`
	TotalTokens         int                  `json:"total_tokens"`
}

type ResponseFormat struct {
	Type       string      `json:"type"`
	JsonSchema *JsonSchema `json:"json_schema,omitempty"`
}

type JsonSchema struct {
	Schema json.RawMessage `json:"schema"`
}

type EmbedRequest struct {
	Input          any    `json:"input"`
	Model          string `json:"model"`
	Dimensions     int    `json:"dimensions,omitempty"`
	EncodingFormat string `json:"encoding_format,omitempty"` // "float" or "base64"
}

type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type Reasoning struct {
	Effort string `json:"effort,omitempty"`
}

type ChatCompletionRequest struct {
	Model               string          `json:"model"`
	Messages            []Message       `json:"messages"`
	Stream              bool            `json:"stream"`
	StreamOptions       *StreamOptions  `json:"stream_options"`
	MaxTokens           *int            `json:"max_tokens"`
	MaxCompletionTokens *int            `json:"max_completion_tokens,omitempty"`
	Seed                *int            `json:"seed"`
	Stop                any             `json:"stop"`
	Temperature         *float64        `json:"temperature"`
	FrequencyPenalty    *float64        `json:"frequency_penalty"`
	PresencePenalty     *float64        `json:"presence_penalty"`
	TopP                *float64        `json:"top_p"`
	ResponseFormat      *ResponseFormat `json:"response_format"`
	Tools               []api.Tool      `json:"tools"`
	Reasoning           *Reasoning      `json:"reasoning,omitempty"`
	ReasoningEffort     *string         `json:"reasoning_effort,omitempty"`
	Logprobs            *bool           `json:"logprobs"`
	TopLogprobs         int             `json:"top_logprobs"`
	DebugRenderOnly     bool            `json:"_debug_render_only"`
	// Ollama extension: without it an OpenAI-API client cannot release a model.
	KeepAlive *api.Duration `json:"keep_alive,omitempty"`
}

// RequestedReasoningEffort gives the nested reasoning object precedence over
// reasoning_effort, including when the object specifies no effort.
func (r *ChatCompletionRequest) RequestedReasoningEffort() string {
	if r.Reasoning != nil {
		return r.Reasoning.Effort
	}
	if r.ReasoningEffort != nil {
		return *r.ReasoningEffort
	}
	return ""
}

// Timings reports server-side inference performance metrics.
type Timings struct {
	PromptN             int     `json:"prompt_n"`
	PromptMS            float64 `json:"prompt_ms"`
	PromptPerTokenMS    float64 `json:"prompt_per_token_ms"`
	PromptPerSecond     float64 `json:"prompt_per_second"`
	PredictedN          int     `json:"predicted_n"`
	PredictedMS         float64 `json:"predicted_ms"`
	PredictedPerTokenMS float64 `json:"predicted_per_token_ms"`
	PredictedPerSecond  float64 `json:"predicted_per_second"`
}

type ChatCompletion struct {
	Id                string         `json:"id"`
	Object            string         `json:"object"`
	Created           int64          `json:"created"`
	Model             string         `json:"model"`
	SystemFingerprint string         `json:"system_fingerprint"`
	Choices           []Choice       `json:"choices"`
	Usage             Usage          `json:"usage,omitempty"`
	Timings           *Timings       `json:"timings,omitempty"`
	DebugInfo         *api.DebugInfo `json:"_debug_info,omitempty"`
}

type ChatCompletionChunk struct {
	Id                string        `json:"id"`
	Object            string        `json:"object"`
	Created           int64         `json:"created"`
	Model             string        `json:"model"`
	SystemFingerprint string        `json:"system_fingerprint"`
	Choices           []ChunkChoice `json:"choices"`
	Usage             *Usage        `json:"usage,omitempty"`
	Timings           *Timings      `json:"timings,omitempty"`
}

// TODO (https://github.com/ollama/ollama/issues/5259): support []string, []int and [][]int
type CompletionRequest struct {
	Model            string         `json:"model"`
	Prompt           string         `json:"prompt"`
	FrequencyPenalty float32        `json:"frequency_penalty"`
	MaxTokens        *int           `json:"max_tokens"`
	PresencePenalty  float32        `json:"presence_penalty"`
	Seed             *int           `json:"seed"`
	Stop             any            `json:"stop"`
	Stream           bool           `json:"stream"`
	StreamOptions    *StreamOptions `json:"stream_options"`
	Temperature      *float32       `json:"temperature"`
	TopP             *float32       `json:"top_p"`
	Suffix           string         `json:"suffix"`
	Logprobs         *int           `json:"logprobs"`
	DebugRenderOnly  bool           `json:"_debug_render_only"`
}

type Completion struct {
	Id                string                `json:"id"`
	Object            string                `json:"object"`
	Created           int64                 `json:"created"`
	Model             string                `json:"model"`
	SystemFingerprint string                `json:"system_fingerprint"`
	Choices           []CompleteChunkChoice `json:"choices"`
	Usage             Usage                 `json:"usage,omitempty"`
	Timings           *Timings              `json:"timings,omitempty"`
}

type CompletionChunk struct {
	Id                string                `json:"id"`
	Object            string                `json:"object"`
	Created           int64                 `json:"created"`
	Choices           []CompleteChunkChoice `json:"choices"`
	Model             string                `json:"model"`
	SystemFingerprint string                `json:"system_fingerprint"`
	Usage             *Usage                `json:"usage,omitempty"`
	Timings           *Timings              `json:"timings,omitempty"`
}

type ToolCall struct {
	ID       string `json:"id"`
	Index    int    `json:"index"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type Model struct {
	Id      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

type Embedding struct {
	Object    string `json:"object"`
	Embedding any    `json:"embedding"` // Can be []float32 (float format) or string (base64 format)
	Index     int    `json:"index"`
}

type ListCompletion struct {
	Object string  `json:"object"`
	Data   []Model `json:"data"`
}

type EmbeddingList struct {
	Object string         `json:"object"`
	Data   []Embedding    `json:"data"`
	Model  string         `json:"model"`
	Usage  EmbeddingUsage `json:"usage,omitempty"`
}

type EmbeddingUsage struct {
	PromptTokens int `json:"prompt_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

func NewError(code int, message string) ErrorResponse {
	var etype string
	switch code {
	case http.StatusBadRequest:
		etype = "invalid_request_error"
	case http.StatusNotFound:
		etype = "not_found_error"
	default:
		etype = "api_error"
	}

	return ErrorResponse{Error{Type: etype, Message: message}}
}

// ToUsage converts an api.ChatResponse to Usage
func ToUsage(r api.ChatResponse) Usage {
	usage := Usage{
		PromptTokens:     r.Metrics.PromptEvalCount,
		CompletionTokens: r.Metrics.EvalCount,
		TotalTokens:      r.Metrics.PromptEvalCount + r.Metrics.EvalCount,
	}
	if r.Metrics.PromptEvalCachedCount != nil {
		usage.PromptTokensDetails = &PromptTokensDetails{CachedTokens: *r.Metrics.PromptEvalCachedCount}
	}
	return usage
}

// ToTimings converts api.Metrics to Timings
func ToTimings(m api.Metrics) *Timings {
	if m.PromptEvalCount == 0 && m.PromptEvalDuration == 0 && m.EvalCount == 0 && m.EvalDuration == 0 {
		return nil
	}

	promptMS := float64(m.PromptEvalDuration) / float64(time.Millisecond)
	predictedMS := float64(m.EvalDuration) / float64(time.Millisecond)
	return &Timings{
		PromptN:             m.PromptEvalCount,
		PromptMS:            promptMS,
		PromptPerTokenMS:    safeDiv(promptMS, float64(m.PromptEvalCount)),
		PromptPerSecond:     safeDiv(float64(m.PromptEvalCount)*1000, promptMS),
		PredictedN:          m.EvalCount,
		PredictedMS:         predictedMS,
		PredictedPerTokenMS: safeDiv(predictedMS, float64(m.EvalCount)),
		PredictedPerSecond:  safeDiv(float64(m.EvalCount)*1000, predictedMS),
	}
}

func safeDiv(a, b float64) float64 {
	if b == 0 {
		return 0
	}
	return a / b
}

// ToToolCalls converts api.ToolCall to OpenAI ToolCall format
func ToToolCalls(tc []api.ToolCall) []ToolCall {
	toolCalls := make([]ToolCall, len(tc))
	for i, tc := range tc {
		toolCalls[i].ID = tc.ID
		// Legacy runners may only supply an index. Clients need a call ID
		// to pair the tool result with this call in the next request.
		if strings.TrimSpace(tc.ID) == "" {
			toolCalls[i].ID = "call_" + rand.Text()
		}
		toolCalls[i].Type = "function"
		toolCalls[i].Function.Name = tc.Function.Name
		toolCalls[i].Index = tc.Function.Index

		args, err := tc.Function.Arguments.MarshalJSON()
		if err != nil {
			slog.Error("could not marshall function arguments to json", "error", err)
			continue
		}

		toolCalls[i].Function.Arguments = string(args)
	}
	return toolCalls
}

// ToChatCompletion converts an api.ChatResponse to ChatCompletion
func ToChatCompletion(id string, r api.ChatResponse) ChatCompletion {
	toolCalls := ToToolCalls(r.Message.ToolCalls)

	var logprobs *ChoiceLogprobs
	if len(r.Logprobs) > 0 {
		logprobs = &ChoiceLogprobs{Content: r.Logprobs}
	}

	return ChatCompletion{
		Id:                id,
		Object:            "chat.completion",
		Created:           r.CreatedAt.Unix(),
		Model:             r.Model,
		SystemFingerprint: "fp_ollama",
		Choices: []Choice{{
			Index:   0,
			Message: Message{Role: r.Message.Role, Content: r.Message.Content, ToolCalls: toolCalls, Reasoning: r.Message.Thinking},
			FinishReason: func(reason string) *string {
				if reason == "stop" && len(toolCalls) > 0 {
					reason = "tool_calls"
				}
				if len(reason) > 0 {
					return &reason
				}
				return nil
			}(r.DoneReason),
			Logprobs: logprobs,
		}}, Usage: ToUsage(r),
		DebugInfo: r.DebugInfo,
	}
}

func toChunk(id string, r api.ChatResponse, includeRole bool) ChatCompletionChunk {
	toolCalls := ToToolCalls(r.Message.ToolCalls)

	var logprobs *ChoiceLogprobs
	if len(r.Logprobs) > 0 {
		logprobs = &ChoiceLogprobs{Content: r.Logprobs}
	}

	var role string
	if includeRole {
		role = "assistant"
	}

	// Content is typed as any with omitempty: nil is omitted, "" is kept.
	// Use the string value from the response so empty-string content (e.g. first
	// chunk or reasoning-only) is explicitly serialized as "content":"".
	var content any = r.Message.Content

	// Stamp the chunk with the response's timestamp; OpenAI reuses one created
	// value across a stream. Fall back to now when the response carries none
	// (e.g. synthetic responses).
	created := r.CreatedAt.Unix()
	if r.CreatedAt.IsZero() {
		created = time.Now().Unix()
	}

	return ChatCompletionChunk{
		Id:                id,
		Object:            "chat.completion.chunk",
		Created:           created,
		Model:             r.Model,
		SystemFingerprint: "fp_ollama",
		Choices: []ChunkChoice{{
			Index:    0,
			Delta:    Delta{Role: role, Content: content, ToolCalls: toolCalls, Reasoning: r.Message.Thinking},
			Logprobs: logprobs,
		}},
	}
}

// ToStreamChunks converts an api.ChatResponse to one or more ChatCompletionChunk values.
// includeRole controls whether the "role" field appears in the delta (should be true
// only for the first chunk in a stream, matching the OpenAI spec).
func ToStreamChunks(id string, r api.ChatResponse, includeRole bool) []ChatCompletionChunk {
	chunk := toChunk(id, r, includeRole)
	hasMixedResponse := r.Message.Thinking != "" && (r.Message.Content != "" || len(r.Message.ToolCalls) > 0)
	if !hasMixedResponse {
		return []ChatCompletionChunk{chunk}
	}

	// A mixed native emission has a single timestamp and set of probabilities.
	// Keep the converted tool arguments on the content choice.
	reasoning := chunk
	choice := &chunk.Choices[0]
	reasoning.Choices = []ChunkChoice{{
		Index: choice.Index, Logprobs: choice.Logprobs,
		Delta: Delta{Role: choice.Delta.Role, Reasoning: choice.Delta.Reasoning},
	}}
	choice.Delta.Role = ""
	choice.Delta.Reasoning = ""
	choice.Logprobs = nil
	return []ChatCompletionChunk{reasoning, chunk}
}

// FinishChunk creates a dedicated finish-reason chunk with an empty delta,
// matching the OpenAI spec where finish_reason is sent on its own chunk.
func FinishChunk(id string, r api.ChatResponse, toolCallSent bool) ChatCompletionChunk {
	// Only remap known terminal reasons; pass anything else through untouched.
	// tool_calls only overrides stop — an unfinished or unknown done reason
	// must not be relabeled tool_calls.
	reason := cmp.Or(r.DoneReason, "stop")
	if reason == "stop" && toolCallSent {
		reason = "tool_calls"
	}
	// Stamp the chunk with the completion's timestamp like OpenAI does; fall
	// back to now when the response carries none (e.g. synthetic responses).
	created := r.CreatedAt.Unix()
	if r.CreatedAt.IsZero() {
		created = time.Now().Unix()
	}
	return ChatCompletionChunk{
		Id:                id,
		Object:            "chat.completion.chunk",
		Created:           created,
		Model:             r.Model,
		SystemFingerprint: "fp_ollama",
		Choices: []ChunkChoice{{
			Index:        0,
			Delta:        Delta{},
			FinishReason: &reason,
		}},
	}
}

// ToUsageGenerate converts an api.GenerateResponse to Usage
func ToUsageGenerate(r api.GenerateResponse) Usage {
	usage := Usage{
		PromptTokens:     r.Metrics.PromptEvalCount,
		CompletionTokens: r.Metrics.EvalCount,
		TotalTokens:      r.Metrics.PromptEvalCount + r.Metrics.EvalCount,
	}
	if r.Metrics.PromptEvalCachedCount != nil {
		usage.PromptTokensDetails = &PromptTokensDetails{CachedTokens: *r.Metrics.PromptEvalCachedCount}
	}
	return usage
}

// ToCompletion converts an api.GenerateResponse to Completion
func ToCompletion(id string, r api.GenerateResponse) Completion {
	var offset completionTextOffset
	return Completion{
		Id:                id,
		Object:            "text_completion",
		Created:           r.CreatedAt.Unix(),
		Model:             r.Model,
		SystemFingerprint: "fp_ollama",
		Choices:           []CompleteChunkChoice{offset.choice(r)},
		Usage:             ToUsageGenerate(r),
	}
}

// A token's display name may be a replacement character or a byte label.
// Use its original bytes, retaining only an incomplete UTF-8 prefix between tokens.
type completionTextOffset struct {
	runes      int
	pending    [utf8.UTFMax]byte
	pendingLen int
}

func (s *completionTextOffset) addByte(b byte) int {
	if s.pendingLen == 0 && b < utf8.RuneSelf {
		s.runes++
		return s.runes - 1
	}
	s.pending[s.pendingLen] = b
	prefix := s.pending[:s.pendingLen+1]
	if !utf8.FullRune(prefix) {
		s.pendingLen++
		return s.runes
	}
	_, size := utf8.DecodeRune(prefix)
	if size == 1 && s.pendingLen != 0 {
		// The new byte cannot complete the prefix. Count each invalid prefix
		// byte as RuneError and process the new byte as a fresh start.
		s.runes += s.pendingLen
		s.pendingLen = 0
		return s.addByte(b)
	}
	s.pendingLen = 0
	s.runes++
	return s.runes - 1
}

func (s *completionTextOffset) addToken(token api.TokenLogprob) int {
	n := len(token.Bytes)
	if token.Bytes == nil {
		n = len(token.Token)
	}
	start := s.runes
	for i := 0; i < n; i++ {
		var b byte
		if token.Bytes == nil {
			b = token.Token[i]
		} else {
			b = byte(token.Bytes[i])
		}
		pos := s.addByte(b)
		if i == 0 {
			start = pos
		}
	}
	return start
}

func (s *completionTextOffset) choice(r api.GenerateResponse) CompleteChunkChoice {
	choice := CompleteChunkChoice{Text: r.Response}
	if r.DoneReason != "" {
		choice.FinishReason = &r.DoneReason
	}
	if len(r.Logprobs) == 0 {
		return choice
	}
	n := len(r.Logprobs)
	probs := &CompletionLogprobs{Tokens: make([]string, n), TokenLogprobs: make([]float64, n),
		TopLogprobs: make([]map[string]float64, n), TextOffset: make([]int, n)}
	for i, lp := range r.Logprobs {
		probs.Tokens[i] = lp.Token
		probs.TokenLogprobs[i] = lp.Logprob
		probs.TextOffset[i] = s.addToken(lp.TokenLogprob)
		top := make(map[string]float64, len(lp.TopLogprobs)+1)
		for _, alt := range lp.TopLogprobs {
			if previous, found := top[alt.Token]; !found || alt.Logprob > previous {
				top[alt.Token] = alt.Logprob
			}
		}
		top[lp.Token] = lp.Logprob
		probs.TopLogprobs[i] = top
	}
	choice.Logprobs = probs
	return choice
}

// CompletionStreamState holds the first timestamp and token text offset for
// one stream, including tokens emitted while a parser buffers visible text.
type CompletionStreamState struct {
	createdAt  time.Time
	textOffset completionTextOffset
}

// ToCompleteChunk converts an api.GenerateResponse to CompletionChunk
func ToCompleteChunk(id string, r api.GenerateResponse) CompletionChunk {
	return new(CompletionStreamState).Chunk(id, r)
}

func (s *CompletionStreamState) Chunk(id string, r api.GenerateResponse) CompletionChunk {
	if s.createdAt.IsZero() {
		s.createdAt = r.CreatedAt
		if s.createdAt.IsZero() {
			s.createdAt = time.Now()
		}
	}
	return CompletionChunk{
		Id:                id,
		Object:            "text_completion",
		Created:           s.createdAt.Unix(),
		Model:             r.Model,
		SystemFingerprint: "fp_ollama",
		Choices:           []CompleteChunkChoice{s.textOffset.choice(r)},
	}
}

// ToListCompletion converts an api.ListResponse to ListCompletion
func ToListCompletion(r api.ListResponse) ListCompletion {
	var data []Model
	if len(r.Models) > 0 {
		data = make([]Model, len(r.Models))
	}
	for i, m := range r.Models {
		id := m.Model
		if id == "" {
			id = m.Name
		}

		data[i] = Model{
			Id:      id,
			Object:  "model",
			Created: m.ModifiedAt.Unix(),
			OwnedBy: model.ParseName(id).Namespace,
		}
	}

	return ListCompletion{
		Object: "list",
		Data:   data,
	}
}

// ToEmbeddingList converts an api.EmbedResponse to EmbeddingList
// encodingFormat can be "float", "base64", or empty (defaults to "float")
func ToEmbeddingList(model string, r api.EmbedResponse, encodingFormat string) EmbeddingList {
	if r.Embeddings != nil {
		var data []Embedding
		if len(r.Embeddings) > 0 {
			data = make([]Embedding, 0, len(r.Embeddings))
		}
		asBase64 := strings.EqualFold(encodingFormat, "base64")
		for i, e := range r.Embeddings {
			var embedding any
			if asBase64 {
				embedding = floatsToBase64(e)
			} else {
				embedding = e
			}

			data = append(data, Embedding{
				Object:    "embedding",
				Embedding: embedding,
				Index:     i,
			})
		}

		return EmbeddingList{
			Object: "list",
			Data:   data,
			Model:  model,
			Usage: EmbeddingUsage{
				PromptTokens: r.PromptEvalCount,
				TotalTokens:  r.PromptEvalCount,
			},
		}
	}

	return EmbeddingList{}
}

// floatsToBase64 encodes a []float32 to a base64 string
func floatsToBase64(floats []float32) string {
	var encoded [1024]byte
	var out strings.Builder
	out.Grow(base64.StdEncoding.EncodedLen(len(floats) * 4))
	for len(floats) > 0 {
		n := min(len(floats), len(encoded)/16*3)
		out.Write(AppendEmbeddingBase64(encoded[:0], floats[:n]))
		floats = floats[n:]
	}
	return out.String()
}

// AppendEmbeddingBase64 appends little-endian float32s. When splitting a row,
// pass multiples of three values until the last chunk to avoid padding mid-row.
func AppendEmbeddingBase64(dst []byte, floats []float32) []byte {
	// The wire format is a contiguous array of little-endian float32s.
	// Borrow its bytes only for the synchronous encode. AppendEncode reads
	// the input without changing or retaining it, including NaN payloads.
	if binary.NativeEndian.Uint16([]byte{1, 0}) == 1 {
		raw := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(floats))), len(floats)*4)
		return base64.StdEncoding.AppendEncode(dst, raw)
	}
	var raw [768]byte
	for len(floats) > 0 {
		n := min(len(floats), len(raw)/4)
		for i, v := range floats[:n] {
			binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(v))
		}
		dst = base64.StdEncoding.AppendEncode(dst, raw[:4*n])
		floats = floats[n:]
	}
	return dst
}

// ToModel converts an api.ShowResponse to Model
func ToModel(r api.ShowResponse, m string) Model {
	return Model{
		Id:      m,
		Object:  "model",
		Created: r.ModifiedAt.Unix(),
		OwnedBy: model.ParseName(m).Namespace,
	}
}

// ThinkingFromReasoningEffort preserves model-defined names when metadata is present.
// Boolean-only models retain the OpenAI on/off controls; models without metadata
// retain the legacy effort aliases.
func ThinkingFromReasoningEffort(effort string, thinking ...*model.Thinking) (*api.ThinkValue, error) {
	switch effort {
	case "":
		return nil, nil
	case "none":
		return &api.ThinkValue{Value: false}, nil
	}
	requestedEffort := effort
	switch effort {
	case "minimal":
		effort = "low"
	case "xhigh", "ultra":
		effort = "max"
	}
	think := &api.ThinkValue{Value: effort}
	err := api.ValidateLegacyThinking(think)
	if len(thinking) > 0 && thinking[0].Valid() {
		if err == nil && thinking[0].Supports(true) {
			for _, value := range thinking[0].Values {
				if _, named := value.(string); named {
					return &api.ThinkValue{Value: requestedEffort}, nil
				}
			}
			return &api.ThinkValue{Value: true}, nil
		}
		return &api.ThinkValue{Value: requestedEffort}, nil
	}
	if err != nil {
		return nil, fmt.Errorf("invalid reasoning value: %q (must be \"minimal\", \"low\", \"medium\", \"high\", \"xhigh\", \"ultra\", \"max\", or \"none\")", requestedEffort)
	}
	return think, nil
}

// FromChatRequest converts a ChatCompletionRequest to api.ChatRequest.
// An optional thinking descriptor preserves model-defined effort names for rendering.
func FromChatRequest(r ChatCompletionRequest, thinking ...*model.Thinking) (*api.ChatRequest, error) {
	var messages []api.Message
	// Most inputs produce one message. Reserve once for the history, leaving
	// room to grow when images split a multipart message.
	if len(r.Messages) > 0 {
		messages = make([]api.Message, 0, len(r.Messages))
	}
	callNames := make(map[string]string)
	for _, msg := range r.Messages {
		base := api.Message{Role: msg.Role, ToolCallID: msg.ToolCallID}
		if strings.EqualFold(msg.Role, "tool") {
			base.ToolName = cmp.Or(msg.Name, callNames[msg.ToolCallID])
		}
		switch content := msg.Content.(type) {
		case string:
			base.Content = content
			messages = append(messages, base)
		case []any:
			if len(content) == 0 && len(msg.ToolCalls) == 0 && msg.Reasoning == "" && base.ToolName == "" && base.ToolCallID == "" {
				continue
			}
			if len(content) == 1 {
				if part, ok := content[0].(map[string]any); ok && part["type"] == "text" {
					text, ok := part["text"].(string)
					if !ok {
						return nil, errors.New("invalid message format")
					}
					base.Content = text
					messages = append(messages, base)
					break
				}
			}
			var err error
			messages, err = appendMessageParts(messages, base, content)
			if err != nil {
				return nil, err
			}
		case nil:
			if msg.ToolCalls == nil {
				return nil, fmt.Errorf("invalid message content type: %T", content)
			}
			messages = append(messages, base)
		default:
			return nil, fmt.Errorf("invalid message content type: %T", content)
		}
		last := &messages[len(messages)-1]
		last.Thinking = msg.Reasoning
		if msg.ToolCalls != nil {
			calls, err := FromCompletionToolCall(msg.ToolCalls)
			if err != nil {
				return nil, err
			}
			last.ToolCalls = calls
			if strings.EqualFold(msg.Role, "assistant") {
				for _, call := range calls {
					if call.ID != "" {
						callNames[call.ID] = call.Function.Name
					}
				}
			}
		}
	}

	if len(messages) == 0 {
		messages = nil
	}
	options := make(map[string]any)

	if err := setStopSequences(options, r.Stop); err != nil {
		return nil, err
	}

	if r.MaxCompletionTokens != nil {
		if *r.MaxCompletionTokens <= 0 {
			return nil, errors.New("max_completion_tokens must be greater than zero")
		}
		options["num_predict"] = *r.MaxCompletionTokens
	} else if r.MaxTokens != nil {
		options["num_predict"] = *r.MaxTokens
	}

	if r.Temperature != nil {
		options["temperature"] = *r.Temperature
	} else {
		options["temperature"] = 1.0
	}

	if r.Seed != nil {
		options["seed"] = *r.Seed
	}

	if r.FrequencyPenalty != nil {
		options["frequency_penalty"] = *r.FrequencyPenalty
	}

	if r.PresencePenalty != nil {
		options["presence_penalty"] = *r.PresencePenalty
	}

	if r.TopP != nil {
		options["top_p"] = *r.TopP
	} else {
		options["top_p"] = 1.0
	}

	var format json.RawMessage
	if r.ResponseFormat != nil {
		switch strings.ToLower(strings.TrimSpace(r.ResponseFormat.Type)) {
		// Support the old "json_object" type for OpenAI compatibility
		case "json_object":
			format = json.RawMessage(`"json"`)
		case "json_schema":
			if r.ResponseFormat.JsonSchema != nil {
				format = r.ResponseFormat.JsonSchema.Schema
			}
		}
	}

	think, err := ThinkingFromReasoningEffort(r.RequestedReasoningEffort(), thinking...)
	if err != nil {
		return nil, err
	}

	return &api.ChatRequest{
		Model:           r.Model,
		Messages:        messages,
		Format:          format,
		Options:         options,
		Stream:          &r.Stream,
		Tools:           r.Tools,
		Think:           think,
		Logprobs:        r.Logprobs != nil && *r.Logprobs,
		TopLogprobs:     r.TopLogprobs,
		DebugRenderOnly: r.DebugRenderOnly,
		KeepAlive:       r.KeepAlive,
	}, nil
}

// appendMessageParts preserves media order while joining adjacent text from the same turn.
func appendMessageParts(messages []api.Message, base api.Message, content []any) ([]api.Message, error) {
	// Most runs contain a single text part beside an image or audio item.
	// Join adjacent fragments once, borrowing the original string for one.
	var firstText string
	var textStart, textBytes int
	start := len(messages)
	flushText := func(end int) {
		if textBytes > 0 {
			part := base
			part.Content = firstText
			if textBytes > len(firstText) {
				var joined strings.Builder
				joined.Grow(textBytes)
				for _, item := range content[textStart:end] {
					// These parts were validated in the main loop.
					joined.WriteString(item.(map[string]any)["text"].(string))
				}
				part.Content = joined.String()
			}
			messages = append(messages, part)
			textBytes = 0
		}
	}
	appendMedia := func(data api.ImageData, index int) {
		flushText(index)
		part := base
		part.Images = []api.ImageData{data}
		messages = append(messages, part)
	}
	for i, c := range content {
		data, ok := c.(map[string]any)
		if !ok {
			return nil, errors.New("invalid message format")
		}
		switch data["type"] {
		case "text":
			text, ok := data["text"].(string)
			if !ok {
				return nil, errors.New("invalid message format")
			}
			if textBytes == 0 {
				firstText = text
				textStart = i
			}
			textBytes += len(text)
		case "image_url":
			var url string
			if urlMap, ok := data["image_url"].(map[string]any); ok {
				if url, ok = urlMap["url"].(string); !ok {
					return nil, errors.New("invalid message format")
				}
			} else {
				if url, ok = data["image_url"].(string); !ok {
					return nil, errors.New("invalid message format")
				}
			}

			img, err := decodeImageURL(url)
			if err != nil {
				return nil, err
			}

			appendMedia(img, i)
		case "input_audio":
			audioMap, ok := data["input_audio"].(map[string]any)
			if !ok {
				return nil, errors.New("invalid input_audio format")
			}
			b64Data, ok := audioMap["data"].(string)
			if !ok {
				return nil, errors.New("invalid input_audio format: missing data")
			}
			audioBytes, err := base64.StdEncoding.DecodeString(b64Data)
			if err != nil {
				return nil, fmt.Errorf("invalid input_audio base64 data: %w", err)
			}
			if len(audioBytes) == 0 {
				return nil, errors.New("empty input_audio data")
			}
			appendMedia(audioBytes, i)
		default:
			return nil, errors.New("invalid message format")
		}
	}
	flushText(len(content))
	if len(messages) == start {
		messages = append(messages, base)
	}
	return messages, nil
}

// decodeImageURL decodes a base64 data URI into raw image bytes.
func decodeImageURL(url string) (api.ImageData, error) {
	if strings.HasPrefix(url, "http://") || strings.HasPrefix(url, "https://") {
		return nil, errors.New("image URLs are not currently supported, please use base64 encoded data instead")
	}

	types := []string{"jpeg", "jpg", "png", "webp"}

	// Support blank mime type to match /api/chat's behavior of taking just unadorned base64
	if strings.HasPrefix(url, "data:;base64,") {
		url = strings.TrimPrefix(url, "data:;base64,")
	} else {
		valid := false
		for _, t := range types {
			prefix := "data:image/" + t + ";base64,"
			if strings.HasPrefix(url, prefix) {
				url = strings.TrimPrefix(url, prefix)
				valid = true
				break
			}
		}
		if !valid {
			return nil, errors.New("invalid image input")
		}
	}

	img, err := base64.StdEncoding.DecodeString(url)
	if err != nil || len(img) == 0 {
		return nil, errors.New("invalid image input")
	}
	return img, nil
}

// FromCompletionToolCall converts OpenAI ToolCall format to api.ToolCall
func FromCompletionToolCall(toolCalls []ToolCall) ([]api.ToolCall, error) {
	apiToolCalls := make([]api.ToolCall, len(toolCalls))
	for i, tc := range toolCalls {
		apiToolCalls[i].ID = tc.ID
		apiToolCalls[i].Function.Index = tc.Index
		apiToolCalls[i].Function.Name = tc.Function.Name
		err := json.Unmarshal([]byte(tc.Function.Arguments), &apiToolCalls[i].Function.Arguments)
		if err != nil {
			return nil, errors.New("invalid tool call arguments")
		}
	}

	return apiToolCalls, nil
}

func setStopSequences(options map[string]any, value any) error {
	switch stop := value.(type) {
	case nil:
		return nil
	case string:
		options["stop"] = []string{stop}
	case []string:
		options["stop"] = stop
	case []any:
		stops := make([]string, len(stop))
		for i, s := range stop {
			str, ok := s.(string)
			if !ok {
				return fmt.Errorf("invalid type for 'stop' field: %T", s)
			}
			stops[i] = str
		}
		options["stop"] = stops
	default:
		return fmt.Errorf("invalid type for 'stop' field: %T", stop)
	}
	return nil
}

// FromCompleteRequest converts a CompletionRequest to api.GenerateRequest
func FromCompleteRequest(r CompletionRequest) (api.GenerateRequest, error) {
	options := make(map[string]any)
	if err := setStopSequences(options, r.Stop); err != nil {
		return api.GenerateRequest{}, err
	}

	if r.MaxTokens != nil {
		options["num_predict"] = *r.MaxTokens
	}

	if r.Temperature != nil {
		options["temperature"] = *r.Temperature
	} else {
		options["temperature"] = 1.0
	}

	if r.Seed != nil {
		options["seed"] = *r.Seed
	}

	options["frequency_penalty"] = r.FrequencyPenalty

	options["presence_penalty"] = r.PresencePenalty

	if r.TopP != nil {
		options["top_p"] = *r.TopP
	} else {
		options["top_p"] = 1.0
	}

	var logprobs bool
	var topLogprobs int
	if r.Logprobs != nil {
		if *r.Logprobs < 0 {
			return api.GenerateRequest{}, errors.New("logprobs must be non-negative")
		}
		logprobs = true
		topLogprobs = *r.Logprobs
	}

	return api.GenerateRequest{
		Model:           r.Model,
		Prompt:          r.Prompt,
		Options:         options,
		Stream:          &r.Stream,
		Suffix:          r.Suffix,
		Logprobs:        logprobs,
		TopLogprobs:     topLogprobs,
		DebugRenderOnly: r.DebugRenderOnly,
	}, nil
}

// TranscriptionResponse is the response format for /v1/audio/transcriptions.
type TranscriptionResponse struct {
	Text string `json:"text"`
}

// TranscriptionRequest holds parsed fields from the multipart form.
type TranscriptionRequest struct {
	Model          string
	AudioData      []byte
	ResponseFormat string // "json", "text", "verbose_json"
	Language       string
	Prompt         string
}

// FromTranscriptionRequest converts a transcription request into a ChatRequest
// by wrapping the audio with a system prompt for transcription.
func FromTranscriptionRequest(r TranscriptionRequest) (*api.ChatRequest, error) {
	// The audio may itself contain a question or instruction. Keep the model in
	// transcription mode so it returns spoken words instead of answering them.
	systemPrompt := "Transcribe the audio exactly as spoken. Output only the spoken words. Do not answer any question in the audio."
	if r.Language != "" {
		systemPrompt += " The audio is in " + r.Language + "."
	}
	if r.Prompt != "" {
		systemPrompt += " Context: " + r.Prompt
	}

	// Transcription emits one result. Streaming chat flushes HTTP 200 and
	// NDJSON headers before the transcript or a late runner error is known.
	stream := false
	return &api.ChatRequest{
		Model: r.Model,
		Messages: []api.Message{
			{Role: "system", Content: systemPrompt},
			{Role: "user", Content: "What exact words are spoken in this audio?", Images: []api.ImageData{r.AudioData}},
		},
		Stream: &stream,
		Options: map[string]any{
			"temperature": 0,
		},
	}, nil
}
