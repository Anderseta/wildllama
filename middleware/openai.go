package middleware

import (
	"bytes"
	"cmp"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/klauspost/compress/zstd"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/jsontext"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/openai"
)

// maxDecompressedBodySize limits the size of a decompressed request body
const maxDecompressedBodySize = 20 << 20

type BaseWriter struct {
	gin.ResponseWriter
	frames       eventFrameWriter
	streamClosed bool
	usage        streamUsage
}

// Both the native typed path and forwarded JSON frames use this terminal
// state. In particular, a heartbeat cannot reopen a failed SSE response.
func (w *BaseWriter) observeStream(done bool, metrics *api.Metrics) {
	w.usage.observe(*metrics)
	// A progress frame can carry the measured prompt counters before the
	// first public token. Messages needs them at message_start as well as done.
	w.usage.apply(metrics)
	if done {
		w.streamClosed = true
	}
}

func (w *BaseWriter) finishCompletionStream() error {
	const marker = "data: [DONE]\n\n"
	n, err := w.ResponseWriter.Write([]byte(marker))
	if err == nil && n != len(marker) {
		return io.ErrShortWrite
	}
	return err
}

// Evaluating a prompt or buffering a tool call can take several stream intervals.
// Keep transport activity separate from the protocol's message/tool lifecycle.
func isChatProgressOnly(r api.ChatResponse) bool {
	if r.Done || r.Message.Content != "" || r.Message.Thinking != "" || len(r.Message.ToolCalls) > 0 || len(r.Logprobs) > 0 {
		return false
	}
	return r.PromptProgress != nil || (r.GenerationProgress != nil &&
		(r.GenerationProgress.Phase == "tool_call" || r.GenerationProgress.Phase == "buffered_output"))
}

func (w *BaseWriter) writeGenerationProgressComment() error {
	const comment = ": generation_progress\n\n"
	n, err := io.WriteString(w.ResponseWriter, comment)
	if err == nil && n != len(comment) {
		err = io.ErrShortWrite
	}
	if err != nil {
		w.streamClosed = true
		return err
	}
	w.Flush()
	return nil
}

type ChatWriter struct {
	stream         bool
	streamOptions  *openai.StreamOptions
	id             string
	toolCallSent   bool
	firstChunkSent bool
	// createdAt pins the shared timestamp for every chunk in the stream,
	// captured from the first response.
	createdAt time.Time
	textChunk *openai.ChatCompletionChunk
	text      string
	BaseWriter
}

type CompleteWriter struct {
	stream        bool
	state         openai.CompletionStreamState
	textChunk     *openai.CompletionChunk
	streamOptions *openai.StreamOptions
	id            string
	BaseWriter
}

type ListWriter struct {
	BaseWriter
}

type RetrieveWriter struct {
	BaseWriter
	model string
}

type EmbedWriter struct {
	BaseWriter
	model          string
	encodingFormat string
}

func (w *BaseWriter) writeError(data []byte) (int, error) {
	// HTTP failures have a single JSON body even on a streaming request.
	// Ignore late progress and completion frames just as for in-band errors.
	w.streamClosed = true
	var serr struct {
		api.StatusError
		Code *string `json:"code"`
	}
	if err := json.Unmarshal(data, &serr); err != nil {
		// If the error response isn't valid JSON, use the raw bytes as the
		// error message rather than surfacing a confusing JSON parse error.
		serr.ErrorMessage = string(data)
	}

	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	response := openai.NewError(w.ResponseWriter.Status(), serr.Error())
	response.Error.Code = serr.Code
	if err := json.NewEncoder(w.ResponseWriter).Encode(response); err != nil {
		return 0, err
	}

	return len(data), nil
}

// A runner can fail after HTTP 200 and partial output have already been sent.
type completionStreamError struct {
	Error *string `json:"error"`
	Code  *string `json:"code"`
}

func (e completionStreamError) write(w *BaseWriter) error {
	w.streamClosed = true
	response := openai.NewError(http.StatusInternalServerError, *e.Error)
	response.Error.Code = e.Code
	w.Header().Set("Content-Type", "text/event-stream")
	return w.writeFrame("", response)
}

func (w *BaseWriter) writeFrame(event string, value any) error {
	err := w.frames.encode(w.ResponseWriter, event, value)
	if err != nil {
		// The client may have received only part of this event.
		w.streamClosed = true
	}
	return err
}

func (w *eventFrameWriter) encode(dst io.Writer, event string, value any) error {
	w.dst, w.event = dst, event
	return json.NewEncoder(w).Encode(value)
}

// Encode supplies a complete JSON value with its trailing newline. Frame it
// in one transport write while the encoder still owns the JSON buffer.
type eventFrameWriter struct {
	dst     io.Writer
	event   string
	scratch []byte
	delta   deltaSpan
}

// Only for simple continuations with a fixed stream ID and timestamp.
// The offsets delimit the previous payload in the bounded SSE frame.
type deltaSpan struct {
	model, field string
	start, end   int
}

func (w *BaseWriter) writeDelta(value any, model, field, lead string, token *string) error {
	text := *token
	if len(text) > 2048 || len(model) > 512 {
		return w.writeFrame("", value)
	}
	if !jsontext.Plain(text) {
		// Keep short escaped code tokens on the stack. Large deltas use
		// the generic encoder to avoid a second large copy.
		if len(text) > 256 {
			return w.writeFrame("", value)
		}
		var scratch [64]byte
		text = string(jsontext.AppendEscaped(scratch[:0], *token))
	}
	f := &w.frames
	span := &f.delta
	buf := f.scratch
	if span.field == field && span.model == model {
		end := span.start + len(lead) + len(text)
		size := end + len(buf) - span.end
		if size <= cap(buf) {
			// Move the suffix first. The two ranges can overlap.
			out := buf[:size]
			copy(out[end:], buf[span.end:])
			copy(out[span.start:], lead)
			copy(out[span.start+len(lead):end], text)
			span.end, f.scratch = end, out
			n, err := w.ResponseWriter.Write(out)
			if err == nil && n != size {
				err = io.ErrShortWrite
			}
			if err != nil {
				w.streamClosed = true
			}
			return err
		}
	}
	// Learn the exact envelope from a successful typed write. Quoted
	// keys cannot match inside escaped IDs, model names or text.
	if err := w.writeFrame("", value); err != nil {
		return err
	}
	if at := bytes.Index(f.scratch, []byte(field)); at >= 0 {
		start := at + len(field)
		body := start + len(lead)
		end := body + len(text)
		if end < len(f.scratch) && f.scratch[end] == '"' &&
			string(f.scratch[start:body]) == lead && string(f.scratch[body:end]) == text {
			f.delta = deltaSpan{model: model, field: field, start: start, end: end}
		}
	}
	return nil
}

// A large tool result must not raise the memory floor for a long-lived stream.
const maxRetainedEventFrame = 4 << 10

func setEventStreamHeader(w gin.ResponseWriter) {
	h := w.Header()
	if h.Get("Content-Type") != "text/event-stream" {
		h.Set("Content-Type", "text/event-stream")
	}
}

func (w *eventFrameWriter) Write(payload []byte) (int, error) {
	const prefix = "data: "
	size := len(prefix) + len(payload) + 1
	if w.event != "" {
		size += len("event: ") + len(w.event) + 1
	}
	frame := w.scratch[:0]
	if cap(frame) < size {
		frame = make([]byte, 0, max(size, 256))
	}
	if w.event != "" {
		frame = append(frame, "event: "...)
		frame = append(frame, w.event...)
		frame = append(frame, '\n')
	}
	frame = append(frame, prefix...)
	frame = append(frame, payload...)
	frame = append(frame, '\n')
	if err := w.send(w.dst, frame); err != nil {
		return 0, err
	}
	return len(payload), nil
}

func (w *eventFrameWriter) send(dst io.Writer, frame []byte) error {
	w.delta = deltaSpan{}
	w.scratch = w.scratch[:0]
	if cap(frame) <= maxRetainedEventFrame {
		w.scratch = frame
	}
	n, err := dst.Write(frame)
	if err != nil {
		return err
	}
	if n != len(frame) {
		return io.ErrShortWrite
	}
	return nil
}

func (w *ChatWriter) writeResponse(data []byte) (int, error) {
	var frame struct {
		api.ChatResponse
		completionStreamError
	}
	if err := json.Unmarshal(data, &frame); err != nil {
		return 0, err
	}
	if w.stream && frame.Error != nil {
		if err := frame.write(&w.BaseWriter); err != nil {
			return 0, err
		}
	} else if err := w.WriteModelResponse(frame.ChatResponse); err != nil {
		return 0, err
	}
	return len(data), nil
}

// A text-only or reasoning-only delta always has one choice. Reuse its
// envelope while the stream ID and timestamp are fixed. The encoder runs
// synchronously, so no field needs to retain the model's text after Write.
func (w *ChatWriter) writeTextChunk(r api.ChatResponse) error {
	if w.textChunk == nil {
		w.textChunk = &openai.ToStreamChunks(w.id, r, !w.firstChunkSent)[0]
		// Delta.Content is an interface. Keep even empty text explicit on
		// the wire without boxing a new string for every token.
		w.textChunk.Choices[0].Delta.Content = &w.text
	}
	delta := &w.textChunk.Choices[0].Delta
	w.textChunk.Model = r.Model
	w.text = r.Message.Content
	delta.Reasoning = r.Message.Thinking
	var err error
	if !w.firstChunkSent {
		err = w.writeFrame("", w.textChunk)
	} else {
		// A reasoning-only chunk has explicit empty content followed by
		// reasoning. Both forms share the prefix and the closing quote.
		lead, text := "", &w.text
		if delta.Reasoning != "" {
			lead, text = `","reasoning":"`, &delta.Reasoning
		}
		err = w.writeDelta(w.textChunk, r.Model, `"content":"`, lead, text)
	}
	w.textChunk.Model, w.text, delta.Reasoning, delta.Role = "", "", "", ""
	return err
}

func (w *ChatWriter) WriteModelResponse(chatResponse api.ChatResponse) error {
	// chat chunk
	if w.stream {
		if w.streamClosed {
			return nil
		}
		w.observeStream(chatResponse.Done, &chatResponse.Metrics)
		setEventStreamHeader(w.ResponseWriter)

		if isChatProgressOnly(chatResponse) {
			return w.writeGenerationProgressComment()
		}

		// OpenAI stamps one created value on every chunk in a stream; pin the
		// timestamp from the first response (the server stamps each response).
		if w.createdAt.IsZero() {
			w.createdAt = chatResponse.CreatedAt
			if w.createdAt.IsZero() {
				w.createdAt = time.Now().UTC()
			}
		}
		chatResponse.CreatedAt = w.createdAt

		// A Done response with an empty message is the metrics-only trailer.
		// OpenAI goes straight from the last content chunk to the finish chunk,
		// so don't emit an empty content chunk for it. If this is the stream's
		// first response, fall through so a wholly empty completion still opens
		// with a role chunk.
		isEmptyTrailer := chatResponse.Done && w.firstChunkSent &&
			chatResponse.Message.Content == "" &&
			chatResponse.Message.Thinking == "" &&
			len(chatResponse.Message.ToolCalls) == 0 &&
			len(chatResponse.Logprobs) == 0

		msg := &chatResponse.Message
		if !isEmptyTrailer && len(msg.ToolCalls) == 0 && len(chatResponse.Logprobs) == 0 &&
			(msg.Content == "" || msg.Thinking == "") {
			if err := w.writeTextChunk(chatResponse); err != nil {
				return err
			}
			w.firstChunkSent = true
		} else if !isEmptyTrailer {
			includeRole := !w.firstChunkSent
			chunks := openai.ToStreamChunks(w.id, chatResponse, includeRole)
			for _, c := range chunks {
				if !w.toolCallSent && len(c.Choices) > 0 && len(c.Choices[0].Delta.ToolCalls) > 0 {
					w.toolCallSent = true
				}
				if err := w.writeFrame("", c); err != nil {
					return err
				}
			}

			// ToStreamChunks always emits at least one chunk.
			w.firstChunkSent = true
		}

		if chatResponse.Done {
			finishChunk := openai.FinishChunk(w.id, chatResponse, w.toolCallSent)
			if err := w.writeFrame("", finishChunk); err != nil {
				return err
			}

			if w.streamOptions != nil && w.streamOptions.IncludeUsage {
				u := openai.ToUsage(chatResponse)
				finishChunk.Usage = &u
				finishChunk.Timings = openai.ToTimings(chatResponse.Metrics)
				finishChunk.Choices = []openai.ChunkChoice{}
				if err := w.writeFrame("", finishChunk); err != nil {
					return err
				}
			}
			return w.finishCompletionStream()
		}

		return nil
	}

	// chat completion
	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w.ResponseWriter).Encode(openai.ToChatCompletion(w.id, chatResponse))
}

func (w *ChatWriter) Write(data []byte) (int, error) {
	if w.streamClosed {
		return len(data), nil
	}
	code := w.ResponseWriter.Status()
	if code != http.StatusOK {
		return w.writeError(data)
	}

	return w.writeResponse(data)
}

func (w *CompleteWriter) writeResponse(data []byte) (int, error) {
	var frame struct {
		api.GenerateResponse
		completionStreamError
	}
	if err := json.Unmarshal(data, &frame); err != nil {
		return 0, err
	}
	if w.stream && frame.Error != nil {
		if err := frame.write(&w.BaseWriter); err != nil {
			return 0, err
		}
	} else if err := w.WriteModelResponse(frame.GenerateResponse); err != nil {
		return 0, err
	}
	return len(data), nil
}

func (w *CompleteWriter) WriteModelResponse(generateResponse api.GenerateResponse) error {
	// completion chunk
	if w.stream {
		if w.streamClosed {
			return nil
		}
		w.observeStream(generateResponse.Done, &generateResponse.Metrics)
		setEventStreamHeader(w.ResponseWriter)
		if generateResponse.PromptProgress != nil && !generateResponse.Done && generateResponse.Response == "" &&
			generateResponse.Thinking == "" && len(generateResponse.ToolCalls) == 0 && len(generateResponse.Logprobs) == 0 {
			return w.writeGenerationProgressComment()
		}
		// A plain completion delta changes only model and text. Let Chunk
		// establish the stream timestamp and handle every token with logprobs
		// so its UTF-8 offset state is always up to date.
		if !generateResponse.Done && generateResponse.DoneReason == "" && len(generateResponse.Logprobs) == 0 {
			if w.textChunk == nil {
				chunk := w.state.Chunk(w.id, generateResponse)
				w.textChunk = &chunk
			}
			w.textChunk.Model = generateResponse.Model
			w.textChunk.Choices[0].Text = generateResponse.Response
			err := w.writeDelta(w.textChunk, generateResponse.Model, `"text":"`, "", &w.textChunk.Choices[0].Text)
			w.textChunk.Model, w.textChunk.Choices[0].Text = "", ""
			return err
		}
		c := w.state.Chunk(w.id, generateResponse)
		if err := w.writeFrame("", c); err != nil {
			return err
		}

		if generateResponse.Done {
			if w.streamOptions != nil && w.streamOptions.IncludeUsage {
				u := openai.ToUsageGenerate(generateResponse)
				c.Usage = &u
				c.Timings = openai.ToTimings(generateResponse.Metrics)
				c.Choices = []openai.CompleteChunkChoice{}
				if err := w.writeFrame("", c); err != nil {
					return err
				}
			}
			return w.finishCompletionStream()
		}

		return nil
	}

	// completion
	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w.ResponseWriter).Encode(openai.ToCompletion(w.id, generateResponse))
}

func (w *CompleteWriter) Write(data []byte) (int, error) {
	if w.streamClosed {
		return len(data), nil
	}
	code := w.ResponseWriter.Status()
	if code != http.StatusOK {
		return w.writeError(data)
	}

	return w.writeResponse(data)
}

func (w *ListWriter) writeResponse(data []byte) (int, error) {
	var listResponse api.ListResponse
	err := json.Unmarshal(data, &listResponse)
	if err != nil {
		return 0, err
	}

	if err := w.WriteModelResponse(listResponse); err != nil {
		return 0, err
	}

	return len(data), nil
}

func (w *ListWriter) WriteModelResponse(resp api.ListResponse) error {
	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w.ResponseWriter).Encode(openai.ToListCompletion(resp))
}

func (w *ListWriter) Write(data []byte) (int, error) {
	code := w.ResponseWriter.Status()
	if code != http.StatusOK {
		return w.writeError(data)
	}

	return w.writeResponse(data)
}

func (w *RetrieveWriter) writeResponse(data []byte) (int, error) {
	var showResponse api.ShowResponse
	err := json.Unmarshal(data, &showResponse)
	if err != nil {
		return 0, err
	}

	if err := w.WriteModelResponse(&showResponse); err != nil {
		return 0, err
	}

	return len(data), nil
}

func (w *RetrieveWriter) WriteModelResponse(resp *api.ShowResponse) error {
	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w.ResponseWriter).Encode(openai.ToModel(*resp, w.model))
}

func (w *RetrieveWriter) Write(data []byte) (int, error) {
	code := w.ResponseWriter.Status()
	if code != http.StatusOK {
		return w.writeError(data)
	}

	return w.writeResponse(data)
}

func (w *EmbedWriter) writeResponse(data []byte) (int, error) {
	var embedResponse api.EmbedResponse
	if err := json.Unmarshal(data, &embedResponse); err != nil {
		return 0, err
	}
	if err := w.WriteModelResponse(embedResponse); err != nil {
		return 0, err
	}
	return len(data), nil
}

func (w *EmbedWriter) WriteModelResponse(resp api.EmbedResponse) error {
	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w.ResponseWriter).Encode(openai.ToEmbeddingList(w.model, resp, w.encodingFormat))
}

func (w *EmbedWriter) Write(data []byte) (int, error) {
	code := w.ResponseWriter.Status()
	if code != http.StatusOK {
		return w.writeError(data)
	}

	return w.writeResponse(data)
}

func ListMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		w := &ListWriter{
			BaseWriter: BaseWriter{ResponseWriter: c.Writer},
		}

		c.Writer = w

		c.Next()
	}
}

// ModelPathName reconstructs the registry name from the retrieval route.
func ModelPathName(c *gin.Context) string {
	name := c.Param("model")
	if second := c.Param("second"); second != "" {
		name += "/" + second
		if third := c.Param("third"); third != "" {
			name += "/" + third
		}
	}
	return name
}

func RetrieveMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		name := ModelPathName(c)
		var b bytes.Buffer
		if err := json.NewEncoder(&b).Encode(api.ShowRequest{Model: name}); err != nil {
			c.AbortWithStatusJSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}

		c.Request.Body = streamio.NewBufferedBody(b.Bytes())

		w := &RetrieveWriter{
			BaseWriter: BaseWriter{ResponseWriter: c.Writer},
			model:      name,
		}

		c.Writer = w

		c.Next()
	}
}

func CompletionsMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		var req openai.CompletionRequest
		if err := BindInferenceJSON(c, &req); err != nil {
			status := requestDecodeStatus(err)
			c.AbortWithStatusJSON(status, openai.NewError(status, err.Error()))
			return
		}

		genReq, err := openai.FromCompleteRequest(req)
		if err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
			return
		}

		if err := writeCompletionBody(c, genReq); err != nil {
			c.AbortWithStatusJSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}

		w := &CompleteWriter{
			BaseWriter:    BaseWriter{ResponseWriter: c.Writer},
			stream:        req.Stream,
			id:            "cmpl-" + rand.Text(),
			streamOptions: req.StreamOptions,
		}

		c.Writer = w
		c.Next()
	}
}

func EmbeddingsMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		var req openai.EmbedRequest
		if err := BindInferenceJSON(c, &req); err != nil {
			status := requestDecodeStatus(err)
			c.AbortWithStatusJSON(status, openai.NewError(status, err.Error()))
			return
		}

		// Validate encoding_format parameter
		if req.EncodingFormat != "" {
			if !strings.EqualFold(req.EncodingFormat, "float") && !strings.EqualFold(req.EncodingFormat, "base64") {
				c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, fmt.Sprintf("Invalid value for 'encoding_format' = %s. Supported values: ['float', 'base64'].", req.EncodingFormat)))
				return
			}
		}

		if req.Input == "" {
			req.Input = []any{""}
		}

		if req.Input == nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "invalid input"))
			return
		}

		if v, ok := req.Input.([]any); ok && len(v) == 0 {
			c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "invalid input"))
			return
		}

		if err := writeEmbeddingBody(c, api.EmbedRequest{Model: req.Model, Input: req.Input, Dimensions: req.Dimensions}); err != nil {
			c.AbortWithStatusJSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}

		w := &EmbedWriter{
			BaseWriter:     BaseWriter{ResponseWriter: c.Writer},
			model:          req.Model,
			encodingFormat: req.EncodingFormat,
		}

		c.Writer = w

		c.Next()
	}
}

func ChatMiddleware(thinkingLookup ...ThinkingLookup) gin.HandlerFunc {
	return func(c *gin.Context) {
		var req openai.ChatCompletionRequest
		if err := BindInferenceJSON(c, &req); err != nil {
			status := requestDecodeStatus(err)
			c.AbortWithStatusJSON(status, openai.NewError(status, err.Error()))
			return
		}

		if len(req.Messages) == 0 {
			c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "[] is too short - 'messages'"))
			return
		}

		thinking := modelThinking(thinkingLookup, req.Model, needsOpenAIThinking(req.RequestedReasoningEffort(), nil))
		chatReq, err := openai.FromChatRequest(req, thinking)
		if err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
			return
		}

		if err := writeChatBody(c, chatReq); err != nil {
			c.AbortWithStatusJSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}

		w := &ChatWriter{
			BaseWriter:    BaseWriter{ResponseWriter: c.Writer},
			stream:        req.Stream,
			id:            "chatcmpl-" + rand.Text(),
			streamOptions: req.StreamOptions,
		}

		c.Writer = w

		c.Next()
	}
}

type ResponsesWriter struct {
	BaseWriter
	converter  *openai.ResponsesStreamConverter
	model      string
	stream     bool
	responseID string
	itemID     string
	request    openai.ResponsesRequest
}

func (w *ResponsesWriter) writeEvent(eventType string, data any) error {
	// The converter lends these two high-frequency payloads only until
	// this call returns. Emit them directly into the bounded SSE buffer.
	if delta, ok := data.(interface{ AppendDeltaJSON([]byte) ([]byte, bool) }); ok {
		frame := append(w.frames.scratch[:0], "event: "...)
		frame = append(frame, eventType...)
		frame = append(frame, "\ndata: "...)
		if frame, ok := delta.AppendDeltaJSON(frame); ok {
			if err := w.frames.send(w.ResponseWriter, append(frame, '\n', '\n')); err != nil {
				w.streamClosed = true
				return err
			}
			w.Flush()
			return nil
		}
	}
	return w.writeSSE(eventType, data)
}

func (w *ResponsesWriter) writeResponse(data []byte) (int, error) {
	var frame nativeChatFrame
	if err := json.Unmarshal(data, &frame); err != nil {
		return 0, err
	}
	if w.stream && frame.Error != nil {
		return w.writeFailure(frame, w.usage, len(data))
	}

	err := w.WriteModelResponse(frame.ChatResponse)
	if w.stream && err != nil {
		return 0, err
	}
	return len(data), err
}

func (w *ResponsesWriter) WriteModelResponse(chatResponse api.ChatResponse) error {
	if w.stream {
		if w.streamClosed {
			return nil
		}
		w.observeStream(chatResponse.Done, &chatResponse.Metrics)
		setEventStreamHeader(w.ResponseWriter)

		if isChatProgressOnly(chatResponse) {
			// SSE comments carry liveness without creating response events or
			// consuming converter sequence numbers. The source bounds frequency.
			return w.writeGenerationProgressComment()
		}

		_, err := w.converter.WriteForWire(chatResponse, w.writeEvent)
		return err
	}

	// Non-streaming response
	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	response := openai.ToResponse(w.model, w.responseID, w.itemID, chatResponse, w.request)
	return json.NewEncoder(w.ResponseWriter).Encode(response)
}

// Decode forwarded JSON once, including empty in-band error messages.
type nativeChatFrame struct {
	api.ChatResponse
	Error *string `json:"error"`
	Code  string  `json:"code"`
}

func (w *ResponsesWriter) writeFailure(frame nativeChatFrame, observed streamUsage, size int) (int, error) {
	w.streamClosed = true
	setEventStreamHeader(w.ResponseWriter)
	details := map[string]any{
		"error": openai.ResponsesError{Code: cmp.Or(frame.Code, "server_error"), Message: *frame.Error},
	}
	observed.observe(frame.Metrics)
	if observed.PromptEvalCount != 0 || observed.EvalCount != 0 || observed.cached != nil {
		observed.apply(&frame.Metrics)
		details["usage"] = openai.ToResponsesUsage(frame.Metrics)
	}
	for _, event := range w.converter.ResponseFailed(details) {
		if err := w.writeEvent(event.Event, event.Data); err != nil {
			return 0, err
		}
	}
	return size, nil
}

func (w *ResponsesWriter) Write(data []byte) (int, error) {
	if w.streamClosed {
		return len(data), nil
	}
	code := w.ResponseWriter.Status()
	// Cloud /v1/responses replies bypass this native response writer.
	if code == http.StatusUnauthorized {
		w.streamClosed = true
		var authorizationError api.AuthorizationError
		if err := json.Unmarshal(data, &authorizationError); err != nil {
			authorizationError.SigninURL = ""
		}
		w.ResponseWriter.Header().Set("Content-Type", "application/json")
		return len(data), json.NewEncoder(w.ResponseWriter).Encode(openai.NewResponsesAuthenticationError(authorizationError.SigninURL))
	}
	if code != http.StatusOK {
		return w.writeError(data)
	}
	return w.writeResponse(data)
}

// WebSearchResponsesWriter runs the built-in Responses web_search tool on the
// server. The model sees it as an ordinary function; callers only see the
// native web_search_call items which describe the searches we actually ran.
type WebSearchResponsesWriter struct {
	BaseWriter
	inner *ResponsesWriter
	req   openai.ResponsesRequest
	chat  *api.ChatRequest

	// The functions are injectable so the protocol lifecycle can be tested
	// without a running server or cloud credentials.
	search         func(context.Context, string) (*api.WebSearchResponse, error)
	followUpChat   func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error)
	followUpStream func(context.Context, []api.Message, api.Tools, func(api.ChatResponse) error) error
	newContext     func() (context.Context, context.CancelFunc)

	// Keep the initial model response for the follow-up context while streaming
	// ordinary output immediately. Once web_search appears, its private function
	// call and terminal chunk are intercepted and replaced by native events.
	initial               streamedSearchInput
	streamedInitialOutput bool
	status                int
	done                  bool

	finalOutputStreamed bool
}

type streamedSearchInput struct {
	content, thinking strings.Builder
	usage             streamUsage
	search            api.ToolCall
}

// Only these fields are needed if the model later requests a search. Logprobs,
// progress, timings and complete response frames never enter follow-up history.
func (s *streamedSearchInput) append(response api.ChatResponse) []api.ToolCall {
	s.content.WriteString(response.Message.Content)
	s.thinking.WriteString(response.Message.Thinking)
	var clientCalls []api.ToolCall
	for _, tc := range response.Message.ToolCalls {
		if tc.Function.Name != "web_search" {
			clientCalls = append(clientCalls, tc)
		} else if s.search.Function.Name == "" {
			s.search = tc
		}
	}
	return clientCalls
}

// SetThinking keeps web-search follow-ups aligned with the resolved chat request.
func (w *WebSearchResponsesWriter) SetThinking(think *api.ThinkValue) {
	w.chat.Think = think
}

func (w *WebSearchResponsesWriter) WriteHeader(code int) {
	w.status = code
}

func (w *WebSearchResponsesWriter) WriteHeaderNow() {
	if w.status != 0 {
		w.ResponseWriter.WriteHeader(w.status)
	}
	w.ResponseWriter.WriteHeaderNow()
}

func (w *WebSearchResponsesWriter) Status() int {
	if w.status != 0 {
		return w.status
	}
	return w.ResponseWriter.Status()
}

func (w *WebSearchResponsesWriter) Write(data []byte) (int, error) {
	if w.done || w.inner.streamClosed {
		return len(data), nil
	}
	if w.Status() != http.StatusOK {
		var metrics api.Metrics
		w.initial.usage.apply(&metrics)
		w.initial = streamedSearchInput{}
		return len(data), w.writeWebSearchError(decodeWebSearchResponseError(w.Status(), data), metrics)
	}
	var frame nativeChatFrame
	if err := json.Unmarshal(data, &frame); err != nil {
		return 0, err
	}
	if w.inner.stream && frame.Error != nil {
		w.done = true
		observed := w.initial.usage
		w.initial = streamedSearchInput{}
		return w.inner.writeFailure(frame, observed, len(data))
	}
	return w.writeChatResponse(frame.ChatResponse, len(data))
}

func (w *WebSearchResponsesWriter) WriteModelResponse(response api.ChatResponse) error {
	if w.done || w.inner.streamClosed {
		return nil
	}
	_, err := w.writeChatResponse(response, 0)
	return err
}

func (w *WebSearchResponsesWriter) writeChatResponse(response api.ChatResponse, size int) (int, error) {
	if w.inner.stream {
		w.initial.usage.observe(response.Metrics)
		if response.Done {
			w.initial.usage.apply(&response.Metrics)
		}
		otherToolCalls := w.initial.append(response)
		if (w.initial.search.Function.Name == "" && len(response.Message.ToolCalls) == 0) || isChatProgressOnly(response) {
			if err := w.inner.WriteModelResponse(response); err != nil {
				return 0, err
			}
			if response.Message.Content != "" || response.Message.Thinking != "" {
				w.streamedInitialOutput = true
			}
			if response.Done {
				w.initial = streamedSearchInput{}
				w.done = true
			}
			return size, nil
		}

		// The server flushes even a buffered search call with no public output.
		// Select SSE before that flush can commit the native NDJSON header.
		setEventStreamHeader(w.ResponseWriter)
		if response.Message.Content != "" || response.Message.Thinking != "" || len(otherToolCalls) != 0 {
			streamed := response
			streamed.Message.ToolCalls = otherToolCalls
			streamed.Done = false
			if err := w.inner.WriteModelResponse(streamed); err != nil {
				return 0, err
			}
			w.streamedInitialOutput = true
		}
		if response.Done {
			if call := w.initial.search; call.Function.Name != "" {
				initial := api.ChatResponse{
					Message: api.Message{
						Role:     "assistant",
						Content:  w.initial.content.String(),
						Thinking: w.initial.thinking.String(),
					},
					Metrics: response.Metrics,
				}
				w.initial = streamedSearchInput{}
				return size, w.runAndWrite(initial, call)
			}
			response.Message = api.Message{}
			if err := w.inner.WriteModelResponse(response); err != nil {
				return 0, err
			}
			w.initial = streamedSearchInput{}
			w.done = true
		}
		return size, nil
	}

	call, found, mixed := findWebSearchToolCall(response.Message.ToolCalls)
	if !found {
		return size, w.inner.WriteModelResponse(response)
	}
	if mixed {
		slog.Debug("preferring web_search tool call over client tool calls in mixed Responses response")
	}
	return size, w.runAndWrite(response, call)
}

func (w *WebSearchResponsesWriter) runAndWrite(initial api.ChatResponse, call api.ToolCall) error {
	ctx, cancel := w.loopContext()
	defer cancel()

	if w.inner.stream {
		setEventStreamHeader(w.ResponseWriter)
	}
	final, prior, usage, err := w.runLoop(ctx, initial, call)
	if err != nil {
		// Only upstream failures can be reported as response.failed. A
		// downstream write failure must stop the native stream immediately.
		if w.inner.streamClosed {
			return err
		}
		return w.writeWebSearchError(err, usage)
	}
	if w.inner.stream {
		return w.writeWebSearchStream(final, usage)
	}
	return w.writeWebSearchResponse(final, prior, usage)
}

func (w *WebSearchResponsesWriter) runLoop(ctx context.Context, initial api.ChatResponse, call api.ToolCall) (api.ChatResponse, []openai.ResponsesOutputItem, api.Metrics, error) {
	messages := append([]api.Message(nil), w.chat.Messages...)
	tools := append(api.Tools(nil), w.chat.Tools...)
	usage := initial.Metrics
	current, currentCall := initial, call
	var prior []openai.ResponsesOutputItem
	currentOutputStreamed := w.streamedInitialOutput

	// Emit response.created / response.in_progress once, before the loop.
	if w.inner.stream {
		for _, event := range w.inner.converter.ProcessForWire(api.ChatResponse{}) {
			if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
				return api.ChatResponse{}, nil, usage, err
			}
		}
	}

	for loop := 1; loop <= maxWebSearchLoops; loop++ {
		if w.inner.stream && currentOutputStreamed {
			for _, event := range w.inner.converter.FinishMessageItem() {
				if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
					return api.ChatResponse{}, nil, usage, err
				}
			}
		}

		// Emit pre-search content (text the model produced before calling
		// web_search) as a completed message item before the search events.
		if current.Message.Thinking != "" && w.inner.stream && !currentOutputStreamed {
			thinkingResponse := api.ChatResponse{Message: api.Message{Role: "assistant", Thinking: current.Message.Thinking}}
			for _, event := range w.inner.converter.ProcessForWire(thinkingResponse) {
				if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
					return api.ChatResponse{}, nil, usage, err
				}
			}
		}
		if current.Message.Content != "" && w.inner.stream && !currentOutputStreamed {
			contentResponse := api.ChatResponse{Message: api.Message{Role: "assistant", Content: current.Message.Content}}
			for _, event := range w.inner.converter.ProcessForWire(contentResponse) {
				if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
					return api.ChatResponse{}, nil, usage, err
				}
			}
			for _, event := range w.inner.converter.FinishMessageItem() {
				if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
					return api.ChatResponse{}, nil, usage, err
				}
			}
		}

		query := extractQueryFromToolCall(&currentCall)
		if strings.TrimSpace(query) == "" {
			return api.ChatResponse{}, nil, usage, fmt.Errorf("web_search requires a non-empty string query")
		}
		responseCall := openai.ResponsesWebSearchCall{
			ID:     fmt.Sprintf("ws_%s_%d", strings.TrimPrefix(w.inner.responseID, "resp_"), loop),
			Type:   "web_search_call",
			Status: "completed",
			Action: &openai.ResponsesWebSearchAction{Type: "search", Query: query},
		}
		outputIndex := 0
		if w.inner.stream {
			var events []openai.ResponsesStreamEvent
			outputIndex, events = w.inner.converter.StartWebSearchCall(responseCall)
			for _, event := range events {
				if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
					return api.ChatResponse{}, nil, usage, err
				}
			}
		}
		slog.Debug("executing Responses web search", "loop", loop)
		searchResponse, err := w.webSearch(ctx, query)
		if err != nil {
			return api.ChatResponse{}, nil, usage, err
		}
		slog.Debug("completed Responses web search", "loop", loop, "results", len(searchResponse.Results))
		if w.inner.stream {
			for _, event := range w.inner.converter.FinishWebSearchCall(responseCall, outputIndex) {
				if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
					return api.ChatResponse{}, nil, usage, err
				}
			}
		} else {
			msg := current.Message
			msg.ToolCalls = nil
			for _, tc := range current.Message.ToolCalls {
				if tc.Function.Name != "web_search" {
					msg.ToolCalls = append(msg.ToolCalls, tc)
				}
			}
			if msg.Thinking != "" || msg.Content != "" || len(msg.ToolCalls) != 0 {
				legID := fmt.Sprintf("%s_leg%d", w.inner.responseID, loop)
				items := openai.ResponseOutputItems(legID, "msg_"+legID, msg, "completed", w.req)
				prior = append(prior, items...)
			}
			prior = append(prior, openai.WebSearchCallOutputItem(responseCall))
		}

		resultContent := formatResponsesWebSearchResults(searchResponse.Results)
		if loop == maxWebSearchLoops {
			tools = slices.DeleteFunc(tools, func(tool api.Tool) bool {
				return tool.Function.Name == "web_search"
			})
			resultContent += "\nThe web search limit for this response has been reached. Continue using the available results and state any limitations."
		}
		messages = append(messages,
			buildWebSearchAssistantMessage(current, currentCall),
			api.Message{Role: "tool", ToolCallID: currentCall.ID, Content: resultContent},
		)
		var followUp api.ChatResponse
		var followUpOutputStreamed bool
		if w.inner.stream {
			followUp, followUpOutputStreamed, err = w.callFollowUpStream(ctx, messages, tools)
		} else {
			followUp, err = w.callFollowUp(ctx, messages, tools)
		}
		// A failed follow-up may already have reported token counts.
		usage.PromptEvalCount += followUp.Metrics.PromptEvalCount
		usage.PromptEvalCachedCount = addOptionalInts(usage.PromptEvalCachedCount, followUp.Metrics.PromptEvalCachedCount)
		usage.EvalCount += followUp.Metrics.EvalCount
		if err != nil {
			return api.ChatResponse{}, nil, usage, err
		}

		next, hasWebSearch, mixed := findWebSearchToolCall(followUp.Message.ToolCalls)
		if mixed {
			slog.Debug("preferring web_search tool call over client tool calls in mixed Responses followup")
		}
		if !hasWebSearch {
			w.finalOutputStreamed = followUpOutputStreamed
			followUp.Metrics = usage
			return followUp, prior, usage, nil
		}
		current, currentCall = followUp, next
		currentOutputStreamed = followUpOutputStreamed
	}

	return current, nil, usage, fmt.Errorf("web_search exceeded the maximum of %d calls", maxWebSearchLoops)
}

func (w *WebSearchResponsesWriter) loopContext() (context.Context, context.CancelFunc) {
	if w.newContext != nil {
		return w.newContext()
	}
	return context.WithTimeout(context.Background(), 5*time.Minute)
}

func (w *WebSearchResponsesWriter) webSearch(ctx context.Context, query string) (*api.WebSearchResponse, error) {
	if w.search != nil {
		return w.search(ctx, query)
	}
	client, err := api.ClientFromEnvironment()
	if err != nil {
		return nil, err
	}
	return client.WebSearchExperimental(ctx, &api.WebSearchRequest{Query: query, MaxResults: 5})
}

func (w *WebSearchResponsesWriter) callFollowUp(ctx context.Context, messages []api.Message, tools api.Tools) (api.ChatResponse, error) {
	if w.followUpChat != nil {
		return w.followUpChat(ctx, messages, tools)
	}
	return doFollowUpChat(ctx, *w.chat, messages, tools)
}

func (w *WebSearchResponsesWriter) callFollowUpStream(ctx context.Context, messages []api.Message, tools api.Tools) (api.ChatResponse, bool, error) {
	var final api.ChatResponse
	var usage streamUsage
	var content strings.Builder
	var thinking strings.Builder
	var role string
	var toolCalls []api.ToolCall
	outputStreamed := false

	yield := func(response api.ChatResponse) error {
		usage.observe(response.Metrics)
		if isChatProgressOnly(response) {
			return w.inner.WriteModelResponse(response)
		}
		final = response
		if response.Message.Role != "" {
			role = response.Message.Role
		}
		content.WriteString(response.Message.Content)
		thinking.WriteString(response.Message.Thinking)
		toolCalls = append(toolCalls, response.Message.ToolCalls...)

		streamed := response
		streamed.Message.ToolCalls = nil
		streamed.Done = false
		if streamed.Message.Content != "" || streamed.Message.Thinking != "" {
			sent, err := w.inner.converter.WriteForWire(streamed, w.inner.writeEvent)
			if err != nil {
				return err
			}
			outputStreamed = outputStreamed || sent
		}

		var otherToolCalls []api.ToolCall
		for _, tc := range response.Message.ToolCalls {
			if tc.Function.Name != "web_search" {
				otherToolCalls = append(otherToolCalls, tc)
			}
		}
		if len(otherToolCalls) > 0 {
			for _, event := range w.inner.converter.FinishMessageItem() {
				if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
					return err
				}
			}
			for _, event := range w.inner.converter.EmitFunctionCallItems(otherToolCalls) {
				if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
					return err
				}
			}
			outputStreamed = true
		}
		return nil
	}

	var err error
	switch {
	case w.followUpStream != nil:
		err = w.followUpStream(ctx, messages, tools, yield)
	case w.followUpChat != nil:
		var response api.ChatResponse
		response, err = w.followUpChat(ctx, messages, tools)
		if err == nil {
			err = yield(response)
		}
	default:
		err = streamFollowUpChat(ctx, *w.chat, messages, tools, yield)
	}
	usage.apply(&final.Metrics)
	if err != nil {
		return api.ChatResponse{Metrics: final.Metrics}, outputStreamed, err
	}

	final.Message.Role = role
	final.Message.Content = content.String()
	final.Message.Thinking = thinking.String()
	final.Message.ToolCalls = toolCalls
	return final, outputStreamed, nil
}

func formatResponsesWebSearchResults(results []api.WebSearchResult) string {
	var text strings.Builder
	for _, result := range results {
		fmt.Fprintf(&text, "Title: %s\nURL: %s\n", result.Title, result.URL)
		if result.Content != "" {
			fmt.Fprintf(&text, "Content: %s\n", result.Content)
		}
		text.WriteByte('\n')
	}
	return text.String()
}

func (w *WebSearchResponsesWriter) writeWebSearchResponse(final api.ChatResponse, prior []openai.ResponsesOutputItem, usage api.Metrics) error {
	final.Metrics = usage
	response := openai.ToResponse(w.inner.model, w.inner.responseID, w.inner.itemID, final, w.req)
	response.Output = append(prior, response.Output...)
	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	w.done = true
	return json.NewEncoder(w.ResponseWriter).Encode(response)
}

func (w *WebSearchResponsesWriter) writeWebSearchStream(final api.ChatResponse, usage api.Metrics) error {
	if w.finalOutputStreamed {
		final.Message = api.Message{}
	}
	final.Metrics = usage
	final.Done = true
	for _, event := range w.inner.converter.ProcessForWire(final) {
		if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
			return err
		}
	}
	w.done = true
	return nil
}

func (w *WebSearchResponsesWriter) writeWebSearchError(err error, usage api.Metrics) error {
	message := err.Error()
	status := http.StatusBadGateway
	errorCode := "api_error"
	signinURL := ""
	var authorizationError api.AuthorizationError
	var statusError api.StatusError
	switch {
	case errors.As(err, &authorizationError):
		status = authorizationError.StatusCode
		errorCode = "authentication_error"
		message = openai.ResponsesSignInMessage
		signinURL = authorizationError.SigninURL
	case errors.As(err, &statusError):
		status = statusError.StatusCode
		if status == http.StatusTooManyRequests {
			errorCode = "rate_limit_exceeded"
		} else if status == http.StatusUnauthorized {
			errorCode = "authentication_error"
			message = openai.ResponsesSignInMessage
		}
	}
	if !w.inner.stream {
		w.ResponseWriter.Header().Set("Content-Type", "application/json")
		w.ResponseWriter.WriteHeader(status)
		w.done = true
		if errorCode == "authentication_error" {
			return json.NewEncoder(w.ResponseWriter).Encode(openai.NewResponsesAuthenticationError(signinURL))
		}
		return json.NewEncoder(w.ResponseWriter).Encode(openai.NewError(status, message))
	}
	setEventStreamHeader(w.ResponseWriter)
	response := map[string]any{
		"error": map[string]any{"code": errorCode, "message": message},
		"usage": openai.ToResponsesUsage(usage),
	}
	if signinURL != "" {
		response["signin_url"] = signinURL
	}
	for _, event := range w.inner.converter.ResponseFailed(response) {
		if err := w.inner.writeEvent(event.Event, event.Data); err != nil {
			return err
		}
	}
	w.done = true
	return nil
}

func decodeWebSearchResponseError(status int, data []byte) error {
	var response struct {
		Error     string `json:"error"`
		SigninURL string `json:"signin_url"`
	}
	if err := json.Unmarshal(data, &response); err != nil {
		response.Error = string(data)
	}
	if status == http.StatusUnauthorized {
		return api.AuthorizationError{StatusCode: status, Status: response.Error, SigninURL: response.SigninURL}
	}
	return api.StatusError{StatusCode: status, ErrorMessage: response.Error}
}

func ResponsesMiddleware(thinkingLookup ...ThinkingLookup) gin.HandlerFunc {
	return func(c *gin.Context) {
		requestCtx := c.Request.Context()
		if c.GetHeader("Content-Encoding") == "zstd" {
			reader, err := zstd.NewReader(c.Request.Body, zstd.WithDecoderMaxMemory(8<<20))
			if err != nil {
				c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "failed to decompress zstd body"))
				return
			}
			defer reader.Close()
			c.Request.Body = http.MaxBytesReader(c.Writer, io.NopCloser(reader), maxDecompressedBodySize)
			c.Request.Header.Del("Content-Encoding")
		}

		var req openai.ResponsesRequest
		if err := BindInferenceJSON(c, &req); err != nil {
			status := requestDecodeStatus(err)
			c.AbortWithStatusJSON(status, openai.NewError(status, err.Error()))
			return
		}

		thinking := modelThinking(thinkingLookup, req.Model, needsOpenAIThinking(req.Reasoning.Effort, req.Think))
		chatReq, err := openai.FromResponsesRequest(req, thinking)
		if err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
			return
		}

		// Clients can retain reasoning effort when switching to a non-thinking
		// model. Ignore that effort, but preserve explicit Ollama think overrides.
		if req.Think == nil {
			c.Set("relax_thinking", true)
		}

		// Check if client requested streaming (defaults to false)
		streamRequested := req.Stream != nil && *req.Stream

		// Pass streaming preference to the underlying chat request
		chatReq.Stream = &streamRequested
		req.ReleaseInputMessages()

		if err := writeChatBody(c, chatReq); err != nil {
			c.AbortWithStatusJSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}

		suffix := rand.Text()
		responseID := "resp_" + suffix
		itemID := "msg_" + suffix

		w := &ResponsesWriter{
			BaseWriter: BaseWriter{ResponseWriter: c.Writer},
			model:      req.Model,
			stream:     streamRequested,
			responseID: responseID,
			itemID:     itemID,
		}

		// Only the converter needs the request metadata during streaming.
		if streamRequested {
			w.converter = openai.NewResponsesStreamConverter(responseID, itemID, req.Model, req)
			c.Writer.Header().Set("Content-Type", "text/event-stream")
			c.Writer.Header().Set("Cache-Control", "no-cache")
			c.Writer.Header().Set("Connection", "keep-alive")
		} else {
			w.request = req
		}

		hasWebSearch := openai.HasWebSearchTool(req.Tools)
		slog.Debug("parsed Responses tools", "count", len(req.Tools), "web_search", hasWebSearch)
		if hasWebSearch {
			c.Writer = &WebSearchResponsesWriter{
				BaseWriter: BaseWriter{ResponseWriter: c.Writer},
				inner:      w,
				req:        w.request,
				chat:       chatReq,
				newContext: func() (context.Context, context.CancelFunc) {
					return context.WithTimeout(requestCtx, 5*time.Minute)
				},
			}
		} else {
			c.Writer = w
		}
		c.Next()
	}
}

// TranscriptionWriter returns one response after the full transcript is known.
type TranscriptionWriter struct {
	BaseWriter
	responseFormat string
}

func (w *TranscriptionWriter) Write(data []byte) (int, error) {
	if w.ResponseWriter.Status() != http.StatusOK {
		return w.writeError(data)
	}
	var response api.ChatResponse
	if err := json.Unmarshal(data, &response); err != nil {
		return 0, err
	}
	if err := w.WriteModelResponse(response); err != nil {
		return 0, err
	}
	return len(data), nil
}

func (w *TranscriptionWriter) WriteModelResponse(response api.ChatResponse) error {
	text := strings.TrimSpace(response.Message.Content)
	if w.responseFormat == "text" {
		w.Header().Set("Content-Type", "text/plain")
		n, err := w.ResponseWriter.WriteString(text)
		if err == nil && n != len(text) {
			return io.ErrShortWrite
		}
		return err
	}
	w.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w.ResponseWriter).Encode(openai.TranscriptionResponse{Text: text})
}

// Multipart parsing stops at the closing boundary, even if a buffered read
// also returned a transport or size error. Check the whole bounded request,
// including any legal MIME epilogue, before dispatching the transcription.
func parseTranscriptionForm(r *http.Request) error {
	if err := r.Context().Err(); err != nil {
		return err
	}
	original := r.Body
	if original == nil {
		return io.EOF
	}
	body := &streamio.Reader{Reader: original}
	r.Body = io.NopCloser(body)
	defer func() { r.Body = original }()
	// This threshold controls spilling to disk. Admission limits total bytes.
	if err := r.ParseMultipartForm(25 << 20); err != nil {
		return err
	}
	if _, err := io.Copy(io.Discard, body); err != nil {
		return err
	}
	return r.Context().Err()
}

// Admission may have cloned the HTTP request before multipart parsing. The
// original request's cleanup won't see temporary files created on the copy.
func readTranscriptionUpload(c *gin.Context) *openai.TranscriptionRequest {
	r := c.Request
	defer func() {
		if form := r.MultipartForm; form != nil {
			if err := form.RemoveAll(); err != nil {
				slog.Warn("failed to remove transcription upload", "error", err)
				return
			}
			r.MultipartForm = nil
		}
	}()
	if err := parseTranscriptionForm(r); err != nil {
		status := requestDecodeStatus(err)
		if errors.Is(err, multipart.ErrMessageTooLarge) {
			status = http.StatusRequestEntityTooLarge
		} else if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			status = 499
		}
		c.AbortWithStatusJSON(status, openai.NewError(status, "failed to parse multipart form: "+err.Error()))
		return nil
	}
	model := r.FormValue("model")
	if model == "" {
		c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "model is required"))
		return nil
	}
	file, header, err := r.FormFile("file")
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "file is required: "+err.Error()))
		return nil
	}
	defer file.Close()
	if header.Size == 0 {
		c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "audio file is empty"))
		return nil
	}
	// FileHeader.Size is the actual part length counted by the multipart reader.
	audioData := make([]byte, header.Size)
	if _, err := io.ReadFull(file, audioData); err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, "failed to read audio file"))
		return nil
	}
	return &openai.TranscriptionRequest{
		Model:          model,
		AudioData:      audioData,
		ResponseFormat: r.FormValue("response_format"),
		Language:       r.FormValue("language"),
		Prompt:         r.FormValue("prompt"),
	}
}

// TranscriptionMiddleware handles /v1/audio/transcriptions requests.
func TranscriptionMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		req := readTranscriptionUpload(c)
		if req == nil {
			return
		}
		chatReq, err := openai.FromTranscriptionRequest(*req)
		if err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
			return
		}

		size, err := writeChatBodySize(c, chatReq)
		if err != nil {
			c.AbortWithStatusJSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}

		c.Request.ContentLength = int64(size)
		c.Request.Header.Set("Content-Type", "application/json")

		w := &TranscriptionWriter{
			BaseWriter:     BaseWriter{ResponseWriter: c.Writer},
			responseFormat: req.ResponseFormat,
		}

		c.Writer = w
		c.Next()
	}
}
