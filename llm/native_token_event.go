package llm

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/buger/jsonparser"
)

// nativeReplyString handles a single string field from a complete local HTTP
// reply. Decode escaped code directly into the result string, without a second
// frame-sized scratch copy. Preserve the input for encoding/json on Unicode
// escapes, invalid UTF-8, extra fields (including errors) or other layouts.
func nativeReplyString(body []byte, prefix string) (string, bool) {
	raw, ok := bytes.CutPrefix(body, []byte(prefix))
	if !ok {
		return "", false
	}
	raw, ok = bytes.CutSuffix(raw, []byte(`"}`))
	if !ok {
		return "", false
	}
	return nativeReplyText(raw)
}

// raw excludes the enclosing quotes. The returned text must outlive the
// response buffer, which can be released immediately after decoding.
func nativeReplyText(raw []byte) (string, bool) {
	if !utf8.Valid(raw) {
		return "", false
	}
	// Long prose commonly has no escapes. Check the JSON delimiters and
	// controls in blocks before copying it into the caller's string.
	if len(raw) >= 4096 && bytes.IndexByte(raw, '\\') < 0 {
		if bytes.IndexByte(raw, '"') >= 0 || hasJSONControl(raw) {
			return "", false
		}
		return string(raw), true
	}
	var out strings.Builder
	start := 0
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		if c < ' ' || c == '"' {
			return "", false
		}
		if c != '\\' {
			continue
		}
		if i+1 == len(raw) {
			return "", false
		}
		decoded := nativeSimpleEscapes[raw[i+1]]
		if decoded == 0 {
			return "", false
		}
		if start == 0 {
			out.Grow(len(raw))
		}
		out.Write(raw[start:i])
		out.WriteByte(decoded)
		i++
		start = i + 1
	}
	if start == 0 {
		return string(raw), true
	}
	out.Write(raw[start:])
	return out.String(), true
}

func hasJSONControl(raw []byte) bool {
	for len(raw) >= 8 {
		// Subtracting a space sets the high bit of the first byte below
		// 0x20. Ignore original high bits (UTF-8). A borrow to the next
		// byte is possible only when a control has already been found.
		x := binary.LittleEndian.Uint64(raw)
		if (x-0x2020202020202020)&^x&0x8080808080808080 != 0 {
			return true
		}
		raw = raw[8:]
	}
	for _, c := range raw {
		if c < ' ' {
			return true
		}
	}
	return false
}

var nativeSimpleEscapes = [256]byte{
	'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t',
}

type nativeChatEvent struct {
	llamaServerChatResponse
	text     nativeTokenText
	metadata []byte
	// Tool continuations are consumed by the accumulator before the next
	// frame. Only the assembled calls can reach a callback.
	tool      [1]nativeToolCallDelta
	toolIndex int
}

type nativeCompletionEvent struct {
	llamaServerCompletionResponse
	text nativeTokenText
}

// Callbacks can outlive both the scanner's buffer and this request. Store
// small tokens in bounded, append-only blocks; never recycle published bytes.
type nativeTokenText struct {
	strings.Builder
	scratch [128]byte
	scores  *nativeScoreScratch
}

// convertLogprobs copies the row and numbers into the callback's result.
// Only the strings and vocabulary bytes must outlive the next event.
// Allocate this scratch once, and only for streams that include scores.
type nativeScoreScratch struct {
	row    [21]llamaServerTokenProb
	values [21]float64
}

func (t *nativeTokenText) copyToken(text []byte) string {
	const block = 1024
	if len(text) <= 1 || len(text) > block/2 {
		return string(text)
	}
	if t.Cap()-t.Len() < len(text) {
		t.Reset()
		t.Grow(block)
	}
	start := t.Len()
	t.Write(text)
	return t.String()[start:]
}

// The native server repeats the same envelope for every ordinary text token.
// Match the entire compact form emitted by server_task_result_cmpl_partial.
// Leave Unicode escapes, extra fields (including errors), tool headers,
// progress, terminal events and other runner versions to encoding/json.
type nativeTokenFrame []byte

func (f *nativeTokenFrame) take(literal string) bool {
	rest, ok := bytes.CutPrefix(*f, []byte(literal))
	*f = rest
	return ok
}

// Only unsigned decimal integers appear in the unused counters and IDs.
func (f *nativeTokenFrame) number() bool {
	n := compactDigitRun(*f)
	if n == 0 || n > 1 && (*f)[0] == '0' {
		return false
	}
	*f = (*f)[n:]
	return true
}

// A non-nil slice, even when empty, is a complete JSON string.
// Only payload fields accept escapes (when supplied with scratch).
func (f *nativeTokenFrame) text(scratch []byte) []byte {
	if !f.take(`"`) {
		return nil
	}
	var highBits byte
	for i, b := range *f {
		if b < ' ' || b == '\\' {
			if b == '\\' && scratch != nil {
				return f.escapedText(i, scratch)
			}
			return nil
		}
		if b == '"' {
			text := (*f)[:i]
			// The repeated ID, model and fingerprint are usually ASCII.
			if highBits >= utf8.RuneSelf && !utf8.Valid(text) {
				return nil
			}
			*f = (*f)[i+1:]
			return text
		}
		highBits |= b
	}
	return nil
}

// Source code frequently arrives as newline, quote and indentation tokens.
// Keep the common unescaped path unchanged. Unescape only bounded fragments
// into caller scratch, never into a scanner buffer or published token block.
func (f *nativeTokenFrame) escapedText(first int, scratch []byte) []byte {
	// Preserve encoding/json handling of surrogate pairs and invalid UTF-8.
	raw := *f
	for i := first; i < len(raw) && i <= len(scratch); i++ {
		switch raw[i] {
		case '\\':
			i++
			if i >= len(raw) || raw[i] == 'u' {
				return nil
			}
		case '"':
			if !utf8.Valid(raw[:i]) {
				return nil
			}
			text, err := jsonparser.Unescape(raw[:i], scratch)
			if err != nil {
				return nil
			}
			*f = raw[i+1:]
			return text
		default:
			if raw[i] < ' ' {
				return nil
			}
		}
	}
	return nil
}

// probs_vector_to_json sends one sampled token and a flat list of alternatives
// per partial event. Size both arrays once. The count is only a sizing hint:
// check every field and delimiter before publishing any of the row.
func (f *nativeTokenFrame) logprobRow(text *nativeTokenText) []llamaServerTokenProb {
	n := bytes.Count(*f, []byte(`{"id":`))
	if n < 2 || n > 21 || !f.take("[") {
		return nil
	}
	if text.scores == nil {
		text.scores = new(nativeScoreScratch)
	}
	row := text.scores.row[:n:n]
	scores := text.scores.values[:n]
	// Typical candidates are one or two bytes. Each slice has a separate
	// capacity boundary so appending to one token cannot change another.
	storage := make([]int, 0, 2*n)
	if !f.logprobToken(&row[0], &scores[0], ',', text, &storage) || !f.take(`,"top_logprobs":[`) {
		return nil
	}
	for i := 1; i < n; i++ {
		if (i > 1 && !f.take(",")) || !f.logprobToken(&row[i], &scores[i], '}', text, &storage) || !f.take("}") {
			return nil
		}
	}
	if !f.take("]}]") {
		return nil
	}
	row[0].TopLogprobs = row[1:]
	return row[:1:1]
}

func (f *nativeTokenFrame) logprobToken(dst *llamaServerTokenProb, score *float64, delim byte, text *nativeTokenText, storage *[]int) bool {
	if !f.take(`{"id":`) || !f.number() || !f.take(`,"token":`) {
		return false
	}
	var scratch [128]byte
	label := f.text(scratch[:])
	if label == nil || !f.take(`,"bytes":`) {
		return false
	}
	// A token may be only part of a UTF-8 character. Its vocabulary bytes
	// must be owned by the callback and can differ from its display label.
	end := bytes.IndexByte(*f, ']')
	if end < 0 {
		return false
	}
	space := *storage
	if end > 4*cap(space) {
		// A byte uses at most three digits and a separator. Size an
		// outlier exactly rather than repeatedly growing the shared tail.
		space = nil
	}
	raw, _, ok := readCompactTokenIDsInto((*f)[:end+1], false, 1, space)
	*f = (*f)[end+1:]
	if !ok || !f.take(`,"logprob":`) {
		return false
	}
	end = bytes.IndexByte(*f, delim)
	// ParseFloat also accepts non-JSON forms such as NaN and hexadecimal.
	if end < 1 || end > 32 || !validNativeScore((*f)[:end]) {
		return false
	}
	value, err := strconv.ParseFloat(string((*f)[:end]), 64)
	if err != nil {
		return false
	}
	*f = (*f)[end:]
	*score = value
	if space != nil {
		*storage = raw[len(raw):]
	}
	*dst = llamaServerTokenProb{Token: text.copyToken(label), Bytes: raw[:len(raw):len(raw)], Logprob: score}
	return true
}

// Fast validation for ordinary decimals. Leave exponents and other unusual
// forms to the standard JSON scanner. ParseFloat still does all rounding.
func validNativeScore(raw []byte) bool {
	if len(raw) == 0 {
		return false
	}
	digits := raw
	if raw[0] == '-' {
		digits = raw[1:]
	}
	i := 0
	for i < len(digits) && digits[i]-'0' < 10 {
		i++
	}
	if i == 0 || i > 1 && digits[0] == '0' {
		return false
	}
	if i < len(digits) && digits[i] == '.' {
		i++
		if i == len(digits) || digits[i]-'0' >= 10 {
			return false
		}
		for i < len(digits) && digits[i]-'0' < 10 {
			i++
		}
	}
	return i == len(digits) || json.Valid(raw)
}

func (r *nativeCompletionEvent) DecodeCompactEvent(event []byte) bool {
	f := nativeTokenFrame(event)
	if len(f) > llamaServerStreamInitialBufferSize {
		return false
	}
	if !f.take(`{"index":0,"content":`) {
		// If response_fields also filters partial events, accept only
		// a complete, nonterminal content projection.
		if !f.take(`{"content":`) {
			return false
		}
		text := f.text(r.text.scratch[:])
		if text == nil || !f.take(`,"stop":false}`) || len(f) != 0 {
			return false
		}
		r.Content = r.text.copyToken(text)
		return true
	}
	text := f.text(r.text.scratch[:])
	if text == nil || !f.take(`,"tokens":[`) || !f.number() ||
		!f.take(`],"stop":false,"id_slot":`) || !f.number() ||
		!f.take(`,"tokens_predicted":`) || !f.number() ||
		!f.take(`,"tokens_evaluated":`) || !f.number() {
		return false
	}
	var probs []llamaServerTokenProb
	if f.take(`,"completion_probabilities":`) {
		if probs = f.logprobRow(&r.text); probs == nil {
			return false
		}
	}
	if !f.take("}") || len(f) != 0 {
		return false
	}
	r.CompletionProbabilities = probs
	r.Content = r.text.copyToken(text)
	return true
}

func (r *nativeChatEvent) DecodeCompactEvent(event []byte) bool {
	f := nativeTokenFrame(event)
	if len(f) > llamaServerStreamInitialBufferSize || !f.take(`{"choices":[{"finish_reason":null,"index":0,"delta":{`) {
		return false
	}
	content := f.take(`"content":`)
	thinking := !content && f.take(`"reasoning_content":`)
	toolIndex := -1
	if !content && !thinking {
		// server_chat_msg_diff_to_json_oaicompat emits just the index
		// and arguments for each token following the function header.
		if !f.take(`"tool_calls":[{"index":`) {
			return false
		}
		start := f
		if !f.number() || len(start)-len(f) > 9 {
			return false // larger indices need encoding/json's overflow checks
		}
		toolIndex = 0
		for _, digit := range start[:len(start)-len(f)] {
			toolIndex = toolIndex*10 + int(digit-'0')
		}
		if !f.take(`,"function":{"arguments":`) {
			return false
		}
	}
	text := f.text(r.text.scratch[:])
	if text == nil || toolIndex >= 0 && !f.take(`}}]`) {
		return false
	}
	var probs []llamaServerTokenProb
	// Plain text, reasoning and tool fragments usually match the cached
	// metadata suffix. Inspect the optional scores only on a miss.
	if !r.validMetadata(f) {
		if !f.take(`},"logprobs":{"content":`) {
			return false
		}
		if probs = f.logprobRow(&r.text); probs == nil || !r.validMetadata(f) {
			return false
		}
	}
	r.Choices = append(r.Choices[:0], llamaServerChatChoice{})
	if probs != nil {
		r.Choices[0].Logprobs.Content = probs
	}
	if toolIndex >= 0 {
		r.toolIndex = toolIndex
		r.tool[0] = nativeToolCallDelta{Index: &r.toolIndex}
		// Only the complete call reaches a callback. Let the accumulator
		// copy this fragment directly from the scanner or unescape scratch.
		r.tool[0].Function.Arguments.fragment = text
		r.Choices[0].Delta.ToolCalls = r.tool[:]
	} else if thinking {
		r.Choices[0].Delta.ReasoningContent = r.text.copyToken(text)
	} else {
		r.Choices[0].Delta.Content = r.text.copyToken(text)
	}
	return true
}

// A stream usually repeats the same timestamp, ID, model and fingerprint
// after every delta. Remember only an exact, fully validated suffix. Copy it
// before the scanner reuses the line, and never retain unusually large IDs.
func (r *nativeChatEvent) validMetadata(f nativeTokenFrame) bool {
	if len(r.metadata) != 0 && bytes.Equal(r.metadata, f) {
		return true
	}
	wire := f
	if !f.take(`}}],"created":`) || !f.number() ||
		!f.take(`,"id":`) || f.text(nil) == nil ||
		!f.take(`,"model":`) || f.text(nil) == nil ||
		!f.take(`,"system_fingerprint":`) || f.text(nil) == nil ||
		!f.take(`,"object":"chat.completion.chunk"}`) || len(f) != 0 {
		return false
	}
	if len(wire) <= 512 {
		r.metadata = append(r.metadata[:0], wire...)
	}
	return true
}
