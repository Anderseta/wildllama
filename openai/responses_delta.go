package openai

import (
	"strconv"

	"github.com/ollama/ollama/internal/jsontext"
)

// Keep the wire structs and map events as the reference encoding. Only
// borrowed deltas with bounded fields write into the stream buffer directly.
func (d *responsesTextDelta) AppendDeltaJSON(dst []byte) ([]byte, bool) {
	if len(d.Delta) > 256 || len(d.ItemID) > 128 {
		return dst, false
	}
	dst = strconv.AppendInt(append(dst, `{"content_index":`...), int64(d.ContentIndex), 10)
	dst = jsontext.AppendEscaped(append(dst, `,"delta":"`...), d.Delta)
	dst = jsontext.AppendEscaped(append(dst, `","item_id":"`...), d.ItemID)
	dst = strconv.AppendInt(append(dst, `","logprobs":[],"output_index":`...), int64(d.OutputIndex), 10)
	dst = strconv.AppendInt(append(dst, `,"sequence_number":`...), int64(d.SequenceNumber), 10)
	dst = jsontext.AppendEscaped(append(dst, `,"type":"`...), d.Type)
	return append(dst, '"', '}'), true
}

func (d *responsesReasoningDelta) AppendDeltaJSON(dst []byte) ([]byte, bool) {
	if len(d.Delta) > 256 || len(d.ItemID) > 128 {
		return dst, false
	}
	dst = jsontext.AppendEscaped(append(dst, `{"delta":"`...), d.Delta)
	dst = jsontext.AppendEscaped(append(dst, `","item_id":"`...), d.ItemID)
	dst = strconv.AppendInt(append(dst, `","output_index":`...), int64(d.OutputIndex), 10)
	dst = strconv.AppendInt(append(dst, `,"sequence_number":`...), int64(d.SequenceNumber), 10)
	dst = strconv.AppendInt(append(dst, `,"summary_index":`...), int64(d.SummaryIndex), 10)
	dst = jsontext.AppendEscaped(append(dst, `,"type":"`...), d.Type)
	return append(dst, '"', '}'), true
}
