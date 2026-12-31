package safetensors

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/buger/jsonparser"
)

// Safetensors and our packed writer emit dense headers with the same three
// fields. Avoid reflection and growing two slices per tensor on this layout.
// Other spellings, escaped Unicode, duplicates and syntax errors go through
// the general decoder, including its original diagnostics.
func compactHeader(data []byte) (map[string]TensorInfo, bool) {
	if len(data) < 4096 {
		return nil, false
	}
	hint := bytes.Count(data, []byte(`{"dtype":"`))
	if hint < 32 || !utf8.Valid(data) || bytes.Contains(data, []byte(`\u`)) || !json.Valid(data) {
		return nil, false
	}
	header := make(map[string]TensorInfo, min(hint, 4096))
	var names strings.Builder
	var rows []compactLayout
	var previousEnd int64
	ordered := true
	metadata := false
	err := jsonparser.ObjectEach(data, func(key, raw []byte, kind jsonparser.ValueType, _ int) error {
		if kind != jsonparser.Object {
			return jsonparser.MalformedObjectError
		}
		if string(key) == "__metadata__" {
			if metadata || json.Unmarshal(raw, &TensorInfo{}) != nil {
				return jsonparser.MalformedObjectError
			}
			metadata = true
			return nil
		}
		if len(rows) == 0 {
			rows = make([]compactLayout, 64)
		}
		info, ok := rows[0].parse(raw, &names)
		if !ok {
			return jsonparser.MalformedObjectError
		}
		rows = rows[1:]
		count := len(header)
		header[compactString(&names, key)] = info
		if len(header) == count {
			return jsonparser.MalformedObjectError
		}
		// Only skip sorting when the input already proves disjoint ranges.
		// The caller still checks shape, dtype, byte size and bounds.
		ordered = ordered && info.DataOffsets[0] >= previousEnd
		previousEnd = info.DataOffsets[1]
		return nil
	})
	if err != nil {
		return nil, false
	}
	return header, ordered
}

// Keep short names and dtypes in bounded immutable chunks. Neither the
// caller's header nor jsonparser's escaped-key scratch can be retained.
func compactString(buf *strings.Builder, s []byte) string {
	const chunk = 4096
	if len(s) > chunk {
		return string(s)
	}
	if buf.Cap()-buf.Len() < len(s) {
		buf.Reset()
		buf.Grow(chunk)
	}
	start := buf.Len()
	buf.Write(s)
	return buf.String()[start:]
}

type compactLayout struct {
	offsets [2]int64
	shape   [5]int32
}

func (row *compactLayout) parse(raw []byte, names *strings.Builder) (TensorInfo, bool) {
	raw, ok := bytes.CutPrefix(raw, []byte(`{"dtype":"`))
	if !ok {
		return TensorInfo{}, false
	}
	dtype, raw, ok := bytes.Cut(raw, []byte(`","shape":[`))
	if !ok || bytes.IndexByte(dtype, '\\') >= 0 || bytes.IndexByte(dtype, '"') >= 0 {
		return TensorInfo{}, false
	}
	dims, raw, ok := bytes.Cut(raw, []byte(`],"data_offsets":[`))
	if !ok {
		return TensorInfo{}, false
	}
	n := 0
	for len(dims) != 0 {
		first, rest, _ := bytes.Cut(dims, []byte(","))
		dim, err := strconv.ParseInt(string(first), 10, 32)
		if err != nil || n == len(row.shape) {
			return TensorInfo{}, false
		}
		row.shape[n] = int32(dim)
		n++
		dims = rest
	}
	raw, ok = bytes.CutSuffix(raw, []byte("]}"))
	if !ok {
		return TensorInfo{}, false
	}
	start, end, ok := bytes.Cut(raw, []byte(","))
	if !ok {
		return TensorInfo{}, false
	}
	var err error
	row.offsets[0], err = strconv.ParseInt(string(start), 10, 64)
	if err != nil {
		return TensorInfo{}, false
	}
	row.offsets[1], err = strconv.ParseInt(string(end), 10, 64)
	if err != nil {
		return TensorInfo{}, false
	}
	return TensorInfo{Dtype: compactString(names, dtype), Shape: row.shape[:n:n], DataOffsets: row.offsets[:]}, true
}
