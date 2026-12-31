package llm

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
)

// The local llama-server encodes the bytes of its float32 vector in native
// byte order. Older runners can still return a JSON array of numbers.
type nativeEmbeddingVector []float32

func (v *nativeEmbeddingVector) UnmarshalJSON(data []byte) error {
	if len(data) < 2 || data[0] != '"' || data[len(data)-1] != '"' {
		// encoding/json silently maps null to zero in a float slice.
		if bytes.Contains(data, []byte("null")) {
			return errors.New("null value in embedding")
		}
		return json.Unmarshal(data, (*[]float32)(v))
	}
	encoded := data[1 : len(data)-1]
	if bytes.IndexByte(encoded, '\\') >= 0 {
		var unescaped string
		if err := json.Unmarshal(data, &unescaped); err != nil {
			return err
		}
		// The base64 decoder ignores newlines. They cannot count toward
		// either the vector width or the block boundaries below.
		encoded = bytes.ReplaceAll([]byte(unescaped), []byte{'\n'}, nil)
		encoded = bytes.ReplaceAll(encoded, []byte{'\r'}, nil)
	}
	return v.decodeBase64(encoded)
}

func (v *nativeEmbeddingVector) decodeBase64(encoded []byte) error {
	size := base64.StdEncoding.DecodedLen(len(encoded))
	if bytes.HasSuffix(encoded, []byte("==")) {
		size -= 2
	} else if bytes.HasSuffix(encoded, []byte("=")) {
		size--
	}
	if len(encoded)%4 != 0 || size < 0 || size%4 != 0 {
		return errors.New("invalid byte length for float32 embedding")
	}
	values := make([]float32, size/4)
	// A whole block spans both base64 quanta and complete float32s. Only the
	// returned vector scales with the number of dimensions.
	var raw [768]byte
	offset := 0
	for len(encoded) > 0 {
		chars := min(len(encoded), len(raw)/3*4)
		n, err := base64.StdEncoding.Decode(raw[:], encoded[:chars])
		if err != nil {
			return err
		}
		encoded = encoded[chars:]
		if len(encoded) > 0 && n != len(raw) {
			return errors.New("invalid byte length for float32 embedding")
		}
		for i := range n / 4 {
			bits := binary.NativeEndian.Uint32(raw[4*i:])
			if bits&0x7f800000 == 0x7f800000 {
				return errors.New("non-finite float32 in embedding")
			}
			values[offset+i] = math.Float32frombits(bits)
		}
		offset += n / 4
	}
	*v = values
	return nil
}
