package streamio

import "io"

// BufferedBody carries a complete request already checked for transport
// errors or freshly serialized by an adapter. Inspection does not consume
// it. The final reader releases the bytes before a long inference starts.
type BufferedBody struct {
	data []byte
}

func NewBufferedBody(data []byte) *BufferedBody {
	return &BufferedBody{data: data}
}

func (b *BufferedBody) Bytes() []byte { return b.data }

// Take transfers the remaining bytes to a single consumer.
func (b *BufferedBody) Take() []byte {
	data := b.data
	b.data = nil
	return data
}

func (b *BufferedBody) Read(p []byte) (int, error) {
	if len(b.data) == 0 {
		return 0, io.EOF
	}
	n := copy(p, b.data)
	if n == len(b.data) {
		b.data = nil
	} else {
		b.data = b.data[n:]
	}
	return n, nil
}

func (*BufferedBody) Close() error { return nil }
