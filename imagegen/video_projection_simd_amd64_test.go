//go:build cgo && !purego

package imagegen

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"golang.org/x/sys/cpu"
)

// Unaligned planes with all 24 channels populated. This never loads the
// video runner or projects a real frame.
func miniMaxProjectionInput(stride int) []byte {
	data := make([]byte, 1+projectionHeader+stride*24*4)[1:]
	for i := 64; i < len(data); i += 4 {
		value := float32((i*127)%257-128) / 211
		binary.LittleEndian.PutUint32(data[i:], math.Float32bits(value))
	}
	return data
}

func TestMiniMaxProjectionCPUExact(t *testing.T) {
	if !cpu.X86.HasAVX2 {
		t.Skip("AVX2 unavailable")
	}
	for _, stride := range []int{79, 385, 48 * 36 * 12} {
		data := miniMaxProjectionInput(stride)
		for count := stride - 15; count <= stride; count++ {
			sse := bytes.Repeat([]byte{0xa7}, count*3+33)
			wide := bytes.Clone(sse)
			a := projectVideoBlocksCPU(sse[1:1+3*count], data, stride, false)
			b := projectVideoBlocksCPU(wide[1:1+3*count], data, stride, true)
			if a != count&^3 || b != a || !bytes.Equal(sse, wide) {
				t.Fatalf("RGB projection diverged for count=%d stride=%d", count, stride)
			}
		}
	}
}

func BenchmarkMiniMaxProjectionCPU(b *testing.B) {
	const stride = 48 * 36 * 12
	data := miniMaxProjectionInput(stride)
	dst := make([]byte, 3*stride)
	for _, wide := range []bool{false, true} {
		if wide && !cpu.X86.HasAVX2 {
			continue
		}
		name := "SSE2"
		if wide {
			name = "AVX2"
		}
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				projectVideoBlocksCPU(dst, data, stride, wide)
			}
		})
	}
}
