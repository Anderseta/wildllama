package bitcos

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"math/bits"
	"strings"
	"testing"
)

func TestPinnedRelease(t *testing.T) {
	files := Files()
	if len(files) != 85 {
		t.Fatal(len(files))
	}
	seen := map[string]bool{}
	for _, file := range files {
		h, err := hex.DecodeString(file.Hash)
		if err != nil || len(h) != sha256.Size || file.Size <= 0 || !strings.HasPrefix(file.Path, "weights/") || !strings.HasSuffix(file.Path, ".safetensors") || strings.Contains(file.Path, "..") || seen[file.Path] {
			t.Fatalf("unexpected release entry: %v", file)
		}
		seen[file.Path] = true
	}
}

func TestScatter(t *testing.T) {
	// Compare all mask/value combinations to a bit-at-a-time reference.
	for m := range 256 {
		for s := range 256 {
			got := scatter[m][s]
			for i := range 8 {
				want := uint16(0)
				if m&(1<<i) != 0 {
					want = 3
					if s&(1<<bits.OnesCount8(uint8(m&((1<<i)-1)))) != 0 {
						want = 1
					}
				}
				if (got>>(2*i))&3 != want {
					t.Fatalf("mask %x signs %x lane %d", m, s, i)
				}
			}
		}
	}
}

func TestMisalignedSignStream(t *testing.T) {
	var out [144]byte
	masks := bytes.Repeat([]byte{0x37, 0, 0x81, 0xf0}, 16)
	signs := bytes.Repeat([]byte{0x71, 0xc5}, 32)
	scales := []byte("abcdefghABCDEFGH")
	end := expandRow(out[:], masks, signs, scales, 5)
	bit := 5
	for i := range 512 {
		want := byte(0)
		if masks[i/8]&(1<<(i%8)) != 0 {
			want = 3
			if signs[bit/8]&(1<<(bit%8)) != 0 {
				want = 1
			}
			bit++
		}
		if out[i/256*72+i%256/4]>>(2*(i%4))&3 != want {
			t.Fatalf("code %d", i)
		}
	}
	if uint64(bit) != end || !bytes.Equal(out[64:72], scales[:8]) || !bytes.Equal(out[136:], scales[8:]) {
		t.Fatal(end, out)
	}
}

func TestEngramRow(t *testing.T) {
	var packed [64]byte
	for i := range packed {
		packed[i] = byte(i * 71)
	}
	var row [80]byte
	engramRow(row[:], packed[:], []byte{1, 2, 3, 4}, []byte{5, 6, 7, 8})
	for i := range 128 {
		block := row[20*(i/32):]
		if !bytes.Equal(block[:4], [][]byte{{1, 2, 5, 6}, {3, 4, 7, 8}}[i/64]) {
			t.Fatal(i)
		}
		if block[4+i%16]>>(4*((i/16)%2))&15 != packed[i/2]>>(4*(i%2))&15 {
			t.Fatalf("nibble %d", i)
		}
	}
}

func TestHeaderBoundsAndDuplicates(t *testing.T) {
	idx := index{}
	add := func(size int64) error {
		var b bytes.Buffer
		data := "{\"x\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]}}"
		pack(&b, uint64(len(data)))
		b.WriteString(data)
		return idx.addHeader(&b, "path", File{Path: "layer_00_test.safetensors", Size: size + int64(b.Len())})
	}
	if add(3) == nil || add(4) != nil || add(4) == nil {
		t.Fatal("invalid span or duplicate entry accepted")
	}
}

func TestReorder(t *testing.T) {
	for i := range 32 {
		if grouped(i, 1) != 2*(i%16)+i/16 {
			t.Fatal(i)
		}
		if rowIndex("linear_attn.in_proj_qkv.weight", 4096+i*128+31) != 4096+128*grouped(i, 1)+31 {
			t.Fatal(i)
		}
	}
}
