// Package bitcos imports the pinned V1 release without loading third-party code.
// It only handles this architecture and its exact signed layout, not arbitrary
// safetensors. Verification of every content digest precedes conversion.
package bitcos

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/x448/float16"
)

const (
	Repository    = "TheSanchezian/Qwen4-35B-Bitcos-Ternary-Hybrid-Uncensored"
	Revision      = "752e80fd866f61464d6f280ba22d115b57760c70"
	TokenizerBlob = "sha256:15de1f950864ffa55ab2dcfe1da06addb69cff87e83538afed2165024d329e05"
	tokenizerHash = "61ee46f0b7c97f2af5705f7f9b1904c332c8594c66813ca024293d37cd955dfe"
	bc2           = 44
	bc4           = 45
)

//go:embed v1.json
var filesJSON []byte

type File struct {
	Path string
	Size int64
	Hash string
}

func Files() []File {
	var files []File
	if err := json.Unmarshal(filesJSON, &files); err != nil {
		panic(err)
	}
	return files
}

// Copy only the 11 tokenizer records, never the model's architecture,
// chat parameters, MTP or weights. Require the exact tested Qwen4 BPE.
func Tokenizer(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("BITCOS V1 precisa do vocabulário local do OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M. Instale-o antes de baixar o BITCOS")
	}
	defer f.Close()
	t := make([]byte, 10948332-3175)
	if _, err = f.ReadAt(t, 3175); err != nil {
		return nil, err
	}
	if fmt.Sprintf("%x", sha256.Sum256(t)) != tokenizerHash {
		return nil, fmt.Errorf("BITCOS: vocabulário de referência incompatível")
	}
	return t, nil
}

var le = binary.LittleEndian

type part struct {
	Dtype   string
	Shape   []int
	Offsets [2]int64 `json:"data_offsets"`
	file    string
	start   int64
}
type index map[string]part

func openIndex(paths map[string]string) (index, error) {
	idx := index{}
	for _, spec := range Files() {
		p := paths[spec.Path]
		f, err := os.Open(p)
		if err != nil {
			return nil, err
		}
		err = idx.addHeader(f, p, spec)
		f.Close()
		if err != nil {
			return nil, fmt.Errorf("BITCOS %s: %w", spec.Path, err)
		}
	}
	return idx, nil
}
func (idx index) addHeader(f io.Reader, p string, spec File) error {
	var n uint64
	if err := binary.Read(f, le, &n); err != nil {
		return err
	}
	if n < 2 || n > 1<<20 {
		return fmt.Errorf("invalid safetensors header size %d", n)
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(f, b); err != nil {
		return err
	}
	var data map[string]json.RawMessage
	if err := json.Unmarshal(b, &data); err != nil {
		return err
	}
	base := filepath.Base(spec.Path)
	prefix := ""
	if strings.HasPrefix(base, "layer_") {
		prefix = strings.TrimSuffix(base, ".safetensors") + "."
	}
	for key, raw := range data {
		if key == "__metadata__" {
			continue
		}
		var t part
		if err := json.Unmarshal(raw, &t); err != nil {
			return err
		}
		width := map[string]int64{"F16": 2, "BF16": 2, "I8": 1, "U8": 1, "I32": 4, "I64": 8}[t.Dtype]
		if width == 0 || len(t.Shape) == 0 {
			return fmt.Errorf("invalid type for %s", key)
		}
		for _, size := range t.Shape {
			if size <= 0 || int64(size) > spec.Size/width {
				return fmt.Errorf("invalid dimensions for %s", key)
			}
			width *= int64(size)
		}
		if t.Offsets[0] < 0 || t.Offsets[1] > spec.Size-int64(n)-8 || t.Offsets[1]-t.Offsets[0] != width {
			return fmt.Errorf("invalid byte span %s", key)
		}
		t.file = p
		t.start = int64(n) + 8 + t.Offsets[0]
		if _, ok := idx[prefix+key]; ok {
			return fmt.Errorf("duplicate tensor %s", key)
		}
		idx[prefix+key] = t
	}
	return nil
}

// The planner only retains tensor descriptors. Rows are read in bounded chunks.
// An internal failure unwinds the plan before it can publish a manifest.
type failure struct{ err error }

func fail(format string, a ...any) { panic(failure{fmt.Errorf("bitcos: "+format, a...)}) }
func check(err error) {
	if err != nil {
		panic(failure{err})
	}
}
func (idx index) require(k string, dtype string, count int) part {
	p, ok := idx[k]
	if !ok || p.Dtype != dtype {
		fail("missing or incompatible %s (%s)", k, dtype)
	}
	n := 1
	for _, s := range p.Shape {
		n *= s
	}
	if count >= 0 && n != count {
		fail("%s has %d elements, expected %d", k, n, count)
	}
	return p
}
func (p part) read(offset, n int) []byte {
	if offset < 0 || n < 0 || int64(offset+n) > p.Offsets[1]-p.Offsets[0] {
		fail("read out of tensor range")
	}
	f, err := os.Open(p.file)
	check(err)
	defer f.Close()
	buf := make([]byte, n)
	_, err = f.ReadAt(buf, p.start+int64(offset))
	check(err)
	return buf
}
func (p part) all() []byte { return p.read(0, int(p.Offsets[1]-p.Offsets[0])) }
func asFloat(p part, d []byte, i int) float32 {
	word := le.Uint16(d[i*2:])
	if p.Dtype == "BF16" {
		return math.Float32frombits(uint32(word) << 16)
	}
	return float16.Frombits(word).Float32()
}

type tensor struct {
	name  string
	kind  uint32
	dims  []int
	bytes int64
	write func()
}
type plan struct {
	ctx         context.Context
	idx         index
	meta        bytes.Buffer
	count       uint64
	tensors     []tensor
	out         io.Writer
	total, done int64
	progress    func(int64, int64)
}

func (p *plan) add(name string, kind uint32, dims []int, write func()) {
	n := int64(1)
	for _, d := range dims {
		n *= int64(d)
	}
	switch kind {
	case 0:
		n *= 4
	case 1, 30:
		n *= 2
	case 3:
		n = n / 32 * 20
	case 8:
		n = n / 32 * 34
	case bc2:
		n = n / 256 * 72
	case bc4:
		n = n / 256 * 144
	default:
		fail("unexpected type %d", kind)
	}
	p.tensors = append(p.tensors, tensor{name, kind, dims, n, write})
	p.total += (n + 31) &^ 31
}
func (p *plan) emit(d []byte) {
	check(p.ctx.Err())
	n, err := p.out.Write(d)
	check(err)
	if n != len(d) {
		check(io.ErrShortWrite)
	}
	p.done += int64(n)
	if p.progress != nil {
		p.progress(p.done, p.total)
	}
}
func pack(w io.Writer, x any)    { check(binary.Write(w, le, x)) }
func text(w io.Writer, s string) { pack(w, uint64(len(s))); _, err := io.WriteString(w, s); check(err) }
func (p *plan) kv(key string, v any) {
	p.count++
	out := &p.meta
	text(out, key)
	arr := func(k uint32, n int) { pack(out, uint32(9)); pack(out, k); pack(out, uint64(n)) }
	switch x := v.(type) {
	case string:
		pack(out, uint32(8))
		text(out, x)
		return
	case int:
		pack(out, uint32(4))
		v = uint32(x)
	case float32:
		pack(out, uint32(6))
	case []int32:
		arr(5, len(x))
	case []uint32:
		arr(4, len(x))
	case []uint64:
		arr(10, len(x))
	case []bool:
		arr(7, len(x))
	default:
		fail("bad GGUF key %s", key)
	}
	pack(out, v)
}
func (p *plan) header(tokenizer []byte) []byte {
	var h bytes.Buffer
	h.WriteString("GGUF")
	pack(&h, uint32(3))
	pack(&h, uint64(len(p.tensors)))
	pack(&h, p.count+11)
	h.Write(p.meta.Bytes())
	h.Write(tokenizer)
	off := int64(0)
	for _, t := range p.tensors {
		text(&h, t.name)
		pack(&h, uint32(len(t.dims)))
		for _, d := range t.dims {
			pack(&h, uint64(d))
		}
		pack(&h, t.kind)
		pack(&h, uint64(off))
		off += (t.bytes + 31) &^ 31
	}
	h.Write(make([]byte, (-h.Len())&31))
	return h.Bytes()
}

func Convert(ctx context.Context, files map[string]string, tokenizer []byte, out io.Writer, progress func(int64, int64)) (err error) {
	defer func() {
		if r := recover(); r != nil {
			if e, ok := r.(failure); ok {
				err = e.err
			} else {
				panic(r)
			}
		}
	}()
	if fmt.Sprintf("%x", sha256.Sum256(tokenizer)) != tokenizerHash {
		return fmt.Errorf("BITCOS tokenizer mismatch")
	}
	check(ctx.Err())
	idx, err := openIndex(files)
	if err != nil {
		return err
	}
	p := &plan{ctx: ctx, idx: idx, out: out, progress: progress}
	p.build()
	h := p.header(tokenizer)
	p.total += int64(len(h))
	p.emit(h)
	for _, t := range p.tensors {
		check(ctx.Err())
		start := p.done
		t.write()
		if p.done-start != t.bytes {
			fail("unexpected output size for %s", t.name)
		}
		if pad := (-t.bytes) & 31; pad != 0 {
			p.emit(make([]byte, pad))
		}
	}
	return nil
}
