package bitcos

import (
	"fmt"
	"math/bits"
)

// Indexed by one bitmap byte and the next eight sign bits. Codes use zero,
// positive one, or negative one, least significant lane first.
var scatter = func() (table [256][256]uint16) {
	for mask := range 256 {
		for signs := range 256 {
			v := signs
			for i := range 8 {
				if mask&(1<<i) != 0 {
					table[mask][signs] |= uint16(3-2*(v&1)) << (2 * i)
					v >>= 1
				}
			}
		}
	}
	return
}()

func expandRow(out, mask, sw, scales []byte, bit uint64) uint64 {
	for b := range len(mask) / 32 {
		block := out[b*72:][:72]
		for j, m := range mask[b*32:][:32] {
			if m == 0 {
				le.PutUint16(block[j*2:], 0)
				continue
			}
			n := uint64(bits.OnesCount8(m))
			if bit+n > uint64(len(sw))*8 {
				fail("truncated ternary signs")
			}
			i := bit >> 3
			v := uint16(sw[i])
			if i+1 < uint64(len(sw)) {
				v |= uint16(sw[i+1]) << 8
			}
			le.PutUint16(block[j*2:], scatter[m][byte(v>>(bit&7))])
			bit += n
		}
		copy(block[64:], scales[b*8:][:8])
	}
	return bit
}
func (p *plan) experts(layer int) {
	prefix := fmt.Sprintf("blk.%d.ffn_", layer)
	stem := fmt.Sprintf("layer_%02d_", layer)
	for _, down := range []bool{false, true} {
		proj, k, n := "gate_up", 2048, 1024
		if down {
			proj, k, n = "down", 512, 2048
		}
		name := prefix + proj + "_exps.weight"
		rows := 256 * n
		a := stem + "int4_g64." + proj
		if _, ok := p.idx[a+"_q4"]; ok {
			q := p.idx.require(a+"_q4", "U8", rows*k/2)
			d := p.idx.require(a+"_s", "F16", rows*k/64)
			m := p.idx.require(a+"_min", "F16", rows*k/64)
			p.add(name, bc4, []int{k, n, 256}, func() {
				const chunk = 32768
				count := rows * k / 256
				out := make([]byte, chunk*144)
				for i := 0; i < count; i += chunk {
					cnt := min(chunk, count-i)
					codes := q.read(i*128, cnt*128)
					sd := d.read(i*8, cnt*8)
					mins := m.read(i*8, cnt*8)
					for j := range cnt {
						b := out[j*144:][:144]
						copy(b[:128], codes[j*128:])
						copy(b[128:136], sd[j*8:])
						copy(b[136:], mins[j*8:])
					}
					p.emit(out[:cnt*144])
				}
			})
			continue
		}
		a = stem + proj + "_proj_bitcos_g64."
		signs := make([]int32, 1+k)
		if layer == 40 {
			a = "mtp.layers.0.mlp.experts." + proj + "_proj."
			signs[0] = 64
			for i := range k {
				signs[i+1] = 1
			}
		} else {
			r := p.idx.require(a+"signrot", "F16", k)
			sign := r.all()
			signs[0] = 128
			for i := range k {
				v := asFloat(r, sign, i)
				if v != 1 && v != -1 {
					fail("unexpected sign rotation in %s", name)
				}
				signs[i+1] = int32(v)
			}
		}
		p.kv("bitcos.rotation."+name, signs)
		bm := p.idx.require(a+"bm", "U8", rows*k/8)
		sw := p.idx.require(a+"sw", "U8", -1)
		ro := p.idx.require(a+"ro", "I32", rows)
		d := p.idx.require(a+"d", "F16", rows*k/64)
		p.add(name, bc2, []int{k, n, 256}, func() {
			signs, offsets := sw.all(), ro.all()
			const chunk = 8192
			stride := k / 256 * 72
			buf := make([]byte, chunk*stride)
			for i := 0; i < rows; i += chunk {
				cnt := min(chunk, rows-i)
				masks, sc := bm.read(i*k/8, cnt*k/8), d.read(i*k/32, cnt*k/32)
				for j := range cnt {
					bit := le.Uint32(offsets[(i+j)*4:])
					expandRow(buf[j*stride:], masks[j*k/8:][:k/8], signs, sc[j*k/32:], uint64(bit))
				}
				p.emit(buf[:cnt*stride])
			}
		})
	}
}

// The table is gathered by the existing CPU PLE implementation. Preserve the
// exact affine parameters by duplicating each g64 pair for two Q4_1 blocks.
func engramRow(out, q, d, m []byte) {
	for j := range 4 {
		b := out[j*20:][:20]
		copy(b[:2], d[j/2*2:])
		copy(b[2:4], m[j/2*2:])
		v := q[j*16:][:16]
		for i := range 8 {
			b[4+2*i] = v[i]&15 | (v[i+8] << 4)
			b[5+2*i] = v[i]>>4 | v[i+8]&240
		}
	}
}
func (p *plan) ple() {
	const rows = 1250028
	const count = 128
	type shard struct{ codes, d, m part }
	shards := make([]shard, count)
	for i := range count {
		prefix := fmt.Sprintf("shard_%d.", i)
		shards[i] = shard{p.idx.require(prefix+"codes", "U8", rows*64), p.idx.require(prefix+"scales", "F16", rows*2), p.idx.require(prefix+"mins", "F16", rows*2)}
	}
	p.add("per_layer_token_embd.weight", 3, []int{128, rows * count}, func() {
		const batch = 65536
		buf := make([]byte, batch*80)
		for _, s := range shards {
			for i := 0; i < rows; i += batch {
				n := min(rows-i, batch)
				q, d, m := s.codes.read(64*i, 64*n), s.d.read(4*i, 4*n), s.m.read(4*i, 4*n)
				for j := range n {
					engramRow(buf[j*80:], q[j*64:], d[j*4:], m[j*4:])
				}
				p.emit(buf[:n*80])
			}
		}
	})
}
