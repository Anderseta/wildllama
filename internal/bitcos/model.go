package bitcos

import (
	"fmt"
	"math"
)

// HF uses [key, repeat, channel]. GGML broadcasts [repeat, key, channel].
func grouped(i, width int) int {
	h := i / width
	return (h%16*2+h/16)*width + i%width
}
func rowIndex(name string, i int) int {
	switch name {
	case "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight", "linear_attn.A_log", "linear_attn.dt_bias":
		return grouped(i, 1)
	case "linear_attn.in_proj_z.weight":
		return grouped(i, 128)
	case "linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight":
		if i >= 4096 {
			return 4096 + grouped(i-4096, 128)
		}
	}
	return i
}
func (p *plan) vector(name, key string, n int, center bool, short string) {
	t := p.idx.require(key, p.idx[key].Dtype, n)
	if t.Dtype != "F16" && t.Dtype != "BF16" {
		fail("bad vector %s", key)
	}
	p.add(name, 0, []int{n}, func() {
		a := t.all()
		out := make([]byte, 4*n)
		for i := range n {
			v := asFloat(t, a, rowIndex(short, i))
			if center {
				v++
			}
			if short == "linear_attn.A_log" {
				v = -float32(math.Exp(float64(v)))
			}
			le.PutUint32(out[i*4:], math.Float32bits(v))
		}
		p.emit(out)
	})
}

type segment struct {
	key  string
	rows int
}

func (p *plan) matrix(name, prefix string, k int, parts ...segment) {
	rows := 0
	var kind uint32
	var emitters []func()
	for _, seg := range parts {
		key := prefix + seg.key
		rows += seg.rows
		if _, ok := p.idx[key+".codes_i8"]; ok {
			if kind != 0 && kind != 8 {
				fail("mixed formats in %s", name)
			}
			kind = 8
			q := p.idx.require(key+".codes_i8", "I8", k*seg.rows)
			d := p.idx.require(key+".scales", "F16", seg.rows)
			emitters = append(emitters, func() {
				const batch = 1024
				sd := d.all()
				stride := k / 32 * 34
				out := make([]byte, stride*batch)
				reordered := seg.key == "linear_attn.in_proj_z.weight" || seg.key == "linear_attn.in_proj_qkv.weight"
				var full []byte
				if reordered {
					full = q.all()
				}
				for i := 0; i < seg.rows; i += batch {
					n := min(batch, seg.rows-i)
					src, first := full, 0
					if !reordered {
						src, first = q.read(i*k, n*k), i
					}
					for j := range n {
						r := rowIndex(seg.key, i+j)
						v := src[(r-first)*k:][:k]
						row := out[j*stride:][:stride]
						for col := 0; col < k; col += 32 {
							off := col / 32 * 34
							from := col
							if seg.key == "linear_attn.out_proj.weight" {
								from = grouped(col, 128)
							}
							copy(row[off:off+2], sd[r*2:])
							copy(row[off+2:off+34], v[from:])
						}
					}
					p.emit(out[:n*stride])
				}
			})
			continue
		}
		t := p.idx.require(key, p.idx[key].Dtype, k*seg.rows)
		dtype := uint32(1)
		if t.Dtype == "BF16" {
			dtype = 30
		} else if t.Dtype != "F16" {
			fail("bad type %s", key)
		}
		if kind != 0 && kind != dtype {
			fail("mixed formats %s", name)
		}
		kind = dtype
		emitters = append(emitters, func() { p.emit(t.all()) })
	}
	p.add(name, kind, []int{k, rows}, func() {
		for _, emit := range emitters {
			emit()
		}
	})
}

func (p *plan) build() {
	p.metadata()
	const base = "model.language_model."
	p.matrix("token_embd.weight", base, 2048, segment{"embed_tokens.weight", 248320})
	p.matrix("output.weight", "", 2048, segment{"lm_head.weight", 248320})
	p.head("output_hc_", base)
	p.ple()
	for i := 0; i <= 40; i++ {
		src := fmt.Sprintf("%slayers.%d.", base, i)
		dst := fmt.Sprintf("blk.%d.", i)
		if i == 40 {
			src = "mtp.layers.0."
			p.head(dst+"nextn.hc_head_", "mtp.")
			p.vector(dst+"nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", 2048, true, "")
			p.vector(dst+"nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", 8192, true, "")
			e := p.idx.require("mtp.fc_embedding.weight", "BF16", 2048*2048)
			h := p.idx.require("mtp.fc_hidden.weight", "BF16", 2048*2048)
			p.add(dst+"nextn.eh_proj.weight", 30, []int{4096, 2048}, func() {
				a, b := e.all(), h.all()
				v := make([]byte, len(a)*2)
				for j := range 2048 {
					copy(v[j*8192:j*8192+4096], a[j*4096:])
					copy(v[j*8192+4096:(j+1)*8192], b[j*4096:])
				}
				p.emit(v)
			})
		}
		mat := func(out, key string, k, n int) { p.matrix(dst+out+".weight", src, k, segment{key + ".weight", n}) }
		norm := func(out, key string, n int) { p.vector(dst+out+".weight", src+key+".weight", n, true, "") }
		for _, attn := range []bool{true, false} {
			a, z := "mlp_hyper_connection.", "hc_ffn_"
			if attn {
				a, z = "attn_hyper_connection.", "hc_attn_"
			}
			norm(z+"norm", a+"hc_norm", 8192)
			mat(z+"up", a+"input_mix_weight_up", 256, 8192)
			p.matrix(dst+z+"down_inject.weight", src, 8192, segment{a + "input_mix_weight_down.weight", 256}, segment{a + "block_inject_weight.weight", 4})
		}
		mat("ffn_gate_inp", "mlp.gate", 2048, 256)
		p.vector(dst+"ffn_gate_inp_shexp.weight", src+"mlp.shared_expert_gate.weight", 2048, false, "")
		mat("ffn_down_shexp", "mlp.shared_expert.down_proj", 512, 2048)
		mat("ffn_gate_shexp", "mlp.shared_expert.gate_proj", 2048, 512)
		mat("ffn_up_shexp", "mlp.shared_expert.up_proj", 2048, 512)
		p.experts(i)
		if i == 1 {
			mat("ple_key", "ple.key_proj", 2048, 8192)
			mat("ple_value", "ple.value_proj", 2048, 2048)
			mat("ple_conv1d", "ple.conv1d", 4, 8192)
			for _, v := range []string{"key", "query", "conv"} {
				norm("ple_norm_"+v, "ple.norm_"+v, 8192)
			}
		}
		if i%4 == 3 || i == 40 {
			mat("attn_q", "self_attn.q_proj", 2048, 8192)
			mat("attn_k", "self_attn.k_proj", 2048, 512)
			mat("attn_v", "self_attn.v_proj", 2048, 512)
			mat("attn_output", "self_attn.o_proj", 4096, 2048)
			for _, v := range []string{"q", "k"} {
				norm("attn_"+v+"_norm", "self_attn."+v+"_norm", 256)
				norm("indexer."+v+"_norm", "self_attn.indexer."+v+"_layernorm", 128)
			}
			ik := src + "self_attn.indexer.index_qk_proj.weight"
			indexer := p.idx.require(ik, p.idx[ik].Dtype, 640*2048)
			kind := uint32(1)
			if indexer.Dtype == "BF16" {
				kind = 30
			}
			p.add(dst+"indexer.q_proj.weight", kind, []int{2048, 512}, func() { p.emit(indexer.read(0, 512*4096)) })
			p.add(dst+"indexer.k_proj.weight", kind, []int{2048, 128}, func() { p.emit(indexer.read(512*4096, 128*4096)) })
		} else {
			p.matrix(dst+"attn_qkv_gate.weight", src, 2048, segment{"linear_attn.in_proj_qkv.weight", 8192}, segment{"linear_attn.in_proj_z.weight", 4096})
			p.matrix(dst+"ssm_beta_alpha.weight", src, 2048, segment{"linear_attn.in_proj_b.weight", 32}, segment{"linear_attn.in_proj_a.weight", 32})
			mat("ssm_out", "linear_attn.out_proj", 4096, 2048)
			p.vector(dst+"ssm_a", src+"linear_attn.A_log", 32, false, "linear_attn.A_log")
			p.vector(dst+"ssm_dt.bias", src+"linear_attn.dt_bias", 32, false, "linear_attn.dt_bias")
			p.vector(dst+"ssm_norm.weight", src+"linear_attn.norm.weight", 128, false, "")
			t := p.idx.require(src+"linear_attn.conv1d.weight", "F16", 8192*4)
			p.add(dst+"ssm_conv1d.weight", 0, []int{4, 8192}, func() {
				a := t.all()
				out := make([]byte, 4*4*8192)
				for r := range 8192 {
					source := rowIndex("linear_attn.conv1d.weight", r)
					for j := range 4 {
						le.PutUint32(out[(r*4+j)*4:], math.Float32bits(asFloat(t, a, source*4+j)))
					}
				}
				p.emit(out)
			})
		}
	}
}
func (p *plan) head(dst, src string) {
	prefix := src + "hyper_connection_mixer."
	p.vector(dst+"norm.weight", prefix+"hc_norm.weight", 8192, true, "")
	p.matrix(dst+"down.weight", prefix, 8192, segment{"input_mix_weight_down.weight", 256})
	p.matrix(dst+"up.weight", prefix, 256, segment{"input_mix_weight_up.weight", 8192})
}

func (p *plan) metadata() {
	p.kv("general.architecture", "qwen4exp")
	p.kv("general.type", "model")
	p.kv("general.name", "Qwen4-35B Bitcos V1 Hybrid Ternary")
	p.kv("general.size_label", "35B-A3B")
	p.kv("general.license", "apache-2.0")
	p.kv("general.quantization_version", 2)
	p.kv("bitcos.repository", Repository)
	p.kv("bitcos.revision", Revision)
	p.kv("general.sampling.temp", float32(1))
	p.kv("general.sampling.top_p", float32(.95))
	p.kv("general.sampling.top_k", 20)
	set := func(k string, v any) { p.kv("qwen4exp."+k, v) }
	set("block_count", 41)
	set("nextn_predict_layers", 1)
	set("context_length", 1048576)
	set("embedding_length", 2048)
	set("attention.head_count", 16)
	set("attention.head_count_kv", 2)
	set("expert_count", 256)
	set("expert_used_count", 8)
	set("attention.key_length", 256)
	set("attention.value_length", 256)
	set("expert_feed_forward_length", 512)
	set("expert_shared_feed_forward_length", 512)
	set("ssm.conv_kernel", 4)
	set("ssm.state_size", 128)
	set("ssm.group_count", 16)
	set("ssm.time_step_rank", 32)
	set("ssm.inner_size", 4096)
	set("full_attention_interval", 4)
	set("rope.dimension_count", 64)
	set("hyper_connection.count", 4)
	set("hyper_connection.low_rank", 256)
	set("attention.indexer.head_count", 4)
	set("attention.indexer.key_length", 128)
	set("attention.indexer.top_k", 2048)
	set("ple.ngram_size", 3)
	set("ple.heads_per_ngram", 8)
	set("ple.conv_kernel", 4)
	set("ple.eos_token_id", 248044)
	set("ple.image_token_id", 248056)
	set("embedding_length_per_layer_input", 128)
	set("rope.dimension_sections", []uint32{11, 11, 10, 0})
	set("rope.freq_base", float32(10000000))
	set("attention.layer_norm_rms_epsilon", float32(1e-6))
	rec := make([]bool, 41)
	ratio := make([]uint32, 41)
	for i := range rec {
		rec[i] = i%4 != 3 && i != 40
		if !rec[i] {
			ratio[i] = 4
		}
	}
	set("attention.recurrent_layers", rec)
	set("attention.compress_ratios", ratio)
	set("ple.layers", []uint32{1})
	for _, a := range []struct {
		src, dst string
		n        int
	}{{"layer_multipliers", "layer_multipliers", 3}, {"ngram_heads_offsets", "head_offsets", 16}, {"ngram_heads_vocab_sizes", "head_vocab_sizes", 16}} {
		buf := p.idx.require("model.language_model.layers.1.ple.ple_embedding."+a.src, "I64", a.n).all()
		v := make([]uint64, a.n)
		for j := range v {
			v[j] = le.Uint64(buf[j*8:])
		}
		set("ple."+a.dst, v)
	}
}
