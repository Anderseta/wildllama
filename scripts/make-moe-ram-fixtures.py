"""Small deterministic GGUF fixtures for native memory-cache regression tests.

Shapes follow the loaders in the local llama.cpp b11845 checkout. These are
random test weights, not useful language models. No network downloads.
"""
from pathlib import Path
import argparse
import sys
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--native-source', type=Path, required=True, help='llama.cpp source tree containing gguf-py')
parser.add_argument('--output', type=Path, required=True, help='Explicit directory for small test models')
parser.add_argument('--qwen4-mtp', action='store_true', help='Create only a Qwen4 MoE trunk and two MTP sidecars')
parser.add_argument('--bitcos', action='store_true', help='Write a packed Qwen4 with embedded MTP and its F32 oracle')
parser.add_argument('--dense-control', action='store_true', help='Create a small dense Llama to check isolation of MoE settings')
args = parser.parse_args()
sys.path.insert(0, str(args.native_source / 'gguf-py'))
import numpy as np
import gguf

DEST = args.output
DEST.mkdir(parents=True, exist_ok=True)

def bitcos_expert(w, rng, key, rows, layer, oracle):
    # Alternate affine and signed blocks. Materialize the mathematical reference
    # independently, folding the orthogonal transform into the F32 weights.
    affine = layer in (0, 3)
    shape = (16, rows, 256)
    scales = rng.uniform(.001, .006, size=(*shape[:2], 4)).astype('<f2')
    if affine:
        vals = rng.integers(0, 16, size=shape, dtype=np.uint8)
        mins = (-7 * scales).astype('<f2')
        packed = np.concatenate([vals[..., ::2] | (vals[..., 1::2] << 4),
                                 scales.view('u1'), mins.view('u1')], axis=-1)
        kind = gguf.GGMLQuantizationType.BITCOS4
    else:
        vals = rng.integers(-1, 2, size=shape, dtype=np.int8)
        codes = vals.astype('u1') & 3
        packed = np.concatenate([sum(codes[..., i::4] << (2*i) for i in range(4)),
                                 scales.view('u1')], axis=-1)
        kind = gguf.GGMLQuantizationType.BITCOS2
        size = 64 if layer == 4 else 128
        signs = [1]*256 if layer == 4 else rng.choice([-1, 1], 256).tolist()
        if not oracle:
            w.add_array('bitcos.rotation.' + key, [size, *signs])
    if not oracle:
        w.add_tensor(key, packed, raw_dtype=kind)
        return
    weights = vals.astype('f4') * scales.repeat(64, axis=-1)
    if affine:
        weights += mins.repeat(64, axis=-1)
    else:
        stride = 1
        while stride < size:
            pair = weights.reshape(-1, 2, stride)
            left, right = pair[:, 0].copy(), pair[:, 1].copy()
            pair[:, 0], pair[:, 1] = left + right, left - right
            stride *= 2
        weights *= np.array(signs, dtype='f4') / np.sqrt(float(size))
    w.add_tensor(key, weights)


# The two drafts differ only at the last element of the output head.
# Their token embeddings are identical to the trunk in both cases.
def make_qwen4_mtp():
    for mode in (('bitcos', 'oracle') if args.bitcos else ('base', 'draft', 'different')):
        draft = mode != 'base'
        width = 256 if args.bitcos else 128
        hc = 2 * width
        w = gguf.GGUFWriter(str(DEST / ('qwen4-' + mode + '.gguf')), 'qwen4exp')
        w.add_name('test-qwen4')
        for k, v in [
            ('block_count', 4 + draft),
            ('context_length', 2048),
            ('embedding_length', width),
            ('attention.head_count', 2),
            ('attention.head_count_kv', 1),
            ('attention.key_length', 64),
            ('attention.value_length', 64),
            ('expert_count', 16),
            ('expert_used_count', 2),
            ('expert_feed_forward_length', width),
            ('expert_shared_feed_forward_length', width),
            ('ssm.conv_kernel', 4),
            ('ssm.state_size', 128),
            ('ssm.group_count', 1),
            ('ssm.time_step_rank', 2),
            ('ssm.inner_size', 256),
            ('full_attention_interval', 2),
            ('rope.dimension_count', 32),
            ('hyper_connection.count', 2),
            ('hyper_connection.low_rank', 32),
            ('attention.indexer.head_count', 2),
            ('attention.indexer.key_length', 64),
            ('attention.indexer.top_k', 128),
        ]:
            w.add_uint32('qwen4exp.' + k, v)
        if draft:
            w.add_uint32('qwen4exp.nextn_predict_layers', 1)
        w.add_array('qwen4exp.rope.dimension_sections', [8, 4, 4, 0])
        w.add_array('qwen4exp.attention.compress_ratios', [0, 4, 0, 4] + ([4] if draft else []))
        w.add_layer_norm_rms_eps(1e-06)
        w.add_rope_freq_base(1000000.0)
        w.add_tokenizer_model('llama')
        w.add_tokenizer_pre('default')
        w.add_token_list(['<unk>', '<s>', '</s>'] + [f'<0x{i:02X}>' for i in range(256)])
        w.add_token_scores([0.0] * 259)
        w.add_token_types([2, 3, 3] + [6] * 256)
        w.add_unk_token_id(0)
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)
        w.add_add_bos_token(True)
        w.add_add_eos_token(False)
        w.add_add_space_prefix(False)
        rng = np.random.default_rng(23)
        p = ''

        def add(name, *shape):
            v = rng.normal(0, 0.016, size=shape).astype(np.float32)
            if 'norm' in name:
                v += 1.0
            if name == 'ssm_a':
                v -= 1.0
            if mode == 'different' and name == 'output':
                v[-1, -1] += 1.0
            w.add_tensor(p + name + ('' if name in ['ssm_a', 'ssm_dt.bias'] else '.weight'), v)
        add('token_embd', 259, width)
        add('output', 259, width)
        if not draft or args.bitcos:
            add('output_hc_norm', hc)
            add('output_hc_down', 32, hc)
            add('output_hc_up', hc, 32)
        for i in range(5) if args.bitcos else ([4] if draft else range(4)):
            draft = i == 4
            p = 'blk.%s.' % i
            for n in ('hc_attn', 'hc_ffn'):
                add(n + '_down_inject', 34, hc)
                add(n + '_up', hc, 32)
                add(n + '_norm', hc)
            if i % 2 or draft:
                add('attn_q', 256, width)
                add('attn_k', 64, width)
                add('attn_v', 64, width)
                add('attn_output', width, 128)
                add('attn_q_norm', 64)
                add('attn_k_norm', 64)
                add('indexer.q_proj', 128, width)
                add('indexer.k_proj', 64, width)
                add('indexer.q_norm', 64)
                add('indexer.k_norm', 64)
            else:
                add('attn_qkv_gate', 768, width)
                add('ssm_conv1d', 512, 4)
                add('ssm_a', 2)
                add('ssm_dt.bias', 2)
                add('ssm_beta_alpha', 4, width)
                add('ssm_norm', 128)
                add('ssm_out', width, 256)
            add('ffn_gate_inp', 16, width)
            add('ffn_gate_inp_shexp', width)
            for n in ('gate', 'up', 'down'):
                if not args.bitcos:
                    add('ffn_' + n + '_exps', 16, 128, width)
                add('ffn_' + n + '_shexp', width, width)
            if args.bitcos:
                for name, rows in [('gate_up', 512), ('down', 256)]:
                    bitcos_expert(w, rng, p + 'ffn_' + name + '_exps.weight', rows, i, mode == 'oracle')
            if draft:
                add('nextn.eh_proj', width, hc)
                add('nextn.enorm', width)
                add('nextn.hnorm', hc)
                add('nextn.hc_head_norm', hc)
                add('nextn.hc_head_down', 32, hc)
                add('nextn.hc_head_up', hc, 32)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

if args.qwen4_mtp or args.bitcos:
    make_qwen4_mtp()
    sys.exit(0)

def make(arch, tied=False, dim=128, dense=False):
    label = arch + ('-tied' if tied else '') + ('-wide' if dim == 256 else '') + ('-dense' if dense else '')
    w = gguf.GGUFWriter(str(DEST / (label + '.gguf')), arch)
    w.add_name('cache-regression-' + label)
    w.add_context_length(256)
    w.add_embedding_length(dim)
    w.add_block_count(4)
    w.add_feed_forward_length(dim)
    w.add_head_count(4)
    w.add_head_count_kv(4 if arch == 'olmoe' else 2)
    w.add_key_length(dim // 4)
    w.add_value_length(dim // 4)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(dim // 4)
    w.add_layer_norm_rms_eps(1e-6)
    if not dense:
        w.add_expert_count(8)
        w.add_expert_used_count(2)
    if arch in ('qwen2moe', 'gpt-oss'):
        w.add_expert_feed_forward_length(dim)
    if arch == 'qwen2moe':
        w.add_expert_shared_feed_forward_length(dim)
    if arch == 'gpt-oss':
        w.add_sliding_window(64)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_tokenizer_model('llama')
    w.add_tokenizer_pre('default')
    w.add_token_list(['<unk>', '<s>', '</s>'] + [f'<0x{i:02X}>' for i in range(256)])
    w.add_token_scores([0.0] * 259)
    w.add_token_types([2, 3, 3] + [6] * 256)
    w.add_unk_token_id(0)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_add_bos_token(True)
    w.add_add_eos_token(False)
    w.add_add_space_prefix(False)
    rng = np.random.default_rng(123456)
    def tensor(name, *shape):
        values = rng.normal(0, 0.02, size=shape).astype(np.float32)
        if name.endswith('_norm.weight'):
            values += 1.0
        w.add_tensor(name, values)
    tensor('token_embd.weight', 259, dim)
    tensor('output_norm.weight', dim)
    if not tied:
        tensor('output.weight', 259, dim)
    for layer in range(4):
        p = f'blk.{layer}.'
        kv = dim if arch == 'olmoe' else dim // 2
        tensor(p + 'attn_norm.weight', dim)
        for name, width in [('q', dim), ('k', kv), ('v', kv)]:
            tensor(p + 'attn_' + name + '.weight', width, dim)
        tensor(p + 'attn_output.weight', dim, dim)
        if arch == 'olmoe':
            tensor(p + 'attn_q_norm.weight', dim)
            tensor(p + 'attn_k_norm.weight', dim)
        tensor(p + ('post_attention_norm.weight' if arch == 'gpt-oss' else 'ffn_norm.weight'), dim)
        if dense:
            for name in ('gate', 'up', 'down'):
                tensor(p + 'ffn_' + name + '.weight', dim, dim)
            continue
        tensor(p + 'ffn_gate_inp.weight', 8, dim)
        for name in ('gate', 'up', 'down'):
            tensor(p + 'ffn_' + name + '_exps.weight', 8, dim, dim)
            if arch == 'gpt-oss':
                tensor(p + 'ffn_' + name + '_exps.bias', 8, dim)
            if arch == 'qwen2moe':
                tensor(p + 'ffn_' + name + '_shexp.weight', dim, dim)
        if arch == 'qwen2moe':
            tensor(p + 'ffn_gate_inp_shexp.weight', dim)
        if arch == 'gpt-oss':
            tensor(p + 'attn_sinks.weight', 4)
            tensor(p + 'attn_output.bias', dim)
            tensor(p + 'ffn_gate_inp.bias', 8)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(label, flush=True)

if args.dense_control:
    make('llama', dense=True)
    sys.exit(0)

for architecture in ('llama', 'qwen2moe', 'olmoe', 'gpt-oss'):
    make(architecture)
make('llama', tied=True)
make('llama', tied=True, dim=256)
make('gpt-oss', dim=256)
