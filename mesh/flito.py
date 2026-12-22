"""Batch-one CUDA inference for Apple's released FLiTo 4-step DMD-init weights.

The checkpoint only supplies data. No training code, downloaded Python modules,
torch.hub, pickle globals or user-supplied model/config paths are executed.
See NOTICE.md for model and implementation references.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def select(weights, prefix):
    return {key[len(prefix):]: value for key, value in weights.items() if key.startswith(prefix)}


def stage(weights, prefix="", dtype=torch.bfloat16):
    # Map only the current stage. Keep biases paired with their matrices, and
    # keep all normalization, position and Fourier data in the original FP32.
    result = {}
    for key, t in select(weights, prefix).items():
        short = key.removesuffix(".bias") + ".weight"
        matrix = key.endswith(".weight") and t.ndim >= 2
        bias = key.endswith(".bias") and weights[prefix + short].ndim >= 2
        result[key] = t.to("cuda", dtype if matrix or bias else torch.float32)
    return result


def linear(x, w, name):
    return F.linear(x, w[name + ".weight"], w.get(name + ".bias"))


def norm(x, w, name, eps=1e-6):
    return F.layer_norm(x.float(), (x.shape[-1],), w[name + ".weight"], w[name + ".bias"], eps)


def rms(x, w, name):
    return F.rms_norm(x.float(), (x.shape[-1],), w[name + ".scale"], 1e-8).to(x.dtype)


def fourier(x, freq, include=False):
    angles = (x.float().unsqueeze(-1) * freq).flatten(-2)
    parts = [angles.sin(), angles.cos()]
    return torch.cat(([x] if include else []) + parts, -1)


def sdpa(q, k, v, heads, mask=None):
    def split(x):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)
    # CUDA's fused attention does not materialize the full 8192 x 8192 matrix.
    out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
    return out.transpose(1, 2).reshape_as(q)


def image_tokens(rgba, ckpt, root):
    w = stage(load_file(root / "dinov2-reg-large.safetensors"))
    patch = stage(ckpt, "patch_encoder.")
    mean, std = rgba.new_tensor([[.485, .456, .406], [.229, .224, .225]]).view(2, 3, 1, 1)
    rgb = (rgba[:, :3] * rgba[:, 3:] - mean) / std

    def embed(img, params, key):
        return F.conv2d(img, params[key + ".weight"], params[key + ".bias"], stride=14).flatten(2).transpose(1, 2)

    x = embed(rgb, w, "embeddings.patch_embeddings.projection")
    x = torch.cat((w["embeddings.cls_token"], x), 1) + w["embeddings.position_embeddings"]
    x = torch.cat((x[:, :1], w["embeddings.register_tokens"], x[:, 1:]), 1)
    features = []
    for i in range(24):
        b = select(w, f"encoder.layer.{i}.")
        inp = norm(x, b, "norm1")
        q, k, v = (linear(inp, b, "attention.attention." + s) for s in ("query", "key", "value"))
        y = linear(sdpa(q, k, v, 16), b, "attention.output.dense")
        x = x + b["layer_scale1.lambda1"] * y
        y = linear(F.gelu(linear(norm(x, b, "norm2"), b, "mlp.fc1")), b, "mlp.fc2")
        x = x + b["layer_scale2.lambda1"] * y
        if i in (4, 11, 17, 23):
            features.append(x)
    dino = F.layer_norm(torch.cat(features, -1), (4096,))
    learned = embed(torch.cat((rgb, rgba[:, 3:]), 1), patch, "learnable_model")
    learned = torch.cat((patch["learnable_paddings"][None], learned), 1)
    return torch.cat((dino, learned), -1)


def key_value(y, w):
    k, v = linear(norm(y, w, "layernorm_kv", 1e-5), w, "linear_kv").chunk(2, -1)
    return rms(k, w, "rmsnorm_k"), v


def cross(x, kv, w, heads):
    q = linear(norm(x, w, "layernorm_q", 1e-5), w, "linear_q")
    return linear(sdpa(rms(q, w, "rmsnorm_q"), *kv, heads), w, "linear_out")


def attention(x, w, heads, windows=None):
    q, k, v = linear(x, w, "linear_qkv").chunk(3, -1)
    q, k = rms(q, w, "rmsnorm_q"), rms(k, w, "rmsnorm_k")
    y = sdpa(q, k, v, heads) if windows is None else windows(q, k, v, heads)
    return linear(y, w, "linear_out")


def gelu_mlp(x, w, key):
    return linear(F.gelu(linear(x, w, key + ".fc1"), approximate="tanh"), w, key + ".fc2")


def flow(cond, ckpt, seed, progress):
    w = stage(ckpt, "velocity_estimator_ema.module.")
    y = gelu_mlp(cond, w, "cond_embedder.y_proj")
    pos = linear(w["pos_mtx"], w, "pos_proj")
    # These projections depend only on the image. Compute them once for all
    # four Euler intervals, rather than four times per transformer block.
    blocks = []
    for i in range(28):
        b = select(w, f"blocks.{i}.")
        c = select(b, "cross_attn.")
        blocks.append((b, select(b, "attn."), c, key_value(y, c)))
    z = torch.randn(1, 8192, 32, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
    ts = torch.linspace(.0001, 1., 5, device="cuda")
    for j in range(4):
        progress(22 + j * 9, f"Gerando o volume · passo {j + 1} de 4")
        t = fourier(ts[j].view(1, 1), w["t_embedder.freq_bands"])
        t = linear(F.silu(linear(t, w, "t_proj.0")), w, "t_proj.2")
        t0 = linear(F.silu(t), w, "t0_proj.1").view(1, 6, -1)
        x = norm(linear(z, w, "z_proj"), w, "z_proj_ln") + pos
        for b, a, c, kv in blocks:
            s, r, g, u, p, h = (b["scale_shift_table"][None] + t0).chunk(6, 1)
            v = F.layer_norm(x, (1152,), eps=1e-6) * (1 + r) + s
            x = x + g * attention(v, a, 16)
            x = F.layer_norm(x + cross(x, kv, c, 16), (1152,), eps=1e-6)
            v = x * (1 + p) + u
            x = x + h * linear(F.silu(linear(v, b, "mlp.w1")) * linear(v, b, "mlp.w3"), b, "mlp.w2")
        mod = "final_layer.adaLN_modulation."
        shift, scale = linear(F.silu(linear(t, w, mod + "0")), w, mod + "2").chunk(2, -1)
        x = F.layer_norm(x, (1152,), eps=1e-6) * (1 + scale[:, None]) + shift[:, None]
        z = z + (ts[j + 1] - ts[j]) * linear(x, w, "final_layer.linear").float()
        torch.cuda.synchronize()
    return z * 1.6464 + .0661


def perceiver(x, z, weights, layers, heads, windows=None):
    for i in range(layers):
        block = select(weights, f"blocks.{i}.")
        tokens = linear(z, block, "kv_linear") if "kv_linear.weight" in block else z
        ca = select(block, "ca_layer.")
        x = x + cross(x, key_value(tokens, ca), ca, heads)

        def mlp(y, key):
            if key + ".fc1.weight" in block:
                return gelu_mlp(y, block, key)
            a, b = linear(y, block, key + ".w12").chunk(2, -1)
            return linear(F.silu(a) * b, block, key + ".w3")

        x = x + mlp(norm(x, block, "ca_ln"), "ca_mlp")
        for j in range(2):
            w = select(block, f"sa_layers.{j}.")
            x = x + attention(norm(x, block, f"ln1_layers.{j}"), w, heads, windows[j] if windows else None)
            x = x + mlp(norm(x, block, f"ln2_layers.{j}"), f"mlp_layers.{j}")
    return x


def voxel_tokens(z, w):
    axis = (torch.arange(16, device="cuda") + .5) / 8 - 1
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(1, -1, 3)
    pos = fourier(xyz, w["net.zyx_pos_encoder.freq_bands"], True)
    x = w["net.init_query"].reshape(1, -1, 512) + linear(pos, w, "net.init_query_linear")
    x = perceiver(x, linear(z, w, "input_linear"), select(w, "net.encoder."), 4, 8)
    x = linear(norm(x, w, "final_layer.norm_final"), w, "final_layer.linear")
    return x.reshape(1, 16, 16, 16, 8).movedim(-1, 1)


def occupancy(x, root):
    w = stage(load_file(root / "ss_dec_conv3d_16l8_fp16.safetensors"))

    def conv(a, name):
        return F.conv3d(a, w[name + ".weight"], w[name + ".bias"], padding=1)

    def act(a, name):
        return F.silu(norm(a.movedim(1, -1), w, name, 1e-5).to(a.dtype)).movedim(-1, 1)

    def residual(a, name):
        y = conv(act(a, name + "norm1"), name + "conv1")
        return a + conv(act(y, name + "norm2"), name + "conv2")

    x = conv(x, "input_layer")
    for i in range(2):
        x = residual(x, f"middle_block.{i}.")
    for i in range(8):
        name = f"blocks.{i}."
        if i in (2, 5):
            n = x.shape[2]
            y = conv(x, name + "conv").reshape(1, -1, 2, 2, 2, n, n, n)
            x = y.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(1, -1, 2*n, 2*n, 2*n)
        else:
            x = residual(x, name)
    return conv(act(x, "out_layer.0"), "out_layer.2")[0, 0].permute(2, 1, 0)


def load_apple(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
