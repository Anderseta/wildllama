"""Localized shape / appearance decoders for the 4-step model."""

import torch
import torch.nn.functional as F

from flito import fourier, linear, norm, perceiver, sdpa, select, stage


def windows(cells, shift):
    """Group occupied voxels by their 8³ window, reusing the same map in all six blocks."""
    x, y, z = ((cells + shift) // 8).unbind(-1)
    key = x * 81 + y * 9 + z
    order = key.argsort(stable=True)
    _, counts = torch.unique_consecutive(key[order], return_counts=True)
    starts = counts.cumsum(0) - counts
    groups, reverse, base, previous = [], torch.empty_like(key), 0, 0
    for width in (32, 64, 128, 256, 512):
        active = (counts > previous) & (counts <= width)
        lengths = counts[active]
        previous = width
        if not len(lengths):
            continue
        columns = torch.arange(width, device=key.device)
        valid = columns[None] < lengths[:, None]
        padded = (starts[active, None] + columns[None]).masked_fill_(~valid, 0)
        ids = order[padded]
        reverse[ids[valid]] = torch.where(valid.flatten())[0] + base
        groups.append((ids.flatten(), valid[:, None, None, :], width))
        base += ids.numel()

    def attend(q, k, v, heads):
        chunks = []
        for ids, mask, width in groups:
            def gather(a):
                return a[0].index_select(0, ids).reshape(-1, width, a.shape[-1])
            chunks.append(sdpa(gather(q), gather(k), gather(v), heads, mask).flatten(0, 1))
        return torch.cat(chunks, 0).index_select(0, reverse)[None]
    return attend


def readout(x, w, key, stride=None, keep=None):
    a, b = linear(norm(x, w, key + ".0"), w, key + ".1.w12").chunk(2, -1)
    y = linear(F.silu(a) * b, w, key + ".1.w3")
    y = norm(y, w, key + ".2.norm_final")
    out = key + ".2.linear"
    if stride is None:
        return linear(y, w, out)
    # The surface only needs the Gaussian centers, opacity and DC color.
    # Avoid producing unused rotation, scale and directional SH coefficients.
    def part(t):
        return t.unflatten(0, (-1, stride))[:, :keep].flatten(0, 1)
    return F.linear(y, part(w[out + ".weight"]), part(w[out + ".bias"])).float().reshape(-1, 64, keep)


def decode(z, cells, w, heads):
    xyz = (cells.float() + .5) / 32 - 1
    x = fourier(xyz, w["xyz_encoding.freq_bands"], True)
    x = readout(linear(x, w, "point_linear"), w, "point_mlp")
    groups = [windows(cells, shift) for shift in (0, 4)]
    return perceiver(x[None], z, select(w, "perceiver."), 6, heads, groups)[0]


def gaussians(z, cells, ckpt):
    w = stage(ckpt, "pretrained_tokenizer.gs_decoder.")
    query = decode(z, cells, w, 8)
    offset = readout(query, w, "gs_output_shape_mlp", 10, 3)
    color = readout(query, w, "gs_output_color_mlp", 49, 4)
    xyz = ((cells.float() + .5) / 32 - 1)[:, None] + (offset.sigmoid() * 2 - 1) * .05
    opacity = (color[..., 0] + .1).sigmoid()
    rgb = (.5 + .28209479177387814 * color[..., 1:]).clamp_(0, 1)
    return xyz.reshape(-1, 3).cpu().numpy(), opacity.flatten().cpu().numpy(), rgb.reshape(-1, 3).cpu().numpy()


def group_norm(x, w, key):
    y = F.group_norm(x.T[None].contiguous(), 32, w[key + ".weight"], w[key + ".bias"], 1e-5)
    return F.silu(y[0].T).contiguous()


def neighbors(cells, resolution):
    # Zero is an empty neighbor. The one-cell border prevents row aliasing.
    size = resolution + 2
    x, y, z = (cells.int() + 1).unbind(1)
    ids = (x * size + y) * size + z
    table = torch.zeros(size ** 3, dtype=torch.int32, device=cells.device)
    table[ids] = torch.arange(1, len(ids) + 1, device=cells.device, dtype=torch.int32)
    offsets = torch.arange(-1, 2, device=cells.device, dtype=torch.int32)
    dx, dy, dz = torch.cartesian_prod(offsets, offsets, offsets).unbind(1)
    steps = (dx * size + dy) * size + dz
    return table[(ids[:, None] + steps[None])]


def sparse_conv(x, indices, w, key, parent=False):
    matrix, bias = w[key + ".weight"].flatten(1), w[key + ".bias"]
    x = F.pad(x, (0, 0, 1, 0))
    output = x.new_empty((len(indices), len(bias)))
    # Bound the feature gather to 96 MiB regardless of occupied volume.
    chunk = min(32768, 96 * 1024**2 // (27 * x.shape[1] * 4))
    for offset in range(0, len(indices), chunk):
        idx = indices[offset:offset + chunk]
        if parent:
            idx = (idx + 7) // 8
        columns = x.index_select(0, idx.flatten()).reshape(len(idx), -1)
        torch.addmm(bias, columns, matrix.T, out=output[offset:offset + chunk])
    return output


def upsample(x, cells, w, res):
    axis = torch.arange(2, device=cells.device, dtype=torch.int32)
    children = torch.cartesian_prod(axis, axis, axis)
    cells = (cells[:, None].int() * 2 + children).reshape(-1, 3)
    indices = neighbors(cells, res)
    # TRELLIS stores its 1x1 sparse projection as a packed [input, output] matrix.
    skip = torch.addmm(w["skip_connection.conv.bias"], x, w["skip_connection.conv.weight"].reshape(x.shape[1], -1))
    h = group_norm(x, w, "act_layers.0")
    h = sparse_conv(h, indices, w, "out_layers.0.conv", parent=True)
    h = group_norm(h, w, "out_layers.1")
    h = sparse_conv(h, indices, w, "out_layers.3.conv")
    h.view(len(skip), 8, -1).add_(skip[:, None])
    return h, cells


def mesh_features(z, cells, ckpt, progress):
    w = stage(ckpt, "pretrained_tokenizer.mesh_decoder.", torch.float32)
    query = decode(z, cells, w, 16)
    with torch.autocast("cuda", enabled=False):
        x = query.float()
        for index, res in enumerate((128, 256)):
            progress(66 + index * 5, f"Refinando a superfície · {res}³")
            x, cells = upsample(x, cells, select(w, f"upsample.{index}."), res)
    sdf = F.linear(x, w["out_layer.weight"][:53], w["out_layer.bias"][:53])
    return cells, sdf.float()
