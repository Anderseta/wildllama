"""Convert the published MLX default_t3 adapter to the WildLlama T3 tensor layout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

SOURCE_SHA256 = "524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a"


def string(value):
    data = value.encode("utf8")
    return struct.pack("<Q", len(data)) + data


def convert(source, target):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the published mlx/default_t3/loop_adapter_mlx.safetensors")
    size, = struct.unpack_from("<Q", data)
    header = json.loads(data[8:8 + size])
    tensors = []
    offset = 0
    for name, info in sorted(header.items()):
        # The export also includes unfurled gates for other recurrence variants.
        if name.endswith((".gamma", ".gm", ".one_plus_dkappa")):
            continue
        start, end = info["data_offsets"]
        raw = memoryview(data)[8 + size + start:8 + size + end]
        if info["dtype"] == "BF16":
            a = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
        elif info["dtype"] == "F32":
            a = np.frombuffer(raw, "<f4")
        else:
            raise ValueError("Unexpected tensor dtype: " + info["dtype"])
        a = a.reshape(info["shape"])
        if name.endswith(("norm.weight", "norm_a.weight", "norm_s.weight")):
            a = 1.0 + a  # MLX GroupedOnePlusRMSNorm stores zero-centered gains.
        if name.endswith("_t"):
            a = a.T  # ggml_mul_mat takes [input, output] in GGML dimension order.
        dims = a.shape[::-1]
        desc = string(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        tensors.append((desc + struct.pack("<IQ", 0, offset), a))
        offset += (a.nbytes + 31) // 32 * 32
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with tmp.open("wb") as out:
            out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1))
            out.write(string("general.architecture") + struct.pack("<I", 8) + string("wildllama.qwen4.loop.t3.v1"))
            for desc, _ in tensors:
                out.write(desc)
            out.write(bytes((-out.tell()) % 32))
            for _, arr in tensors:
                out.write(arr.tobytes())
                out.write(bytes((-out.tell()) % 32))
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    convert(args.source, args.target)
