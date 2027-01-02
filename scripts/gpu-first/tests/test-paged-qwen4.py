"""Run the same small random Qwen4 MoE on the shared, paged and graph CUDA paths.

python -B test-paged-qwen4.py --native-source <patched llama.cpp> --output <scratch> \
    --server <llama-server> --backend <ggml-cuda.dll or libggml-cuda.so>

Requires NumPy and the pinned gguf-py. No existing weights or services are used.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def fixture(path, source, gdn_width=16, looped=False, *, host=False, vocab_size=258):
    # Looped requires 40 physical layers. Shrink its expert banks to keep
    # the fixture small and leave different experts cold on each visit.
    layers, experts, active = (40, 32, 2) if looped else (4, 256, 8)
    if host:
        experts = 32
    sys.path.insert(0, str(source / "gguf-py"))
    import gguf
    import numpy as np

    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_name("synthetic-paged-qwen4")
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen4")
    printable = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    vocab = [chr(i if i in printable else next(extra)) for i in range(256)]
    writer.add_token_list(vocab + ["aa", "<|endoftext|>"] + [f"t_{i}" for i in range(vocab_size - 258)])
    writer.add_token_merges(["a a"])
    writer.add_eos_token_id(257)
    for key, val in {
        "block_count": layers, "context_length": 4096 if host else 1024, "embedding_length": 256,
        "attention.head_count": 16, "attention.head_count_kv": 2,
        "attention.key_length": 32, "attention.value_length": 32,
        "expert_count": experts, "expert_used_count": active,
        "expert_feed_forward_length": 64, "expert_shared_feed_forward_length": 64,
        "ssm.conv_kernel": 4, "ssm.state_size": gdn_width, "ssm.group_count": 16,
        "ssm.time_step_rank": 32, "ssm.inner_size": 32*gdn_width, "full_attention_interval": 4,
        "rope.dimension_count": 8, "hyper_connection.count": 4, "hyper_connection.low_rank": 32,
        "attention.indexer.head_count": 4, "attention.indexer.key_length": 16,
        "attention.indexer.top_k": 8, "ple.ngram_size": 3, "ple.heads_per_ngram": 8,
        "ple.conv_kernel": 4, "ple.eos_token_id": 257, "ple.image_token_id": 256,
        "embedding_length_per_layer_input": 16,
    }.items():
        writer.add_uint32("qwen4exp." + key, val)
    writer.add_float32("qwen4exp.rope.freq_base", 1e7)
    writer.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    types = gguf.GGUFValueType
    for key, typ, values in (
        ("rope.dimension_sections", types.UINT32, [2, 1, 1, 0]),
        ("attention.recurrent_layers", types.BOOL, [True, True, True, False] * (layers // 4)),
        ("attention.compress_ratios", types.UINT32, [0, 0, 0, 4] * (layers // 4)),
        ("ple.layers", types.UINT32, [1]),
        ("ple.layer_multipliers", types.UINT64, [23703573157769, 20109073645365, 8052911324071]),
        ("ple.head_offsets", types.UINT64, [i * 97 for i in range(16)]),
        ("ple.head_vocab_sizes", types.UINT64, [97] * 16),
    ):
        writer.add_key_value("qwen4exp." + key, values, types.ARRAY, sub_type=typ)

    rng = np.random.default_rng(20261211)

    def tensor(name, *shape):
        values = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.025)
        if "norm" in name:
            values += 1
        if name.endswith(".ssm_a"):
            values = -abs(values)
        if "_exps." in name or name.endswith(("attn_q.weight", "attn_k.weight", "attn_v.weight")):
            q = gguf.GGMLQuantizationType.Q8_0
            writer.add_tensor(name, gguf.quants.quantize(values, q), raw_dtype=q)
        else:
            writer.add_tensor(name, values)

    tensor("output.weight", vocab_size, 256)
    tensor("token_embd.weight", vocab_size, 256)
    tensor("output_hc_down.weight", 32, 1024)
    tensor("output_hc_norm.weight", 1024)
    tensor("output_hc_up.weight", 1024, 32)
    tensor("per_layer_token_embd.weight", 1552, 16)
    for i in range(layers):
        prefix = f"blk.{i}."
        for op in ("gate", "up", "down"):
            dims = (256, 64) if op == "down" else (64, 256)
            tensor(prefix + f"ffn_{op}_exps.weight", experts, *dims)
            tensor(prefix + f"ffn_{op}_shexp.weight", *dims)
        tensor(prefix + "ffn_gate_inp.weight", experts, 256)
        tensor(prefix + "ffn_gate_inp_shexp.weight", 256)
        for block in ("attn", "ffn"):
            hc = prefix + f"hc_{block}_"
            tensor(hc + "down_inject.weight", 36, 1024)
            tensor(hc + "norm.weight", 1024)
            tensor(hc + "up.weight", 1024, 32)
        if i == 1:
            tensor(prefix + "ple_conv1d.weight", 1024, 4)
            tensor(prefix + "ple_key.weight", 1024, 256)
            tensor(prefix + "ple_value.weight", 256, 256)
            for part in ("conv", "query", "key"):
                tensor(prefix + f"ple_norm_{part}.weight", 1024)
        if i % 4 < 3:
            tensor(prefix + "attn_qkv_gate.weight", 96*gdn_width, 256)
            tensor(prefix + "ssm_a", 32)
            tensor(prefix + "ssm_beta_alpha.weight", 64, 256)
            tensor(prefix + "ssm_conv1d.weight", 64*gdn_width, 4)
            tensor(prefix + "ssm_dt.bias", 32)
            tensor(prefix + "ssm_norm.weight", gdn_width)
            tensor(prefix + "ssm_out.weight", 256, 32*gdn_width)
        else:
            for part, width in (("q", 1024), ("k", 64), ("v", 64)):
                tensor(prefix + f"attn_{part}.weight", width, 256)
            tensor(prefix + "attn_output.weight", 256, 512)
            for part, width in (("q", 64), ("k", 16)):
                tensor(prefix + f"attn_{part}_norm.weight", 32)
                tensor(prefix + f"indexer.{part}_norm.weight", 16)
                tensor(prefix + f"indexer.{part}_proj.weight", width, 256)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def loop_fixture(path):
    import gguf
    import numpy as np

    writer = gguf.GGUFWriter(path, "wildllama.qwen4.loop.t3.v1")
    rng = np.random.default_rng(12122026)

    def add(name, rows=4, cols=256, bias=0.0):
        writer.add_tensor(name, rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(.02) + np.float32(bias))

    add("workspace_entry.norm_a.weight", bias=1)
    add("workspace_entry.norm_s.weight", bias=1)
    add("workspace_entry.entry_a_t", 128, 2048)
    add("workspace_entry.entry_b_t", 1024, 128)
    for i in range(15, 28, 4):
        add(f"mixer.{i}.norm.weight", bias=1)
        add(f"mixer.{i}.mix_a_t", 128, 1024)
        add(f"mixer.{i}.mix_b_t", 1024, 128)
    for i in (1, 2):
        add(f"pass.{i}.workspace_entry.gs_tanh", bias=.75)
        add(f"pass.{i}.workspace_entry.gm_tanh", bias=.35)
        for j in range(15, 28, 4):
            add(f"pass.{i}.mixer.{j}.gamma_tanh", bias=.2)
            add(f"pass.{i}.mixer.{j}.one_plus_dkappa_tanh", bias=1)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def run(args, model, name, mapping, lru, graph, ahead, budget=25, compact=0):
    prompt_test = name in ("prompt-control", "prompt-legacy", "prompt-cache")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("OLLAMA_", "LLAMA_", "WILDLLAMA_", "GGML_"))}
    env.update(GGML_BACKEND_PATH=str(args.backend), CUDA_VISIBLE_DEVICES="0",
               PATH=str(args.backend.parent) + os.pathsep + env["PATH"],
               TMP=str(model.parent), TEMP=str(model.parent), TMPDIR=str(model.parent),
               CUDA_CACHE_PATH=str(model.parent), WILDLLAMA_MOE_FILE_EXPERTS="resident",
               WILDLLAMA_MOE_TRANSPORT="blackwell", WILDLLAMA_MOE_PAGED_MIB=str(mapping),
               WILDLLAMA_MOE_DEVICE_LRU=str(lru), WILDLLAMA_MOE_CAPTURE=str(graph),
               WILDLLAMA_MOE_PRECOPY=str(ahead), WILDLLAMA_QSA_OVERLAP=str(ahead),
               WILDLLAMA_MOE_COMPACT_BANK=str(compact), WILDLLAMA_MOE_STATS="0" if name == "quiet" else "1")
    if name in ("hybrid", "staged") or prompt_test:
        # Exercise automatic resident DMA with the ordinary single GPU bank.
        env.pop("WILDLLAMA_MOE_PAGED_MIB")
        env["WILDLLAMA_MOE_RESIDENT_DMA"] = "0" if name == "staged" else "1"
        env["WILDLLAMA_MOE_DIRECT_PREFILL"] = env["WILDLLAMA_MOE_RESIDENT_DMA"]
    if name == "prompt-control":
        env["WILDLLAMA_MOE_PROMPT_ADMISSION"] = "0"
    if name in ("hybrid", "prompt-control", "prompt-legacy"):
        env["WILDLLAMA_MOE_PROMPT_BATCH"] = "0"
    if name == "selected":
        env["WILDLLAMA_MOE_ROUTE_LAYERS"] = "3,1"
    if name == "adaptive":
        env["WILDLLAMA_MOE_ROUTE_AUTO"] = "1"
    if name == "pinned":
        env["WILDLLAMA_MOE_PINNED_ROUTE"] = "1"
    if args.require_qk_pair:
        env["WILDLLAMA_CUDA_GDN_GATHER_TRACE"] = "1"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    context, batch = ("1024", "512") if prompt_test else ("256", "64")
    command = [str(args.server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
               "--offline", "--no-webui", "--no-warmup", "--fit", "off", "-ngl", "99",
               "-np", "1", "-c", context, "-b", batch, "-ub", batch, "-lv", "4"]
    if args.looped:
        env.update(WILDLLAMA_QWEN4_LOOP="t3", WILDLLAMA_QWEN4_LOOP_FILE=str(model.with_name("loop.gguf")))
        if name != "device":
            command += ["--n-cpu-moe", "40"]
        if name in ("resident", "bank"):
            command += ["--moe-ram-limit-mib", "256"]
        else:
            env.pop("WILDLLAMA_MOE_FILE_EXPERTS")
        if name == "paged":
            command += ["--moe-ram-limit-mib", "24"]
        if name == "bank":
            command += ["--moe-cache-mib", str(budget)]
    else:
        command += ["--n-cpu-moe", "4", "--moe-ram-limit-mib", "128", "--moe-cache-mib", str(budget)]
    base = f"http://127.0.0.1:{port}"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    path = args.output / (name + ".log")
    results = []
    with path.open("wb") as log:
        process = subprocess.Popen(command, env=env, cwd=model.parent, stdout=log,
                                   stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited during startup. See {path}")
                try:
                    with client.open(base + "/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except OSError:
                    pass
                time.sleep(.1)
            else:
                raise TimeoutError(f"Server did not start. See {path}")
            # Three/four rows exercise MTP-shaped dispatch. Five cross the 32-entry
            # route limit. Long prefill followed by repeated decode stresses eviction.
            lengths = (3, 5, 33, 64) if args.looped else (3, 4, 5, 32, 33, 64, 5, 3)
            if prompt_test:
                lengths = (3, 4, 5, 32, 33, 64, 127, 128, 255, 256, 512, 530, 991, 5, 3)
            predictions = 4 if args.looped else 24
            for length in lengths:
                body = dict(prompt=[33 + i % 80 for i in range(length)], temperature=0,
                            seed=17, ignore_eos=True, n_predict=predictions, return_tokens=True, cache_prompt=False)
                if prompt_test:
                    body["n_probs"] = 8
                request = urllib.request.Request(base + "/completion", json.dumps(body).encode(),
                                                 {"Content-Type": "application/json"})
                with client.open(request, timeout=60) as response:
                    reply = json.load(response)
                times = reply["timings"]
                if len(reply["tokens"]) != predictions or times["prompt_n"] != length or times["cache_n"]:
                    raise RuntimeError(f"Invalid fixture workload for {name}: {times}")
                results.append(dict(tokens=reply["tokens"], prefill_ms=times["prompt_ms"],
                                    decode_ms=times["predicted_ms"]))
                if prompt_test:
                    probabilities = reply["completion_probabilities"]
                    if len(probabilities) != predictions or any(len(row["top_logprobs"]) != 8 for row in probabilities):
                        raise RuntimeError(f"Incomplete top-eight probabilities for {name}")
                    payload = json.dumps(probabilities, sort_keys=True).encode()
                    results[-1]["probabilities"] = hashlib.sha256(payload).hexdigest()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    logs = path.read_text(errors="replace")
    if args.require_qk_pair and "CUDA_GDN_QK paired RMSNorm" not in logs:
        raise RuntimeError(f"Missing Q/K normalization pair. See {path}")
    bank = re.search(r"CUDA0 MoE cache size =\s*([\d.]+) MiB", logs)
    if args.looped:
        compute = re.search(r"CUDA0 compute buffer size =\s*([\d.]+) MiB", logs)
        if "72 logical layers, 40 shared weight layers" not in logs or not compute:
            raise RuntimeError(f"Missing Looped T3 execution on CUDA. See {path}")
        if (name in ("resident", "bank")) != ("moe_ram: locked all" in logs):
            raise RuntimeError(f"Unexpected host weight mode. See {path}")
        if name == "paged" and "moe_ram: host weight budget = 25165824 bytes" not in logs:
            raise RuntimeError(f"Missing paged host budget. See {path}")
        if name == "bank" and (not bank or not 0 < float(bank[1]) <= budget):
            raise RuntimeError(f"Missing or oversized expert cache. See {path}")
        return dict(requests=results, compute_mib=float(compute[1]))
    if not bank or not 0 < float(bank[1]) <= budget or "moe_ram: locked all" not in logs:
        raise RuntimeError(f"Missing resident weights or exceeded GPU bank budget. See {path}")
    # 17 MiB fits 340 slots plus the guard. After the 256-slot reserve only two
    # layers can keep 32 private slots and their metadata rows.
    mapped = 2 if budget == 17 else 4
    if name == "selected":
        mapped = 2
    if name == "adaptive":
        mapped = 1
        if not re.search(r"resident_moe: selected layer=[0-3] host_misses=\d+ shadow_misses=\d+", logs):
            raise RuntimeError(f"Automatic route selection did not complete. See {path}")
    if prompt_test:
        if ("resident_moe: prompt admission active" in logs) != (name != "prompt-control"):
            raise RuntimeError(f"Unexpected prompt admission state. See {path}")
        batch = "resident_moe: batched prompt DMA" in logs
        if (batch and name != "prompt-cache") or (args.require_prompt_batch and name == "prompt-cache" and not batch):
            raise RuntimeError(f"Unexpected CUDA prompt transfer mode. See {path}")
    elif name in ("hybrid", "staged"):
        accelerated = name == "hybrid"
        for marker in ("resident_moe: shared DMA sources", "resident_moe: direct prompt DMA"):
            if (marker in logs) != accelerated:
                raise RuntimeError(f"Unexpected {marker} in {name}. See {path}")
        if accelerated and not re.search(r"resident_transport: layer=\d+ upload=[12] device_route=0", logs):
            raise RuntimeError(f"Missing shared-bank uploads. See {path}")
    elif mapping and name != "adaptive" and not re.search(fr"resident_moe: layers={mapped} .*lru={lru} capture={graph} precopy={ahead}", logs):
        raise RuntimeError(f"Expected {mapped} mapped layers. See {path}")
    repacked = re.findall(r"resident_moe: compact layers=(\d+) shared=(\d+) reclaimed=(\d+) total=(\d+)", logs)
    if compact and mapped == 4 and not ahead:
        if len(repacked) != 1 or repacked[0][:2] != ("4", "256") or int(repacked[0][2]) < 224:
            raise RuntimeError(f"Expected compact bank. See {path}")
    elif repacked:
        raise RuntimeError(f"Unexpected resize of a partial or baseline bank. See {path}")
    # Graph nodes bypass the route callback entirely. Fail if capture silently
    # falls back to per-layer callbacks on the one-token decode path.
    layers = set(re.findall(r"resident_transport: layer=(\d+) .*device_route=4 ", logs))
    expected = {str(i) for i in range(mapped)} if lru and not graph else set()
    if name == "selected":
        expected = {"1", "3"}
    traffic = [tuple(map(int, row)) for row in re.findall(
        r"device_moe: calls=(\d+) hits=(\d+) misses=(\d+) h2d=(\d+)", logs)]
    if name == "pinned" and "resident_moe: pinned route readback enabled" not in logs:
        raise RuntimeError(f"Missing page-locked route destination. See {path}")
    if name == "quiet" and ("resident_moe: hits=" in logs or "moe_scheduling: eval=" in logs):
        raise RuntimeError(f"Disabled MoE diagnostics still active. See {path}")
    if bool(traffic) != (bool(mapping) and name != "quiet"):
        raise RuntimeError(f"Unexpected device metrics for {name}: {traffic}")
    for index, counters in enumerate(traffic):
        calls, hits, misses, uploaded = counters
        if not (calls and misses and 8*calls <= hits + misses <= 32*calls and uploaded >= misses*1024):
            raise RuntimeError(f"Inconsistent device counters: {counters}. See {path}")
        if index and any(a > b for a, b in zip(traffic[index-1], counters)):
            raise RuntimeError(f"Lost device counters across prefill and decode. See {path}")
    if layers != expected:
        raise RuntimeError(f"Unexpected CUDA route callbacks: {layers}. See {path}")
    if graph and "resident_moe: CUDA capture" not in logs:
        raise RuntimeError(f"CUDA graph did not capture any routes. See {path}")
    if ahead and ("captured next-router pre-copy" not in logs or "QSA: captured QKV overlap" not in logs):
        raise RuntimeError(f"Missing next-router or QSA overlap. See {path}")
    return dict(bank_mib=float(bank[1]), requests=results, device_traffic=traffic,
                captured="resident_moe: CUDA capture" in logs,
                precopy="captured next-router pre-copy" in logs,
                qsa="QSA: captured QKV overlap" in logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("native-source", "output", "server", "backend"):
        parser.add_argument("--" + option, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--gdn-width", type=int, choices=(16, 128), default=16,
                        help="Use 128 to exercise the full-width recurrent attention heads")
    parser.add_argument("--require-qk-pair", action="store_true",
                        help="Check paired CUDA normalization in the full-width fixture")
    parser.add_argument("--looped", action="store_true", help="Compare tied Qwen4 T3 routes to GPU-only execution")
    parser.add_argument("--require-prompt-batch", action="store_true",
                        help="Require the CUDA 13 mixed prompt transfer on the Windows resident fixture")
    args = parser.parse_args()
    if args.require_prompt_batch and (os.name != "nt" or args.looped or args.gdn_width != 16):
        parser.error("--require-prompt-batch needs the regular Windows fixture")
    if args.looped and args.gdn_width != 16:
        parser.error("--looped requires the small recurrent fixture")
    if args.require_qk_pair and args.gdn_width != 128:
        parser.error("--require-qk-pair needs --gdn-width 128")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as scratch:
        model = Path(scratch) / "fixture.gguf"
        fixture(model, args.native_source, args.gdn_width, args.looped)
        report = {}
        if args.looped:
            loop_fixture(model.with_name("loop.gguf"))
            for name in ("device", "host", "resident", "bank", "paged"):
                report[name] = run(args, model, name, 0, 0, 0, 0, budget=2)
                (args.output / "looped-qwen4.json").write_text(json.dumps(report, indent=2))
                for index, row in enumerate(report[name]["requests"]):
                    if row["tokens"] != report["device"]["requests"][index]["tokens"]:
                        raise RuntimeError(f"{name} reused a different route at request {index}")
                print(f"{name}: exact tokens, {report[name]['compute_mib']} MiB compute buffer")
            return
        if os.name == "nt" and args.gdn_width == 16:
            for name in ("prompt-control", "prompt-legacy", "prompt-cache"):
                report[name] = run(args, model, name, 512, 0, 0, 0, budget=38)
                if name == "prompt-control":
                    continue
                control, candidate = report["prompt-control"], report[name]
                if control["bank_mib"] != candidate["bank_mib"]:
                    raise RuntimeError("Prompt admission changed the expert budget")
                for index, row in enumerate(candidate["requests"]):
                    baseline = control["requests"][index]
                    if row["tokens"] != baseline["tokens"] or row["probabilities"] != baseline["probabilities"]:
                        raise RuntimeError(f"{name} changed request {index}")
                print(f"{name}: exact tokens and top-eight probabilities")
        dma = (("staged", 512, 0, 0, 0), ("hybrid", 512, 0, 0, 0)) if os.name == "nt" else ()
        for variant in (("shared", 0, 0, 0, 0), *dma, ("pinned", 0, 0, 0, 0), ("selected", 16384, 1, 0, 0),
                        ("adaptive", 512, 0, 0, 0), ("partial", 16384, 1, 0, 0, 17, 1),
                        ("lru", 16384, 1, 0, 0), ("quiet", 16384, 1, 0, 0),
                        ("capture", 16384, 1, 1, 0), ("lookahead", 16384, 1, 1, 1, 25, 1),
                        ("compact", 16384, 1, 1, 0, 25, 1),
                        ("compact-callback", 16384, 1, 0, 0, 25, 1)):
            name = variant[0]
            report[name] = run(args, model, *variant)
            (args.output / "paged-qwen4.json").write_text(json.dumps(report, indent=2))
            if name != "partial" and report[name]["bank_mib"] != report["shared"]["bank_mib"]:
                raise RuntimeError(f"{name} changed the GPU expert bank size")
            for index, row in enumerate(report[name]["requests"]):
                if row["tokens"] != report["shared"]["requests"][index]["tokens"]:
                    raise RuntimeError(f"{name} token mismatch at request {index}")
            executed = [k for k in ("captured", "precopy", "qsa") if report[name][k]]
            print(f"{name}: exact tokens, {report[name]['bank_mib']} MiB expert bank, {executed}")


if __name__ == "__main__":
    main()
