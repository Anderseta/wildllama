"""Compare two CPU builds using small, generated GGUFs. No service or model downloads.

Use a matching CPU build on both sides and a fresh scratch directory. Windows
also exercises the locked-weight and demand-driven host caches.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def prompt(size, temperature=0, k=20, tail=0, out=12, cache=False, scores=True, **kwargs):
    ids = [33 + i % 76 for i in range(size)]
    if tail:
        ids[-tail:] = [131 + i % 70 for i in range(tail)]
    if size > 150:
        ids[100] = 257  # PLE reset in the synthetic Qwen4 vocabulary
    return dict(prompt=ids, seed=1729, temperature=temperature, ignore_eos=True,
                cache_prompt=cache, return_tokens=True, n_predict=out, n_probs=8 if scores else 0,
                top_k=k, top_p=.92, min_p=.01, repeat_penalty=1.15, repeat_last_n=64, **kwargs)


def run(server, model, extra, requests, settings):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", body, {"Content-Type": "application/json"})
        with client.open(req, timeout=90) as response:
            return json.load(response)

    command = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
               "--offline", "--no-ui", "--no-warmup", "--fit", "off", "--device", "none",
               "-ngl", "0", "-t", "1", "-tb", "1", "-np", "1", "--cache-ram", "0", "-b", "512",
               "-ub", "256", "--no-op-offload", "-fa", "off", "-c", "2048", "-lv", "4", *extra]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("OLLAMA_", "GGML_", "WILDLLAMA_", "LLAMA_", "CUDA_"))}
    env.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
               GGML_VK_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
               PATH=os.pathsep.join([str(server.parent), env["PATH"]]), **settings)
    results = []
    with tempfile.TemporaryFile(dir=model.parent) as log:
        process = subprocess.Popen(command, env=env, cwd=model.parent, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(400):
                if process.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-1800:])
                try:
                    if call("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(.05)
            else:
                raise TimeoutError("CPU server did not become ready")
            for request in requests:
                reply = call("completion", request)
                scores = reply.get("completion_probabilities", [])
                if len(reply["tokens"]) != request["n_predict"] or (request["n_probs"] and len(scores) != request["n_predict"]):
                    raise RuntimeError("incomplete native response")
                results.append((reply["tokens"], reply["stop_type"], reply["timings"]["cache_n"], scores))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if settings.get("WILDLLAMA_MOE_FILE_EXPERTS") == "resident":
            log.seek(0)
            if b"locked all" not in log.read():
                raise RuntimeError("resident fixture did not lock its weights")
    return results


def check(args, work):
    tests = Path(__file__).resolve().parent
    fixture = runpy.run_path(str(tests / "test-paged-qwen4.py"))["fixture"]
    for name, size in [("ple", 258), ("vocab", 32768)]:
        fixture(work / f"{name}.gguf", args.native_source, host=True, vocab_size=size)
    for flag in ("--qwen4-mtp", "--dense-control"):
        subprocess.run([sys.executable, "-B", str(tests.parents[1] / "make-moe-ram-fixtures.py"),
                        "--output", str(work), "--native-source", str(args.native_source), flag], check=True)

    prefix = [prompt(n) for n in (1, 2, 3, 4, 5, 17, 33, 63, 127, 255, 256, 257, 512, 530, 1023, 1099)]
    prefix.extend(prompt(n, tail=t, cache=True) for n, t in ((1120, 0), (1133, 17), (1111, 9), (1111, 9)))
    sampler = [prompt(73, .9, out=28, scores=False),
               prompt(97, .8, 40, out=27, scores=False, presence_penalty=.12, frequency_penalty=.08),
               prompt(83, .75, 64, out=25, scores=False, logit_bias=[[405, 1.8], [124, -.1], [121, 2.6]]),
               prompt(41, .1, 80, out=18)]
    mtp = ["--spec-type", "draft-mtp", "--spec-draft-model", str(work / "qwen4-draft.gguf"),
           "--spec-draft-n-max", "3", "--spec-draft-device", "none"]
    cases = [
        ("ple", "ple", [], prefix, {}),
        ("sampling", "vocab", [], sampler, {}),
        ("mtp", "qwen4-base", mtp, [prompt(n, scores=False, cache=n >= 515, tail=6 if n == 518 else 0)
                                    for n in (6, 244, 515, 518)], {}),
        ("dense", "llama-dense", [], [prompt(5), prompt(35), prompt(179),
                                      prompt(199, .8, cache=True, scores=False)], {}),
    ]
    if os.name == "nt":
        rows = [prompt(n, tail=t, cache=True, out=4)
                for n, t in ((1, 0), (64, 2), (259, 60), (519, 3), (489, 27), (777, 5))]
        for mode in ("resident", "sectors", "pages"):
            options = ["--moe-ram-limit-mib", "40" if mode == "resident" else "12", "--no-host",
                       "--no-repack", "--no-gpu-exclusive", "--load-mode", "mmap", "--cpu-moe"]
            settings = {"WILDLLAMA_MOE_REUSE_ROUTING": "0" if mode == "pages" else "1",
                        "WILDLLAMA_ENGRAM_SECTOR_READS": "0" if mode == "pages" else "1"}
            if mode == "resident":
                settings["WILDLLAMA_MOE_FILE_EXPERTS"] = "resident"
            cases.append((mode, "ple", options, rows, settings))

    for label, model, options, requests, settings in cases:
        outputs = [run(exe, work / f"{model}.gguf", options, requests, settings)
                   for exe in (args.baseline, args.candidate)]
        encoded = [json.dumps(r, sort_keys=True, allow_nan=False).encode() for r in outputs]
        if encoded[0] != encoded[1]:
            raise RuntimeError(f"{label} changed tokens, stop reason, cached prefix or scores")
        print("PASS", label, len(requests), hashlib.sha256(encoded[0]).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("baseline", "candidate", "native-source", "output"):
        parser.add_argument("--" + option, type=lambda s: Path(s).resolve(), required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.output, prefix="qwen4-cpu-") as tmp:
        check(args, Path(tmp))
