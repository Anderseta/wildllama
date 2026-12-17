"""Exercise native Qwen4 rewind with and without MTP, no downloads.

Generate --fixtures using scripts/make-moe-ram-fixtures.py --qwen4-mtp.
Pass --server and --backend as in test-paged-qwen4.py. Use a fresh --output.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
import urllib.request


def exercise(args, mtp):
    work = args.output / ("mtp" if mtp else "target")
    work.mkdir(parents=True)
    key = secrets.token_hex(24)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GGML_", "OLLAMA_", "LLAMA_", "WILDLLAMA_"))}
    env.update(GGML_BACKEND_PATH=str(args.backend), WILDLLAMA_IMAGE_HANDOFF_AUTH=key,
               WILDLLAMA_SLOT_RAM_ADAPTIVE="1",
               PATH=os.pathsep.join([str(args.server.parent), str(args.backend.parent), env["PATH"]]))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(args.server), "-m", str(args.fixtures / "qwen4-base.gguf"),
               "--offline", "--host", "127.0.0.1", "--port", str(port), "--no-webui",
               "--no-warmup", "-ngl", "99" if args.gpu else "0", "-b", "256", "-ub", "256",
               "-c", "2048", "-np", "1", "-t", "3", "--cache-ram", "0",
               "--slot-save-path", str(work)]
    if mtp:
        command.extend(["--spec-type", "draft-mtp", "--spec-draft-model",
                        str(args.fixtures / "qwen4-draft.gguf"), "--spec-draft-n-max", "2"])

    def request(route, data=None):
        url = f"http://127.0.0.1:{port}{route}"
        payload = None if data is None else json.dumps(data).encode()
        req = urllib.request.Request(url, payload, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=45) as response:
            return json.load(response), response.headers.get("X-WildLlama-Checkpoint-Captured")

    def slot(action, **options):
        return request("/slots/0?action=" + action, dict(filename="resume.bin", handoff_auth=key,
                                                         image_budget=64 << 20, **options))

    def generate(tokens, prefix=0):
        result, _ = request("/completion", dict(prompt=tokens, seed=343, temperature=0,
                                                cache_prompt=True, n_predict=10,
                                                ignore_eos=True, return_tokens=True))
        cached = result["timings"]["cache_n"]
        assert prefix <= cached <= len(tokens) and len(result["tokens"]) == 10, result
        return result["tokens"], cached

    def save(detach=True, **options):
        result, ack = slot("save", checkpoint_async=detach, **options)
        data = (work / "resume.bin").read_bytes()
        assert ack == ("1" if detach else None) and result["n_written"] == len(data) > 0, (result, ack)
        return data

    with (work / "server.log").open("wb") as log:
        process = subprocess.Popen(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(400):
                if process.poll() is not None:
                    raise RuntimeError(f"server exited, see {log.name}")
                try:
                    if request("/health")[0]["status"] == "ok":
                        break
                except OSError:
                    time.sleep(0.075)
            else:
                raise TimeoutError(log.name)

            # Without PLE, indexer rows don't serialize M-RoPE coordinates.
            # Restoring must recompute pooled keys using the attention positions.
            original = [33 + i % 64 for i in range(1200)]
            edit = original[:-7] + [143 + i % 10 for i in range(117)]
            branch = edit[:-7] + [207] * 28
            generate(original)
            full = save()
            assert save(detach=False) == full, "synchronous and frozen captures differ"
            live = generate(edit, len(original) - 32)
            live_state = save()
            slot("erase")
            (work / "resume.bin").write_bytes(full)
            restored, _ = slot("restore")
            assert restored["n_read"] == len(full)
            assert generate(edit, len(original) - 32) == live
            assert save() == live_state, "restored edit changed the serialized state"

            (work / "resume.bin.base").write_bytes(full)
            digest = hashlib.sha256(full).hexdigest()
            delta = save(checkpoint_base=digest)
            assert delta.startswith(b"WLDDEL01" + digest.encode())
            live_branch = generate(branch, len(edit) - 32)
            branch_state = save()
            slot("erase")
            (work / "resume.bin").write_bytes(delta)
            slot("restore", checkpoint_base=digest)
            assert generate(branch, len(edit) - 32) == live_branch
            assert save() == branch_state, "restored branch changed the serialized state"
            print(work.name, "full and delta match live tokens and state, cached", live[1], live_branch[1])
        finally:
            process.terminate()
            process.wait(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("fixtures", "server", "backend", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    for with_mtp in (False, True):
        exercise(args, with_mtp)
