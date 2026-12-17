"""Compare packed hybrid experts against the independent, folded F32 fixture."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request


def run(args, kind, mtp=False, resident=False):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GGML_", "OLLAMA_", "LLAMA_", "WILDLLAMA_"))}
    gpu = kind != 'oracle' and args.backend
    if gpu:
        env.update(GGML_BACKEND_PATH=str(args.backend),
                   PATH=os.pathsep.join([str(args.server.parent), str(args.backend.parent), env['PATH']]))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    address = f'http://127.0.0.1:{port}'
    cmd = [str(args.server), '-m', str(args.fixtures / f'qwen4-{kind}.gguf'),
           '--host', '127.0.0.1', '--port', str(port), '--offline', '--no-webui', '-lv', '4',
           '-t', '3', '-ngl', '99' if gpu else '0', '-c', '512', '-b', '128',
           '-ub', '64', '-np', '1', '--cache-ram', '0']
    if mtp:
        cmd.extend(['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2'])
    if resident:
        env.update(WILDLLAMA_MOE_FILE_EXPERTS='resident')
        cmd.extend(['-ot', 'blk[.](0|1)[.]ffn_(down|gate_up)_exps[.]=CPU',
                    '--moe-ram-limit-mib', '128', '--moe-cache-mib', '2'])
    with (args.fixtures / f'{kind}-{mtp}-{resident}.log').open('wb') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f'server failed, see {log.name}')
                try:
                    with urllib.request.urlopen(address + '/health', timeout=2):
                        break
                except OSError:
                    time.sleep(.1)
            else:
                raise TimeoutError(log.name)
            data = {'prompt': [1, 40, 55, 61, 20, 63, 34, 211, 115, 135],
                    'n_predict': 10, 'temperature': 0, 'return_tokens': True, 'n_probs': 5}
            with urllib.request.urlopen(urllib.request.Request(
                    address + '/completion', json.dumps(data).encode(),
                    {'Content-Type': 'application/json'}), timeout=45) as reply:
                result = json.load(reply)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)
    log_text = Path(log.name).read_text(encoding='utf-8', errors='replace')
    if gpu:
        assert 'CUDA0' in log_text, log.name
    if resident:
        assert 'MoE cache size' in log_text and 'moe_ram: locked' in log_text, log.name
    if mtp:
        assert 'creating MTP draft context' in log_text, log.name
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', required=True, type=Path)
    parser.add_argument('--server', required=True, type=Path)
    parser.add_argument('--backend', type=Path)
    args = parser.parse_args()
    expected = run(args, 'oracle')
    assert len(expected['tokens']) == 10
    for mtp, resident in [(False, False), (True, False)] + ([(True, True)] if args.backend else []):
        actual = run(args, 'bitcos', mtp, resident)
        print(f'{mtp=}, {resident=}: {actual["tokens"]}')
        assert actual['tokens'] == expected['tokens'], expected['tokens']
        if not mtp:
            delta = max(abs(a['logprob'] - b['logprob']) for a, b in zip(
                actual['completion_probabilities'], expected['completion_probabilities'], strict=True))
            print('maximum log probability difference', delta)
            assert delta < (0.003 if args.backend else 0.0001)


if __name__ == '__main__':
    main()
