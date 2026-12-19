#!/usr/bin/env python3
"""Check that two deterministic MiniMax WebM renders have identical audio and video."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path


def records(path, encoded):
    # Include timestamps, stream time bases, dimensions and audio format. WebM
    # container IDs and metadata can change even for identical frames.
    options = ["-c", "copy"] if encoded else ["-fps_mode", "passthrough", "-threads", "2"]
    data = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts", "-threads", "2",
         "-i", str(path.resolve(strict=True)), "-map", "0:v:0", "-map", "0:a:0",
         *options, "-f", "framehash", "-hash", "sha256", "-"],
        text=True,
    )
    lines = [line.strip() for line in data.splitlines() if line.strip()]
    counts = tuple(sum(line.startswith(f"{stream},") for line in lines) for stream in (0, 1))
    if not all(counts):
        raise ValueError(f"missing audio or video in {path}")
    return lines, counts


def compare(reference, candidate, frames):
    for encoded, label in [(True, "packets"), (False, "decoded")]:
        before, counts = records(reference, encoded)
        after, other = records(candidate, encoded)
        if counts != other:
            raise ValueError(f"{label} counts differ, {counts} vs {other}")
        if not encoded and frames is not None and counts[0] != frames:
            raise ValueError(f"expected {frames} frames, found {counts[0]}")
        if before != after:
            match = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b),
                         min(len(before), len(after)))
            raise ValueError(f"{label} differ at FFmpeg framehash line {match + 1}")
        digest = hashlib.sha256("\n".join(before).encode()).hexdigest()
        print(f"{label} identical, {counts[0]} video and {counts[1]} audio records, SHA256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--frames", type=int, help="Expected decoded frame count after final trimming")
    args = parser.parse_args()
    try:
        compare(args.reference, args.candidate, args.frames)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(f"MiniMax parity failed, {error}")
