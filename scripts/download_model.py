"""Download Qwen/Qwen3-0.6B (weights, config, tokenizer) into the HF cache.

Run by run.sh BEFORE the service starts; afterwards the service runs with
HF_HUB_OFFLINE=1 and never touches the network. Retries transient failures.
"""

from __future__ import annotations

import argparse
import sys
import time

from huggingface_hub import snapshot_download

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "merges.txt", "vocab*"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--attempts", type=int, default=5)
    args = parser.parse_args()
    for attempt in range(1, args.attempts + 1):
        t0 = time.time()
        try:
            path = snapshot_download(args.model, allow_patterns=PATTERNS)
        except Exception as exc:
            print(f"[download_model] attempt {attempt} failed: {exc}", file=sys.stderr)
            time.sleep(min(30, 2**attempt))
            continue
        print(f"[download_model] {args.model} -> {path} ({time.time() - t0:.1f}s)", file=sys.stderr)
        return 0
    print(f"[download_model] giving up on {args.model}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
