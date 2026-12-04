#!/usr/bin/env bash
# Regenerate requirements/runtime.lock from requirements/runtime.in.
# The torch/CUDA family and packages torch itself depends on are removed: on
# Kaggle they come from the image, and installing them into the service venv
# could shadow the image's CUDA libraries.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="$(mktemp)"
uv pip compile requirements/runtime.in --universal --python-version 3.11 \
  --no-header --no-annotate -o "$tmp" >/dev/null
{
  echo "# Pinned runtime dependencies for run.sh (generated from requirements/runtime.in with"
  echo "# 'uv pip compile --universal --python-version 3.11', then filtered by scripts/make_lock.sh)."
  echo "# Excluded on purpose -- provided by the Kaggle image and never reinstalled, so the"
  echo "# image's CUDA build of torch keeps its own libraries: torch, triton, nvidia-*, cuda-*,"
  echo "# numpy, typing-extensions, filelock, fsspec, jinja2, markupsafe, networkx, sympy, mpmath,"
  echo "# setuptools. jinja2 in particular must stay the image's: the harness renders the same"
  echo "# chat template with it."
  grep -vE "^(torch|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+|numpy|typing-extensions|filelock|fsspec|jinja2|markupsafe|networkx|sympy|mpmath|setuptools)==" "$tmp"
} > requirements/runtime.lock
rm -f "$tmp"
echo "wrote requirements/runtime.lock ($(grep -c '==' requirements/runtime.lock) pins)"
