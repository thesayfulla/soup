#!/usr/bin/env bash
# Starts the multi-LoRA training service on http://127.0.0.1:8000.
#
# Contract (brief 1.1 / notebook template): `bash run.sh` on a clean Kaggle 2xT4
# machine; the service is ready when GET /v1/stats returns 200 (< 5 minutes);
# no network access after readiness. The script ends by exec-ing the server, so
# the server IS this process: it runs in the foreground until terminated.
#
# Steps:
#   1. pick the image's python whose torch can use CUDA (fails loudly instead of
#      falling back to CPU); its torch/triton/numpy versions become pip constraints
#   2. remove torchao 0.10 (breaks current PEFT; same step as the harness kit)
#   3. venv with --system-site-packages (sees the image's torch) + pinned deps
#      from requirements/runtime.lock; the system environment is not modified and
#      torch is never reinstalled
#   4. download Qwen/Qwen3-0.6B into the HF cache
#   5. go offline and exec the server (workers load fp16 models on both GPUs and
#      warm up before the HTTP port opens)
set -euo pipefail

SOL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SOL_DIR"
log() { echo "[run.sh $(date +%H:%M:%S)] $*" >&2; }
T0=$(date +%s)

# ---------------------------------------------------------------- 1. python
# The service must train on the GPUs: take the first python whose torch sees CUDA.
# A python with a CPU-only torch is only accepted when SOUP_DEVICES asks for it.
N_GPU=0
if command -v nvidia-smi >/dev/null 2>&1; then
  N_GPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
fi
log "nvidia-smi sees $N_GPU GPU(s)"
PY="${SOUP_PYTHON:-}"
if [ -z "$PY" ]; then
  FALLBACK=""
  for cand in python3 python /usr/local/bin/python3 /usr/bin/python3 /opt/conda/bin/python; do
    command -v "$cand" >/dev/null 2>&1 || continue
    if "$cand" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)" >/dev/null 2>&1; then
      PY="$(command -v "$cand")"
      break
    elif [ -z "$FALLBACK" ] && "$cand" -c "import torch" >/dev/null 2>&1; then
      FALLBACK="$(command -v "$cand")"
    fi
  done
  if [ -z "$PY" ]; then
    if [ -n "$FALLBACK" ] && [ -n "${SOUP_DEVICES:-}" ]; then
      PY="$FALLBACK"
    else
      log "ERROR: no python whose torch can use CUDA (nvidia-smi sees $N_GPU GPU(s), fallback: ${FALLBACK:-none})"
      [ -n "$FALLBACK" ] && "$FALLBACK" -c 'import torch; print("torch", torch.__version__, "cuda build", torch.version.cuda)' >&2 || true
      exit 1
    fi
  fi
fi
log "python: $PY ($("$PY" -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())'))"
# Exact torch/triton of the image: pip may never replace them (a torch from PyPI
# would be a 3 GB download, and may not match the driver -> CPU only).
CONSTRAINTS="$(mktemp)"
"$PY" - > "$CONSTRAINTS" <<'EOF'
import importlib.metadata as md
for name in ("torch", "triton", "numpy"):
    try:
        print(f"{name}=={md.version(name)}")
    except md.PackageNotFoundError:
        pass
EOF
log "pinned from the image: $(tr '\n' ' ' < "$CONSTRAINTS")"

# ---------------------------------------------------------------- 2. torchao
if "$PY" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torchao') else 1)" 2>/dev/null; then
  log "removing torchao (incompatible with current PEFT)"
  "$PY" -m pip uninstall -y -q torchao >&2 || log "WARNING: could not uninstall torchao"
fi

# ---------------------------------------------------------------- 3. dependencies
VENV="${SOUP_VENV:-/tmp/soup-backend-venv}"
PIP_FLAGS=(-q --disable-pip-version-check --no-input --progress-bar off)
MARKER=".soup-backend-venv"  # only a venv carrying this marker is ever deleted/recreated
venv_ok() { [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -m pip --version >/dev/null 2>&1; }
if ! venv_ok; then
  if [ -e "$VENV" ] && [ ! -f "$VENV/$MARKER" ]; then
    log "WARNING: $VENV exists, is not usable and was not created by run.sh; leaving it alone"
    VENV=""
  else
    rm -rf "$VENV"
    if "$PY" -m venv --system-site-packages "$VENV" >&2 && touch "$VENV/$MARKER" && venv_ok; then
      log "created venv $VENV"
    else
      log "WARNING: venv creation failed; installing pinned deps into the image python"
      [ -f "$VENV/$MARKER" ] && rm -rf "$VENV"
      VENV=""
    fi
  fi
fi
if [ -n "$VENV" ]; then
  SPY="$VENV/bin/python"
else
  SPY="$PY"
fi
log "installing pinned dependencies (requirements/runtime.lock)"
"$SPY" -m pip install "${PIP_FLAGS[@]}" -r requirements/runtime.lock -c "$CONSTRAINTS" >&2
log "dependencies installed ($(( $(date +%s) - T0 ))s)"
"$SPY" - <<'EOF' >&2
import importlib.metadata as md, os, torch
pins = {"transformers": "5.25.1", "peft": "0.22.0", "soup-cli": "0.78.0", "fastapi": "0.165.0"}
bad = {k: md.version(k) for k, v in pins.items() if md.version(k) != v}
assert not bad, f"unexpected versions: {bad}"
if not os.environ.get("SOUP_DEVICES"):
    assert torch.cuda.is_available(), f"torch {torch.__version__} cannot use CUDA"
    print("[run.sh] GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print("[run.sh] dependency check ok:", {k: md.version(k) for k in pins}, "torch", torch.__version__)
EOF

# ---------------------------------------------------------------- 4. model
if [ -z "${SOUP_SKIP_DOWNLOAD:-}" ]; then
  "$SPY" scripts/download_model.py --model "${SOUP_MODEL_NAME:-Qwen/Qwen3-0.6B}"
  log "model ready ($(( $(date +%s) - T0 ))s)"
fi

# ---------------------------------------------------------------- 5. serve (offline)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv >&2 || true
log "setup done in $(( $(date +%s) - T0 ))s; starting server (ready when GET /v1/stats -> 200)"
exec "$SPY" -m app.main
