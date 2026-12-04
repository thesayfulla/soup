"""Service configuration.

Every field can be overridden with an environment variable ``SOUP_<FIELD_NAME>``
(upper-case), e.g. ``SOUP_ROUND_TOKENS=12288``. The values here are the defaults
used on Kaggle 2x T4; tests construct ``Settings`` directly.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class Settings:
    # --- model -----------------------------------------------------------
    model_name: str = "Qwen/Qwen3-0.6B"
    # Local directory with the model (config, weights, tokenizer). When empty the
    # HF cache is used (populated by scripts/download_model.py before readiness).
    model_path: str = ""
    # "auto" = every visible CUDA device, else comma-separated list ("cuda:0,cuda:1", "cpu").
    devices: str = "auto"
    # Base model dtype. "auto" = float16 on CUDA (spec: fp16 base), float32 on CPU.
    base_dtype: str = "auto"

    # --- HTTP --------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8000

    # --- workers -----------------------------------------------------------
    # "process": one OS process per device (production). "thread": in-process
    # threads (tests / debugging; shares the GIL).
    worker_mode: str = "process"
    artifacts_dir: str = "/tmp/soup-backend/artifacts"
    warmup: bool = True

    # --- training engine -------------------------------------------------------
    # Real (unpadded) tokens one scheduling round may train, across all its jobs.
    round_tokens: int = 8192
    # While a fast job is at the head of the queue, batch rows only ride along in
    # its round up to min(this, the fast jobs' own tokens in the round): a fast
    # job advances one optimizer step per round, so a short round is what keeps
    # it inside max(60 s, 3x baseline). (Was a fixed 4096-token round: hetero
    # fast jobs ran at a median 3.3x the baseline time and missed 3x.)
    fast_fill_tokens: int = 1024
    # Padded tokens per forward/backward micro-batch (rows x padded length).
    micro_batch_tokens: int = 4096
    # Fixed cost of one more micro-batch (kernel launches), in padded-token
    # equivalents: the micro-batch split trades padding against this.
    micro_batch_overhead_tokens: int = 512
    # Tokens per chunk of the fused lm_head + cross-entropy (bounds logits memory).
    loss_chunk_tokens: int = 1024
    # Initial per-adapter loss scale for fp16 backward (dynamic, halves on overflow,
    # the step is then recomputed -- never skipped). 2**16 is the init_scale of the
    # torch GradScaler that the baseline (HF Trainer, fp16 AMP) starts from: a lower
    # scale makes the gradients through the fp16 base 64x smaller than the
    # baseline's and loses precision to fp16 underflow; too high only costs a redo.
    init_loss_scale: float = 65536.0
    # Compute dtype of the LoRA branch (adapter weights, grads and Adam state stay
    # fp32). "auto" = float16 on CUDA, float32 on CPU. The baseline (PEFT under
    # HF Trainer fp16 autocast) runs its LoRA matmuls in fp16 too; fp32 compute
    # cost ~20 MB of activation casts per token and ~1/4 of every micro-batch.
    lora_compute_dtype: str = "auto"

    # --- scheduling / memory -------------------------------------------------------
    # GPU memory reserved for adapters (params + grads + 2 Adam moments, fp32).
    adapter_memory_gb: float = 4.0
    max_jobs_per_worker: int = 64
    # A worker is handed more batch jobs while the per-step tokens of its unfinished
    # jobs are below round_tokens * dispatch_load_factor.
    dispatch_load_factor: float = 1.5
    # Used only for the advisory `deadline` field (the harness computes its own).
    baseline_tokens_per_s: float = 1100.0
    batch_window_s: float = 360.0
    fast_min_deadline_s: float = 60.0
    stats_interval_s: float = 2.0

    log_level: str = "INFO"

    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        values: dict[str, object] = {}
        for f in dataclasses.fields(cls):
            env = os.environ.get(f"SOUP_{f.name.upper()}")
            if env is None:
                continue
            values[f.name] = _parse(env, f.type)
        values.update(overrides)
        return cls(**values)  # type: ignore[arg-type]

    def model_source(self) -> str:
        return self.model_path or self.model_name


def _parse(raw: str, type_name: object) -> object:
    t = str(type_name)
    if t == "bool":
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if t == "int":
        return int(raw)
    if t == "float":
        return float(raw)
    return raw
