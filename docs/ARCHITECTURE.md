# Architecture notes

Decisions, the maths behind the shared step, and known limitations.

## Decisions

| # | Decision | Why | Alternatives considered |
|---|---|---|---|
| D1 | Custom multi-LoRA layer + custom autograd backward | Exact control of per-job gradients, loss normalisation and optimizer; PEFT mixed-adapter batches are inference-only; Punica/S-LoRA/LoRAX lack backward/optimizer | mLoRA (shared training, but different data/optimizer conventions → re-implementing the spec on top is riskier than ~400 tested lines) |
| D2 | Gradients written straight into per-job flat fp32 buffers | One norm kernel + one fused AdamW per job; isolation is structural (no other code path writes the buffer) | autograd leaf params per module (≈400 tensors/job; per-tensor clip/AdamW) |
| D3 | Right padding, causal SDPA, no attention mask, length-sorted micro-batches | Padding is provably inert under causal attention; keeps SDPA's `is_causal` fast path on T4 (no FlashAttention-2 on sm75) | packing with block-diagonal masks (needs a mask → no `is_causal`, quadratic over the packed length) |
| D4 | Fused chunked lm_head + CE on answer positions only | Qwen3 vocab is 151 936; full logits for 4k tokens would be > 2 GB fp16 + fp32 upcast | HF `labels=` path |
| D5 | One worker process per GPU | Many small kernel launches per step; two devices in one interpreter would contend for the GIL | threads (kept as `worker_mode=thread` for tests) |
| D6 | Late-binding dispatch (load-gated), step-boundary preemption by round planning | Balances GPUs without moving optimizer state; preemption without losing work | eager assignment; killing/restarting jobs |
| D7 | Per-job dynamic loss scale, recompute on overflow | fp16 backward through the frozen base; one job's overflow must not affect others; every step must be completed | global GradScaler (would couple jobs and skip steps) |
| D8 | Reference formatting imported from `soup_cli` at runtime | The harness formats with the same functions; 0.37 ms/example is cheap | re-implementation (risk of off-by-one in the masked span) |
| D9 | venv with `--system-site-packages` in `run.sh` | Pins our libraries without reinstalling torch and without modifying the environment the harness itself runs in | installing into the image python |

## Gradient equivalence

For job j, step t: let `S` be the set of answer tokens of the step's examples,
`N = |S|`, `ℓ_k` the token cross-entropies. The required step loss is
`L_j = (1/N) Σ_{k∈S} ℓ_k`.

The engine back-propagates, per micro-batch m, `T_m = Σ_j Σ_{k∈S_j ∩ m} (c_j / N_j) ℓ_k`
with `c_j` the job's loss scale. Because

1. job j's adapter parameters `θ_j` only enter the computation of rows of job j
   (forward: `out[rows_j]` uses `θ_j`, other rows do not), and
2. rows never interact (attention is within a row, everything else is row-wise),

`∂ℓ_k/∂θ_j = 0` for every token k of another job. Summing over micro-batches,

```
Σ_m ∂T_m/∂θ_j = (c_j / N_j) Σ_{k∈S_j} ∂ℓ_k/∂θ_j = c_j · ∂L_j/∂θ_j
```

The finaliser multiplies by `min(1, 1/(‖g_j‖/c_j + 1e-6)) / c_j`, which is unscale
followed by `clip_grad_norm_(max_norm=1.0)` (same formula as PyTorch), then runs AdamW.

Padding: a padded position p of row r only influences positions ≥ p of row r under
causal attention; all real tokens precede it, so no trained logit depends on it, and
its activation gradient is exactly zero.

Empirically (CPU, fp32): final adapters of three heterogeneous jobs trained together,
with steps split over micro-batches of 96 tokens, differ from an independent PEFT +
HF-loss + `clip_grad_norm_` + AdamW implementation by ≤ 7.5e-8 (weights moved by up to
1.2e-3); step losses by ≤ 1.9e-6 (`tests/training/test_equivalence.py`).

## Failure handling

| Event | Handling |
|---|---|
| Non-finite gradient for a job | discard that job's step, halve its loss scale, recompute; other jobs unaffected; give up after 12 retries (or 3 if the forward loss itself is non-finite) → job `failed`, logged |
| CUDA OOM in a round | restart the current step of every job in the round, halve `micro_batch_tokens` (≥ 256), retry |
| Other exception in a round | logged with traceback; steps restarted; a job failing 3 times is marked `failed` |
| Export error | job `failed`, logged |
| Worker process dies | detected by the event pump; its unfinished jobs are re-queued (from scratch) to the surviving GPU |
| Tokenisation error | job `failed`, logged |

Nothing is swallowed silently: every path logs and is visible in `/v1/stats`.

## Known limitations / next steps

* **Not yet measured on T4.** Tuning of `round_tokens`, `micro_batch_tokens`,
  `adapter_memory_gb` and the dispatch load factor must be done with
  `bench/engine_bench.py` and `bench/load_test.py` on Kaggle.
* **Per-segment kernel launches.** The LoRA branch loops over the jobs in a
  micro-batch (≈6 launches forward, ≈8 backward per job per module). With many tiny
  jobs per round (Tiny scenario) CPU launch overhead may dominate; the fix is a
  concatenated-adapter formulation (`X·[A_1;…;A_K]ᵀ` masked per row block, then
  `·[B_1;…;B_K]`), mathematically identical and with a constant number of launches.
* **No migration** of a paused job between GPUs; balance relies on late binding.
* **Harness kit** (organisers' Kaggle dataset, kept out of git) was checked
  statically against the service: start/stop contract (`setsid bash run.sh`, ready on
  `GET /v1/stats`, process-group SIGTERM), API checks (fields, 409/404/400), tar with
  exactly two regular files, Soup formatting with the job's `max_len`, optimizer per
  `soup train` defaults (AdamW wd 0.01, clip 1.0, constant lr, fp16 AMP). The quality
  gate is previewed on Kaggle with `bench/harness_quality.py`, which runs the kit's own
  job generator and evaluation.
