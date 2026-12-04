# soup-backend: many LoRAs, one frozen Qwen3-0.6B

Writeup for the Kaggle competition *Backend: Cheap Fine-Tuning of Many LoRAs on One
Model*. The service keeps one frozen fp16 `Qwen/Qwen3-0.6B` resident on each T4 and
trains the LoRA adapters of many users **in shared forward/backward passes**, while
every job keeps its own gradients, optimizer, loss normalisation and fp16 loss scale.

* Code: <https://github.com/thesayfulla/soup>. The notebook clones a pinned commit
  and runs `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`.
* **Harness score on the open seed: 1.830** (pass threshold 1.2). Every gate passed:
  API, quality, isolation, all four scenarios. 0 jobs failed, 0 adapters missing.
  Tie-break mean fast p95 slowdown: 1.434.

## Results

Full `run_stand.sh` on Kaggle 2×T4, commit `e4d5ac9`:

| Scenario | In SLA | GPU-h | In SLA per GPU-h | Baseline | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|
| Steady | 40/40 | 0.137 | 292.2 | 182.1 | **1.605** | 0.72 / 1.51 | 39 | −0.0022 / 0.0076 |
| Burst | 56/56 | 0.165 | 339.7 | 114.9 | **2.957** | 1.16 / 1.52 | 297 | −0.0003 / 0.0131 |
| Mixed | 30/30 | 0.193 | 155.8 | 128.5 | **1.212** | 1.07 / 1.37 | 115 | +0.0013 / 0.0183 |
| Tiny | 60/60 | 0.102 | 590.1 | 302.8 | **1.949** | 1.12 / 1.34 | 65 | +0.0036 / 0.0813 |

Isolation results:
* Garbage neighbour: Δ 0.0002 (tolerance 0.03).
* Canary: neighbour phrase-loss shifts ≤ 0.0042 (tolerance 0.03). Adapter A learned the
  phrase: base 7.31 → 1.14.
* Access: wrong, foreign or missing token → 404.

The service is ready in 27–29 s.

How the score developed (each row is a full harness run; details in the hypothesis
table):

| Commit | Change | Steady | Burst | Mixed | Tiny | Score |
|---|---|---|---|---|---|---|
| `9152461` | first run that starts on T4 (SDPA without `enable_gqa`) | 1.337 | 1.633 (44/56) | 1.073 (28/30) | 2.032 | 1.477 |
| `2de42a5` | shortest-first in 60 s deadline buckets; short fast-led rounds | 1.305 | 1.758 (48/56) | 1.121 (30/30) | 1.884 | 1.484 |
| `e4d5ac9` | fp16 LoRA branch in place; DP micro-batch split | 1.605 | 2.957 (56/56) | 1.212 | 1.949 | **1.830** |

## How the service works

```
                     API process (FastAPI, port 8000)
 POST /v1/jobs ──► validate (400) ──► JobManager (queued, token hash)
                                          │
                    tokenizer thread (soup_cli reference formatting, fast jobs first)
                                          │
              Scheduler: fast now; batch by 60 s deadline bucket, then shortest
                        first, load-gated late binding to the least-loaded GPU
                         ┌────────────────┴────────────────┐
                  mp.Queue                                mp.Queue
                         ▼                                 ▼
       worker process 0 (cuda:0)               worker process 1 (cuda:1)
       frozen fp16 Qwen3-0.6B                  frozen fp16 Qwen3-0.6B
       MultiLoRALinear x 196                   MultiLoRALinear x 196
       jobs: adapter + AdamW each              jobs: adapter + AdamW each
       rounds of shared fwd/bwd                rounds of shared fwd/bwd
                         │  events: started/progress/done/failed/stats
                         └──────────────► event pump ──► JobManager / Scheduler
 GET /v1/jobs/{id}[/adapter] ◄── bearer token check (404) ◄── ArtifactStore (adapter.tar)
```

### A job's path

1. **POST /v1/jobs.** The request is validated (bad tier or examples without `output`
   → 400). The service assigns its own `job_id` and a 256-bit token, so a repeated
   client `job_id` is never a 400. It answers `{job_id, token, tier, deadline}`
   immediately. `deadline` is an advisory estimate.
2. **Tokenisation** runs on a background thread, fast jobs first. It uses the reference
   formatting itself (`soup_cli.data.formats` +
   `soup_cli.data.loss_mask.build_assistant_only_labels`, truncated at the job's
   `max_len`), so the loss mask is exactly the harness's. Each example keeps only the
   positions that carry answer tokens.
3. **Scheduling** (`app/scheduler/`, details below) binds the job to a GPU worker.
4. **Training** in the worker: one optimizer step per round, shared with other jobs.
5. **Export.** The flat adapter is written as the two PEFT files
   (`adapter_config.json` + `adapter_model.safetensors`, PEFT key names) in a
   two-member tar. Only then does the status become `done`.

### The shared training step (`app/training/`)

* **Multi-LoRA layer.** Every LoRA-able linear of the 28 decoder layers (7 × 28 = 196)
  is wrapped once at startup. A micro-batch holds the rows of several jobs, grouped
  so that each job owns a contiguous row range. The frozen base GEMM `y = x Wᵀ` runs
  **once for all rows**. Each job's branch `s_j · (x_j A_jᵀ) B_jᵀ` is then added in
  place into its rows of `y`. A custom autograd function writes each job's gradient
  straight into that job's private flat fp32 gradient buffer.
* **Precision.** The base is fp16. Adapter weights, gradients and Adam moments are
  fp32. The LoRA matmuls run in fp16 on GPU, like the baseline's PEFT layers under
  HF Trainer fp16 autocast. No activation-sized tensor is converted between dtypes.
* **Loss.** Step loss = mean over all answer tokens of the step's examples. Every
  token is weighted by `1 / (answer tokens in its job's step)`, so one backward over
  a shared batch yields each job's own step gradient. lm_head + cross-entropy is
  fused and chunked over answer positions only (Qwen3's 151,936-token vocabulary
  never materialises full logits).
* **Micro-batches.** A round's rows are sorted by length and split by an exact
  dynamic programme. It minimises padded tokens plus a fixed per-micro-batch cost
  (`micro_batch_overhead_tokens`), within `micro_batch_tokens` per micro-batch.
  Right padding with causal attention needs no mask; padding never touches real
  tokens.
* **Attention on T4.** transformers' SDPA passes `enable_gqa=True` when there is no
  mask. On sm75 that forces the math kernel, which kept a full fp32 attention matrix
  per layer and ran out of memory. `app/training/attention.py` repeats the KV heads
  instead, so PyTorch uses the memory-efficient kernel. The result is the same
  attention.
* **Optimizer.** It follows brief 1.4 for each job separately:
  * AdamW (0.9, 0.999, eps 1e-8, weight decay 0.01), PyTorch's fused implementation;
  * gradient-norm clipping at 1.0;
  * constant lr, no warmup;
  * LoRA dropout 0; PEFT init (Kaiming-uniform A, zero B).
  * Steps per job: ⌈n / batch_size⌉ × epochs. The last step of an epoch takes the
    remainder, and there is no early stopping.
* **fp16 stability.** Each job has its own dynamic loss scale, starting at 2¹⁶ like the
  baseline's GradScaler. On a non-finite gradient the step is **recomputed** at half
  the scale (never skipped), and only for that job. All jobs that finish a step in a
  round share one host sync.

### Scheduling (`app/scheduler/`, `app/workers/gpu_worker.py`)

* **Fast jobs** are dispatched at once to the GPU with the least outstanding fast
  work. A round led by fast jobs takes batch rows only up to
  `min(fast_fill_tokens, the fast jobs' own tokens)`. A fast job advances one
  optimizer step per round, so short rounds keep it well inside max(60 s, 3× the
  baseline time).
* **Batch jobs** wait in a global queue. They are ordered by deadline in **60 s
  buckets**, then by **shortest remaining work**. Exact EDF would degrade to FIFO,
  because a burst's deadlines differ only by our receive times (milliseconds).
  Shortest-first is optimal for a common deadline. A job is bound to a GPU only while
  that GPU's in-flight per-step load is below `round_tokens × dispatch_load_factor`
  (late binding balances both GPUs without migrating state).
* **Late jobs.** A batch job past its window no longer counts in the load gate. It
  trains only on spare capacity, behind jobs that can still be on time, and is still
  delivered.
* **Preemption and memory.** Jobs that do not fit in a round pause at a step boundary,
  keeping their state. Adapters beyond the `adapter_memory_gb` budget are offloaded to
  CPU RAM. A CUDA OOM halves the micro-batch size and restarts the affected steps.

### Startup (`run.sh`)

`run.sh` does the following, in order:

1. Picks the image python whose torch sees CUDA. It never falls back to CPU.
2. Removes torchao.
3. Creates a venv with `--system-site-packages` and installs the pinned
   `requirements/runtime.lock`. The image's torch, triton and numpy versions are
   pip constraints, so torch is never reinstalled.
4. Downloads Qwen3-0.6B.
5. Sets `HF_HUB_OFFLINE=1`: no network after readiness.
6. Starts one worker per GPU. Each loads the model, warms up with a synthetic job,
   and checks the attention kernel.

`GET /v1/stats` returns 200 only after this.

### Isolation guarantees

* **Data and gradients.** Rows never interact in a transformer forward (attention is
  within a row; norms and MLP are row-wise). A job's adapter only sees its own rows.
  Its gradient buffer is only written by its own rows' backward. Loss weights,
  clipping, AdamW and the loss scale are per job.
* **Fresh training.** An adapter is created from the job's seed at first use. Nothing
  is cached or reused between jobs, even identical ones.
* **No harness detection.** Every job goes through the same code path.
* **Access.** Tokens are stored as SHA-256 and compared in constant time. A missing,
  wrong or foreign token and an unknown job all return the identical 404 body.

## Hypotheses

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A shared multi-LoRA step (one base GEMM for all jobs, per-job LoRA branches, per-job loss weights `1/N_step`) gives exactly the same adapters as training each job alone with PEFT | `tests/training/test_equivalence.py`: 3 heterogeneous jobs (r 2/4/8, different targets, bs 1/3/4 with partial batches, 1–2 epochs, steps split over 96-token micro-batches) vs an independent PEFT + HF loss + `clip_grad_norm_` + AdamW loop, same init and order, fp32 CPU | max \|ΔW\| = 7.5e-8 (weights moved up to 1.2e-3); max \|Δ step loss\| = 1.9e-6 | Confirmed |
| 2 | A job's adapter does not depend on its neighbours | `tests/isolation/test_isolation.py`: P trained next to Q vs next to random tokens of identical lengths (fp32 CPU); harness garbage-neighbour check on T4 | CPU: max \|ΔW_P\| = 0.0; harness: Δ val loss 0.0002 (tolerance 0.03) | Confirmed |
| 3 | Neighbours trained next to a canary job learn nothing about the canary | `tests/isolation/test_isolation.py`; harness canary check | CPU: neighbour weights equal within 1e-6; harness: neighbour shifts ≤ 0.0042 (tolerance 0.03), A: 7.31 → 1.14 | Confirmed |
| 4 | Sharing the base GEMMs across concurrent jobs needs much less GPU time than one job at a time | Harness burst: 56 jobs, all batch jobs at t = 0 | 2 × 297 s = 594 GPU-s vs the baseline's 1,128 GPU-s (2 × 564 s) | Confirmed (1.9× less GPU time); a sweep over the number of concurrent jobs was not run |
| 5 | fp16 base + fp32 adapter weights + per-job loss scale keeps quality within the threshold (mean shift ≤ +0.01, max ≤ +0.10) | Full harness, every adapter of all scenarios | mean Δ −0.0022 / −0.0003 / +0.0013 / +0.0036; max Δ 0.081 (Tiny) | Confirmed |
| 6 | Without a fix, transformers' SDPA with `enable_gqa` falls back to the math kernel on T4 (sm75) and runs out of memory | Kaggle startup log before / after `app/training/attention.py` | before: CUDA OOM, 14.4 GiB held in attention on both GPUs during warm-up; after: ready in 28 s | Confirmed |
| 7 | A fixed 4096-token round while a fast job leads keeps fast jobs inside max(60 s, 3× baseline) | Full harness, commit `9152461` | fast slowdown p50 / p95: Steady 2.17 / 4.12, Burst 3.36 / 5.38, Mixed 3.34 / 4.21; Mixed 28/30 in SLA | Rejected: fast jobs with a baseline time > 20 s missed 3× (replaced by 9) |
| 8 | Comparing batch deadlines exactly gives EDF; in 60 s buckets plus shortest remaining first, the burst finishes more jobs on time | Full harness `9152461` → `2de42a5`; `tests/unit/test_scheduler.py::test_burst_*` | Burst 44/56 → 48/56 in SLA, ratio 1.633 → 1.758; the 8 remaining misses were the 8 longest jobs | Confirmed: deadlines were ms apart, so exact EDF was FIFO |
| 9 | Fast-led rounds with batch fill ≤ min(1024, the fast jobs' tokens) cut fast slowdown enough for 3× deadlines | Full harness `9152461` → `2de42a5` | Mixed 28/30 → 30/30, fast p95 4.21 → 2.44; Burst fast p95 5.38 → 2.28; Steady ratio 1.337 → 1.305, Tiny 2.03 → 1.88 | Confirmed for latency; costs some batch throughput (score 1.477 → 1.484) |
| 10 | The engine was overhead-bound, not FLOP-bound, and an fp16 LoRA branch added in place (no fp32 activation copies, ~20 MB/token) plus an exact DP micro-batch split (padding efficiency was 0.62–0.66) remove most of it | `/v1/stats` of `2de42a5`; full harness `2de42a5` → `e4d5ac9` | before: 1,528–1,792 real tokens per busy second, 0.64 s per micro-batch for ~1,140 real tokens; after: makespan Burst 428 → 297 s, Steady 303 → 246 s, Mixed 375 → 347 s, Tiny 189 → 183 s; Burst 48/56 → 56/56; score 1.484 → 1.830; quality unchanged (mean Δ within 1e-4) | Confirmed (both changes shipped together; their separate shares were not measured) |
| 11 | Load-gated late binding keeps both GPUs busy and balanced | `/v1/stats` after a full harness run (`2de42a5`) | busy fraction 0.85 / 0.82; jobs 99 / 88; real tokens 2.14 M / 1.76 M | Confirmed |
| 12 | 4096-token micro-batches with chunked logits fit in a T4 next to many adapters (up to r = 64 in Mixed) | `/v1/stats` after a full harness run (`2de42a5`) | peak 12,124 / 11,559 MB of 15,360; 0 OOM events; 0 offloads | Confirmed |
| 13 | Starting each job's loss scale at 2¹⁶ (the baseline GradScaler's init) costs few recomputed steps | `/v1/stats` `overflow_redos` (`2de42a5`) | 18 redone steps out of 5,733 (0.3 %) with quality passing | Confirmed; a 1024 start was not compared |
| 14 | The service is ready well within 5 minutes on a fresh Kaggle session | harness `ready.txt` | 27–29 s (notebook startup check first fills the venv and model cache); the same `run.sh` from a fresh session passed the notebook's 300 s check | Confirmed |

Shipped but not measured separately:
* Demoting batch jobs past their window behind on-time ones (it shipped together with
  other changes).
* One process per GPU instead of two threads (chosen by design: the training loop
  launches many small kernels, and two GPUs must not share one Python interpreter).

## Third-party code and licences

| Component | Used for | Licence | Link |
|---|---|---|---|
| PyTorch | tensors, autograd, SDPA, fused AdamW | BSD-3-Clause | <https://github.com/pytorch/pytorch> |
| Hugging Face Transformers | Qwen3 model, tokenizer, attention registry; `attention.py` follows its `sdpa_attention_forward` / `repeat_kv` | Apache-2.0 | <https://github.com/huggingface/transformers> |
| PEFT | adapter format (export keys, `adapter_config.json`); reference in tests | Apache-2.0 | <https://github.com/huggingface/peft> |
| soup-cli 0.78.0 | reference formatting and loss mask (`soup_cli.data.formats`, `build_assistant_only_labels`) | Apache-2.0 | <https://pypi.org/project/soup-cli/> |
| safetensors | adapter weights file | Apache-2.0 | <https://github.com/huggingface/safetensors> |
| huggingface_hub, tokenizers, accelerate | model download, tokenisation, transformers dependency | Apache-2.0 | <https://github.com/huggingface> |
| FastAPI, Starlette, Uvicorn, Pydantic | HTTP API, server, validation | MIT, BSD-3-Clause, BSD-3-Clause, MIT | <https://github.com/fastapi/fastapi>, <https://github.com/encode/starlette>, <https://github.com/encode/uvicorn>, <https://github.com/pydantic/pydantic> |
| Qwen/Qwen3-0.6B | frozen base model | Apache-2.0 | <https://huggingface.co/Qwen/Qwen3-0.6B> |
| databricks-dolly-15k | harness data (the service never reads it) | CC BY-SA 3.0 | <https://huggingface.co/datasets/databricks/databricks-dolly-15k> |

Pinned versions: `requirements/runtime.lock`. Everything else in this repository was
written for this competition.

## Repository

| Path | What it holds |
|---|---|
| `run.sh` | entry point used by the harness |
| `app/api`, `app/schemas`, `app/core` | HTTP API, request validation, settings, tokens |
| `app/services` | job registry, tokenizer thread, event handling |
| `app/scheduler` | priority policy and global dispatcher |
| `app/workers` | worker pool and per-GPU round loop |
| `app/training` | multi-LoRA layer, trainer, loss, attention, export |
| `app/storage` | adapter tar files |
| `bench/` | engine benchmark, harness-like load test, quality preview against the harness kit (`harness_quality.py`) |
| `docs/` | architecture decisions, Kaggle runbook |

## Testing

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q                 # CPU suite (tiny random Qwen3 + real tokenizer)
.venv/bin/ruff check app tests bench
# on a GPU machine (Kaggle):
python -m pytest -m gpu tests/gpu -s          # fp16 quality vs a baseline-style reference, isolation
python -m bench.harness_quality --kit $KIT    # quality gate preview with the harness kit's own jobs
```

| Layer | Files | What it checks |
|---|---|---|
| unit | `tests/unit/` | schema validation, ids/tokens, auth, state machine, scheduler policy (buckets, late jobs), micro-batch split, device selection, attention, template + mask, step plan, export/tar |
| integration | `tests/integration/` | the four endpoints over HTTP with two live workers: lifecycle, 409, 400, 404 variants, stats |
| training | `tests/training/` | frozen base, LoRA grads, AdamW update, step loss = HF masked CE, fresh training, overflow → recompute, PEFT load + identical logits, **shared == independent PEFT reference** |
| isolation | `tests/isolation/` | canary, garbage neighbour, access isolation |
| gpu | `tests/gpu/` | fp16 quality shift vs reference, canary/garbage with harness tolerances |

## Configuration

All settings are in `app/core/config.py` and can be overridden with `SOUP_<NAME>`
environment variables. Defaults used for the results above:

| Setting | Default | Meaning |
|---|---|---|
| `round_tokens` | 8192 | real tokens per shared round |
| `fast_fill_tokens` | 1024 | batch tokens allowed in a fast-led round (capped by the fast jobs' own tokens) |
| `micro_batch_tokens` | 4096 | padded tokens per micro-batch |
| `micro_batch_overhead_tokens` | 512 | per-micro-batch cost used by the DP split |
| `lora_compute_dtype` | `auto` | fp16 on GPU, fp32 on CPU |
| `init_loss_scale` | 65536 | initial per-job fp16 loss scale |
| `dispatch_load_factor` | 1.5 | in-flight per-step load per GPU, as a multiple of `round_tokens` |
| `adapter_memory_gb` | 4.0 | GPU memory for adapters before offloading to RAM |

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (decisions, gradient maths,
failure handling) and [docs/KAGGLE.md](docs/KAGGLE.md) (runbook, troubleshooting).
