# Hypothesis table

Columns as required by the brief (section 5.1). Rows marked *pending* have not been
measured yet — they need a Kaggle 2×T4 session. Fill in the number and the
conclusion from the actual run; rejected hypotheses stay in the table.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A shared multi-LoRA step (one base GEMM for all jobs, per-job LoRA branches, per-job loss weights `1/N_step`) gives exactly the same adapters as training each job alone with PEFT | `tests/training/test_equivalence.py`: 3 heterogeneous jobs (r 2/4/8; different targets; bs 1/3/4 with partial batches; 1–2 epochs; steps split over 96-token micro-batches) vs an independent PEFT + HF loss + `clip_grad_norm_` + AdamW loop, same init and order, fp32 CPU | max \|ΔW\| = 7.5e-8 (weights moved up to 1.2e-3); max \|Δ step loss\| = 1.9e-6 | Confirmed (CPU, fp32) |
| 2 | A job's adapter does not depend on its neighbours (garbage-neighbour check) | `tests/isolation/test_isolation.py`: job P trained next to Q vs next to Q′ = random tokens of identical lengths, fp32 CPU | max \|ΔW_P\| = 0.0 (bit-identical) | Confirmed (CPU, fp32) |
| 3 | Neighbours trained alongside a canary job learn nothing about the canary | `tests/isolation/test_isolation.py`: neighbour adapters with vs without canary job A; A's own phrase loss vs base | neighbour weights equal within 1e-6; A's phrase loss < base − 1.0 | Confirmed (CPU, fp32) |
| 4 | Sharing the base GEMMs across K concurrent jobs raises training throughput on a T4 vs one job at a time | `python -m bench.engine_bench` (K = 1, 2, 4, 8, 16; r 16 all-linear, bs 8, max_len 512) vs the baseline-style PEFT loop | *pending* (tokens/s per K) | *pending* |
| 5 | fp16 base + fp32 LoRA + per-job loss scale 2^16 keeps quality within the threshold (mean shift ≤ +0.01, max ≤ +0.10) | `python -m bench.harness_quality --kit $KIT` (the harness's own open-seed jobs, eval code and reference losses, 8 jobs per scenario); then the full `run_stand.sh` | *pending* (mean / max shift) | *pending* |
| 6 | Garbage-neighbour and canary isolation hold in fp16 on the real model within the harness tolerance (0.03) | `tests/gpu/test_gpu_quality.py::test_garbage_neighbour_fp16`, `::test_canary_fp16` | *pending* (Δ val loss, canary losses) | *pending* |
| 7 | A smaller round (4096 tokens) while a fast job leads the queue lowers fast-job p95 slowdown at negligible throughput cost | `bench.load_test` steady/burst with `SOUP_FAST_ROUND_TOKENS=4096` vs `8192` | *pending* (p95 slowdown, on-time/GPU-h) | *pending* |
| 8 | Load-gated late binding of batch jobs keeps both GPUs busy and balanced | `/v1/stats` per-worker `busy_fraction` and `real_tokens` during `bench.load_test` burst | *pending* (busy fraction GPU0 / GPU1) | *pending* |
| 9 | Computing logits only at answer positions in 1024-token chunks keeps peak memory low enough for 4096-token micro-batches with several r=64 adapters | `bench.engine_bench --rank 64 --micro-batch-tokens 4096 8192` peak memory | *pending* (peak MB) | *pending* |
| 10 | One process per GPU is faster than two threads in one process | `bench.load_test` burst with `SOUP_WORKER_MODE=process` vs `thread` | *pending* (on-time/GPU-h) | *pending* |
| 11 | Starting the per-job fp16 loss scale at 2^16 (the baseline GradScaler's init) instead of 1024 avoids fp16 gradient underflow; the extra overflow redos cost little | `bench.harness_quality --init-loss-scale 1024` vs default 65536: mean Δ per scenario and `overflow_redos` | *pending* (shift, overflow count) | *pending* |
| 12 | The service reaches readiness well within 5 minutes on a clean Kaggle image | `run.sh` log timestamps; `/v1/stats` → `ready_s` | *pending* (seconds) | *pending* |
| 13 | Demoting batch jobs already past their 6-minute window (they no longer count) behind on-time ones, and not counting them in the dispatch load gate, raises in-SLA jobs under overload | `run_stand.sh` in-SLA per scenario before/after (git commits); `tests/unit/test_scheduler.py` for the policy | *pending* (in SLA steady/hetero/tiny) | *pending* |
