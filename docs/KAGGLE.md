# Running on Kaggle (2× T4)

## 1. Publish the code

```bash
git push origin <branch>      # the repo must be public, or cloneable by the notebook
git rev-parse HEAD            # full commit hash for the notebook
```

## 2. Competition notebook

Settings: **Accelerator GPU T4 ×2**, **Internet on**, harness kit dataset attached
(*Add Input*). In the template's *Solution* cell:

```python
REPO = 'https://github.com/<you>/soup-backend'
COMMIT = '<full 40-char hash>'
```

Leave `FILES` empty. The harness scripts run in the **image python** and need Soup
(kit README); make sure the notebook has this before the *Harness* cell:

```python
!pip install -q 'soup-cli[train]==0.78.0' && pip uninstall -y -q torchao
KIT = '/kaggle/input/<harness-kit-dataset>'   # folder with run_stand.sh, reference.json
```

Then run all cells; the *Harness* cell runs
`bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out` (~40 min) and
prints `score.md`. `run_stand.sh` starts our `run.sh` itself: do not start the service
yourself before it (port 8000 must be free), and stop any server from section 3 first.

## 3. Validate before the full harness run (recommended)

Add cells after the *Solution* cell (each is optional and independent). Run them
**before** the harness: they need the GPUs free.

```python
# 0) Quality gate preview with the KIT's own jobs, eval code and reference losses
#    (~10 min, no HTTP). The quality gate zeroes the score if it fails, so run this first.
!cd /kaggle/working/solution && pip install -q -r requirements/runtime.lock && \
   python -m bench.harness_quality --kit $KIT --per-scenario 8 --out /kaggle/working/hq
```

Prints mean/max loss shift per scenario vs `reference.json` with the harness
tolerances (mean ≤ +0.01, max ≤ +0.10). A/B a setting with e.g.
`--init-loss-scale 1024` (hypothesis 11).

```python
# a) GPU quality + isolation tests (~10 min). Uses the image python + pinned libs.
!cd /kaggle/working/solution && pip install -q -r requirements/runtime.lock && \
   pip install -q pytest datasets && python -m pytest -m gpu tests/gpu -s -q
```

```python
# b) Engine throughput/memory profile on one GPU (~5 min)
!cd /kaggle/working/solution && python -m bench.engine_bench --concurrency 1 4 8 16
```

```python
# c) Start the service exactly like the harness does, then a harness-like load test
import subprocess, time, urllib.request
srv = subprocess.Popen(['bash', '/kaggle/working/solution/run.sh'],
                       stdout=open('/kaggle/working/server.log', 'w'), stderr=subprocess.STDOUT)
t0 = time.time()
while True:
    try:
        if urllib.request.urlopen('http://127.0.0.1:8000/v1/stats', timeout=2).status == 200:
            break
    except Exception:
        time.sleep(1)
print(f'ready after {time.time() - t0:.0f}s')
```

```python
!cd /kaggle/working/solution && python -m bench.load_test --scenario steady tiny \
    --out /kaggle/working/load_test.json
```

```python
srv.terminate(); srv.wait()   # stop before running the official harness
```

Record the numbers in [HYPOTHESES.md](HYPOTHESES.md). The load test *estimates*
baseline times from the brief's means, so its ratios are indicative only — the
official harness is the source of truth.

## 4. Things to check in the logs

* `run.sh` prints the python/torch/CUDA versions and `dependency check ok`.
* `worker 0 ready on cuda:0` and `worker 1 ready on cuda:1`, each with
  `warmup_tokens_per_s`.
* During load: `/v1/stats` → `workers.*.busy_fraction`, `tokens_per_busy_s`,
  `padding_efficiency`, `mem_peak_mb`, `overflow_redos`, `oom_events`, `offloads`.

## 5. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| harness: `solution not ready within 5 minutes` | read `stand-out/solution.log` (the harness cell prints its tail). Run the notebook's startup-check cell first: it starts `run.sh` like the harness, prints the log, and leaves the venv and model cached, so the harness start is quick |
| `no python whose torch can use CUDA` / `no CUDA device visible` | accelerator is not GPU T4 ×2, or the image torch cannot see the driver. The service no longer falls back to CPU (CPU only with `SOUP_DEVICES=cpu`) |
| `CUDA out of memory` in `sdpa_attention_forward` during warm-up | transformers' `enable_gqa` SDPA path takes the O(L²) math kernel on T4 (sm75). Fixed by `app/training/attention.py` (KV heads repeated → memory-efficient kernel); the worker logs `memory-efficient SDPA kernel usable: True` |
| `dependency check` fails | the image changed; regenerate `requirements/runtime.lock` with `scripts/make_lock.sh` |
| `oom_events` > 0 | lower `SOUP_MICRO_BATCH_TOKENS` / `SOUP_ADAPTER_MEMORY_GB` (env vars are read by `app.main`) |
| quality preview: positive mean Δ | compare `--init-loss-scale 1024` vs the default 65536 and `--lora-dtype float32` vs the GPU default float16 (`SOUP_LORA_COMPUTE_DTYPE=float32` for the service) |
| many `overflow_redos` (each redo recomputes one step) | lower `SOUP_INIT_LOSS_SCALE` (e.g. 16384) if the quality preview still passes |
| one GPU idle | check `scheduler.devices` in `/v1/stats`; raise `SOUP_DISPATCH_LOAD_FACTOR` |
| `overflow_redos` large | fp16 overflow; lower `SOUP_INIT_LOSS_SCALE` |
| PEFT error mentioning torchao | torchao still installed in the image python: `pip uninstall -y torchao` |
