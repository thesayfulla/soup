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

Leave `FILES` empty. Then run all cells; the *Harness* cell runs
`bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out` (~40 min) and
prints `score.md`.

## 3. Validate before the full harness run (recommended)

Add cells after the *Solution* cell (each is optional and independent):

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
| `dependency check` fails | the image changed; regenerate `requirements/runtime.lock` with `scripts/make_lock.sh` |
| `oom_events` > 0 | lower `SOUP_MICRO_BATCH_TOKENS` / `SOUP_ADAPTER_MEMORY_GB` (env vars are read by `app.main`) |
| one GPU idle | check `scheduler.devices` in `/v1/stats`; raise `SOUP_DISPATCH_LOAD_FACTOR` |
| `overflow_redos` large | fp16 overflow; lower `SOUP_INIT_LOSS_SCALE` |
| PEFT error mentioning torchao | torchao still installed in the image python: `pip uninstall -y torchao` |
