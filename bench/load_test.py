"""Harness-like load test against a running service (python -m bench.load_test).

Replays the brief's scenarios in real time, polls every 0.25 s, downloads each
adapter when done, and reports the brief's metrics. Baseline times per job are
ESTIMATED from the reference means (the real harness measures them), so the
ratios printed here are indicative only -- the official harness is the source
of truth.

    python -m bench.load_test --scenario steady tiny --out /kaggle/working/lt.json
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import tarfile
import threading
import time
import urllib.error
import urllib.request

from bench.data import REFERENCE, fast_deadline, geometric_mean, load_pool, scenario

BASE = "http://127.0.0.1:8000"


def _call(method: str, path: str, body: dict | None = None, token: str | None = None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def run_scenario(name: str, seed: int, pool: dict, time_scale: float) -> dict:
    plan = scenario(name, seed, pool)
    results: list[dict] = [{} for _ in plan]
    t0 = time.time()

    def one(i: int) -> None:
        job = plan[i]
        delay = t0 + job.arrival * time_scale - time.time()
        if delay > 0:
            time.sleep(delay)
        arrived = time.time()
        status, raw = _call("POST", "/v1/jobs", job.body)
        if status != 200:
            results[i] = {"error": f"POST {status} {raw[:200]!r}"}
            return
        created = json.loads(raw)
        jid, tok = created["job_id"], created["token"]
        while True:
            time.sleep(0.25)
            status, raw = _call("GET", f"/v1/jobs/{jid}", token=tok)
            st = json.loads(raw)
            if st["status"] in ("done", "failed"):
                break
        if st["status"] != "done":
            results[i] = {"error": "failed", "tier": job.body["tier"]}
            return
        status, raw = _call("GET", f"/v1/jobs/{jid}/adapter", token=tok)
        finished = time.time()
        names: list[str] = []
        if status == 200:
            with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
                names = tar.getnames()
        results[i] = {
            "tier": job.body["tier"],
            "arrival": arrived - t0,
            "latency": finished - arrived,
            "finished": finished - t0,
            "est_baseline_s": job.est_baseline_s,
            "adapter_ok": status == 200
            and sorted(names) == ["adapter_config.json", "adapter_model.safetensors"],
            "loss": st["loss"],
            "steps": st["total_steps"],
        }

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(plan))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    ok = [r for r in results if "latency" in r]
    errors = [r for r in results if "error" in r]
    first = min(r["arrival"] for r in ok) if ok else 0.0
    last = max(r["finished"] for r in ok) if ok else 0.0
    gpu_hours = 2.0 * (last - first) / 3600.0

    def on_time(r: dict) -> bool:
        limit = fast_deadline(r["est_baseline_s"]) if r["tier"] == "fast" else 360.0
        return r["adapter_ok"] and r["latency"] <= limit

    n_on_time = sum(1 for r in ok if on_time(r))
    per_gpu_hour = n_on_time / gpu_hours if gpu_hours > 0 else 0.0
    fast = sorted(r["latency"] / r["est_baseline_s"] for r in ok if r["tier"] == "fast")
    batch_wait = [r["latency"] for r in ok if r["tier"] == "batch"]
    return {
        "scenario": name,
        "jobs": len(plan),
        "delivered": len(ok),
        "errors": errors[:5],
        "on_time": n_on_time,
        "makespan_s": round(last - first, 1),
        "on_time_per_gpu_hour": round(per_gpu_hour, 1),
        "est_ratio_vs_baseline": round(per_gpu_hour / REFERENCE[name]["per_gpu_hour"], 3),
        "fast_slowdown_p50": round(statistics.median(fast), 2) if fast else None,
        "fast_slowdown_p95": round(fast[min(len(fast) - 1, int(0.95 * len(fast)))], 2)
        if fast
        else None,
        "batch_max_wait_s": round(max(batch_wait), 1) if batch_wait else None,
        "mean_final_loss": round(statistics.mean(r["loss"] for r in ok if r["loss"]), 4)
        if ok
        else None,
    }


def main() -> None:
    global BASE
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", nargs="+", default=["steady", "burst", "mixed", "tiny"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="<1 compresses arrivals (overload test); 1.0 = brief timing",
    )
    p.add_argument("--base-url", default=BASE)
    p.add_argument("--out", default="")
    args = p.parse_args()
    BASE = args.base_url
    pool = load_pool(args.seed)
    reports = []
    for name in args.scenario:
        print(f"=== scenario {name}", flush=True)
        rep = run_scenario(name, args.seed, pool, args.time_scale)
        reports.append(rep)
        print(json.dumps(rep, indent=1), flush=True)
        _, raw = _call("GET", "/v1/stats")
        print("stats:", raw.decode()[:2000], flush=True)
    if len(reports) == 4:
        print(
            "estimated score (geomean):",
            round(geometric_mean([r["est_ratio_vs_baseline"] for r in reports]), 3),
        )
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(reports, fh, indent=1)


if __name__ == "__main__":
    main()
