from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import build_service, create_app


@pytest.fixture(scope="session")
def service(tiny_model_dir, tmp_path_factory):
    settings = Settings(
        model_path=str(tiny_model_dir),
        devices="cpu,cpu",  # two workers, exercising the two-device scheduler
        worker_mode="thread",
        artifacts_dir=str(tmp_path_factory.mktemp("artifacts")),
        stats_interval_s=0.1,
        round_tokens=2048,
        micro_batch_tokens=1024,
    )
    svc = build_service(settings)
    svc.start(ready_timeout=120)
    yield svc
    svc.stop()


@pytest.fixture(scope="session")
def client(service):
    return TestClient(create_app(service))


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def wait_done(client, job_id: str, token: str, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/v1/jobs/{job_id}", headers=auth(token))
        assert r.status_code == 200
        body = r.json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} not finished after {timeout}s")
