"""HTTP contract of the four endpoints (brief section 1.2)."""

from __future__ import annotations

import io
import tarfile

import pytest

from tests.conftest import job_payload
from tests.integration.conftest import auth, wait_done

pytestmark = pytest.mark.tokenizer


def _create(client, **kw):
    r = client.post("/v1/jobs", json=job_payload(**kw))
    assert r.status_code == 200, r.text
    return r.json()


def test_create_returns_contract_fields(client):
    body = _create(client, n=6, tier="batch")
    assert set(body) == {"job_id", "token", "tier", "deadline"}
    assert body["tier"] == "batch"
    assert body["job_id"] != "client-label"  # the service assigns its own id
    assert isinstance(body["deadline"], float)


def test_repeated_client_job_id_is_not_rejected(client):
    a, b = _create(client, n=4), _create(client, n=4)
    assert a["job_id"] != b["job_id"]


def test_full_lifecycle_and_adapter_download(client):
    job = _create(client, n=10, batch_size=3, epochs=2)
    status = client.get(f"/v1/jobs/{job['job_id']}", headers=auth(job["token"])).json()
    assert set(status) == {"status", "done_steps", "total_steps", "loss", "done_at"}
    assert status["total_steps"] == 8  # ceil(10/3) * 2
    final = wait_done(client, job["job_id"], job["token"])
    assert final["status"] == "done"
    assert final["done_steps"] == final["total_steps"] == 8
    assert final["loss"] is not None and final["done_at"] is not None

    r = client.get(f"/v1/jobs/{job['job_id']}/adapter", headers=auth(job["token"]))
    assert r.status_code == 200
    with tarfile.open(fileobj=io.BytesIO(r.content)) as tar:
        members = tar.getmembers()
        assert sorted(m.name for m in members) == [
            "adapter_config.json",
            "adapter_model.safetensors",
        ]
        assert all(m.isfile() for m in members)


def test_adapter_not_ready_is_409(client, service):
    # 200 examples on a 1-row-per-step job keeps it busy long enough to observe.
    job = _create(client, n=200, batch_size=1)
    r = client.get(f"/v1/jobs/{job['job_id']}/adapter", headers=auth(job["token"]))
    assert r.status_code == 409
    wait_done(client, job["job_id"], job["token"], timeout=120)


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b'{"tier": "fast"}',
        b'{"tier": "warp", "lora": {"r": 4, "alpha": 8, "targets": ["q_proj"]}, '
        b'"train": {"lr": 1e-4, "epochs": 1, "batch_size": 1, "max_len": 128, "seed": 1}, '
        b'"examples": [{"instruction": "a", "output": "b"}]}',
    ],
)
def test_invalid_job_is_400(client, body):
    r = client.post("/v1/jobs", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_auth_failures_are_404_and_indistinguishable(client):
    a = _create(client, n=4)
    b = _create(client, n=4)
    bad = [
        {},  # no token
        {"Authorization": "Bearer wrong"},
        {"Authorization": f"Basic {a['token']}"},
        auth(b["token"]),  # another job's token
    ]
    for path in (f"/v1/jobs/{a['job_id']}", f"/v1/jobs/{a['job_id']}/adapter"):
        for headers in bad:
            r = client.get(path, headers=headers)
            assert r.status_code == 404, (path, headers)
            assert r.json() == {"detail": "Not Found"}
    # unknown job id with a valid token looks exactly the same
    r = client.get("/v1/jobs/job-000000000000000000000000", headers=auth(a["token"]))
    assert r.status_code == 404 and r.json() == {"detail": "Not Found"}
    wait_done(client, a["job_id"], a["token"])
    wait_done(client, b["job_id"], b["token"])
    # still 404 after completion: another user's adapter cannot be downloaded
    r = client.get(f"/v1/jobs/{a['job_id']}/adapter", headers=auth(b["token"]))
    assert r.status_code == 404


def test_stats(client):
    r = client.get("/v1/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert {"jobs", "tiers", "scheduler", "workers"} <= set(body)
