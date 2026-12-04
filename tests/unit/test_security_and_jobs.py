import pytest

from app.core import security
from app.services.job_manager import InvalidTransition, JobManager, JobStatus, total_steps_for


def test_job_ids_and_tokens_are_unique_and_random():
    ids = {security.new_job_id() for _ in range(2000)}
    tokens = {security.new_token() for _ in range(2000)}
    assert len(ids) == 2000 and len(tokens) == 2000
    assert all(len(t) >= 40 for t in tokens)  # 256 bits urlsafe


def test_token_verification():
    tok = security.new_token()
    digest = security.hash_token(tok)
    assert digest != tok
    assert security.verify_token(tok, digest)
    assert not security.verify_token(tok + "x", digest)
    assert not security.verify_token(None, digest)
    assert not security.verify_token(tok, None)
    assert not security.verify_token("", digest)


@pytest.mark.parametrize(
    "header,expected",
    [
        ("Bearer abc", "abc"),
        ("bearer   abc  ", "abc"),
        ("Basic abc", None),
        ("Bearer", None),
        ("", None),
        (None, None),
        ("abc", None),
    ],
)
def test_parse_bearer(header, expected):
    assert security.parse_bearer(header) == expected


def _create(jm: JobManager, **kw):
    args = dict(tier="fast", total_steps=4, n_examples=10, rank=8, deadline=0.0)
    args.update(kw)
    return jm.create(**args)


def test_job_manager_service_assigns_ids_and_stores_only_hashes():
    jm = JobManager()
    r1, t1 = _create(jm, client_job_id="same")
    r2, t2 = _create(jm, client_job_id="same")
    assert r1.job_id != r2.job_id
    assert t1 != t2
    assert t1 not in r1.token_hash


def test_authorize_isolates_jobs():
    jm = JobManager()
    r1, t1 = _create(jm)
    _r2, t2 = _create(jm)
    assert jm.authorize(r1.job_id, t1).job_id == r1.job_id
    assert jm.authorize(r1.job_id, t2) is None  # another job's token
    assert jm.authorize(r1.job_id, None) is None
    assert jm.authorize(r1.job_id, "wrong") is None
    assert jm.authorize("job-does-not-exist", t1) is None


def test_state_machine():
    jm = JobManager()
    r, _ = _create(jm)
    assert jm.snapshot(r.job_id).status == JobStatus.QUEUED
    with pytest.raises(InvalidTransition):
        jm.mark_done(r.job_id, "/x", 1.0)  # queued -> done is not allowed
    jm.mark_running(r.job_id, "cuda:0")
    jm.update_progress(r.job_id, 2, 1.5)
    snap = jm.snapshot(r.job_id)
    assert (snap.status, snap.done_steps, snap.loss, snap.device) == ("running", 2, 1.5, "cuda:0")
    jm.update_progress(r.job_id, 1, float("nan"))  # never goes backwards, ignores NaN
    assert jm.snapshot(r.job_id).done_steps == 2 and jm.snapshot(r.job_id).loss == 1.5
    jm.mark_done(r.job_id, "/tmp/a.tar", 1.2, at=123.0)
    snap = jm.snapshot(r.job_id)
    assert snap.status == "done" and snap.done_at == 123.0 and snap.done_steps == 4
    with pytest.raises(InvalidTransition):
        jm.mark_running(r.job_id, "cuda:1")
    jm.mark_failed(r.job_id, "late error")  # terminal state is kept
    assert jm.snapshot(r.job_id).status == "done"
    assert [h[1] for h in snap.history] == ["queued", "running", "done"]


def test_total_steps():
    assert total_steps_for(10, 4, 1) == 3
    assert total_steps_for(10, 4, 2) == 6
    assert total_steps_for(8, 8, 2) == 2
    assert total_steps_for(1, 16, 1) == 1
