"""Job endpoints. Thin: validation, auth, and delegation to JobService.

Authentication: ``Authorization: Bearer <token>``. A missing/malformed header, a
wrong token, another job's token and an unknown job id all produce the same
404 response, so the API never reveals whether a job exists.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from app.core.security import parse_bearer
from app.schemas.job import JobRequest
from app.schemas.response import CreateJobResponse, JobStatusResponse
from app.services.job_manager import JobRecord
from app.services.job_service import AdapterNotReady, JobService

router = APIRouter()

_NOT_FOUND = {"detail": "Not Found"}


def _service(request: Request) -> JobService:
    return request.app.state.service


def _authorized(request: Request, job_id: str) -> JobRecord | None:
    token = parse_bearer(request.headers.get("authorization"))
    return _service(request).jobs.authorize(job_id, token)


@router.post("/v1/jobs")
async def create_job(request: Request) -> JSONResponse:
    raw = await request.body()
    try:
        payload = json.loads(raw)
        job = JobRequest.model_validate(payload)
    except (json.JSONDecodeError, UnicodeDecodeError, ValidationError, ValueError, TypeError) as e:
        return JSONResponse(status_code=400, content={"detail": _short_error(e)})
    record, token = _service(request).submit(job)
    body = CreateJobResponse(
        job_id=record.job_id,
        token=token,
        tier=record.tier,
        deadline=record.deadline,  # type: ignore[arg-type]
    )
    return JSONResponse(status_code=200, content=body.model_dump())


@router.get("/v1/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> JSONResponse:
    record = _authorized(request, job_id)
    if record is None:
        return JSONResponse(status_code=404, content=_NOT_FOUND)
    body = JobStatusResponse(
        status=record.status.value,  # type: ignore[arg-type]
        done_steps=record.done_steps,
        total_steps=record.total_steps,
        loss=record.loss,
        done_at=record.done_at,
    )
    return JSONResponse(status_code=200, content=body.model_dump())


@router.get("/v1/jobs/{job_id}/adapter", response_model=None)
async def get_adapter(job_id: str, request: Request) -> FileResponse | JSONResponse:
    record = _authorized(request, job_id)
    if record is None:
        return JSONResponse(status_code=404, content=_NOT_FOUND)
    try:
        path = _service(request).adapter_path(record)
    except AdapterNotReady as e:
        return JSONResponse(status_code=409, content={"detail": f"adapter not ready ({e})"})
    return FileResponse(path, media_type="application/x-tar", filename="adapter.tar")


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        errs = exc.errors()[:5]
        return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in errs)
    return f"invalid request: {exc}"[:500]
