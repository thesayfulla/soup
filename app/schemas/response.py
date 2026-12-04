from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class CreateJobResponse(BaseModel):
    job_id: str
    token: str
    tier: Literal["fast", "batch"]
    deadline: float


class JobStatusResponse(BaseModel):
    status: Literal["queued", "running", "done", "failed"]
    done_steps: int
    total_steps: int
    loss: float | None
    done_at: float | None
