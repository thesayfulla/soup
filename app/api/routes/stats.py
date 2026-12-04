from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/v1/stats")
async def stats(request: Request) -> JSONResponse:
    return JSONResponse(status_code=200, content=request.app.state.service.stats())
