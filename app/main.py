"""Service entrypoint: ``python -m app.main``.

Startup order (the HTTP port only opens once training is possible, so
``GET /v1/stats`` returning 200 really means "ready"):

1. Load settings, tokenizer and model config from the local HF cache
   (``run.sh`` downloaded them; the process runs with HF_HUB_OFFLINE=1).
2. Spawn one worker per GPU; each loads the frozen base model in fp16, injects
   the multi-LoRA layers and runs a warm-up training job.
3. Start uvicorn on 127.0.0.1:8000.
"""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes import jobs, stats
from app.core.config import Settings
from app.core.logging import configure_logging
from app.services.job_service import JobService

log = logging.getLogger("app.main")


def create_app(service: JobService) -> FastAPI:
    app = FastAPI(title="soup-backend multi-LoRA trainer", docs_url=None, redoc_url=None)
    app.state.service = service
    app.include_router(jobs.router)
    app.include_router(stats.router)

    @app.exception_handler(RequestValidationError)
    async def _validation(_request, exc):  # pragma: no cover - routes validate manually
        return JSONResponse(status_code=400, content={"detail": str(exc)[:500]})

    return app


def build_service(settings: Settings) -> JobService:
    from transformers import AutoConfig, AutoTokenizer

    from app.training.model import geometry_from_config
    from app.workers.worker_pool import resolve_devices

    local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    source = settings.model_source()
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    config = AutoConfig.from_pretrained(source, local_files_only=local_only)
    devices = resolve_devices(settings.devices)
    log.info("devices: %s, worker mode: %s", devices, settings.worker_mode)
    return JobService(settings, tokenizer, geometry_from_config(config), devices)


def main() -> None:
    settings = Settings.from_env()
    configure_logging(settings.log_level, prefix="api")
    service = build_service(settings)
    service.start()
    app = create_app(service)

    import uvicorn

    try:
        uvicorn.run(
            app,
            host=settings.host,
            port=settings.port,
            log_level="warning",
            access_log=False,
            timeout_keep_alive=30,
        )
    finally:
        service.stop()


if __name__ == "__main__":
    main()
