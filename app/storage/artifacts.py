"""On-disk artifacts: one TAR per finished job.

The TAR is built once, by the GPU worker when the job finishes, and contains
exactly two regular files at its root (``adapter_config.json``,
``adapter_model.safetensors``). It is written to a temporary name and renamed
atomically, so the API never serves a partial file.
"""

from __future__ import annotations

import io
import os
import tarfile
import time
from pathlib import Path

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
TAR_NAME = "adapter.tar"


class ArtifactStore:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)

    def job_dir(self, job_id: str) -> Path:
        if not job_id or "/" in job_id or job_id.startswith("."):
            raise ValueError(f"invalid job id {job_id!r}")
        return self.root / job_id

    def tar_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / TAR_NAME

    def write_adapter(self, job_id: str, config_json: bytes, weights: bytes) -> Path:
        directory = self.job_dir(job_id)
        directory.mkdir(parents=True, exist_ok=True)
        final = directory / TAR_NAME
        tmp = directory / (TAR_NAME + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(build_tar({ADAPTER_CONFIG: config_json, ADAPTER_WEIGHTS: weights}))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)
        return final


def build_tar(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    now = int(time.time())
    # USTAR: plain 512-byte headers, never extra pax/GNU metadata entries.
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = now
            info.type = tarfile.REGTYPE
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()
