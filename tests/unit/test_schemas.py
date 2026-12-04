import pytest
from pydantic import ValidationError

from app.core.config import LORA_TARGET_MODULES
from app.schemas.job import JobRequest
from tests.conftest import job_payload


def test_valid_request_parses():
    req = JobRequest.model_validate(job_payload(3))
    assert req.tier == "fast"
    assert req.lora.targets == ["q_proj", "v_proj"]
    assert len(req.examples) == 3


def test_example_from_brief_parses():
    body = {
        "job_id": "st-07",
        "tier": "fast",
        "lora": {"r": 16, "alpha": 32, "targets": list(LORA_TARGET_MODULES)},
        "train": {"lr": 2e-4, "epochs": 1, "batch_size": 8, "max_len": 512, "seed": 171733784},
        "examples": [{"instruction": "...", "input": "...", "output": "..."}],
    }
    req = JobRequest.model_validate(body)
    assert req.lora.targets == list(LORA_TARGET_MODULES)


@pytest.mark.parametrize(
    "targets,expected",
    [
        ("all-linear", list(LORA_TARGET_MODULES)),
        (["v_proj", "q_proj", "q_proj"], ["q_proj", "v_proj"]),
        (["self_attn.o_proj"], ["o_proj"]),
    ],
)
def test_target_normalisation(targets, expected):
    body = job_payload(1)
    body["lora"]["targets"] = targets
    assert JobRequest.model_validate(body).lora.targets == expected


def test_input_is_optional_and_nullable():
    body = job_payload(1)
    del body["examples"][0]["input"]
    assert JobRequest.model_validate(body).examples[0].input == ""
    body["examples"][0]["input"] = None
    assert JobRequest.model_validate(body).examples[0].input is None


def test_repeated_or_missing_client_job_id_is_fine():
    body = job_payload(1)
    del body["job_id"]
    JobRequest.model_validate(body)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.update(tier="slow"),
        lambda b: b.pop("tier"),
        lambda b: b.update(examples=[]),
        lambda b: b["examples"][0].pop("output"),
        lambda b: b["examples"][0].update(instruction=None),
        lambda b: b["lora"].update(r=0),
        lambda b: b["lora"].update(targets=["lm_head"]),
        lambda b: b["lora"].update(targets=[]),
        lambda b: b["train"].update(lr=-1.0),
        lambda b: b["train"].update(epochs=0),
        lambda b: b["train"].update(batch_size=0),
        lambda b: b["train"].update(max_len=0),
        lambda b: b["train"].pop("seed"),
        lambda b: b.pop("lora"),
    ],
)
def test_invalid_requests_rejected(mutate):
    body = job_payload(2)
    mutate(body)
    with pytest.raises(ValidationError):
        JobRequest.model_validate(body)
