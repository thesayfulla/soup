import io
import json
import tarfile

import torch
from safetensors.torch import load as safetensors_load

from app.storage.artifacts import ArtifactStore, build_tar
from app.training.export import adapter_config_bytes, adapter_weights_bytes
from app.training.lora import AdapterState, ModuleGeom

GEOMS = [
    ModuleGeom(f"model.layers.{i}.{blk}.{t}", t, fin, fout)
    for i in range(2)
    for blk, t, fin, fout in [
        ("self_attn", "q_proj", 8, 16),
        ("self_attn", "v_proj", 8, 4),
        ("mlp", "down_proj", 12, 8),
    ]
]


def _adapter(seed=0, targets=("q_proj", "v_proj")):
    return AdapterState(
        job_id="j",
        rank=4,
        alpha=8.0,
        targets=targets,
        geoms=GEOMS,
        seed=seed,
        lr=1e-4,
        device="cpu",
    )


def test_adapter_init_is_peft_default_and_seeded():
    a, b, c = _adapter(1), _adapter(1), _adapter(2)
    for name in a.A:
        bound = 1.0 / (a.A[name].shape[1] ** 0.5)  # kaiming_uniform(a=sqrt(5)) bound
        assert a.A[name].abs().max() <= bound + 1e-7
        assert a.A[name].std() > 0
        assert torch.count_nonzero(a.B[name]) == 0
        assert torch.equal(a.A[name], b.A[name])
        assert not torch.equal(a.A[name], c.A[name])
    assert a.scaling == 2.0


def test_peft_key_names_and_shapes():
    sd = _adapter().peft_state_dict()
    assert set(sd) == {
        f"base_model.model.model.layers.{i}.self_attn.{t}.lora_{ab}.weight"
        for i in range(2)
        for t in ("q_proj", "v_proj")
        for ab in "AB"
    }
    assert sd["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"].shape == (4, 8)
    assert sd["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"].shape == (16, 4)
    assert all(t.dtype == torch.float32 and t.is_contiguous() for t in sd.values())


def test_adapter_config_json():
    cfg = json.loads(
        adapter_config_bytes(
            rank=16, alpha=32, targets=("q_proj", "v_proj"), base_model_name="Qwen/Qwen3-0.6B"
        )
    )
    assert cfg["peft_type"] == "LORA"
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32 and cfg["lora_dropout"] == 0.0
    assert sorted(cfg["target_modules"]) == ["q_proj", "v_proj"]
    assert cfg["base_model_name_or_path"] == "Qwen/Qwen3-0.6B"
    assert cfg["task_type"] == "CAUSAL_LM" and cfg["bias"] == "none"
    assert not cfg.get("use_dora") and not cfg.get("use_rslora")


def test_tar_contains_exactly_two_root_files(tmp_path):
    sd = _adapter().peft_state_dict()
    store = ArtifactStore(tmp_path)
    path = store.write_adapter(
        "job-1",
        adapter_config_bytes(
            rank=4, alpha=8, targets=("q_proj", "v_proj"), base_model_name="Qwen/Qwen3-0.6B"
        ),
        adapter_weights_bytes(sd),
    )
    with tarfile.open(path) as tar:
        members = tar.getmembers()
        assert sorted(m.name for m in members) == [
            "adapter_config.json",
            "adapter_model.safetensors",
        ]
        assert all(m.isfile() and "/" not in m.name for m in members)
        loaded = safetensors_load(tar.extractfile("adapter_model.safetensors").read())
    assert loaded.keys() == sd.keys()
    assert all(torch.equal(loaded[k], sd[k]) for k in sd)
    assert not list(tmp_path.glob("**/*.tmp"))


def test_build_tar_raw_bytes_have_no_extra_headers():
    data = build_tar({"a.json": b"{}", "b.bin": b"x" * 1000})
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        assert tar.getnames() == ["a.json", "b.bin"]
