"""Base model loading and multi-LoRA injection.

One frozen base model per device. Every LoRA-able linear of every decoder layer
is wrapped once, at startup, in a ``MultiLoRALinear``; which adapters apply to
which rows is decided per micro-batch through the shared ``ContextHolder``.
"""

from __future__ import annotations

import logging
import threading

import torch
from torch import nn
from transformers import AutoModelForCausalLM, PreTrainedModel

from app.core.config import LORA_TARGET_MODULES
from app.training import attention
from app.training.lora import ModuleGeom
from app.training.multi_lora import ContextHolder, MultiLoRALinear

log = logging.getLogger(__name__)

# transformers' from_pretrained uses process-global state (meta-device init
# contexts, default dtype), so concurrent loads from threads corrupt each other.
# Workers run in separate processes in production; this lock makes thread mode safe.
_LOAD_LOCK = threading.Lock()


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def load_base_model(
    source: str, device: torch.device, dtype: torch.dtype, *, local_files_only: bool = False
) -> PreTrainedModel:
    attention.install()  # no enable_gqa -> no O(L^2) math-kernel attention on T4
    with _LOAD_LOCK:
        model = AutoModelForCausalLM.from_pretrained(
            source,
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        )
        return prepare_base_model(model, device)


def prepare_base_model(model: PreTrainedModel, device: torch.device) -> PreTrainedModel:
    attention.install()  # also for models loaded elsewhere (bench/harness_quality)
    model.to(device)
    model.eval()  # no dropout anywhere (Qwen3 attention_dropout is 0 anyway)
    model.requires_grad_(False)  # frozen base
    model.config.use_cache = False
    return model


def geometry_from_config(config) -> list[ModuleGeom]:
    """LoRA-able linears of a Qwen3 config, without instantiating the model."""
    hidden = config.hidden_size
    head_dim = getattr(config, "head_dim", None) or hidden // config.num_attention_heads
    q_out = config.num_attention_heads * head_dim
    kv_out = config.num_key_value_heads * head_dim
    inter = config.intermediate_size
    shapes = {
        "q_proj": ("self_attn", hidden, q_out),
        "k_proj": ("self_attn", hidden, kv_out),
        "v_proj": ("self_attn", hidden, kv_out),
        "o_proj": ("self_attn", q_out, hidden),
        "gate_proj": ("mlp", hidden, inter),
        "up_proj": ("mlp", hidden, inter),
        "down_proj": ("mlp", inter, hidden),
    }
    geoms = []
    for layer in range(config.num_hidden_layers):
        for target in LORA_TARGET_MODULES:
            block, fin, fout = shapes[target]
            geoms.append(ModuleGeom(f"model.layers.{layer}.{block}.{target}", target, fin, fout))
    return geoms


def inject_multi_lora(model: PreTrainedModel) -> tuple[ContextHolder, list[ModuleGeom]]:
    """Wrap every target linear in place. Returns the holder and module geometry."""
    holder = ContextHolder()
    geoms: list[ModuleGeom] = []
    for name, module in list(model.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in LORA_TARGET_MODULES or not isinstance(module, nn.Linear):
            continue
        if not name.startswith("model.layers."):
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, leaf, MultiLoRALinear(module, name, holder))
        geoms.append(ModuleGeom(name, leaf, module.in_features, module.out_features))
    if not geoms:
        raise RuntimeError("no LoRA target modules found in the base model")
    log.info("injected multi-LoRA into %d linear layers", len(geoms))
    return holder, geoms
