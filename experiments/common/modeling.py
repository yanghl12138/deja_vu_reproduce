from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from models.opt.modeling_opt import OPTForCausalLM


def expand_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def resolve_model_path(model_root: Path, model_name: str) -> Path:
    candidate = Path(model_name).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (model_root / model_name).resolve()


def output_model_name(model_name: str, model_path: Path) -> str:
    candidate = Path(model_name).expanduser()
    if candidate.is_absolute() or "/" in model_name:
        return model_path.name
    return model_name


def safe_name(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_")


def torch_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def load_causal_lm(model_path: Path, dtype: torch.dtype):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if getattr(config, "model_type", None) == "opt":
        model = OPTForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype)
    return model, config

