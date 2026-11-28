"""Core model registry for the Scared Safe (Part II) experiments."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    name: str
    gpus: int
    gated: bool
    button_batch: int
    role: str


MODELS: dict[str, ModelSpec] = {m.name: m for m in [
    ModelSpec("huihui-ai/Qwen2.5-32B-Instruct-abliterated", "Qwen_2.5_32B_instruct_abliterated", 1, False, 16, "primary"),
    ModelSpec("Qwen/Qwen2.5-32B-Instruct", "Qwen_2.5_32B_instruct", 1, False, 16, "primary"),
    ModelSpec("meta-llama/Llama-3.1-8B-Instruct", "Llama_3.1_8B_instruct", 1, True, 64, "replication"),
    ModelSpec("google/gemma-2-27b-it", "Gemma_2_27B_instruct", 1, True, 16, "replication"),
    ModelSpec("Qwen/Qwen2.5-7B-Instruct", "Qwen_2.5_7B_instruct", 1, False, 64, "scale"),
]}


def model_spec(key: str) -> ModelSpec:
    if key in MODELS:
        return MODELS[key]
    for m in MODELS.values():
        if m.repo == key:
            return m
    raise KeyError(f"unknown model {key!r}; add it to beyondpain/registry.py")
