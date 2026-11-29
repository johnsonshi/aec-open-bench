"""Pinned single-A100 80GiB vLLM model recipes, catalog, and execution queues."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ALLOWED_ARCH_KINDS",
    "ModelRecipe",
    "QueueSpec",
    "RecipeValidationError",
    "SamplingConfig",
    "build_vllm_command",
    "load_catalog",
    "load_queue",
    "load_recipe",
    "validate_recipe",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from recipes import loader

        return getattr(loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
