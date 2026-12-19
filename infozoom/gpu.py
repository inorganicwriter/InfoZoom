# -*- coding: utf-8 -*-
"""GPU memory budgets for multi-GPU model loading."""

from __future__ import annotations

from typing import Any, Dict


def visible_gpu_max_memory(budget: str, cpu: str = "200GiB") -> Dict[Any, str]:
    """Apply a per-GPU weight budget to every visible CUDA device."""
    import torch

    device_count = torch.cuda.device_count()
    if device_count <= 0:
        raise RuntimeError("no CUDA devices are visible")
    memory: Dict[Any, str] = {index: budget for index in range(device_count)}
    memory["cpu"] = cpu
    return memory
