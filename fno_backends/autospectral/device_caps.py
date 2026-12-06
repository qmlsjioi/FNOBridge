from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def _safe_device_name(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        return str(device)
    try:
        return str(torch.cuda.get_device_name(device))
    except Exception:
        return str(device)


def _normalize_cuda_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    current = torch.cuda.current_device()
    return int(current)


@dataclass(frozen=True)
class DeviceCaps:
    """Runtime-visible GPU capability descriptor used by the cross-device planner."""

    device_name: str
    device_family: str
    device_type: str
    device_index: int | None
    compute_capability: tuple[int, int] | None
    total_global_mem_bytes: int | None
    sm_count: int | None
    max_shared_mem_per_sm_bytes: int | None
    max_shared_mem_per_block_bytes: int | None
    registers_per_sm: int | None
    l2_bytes: int | None
    warp_size: int | None
    max_threads_per_sm: int | None
    tensor_core_class: str
    supports_tf32: bool
    supports_cudnn_fused_bias_tail: bool

    def scope_class(self) -> str:
        family = str(self.device_family)
        if family == "ampere_a100":
            return "a100"
        if family == "ada_4090":
            return "rtx4090"
        if family == "turing_2080ti":
            return "rtx2080ti"
        return "other"

    def coarse_device_class(self) -> str:
        scope = self.scope_class()
        if scope == "a100":
            return "datacenter_large"
        if scope == "rtx4090":
            return "consumer_24g"
        if scope == "rtx2080ti":
            return "consumer_11g"
        mem_class = self.memory_budget_class()
        if mem_class in {"xlarge", "large"}:
            return "datacenter_like"
        if mem_class == "medium":
            return "prosumer_like"
        return "other"

    @property
    def global_mem_gb(self) -> float | None:
        if self.total_global_mem_bytes is None:
            return None
        return float(self.total_global_mem_bytes) / float(1024**3)

    @property
    def total_global_mem_mb(self) -> float | None:
        if self.total_global_mem_bytes is None:
            return None
        return float(self.total_global_mem_bytes) / float(1024**2)

    @property
    def compute_capability_str(self) -> str:
        if self.compute_capability is None:
            return "unknown"
        major, minor = self.compute_capability
        return f"{major}.{minor}"

    def memory_budget_class(self) -> str:
        mem = self.total_global_mem_bytes
        if mem is None:
            return "unknown"
        if mem >= 60 * 1024**3:
            return "xlarge"
        if mem >= 36 * 1024**3:
            return "large"
        if mem >= 20 * 1024**3:
            return "medium"
        return "small"

    def summary_dict(self) -> dict[str, Any]:
        return {
            "device_name": self.device_name,
            "device_family": self.device_family,
            "device_type": self.device_type,
            "device_index": self.device_index,
            "compute_capability": None
            if self.compute_capability is None
            else [int(self.compute_capability[0]), int(self.compute_capability[1])],
            "total_global_mem_bytes": self.total_global_mem_bytes,
            "sm_count": self.sm_count,
            "max_shared_mem_per_sm_bytes": self.max_shared_mem_per_sm_bytes,
            "max_shared_mem_per_block_bytes": self.max_shared_mem_per_block_bytes,
            "registers_per_sm": self.registers_per_sm,
            "l2_bytes": self.l2_bytes,
            "warp_size": self.warp_size,
            "max_threads_per_sm": self.max_threads_per_sm,
            "tensor_core_class": self.tensor_core_class,
            "supports_tf32": self.supports_tf32,
            "supports_cudnn_fused_bias_tail": self.supports_cudnn_fused_bias_tail,
            "memory_budget_class": self.memory_budget_class(),
            "scope_class": self.scope_class(),
            "coarse_device_class": self.coarse_device_class(),
        }


def classify_device_family(device_name: str) -> str:
    name = device_name.lower()
    if "a100" in name:
        return "ampere_a100"
    if "h100" in name:
        return "hopper_h100"
    if "4090" in name:
        return "ada_4090"
    if "2080 ti" in name or "2080ti" in name:
        return "turing_2080ti"
    if "3090" in name:
        return "ampere_rtx3090"
    if "l40" in name:
        return "ada_l40"
    if "a10" in name:
        return "ampere_a10"
    if "t4" in name:
        return "turing_t4"
    return name.replace(" ", "_")


def infer_tensor_core_class(
    compute_capability: tuple[int, int] | None,
    *,
    supports_tf32: bool,
) -> str:
    if compute_capability is None:
        return "unknown"
    major, minor = compute_capability
    if major >= 9:
        return "hopper_or_newer"
    if major == 8:
        return "ampere_or_ada_tf32" if supports_tf32 else "ampere_or_ada"
    if major == 7:
        return "volta_turing"
    return "legacy_or_none"


def detect_device_caps(device: torch.device | str = "cuda") -> DeviceCaps:
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return DeviceCaps(
            device_name=str(device),
            device_family=str(device),
            device_type=device.type,
            device_index=device.index,
            compute_capability=None,
            total_global_mem_bytes=None,
            sm_count=None,
            max_shared_mem_per_sm_bytes=None,
            max_shared_mem_per_block_bytes=None,
            registers_per_sm=None,
            l2_bytes=None,
            warp_size=None,
            max_threads_per_sm=None,
            tensor_core_class="unknown",
            supports_tf32=False,
            supports_cudnn_fused_bias_tail=False,
        )

    index = _normalize_cuda_index(device)
    props = torch.cuda.get_device_properties(index)
    cc = (int(props.major), int(props.minor))
    tf32_supported = bool(cc[0] >= 8)
    device_name = _safe_device_name(torch.device("cuda", index))
    return DeviceCaps(
        device_name=device_name,
        device_family=classify_device_family(device_name),
        device_type="cuda",
        device_index=index,
        compute_capability=cc,
        total_global_mem_bytes=int(getattr(props, "total_memory", 0)) or None,
        sm_count=int(getattr(props, "multi_processor_count", 0)) or None,
        max_shared_mem_per_sm_bytes=int(getattr(props, "shared_memory_per_multiprocessor", 0)) or None,
        max_shared_mem_per_block_bytes=int(getattr(props, "shared_memory_per_block", 0)) or None,
        registers_per_sm=int(getattr(props, "regs_per_multiprocessor", 0)) or None,
        l2_bytes=int(getattr(props, "l2_cache_size", 0)) or None,
        warp_size=int(getattr(props, "warp_size", 0)) or None,
        max_threads_per_sm=int(getattr(props, "max_threads_per_multi_processor", 0)) or None,
        tensor_core_class=infer_tensor_core_class(cc, supports_tf32=tf32_supported),
        supports_tf32=tf32_supported,
        supports_cudnn_fused_bias_tail=True,
    )
