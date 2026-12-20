"""Platform-agnostic Xavier / Jetson edge fallback hooks."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(slots=True)
class EdgePlatformProfile:
    """Structured runtime policy overrides for Tegra / Jetson / Xavier edge targets."""

    is_edge_platform: bool
    platform_tag: str
    detection_reasons: list[str] = field(default_factory=list)
    nvml_required: bool = True
    unified_memory_cap: bool = False
    fp8_hw_supported: bool = True
    preferred_attention_backends: list[str] = field(
        default_factory=lambda: ["FLASH_ATTN", "TRITON_ATTN", "TORCH_SDPA"]
    )
    cudagraph_max_batch: str = "default"
    memory_reserve_bytes: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_cc_tuple(cc: Any) -> tuple[int, int] | None:
    if isinstance(cc, tuple) and len(cc) == 2:
        try:
            return (int(cc[0]), int(cc[1]))
        except (TypeError, ValueError):
            return None
    if isinstance(cc, str) and cc:
        cleaned = cc.strip().lower().removeprefix("sm_")
        if "." in cleaned:
            parts = cleaned.split(".", 1)
            try:
                return (int(parts[0]), int(parts[1]))
            except ValueError:
                return None
        if len(cleaned) == 2 and cleaned.isdigit():
            return (int(cleaned[0]), int(cleaned[1]))
    return None


def detect_edge_fallbacks(
    sys_info: Mapping[str, Any] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> EdgePlatformProfile:
    """Detect Jetson/Xavier edge profiles and return safe fallback overrides.

    Recognizes Tegra sysfs/etc markers (``/etc/nv_tegra_release``,
    ``/sys/class/tegra-firmware``), ``aarch64`` + ``sm_72`` (``(7, 2)``),
    or explicit ``RUNTIME_PROBE_EDGE_PROFILE=xavier`` override.
    """
    info = dict(sys_info or {})
    env_map = env if env is not None else os.environ

    reasons: list[str] = []
    override = str(env_map.get("RUNTIME_PROBE_EDGE_PROFILE", "")).strip().lower()
    if override in ("xavier", "jetson", "jetson-xavier", "tegra"):
        reasons.append(f"env_override:RUNTIME_PROBE_EDGE_PROFILE={override}")

    tegra_release_path = info.get("tegra_release_path", "/etc/nv_tegra_release")
    tegra_fw_path = info.get("tegra_firmware_path", "/sys/class/tegra-firmware")

    has_tegra_release = bool(info.get("has_tegra_release")) or Path(str(tegra_release_path)).exists()
    has_tegra_fw = bool(info.get("has_tegra_firmware")) or Path(str(tegra_fw_path)).exists()
    if has_tegra_release:
        reasons.append("marker:/etc/nv_tegra_release")
    if has_tegra_fw:
        reasons.append("marker:/sys/class/tegra-firmware")

    arch = str(info.get("arch", "")).strip().lower()
    gpu_name = str(info.get("gpu_name", "")).strip().lower()
    cc_tuple = _parse_cc_tuple(info.get("compute_capability"))

    if arch in ("aarch64", "arm64") and cc_tuple == (7, 2):
        reasons.append("arch_cc:aarch64+sm_72")
    elif "xavier" in gpu_name or "orin" in gpu_name or "tegra" in gpu_name:
        reasons.append(f"gpu_name:{gpu_name}")

    is_edge = len(reasons) > 0
    if not is_edge:
        return EdgePlatformProfile(
            is_edge_platform=False,
            platform_tag="standard",
            detection_reasons=[],
            nvml_required=True,
            unified_memory_cap=False,
            fp8_hw_supported=True,
            preferred_attention_backends=["FLASH_ATTN", "TRITON_ATTN", "TORCH_SDPA"],
            cudagraph_max_batch="default",
            memory_reserve_bytes=0,
            notes=["Standard discrete/server GPU profile; no edge fallback overrides applied."],
        )

    is_xavier = (
        "xavier" in override
        or cc_tuple == (7, 2)
        or "xavier" in gpu_name
        or override in ("jetson", "tegra")
    )
    platform_tag = "jetson-xavier-sm72" if is_xavier else "jetson-tegra"

    return EdgePlatformProfile(
        is_edge_platform=True,
        platform_tag=platform_tag,
        detection_reasons=reasons,
        nvml_required=False,
        unified_memory_cap=True,
        fp8_hw_supported=False,
        preferred_attention_backends=["TRITON_ATTN", "TORCH_SDPA"],
        cudagraph_max_batch="conservative",
        memory_reserve_bytes=1024 * 1024 * 1024,  # 1 GiB OS/display headroom on unified DRAM
        notes=[
            "NVML optional on Tegra/Jetson; fall back to libcuda + sysfs tegrastats.",
            "Cap KV/workspace budget by min(MemAvailable, cma_or_device_total - reserve).",
            "SM72 lacks native FP8 tensor cores; disable FP8 scaled_mm.",
            "Prefer TRITON_ATTN / TORCH_SDPA over FlashAttention startup checks.",
            "Use conservative CUDA Graph max batch / opt-out under unified-memory pressure.",
        ],
    )
