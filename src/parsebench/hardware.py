"""Кроссплатформенный профайлер ПК: чип, RAM, GPU/VRAM, диск, бэкенды и локальный кэш HF."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from parsebench import __version__
from parsebench.presets import BUILTIN_PRESETS


class HardwareProfile(BaseModel):
    """Паспорт железа и окружения пользователя."""

    version: str = __version__
    python: str = ""
    os: str = ""
    arch: str = ""
    chip: str = "Unknown CPU"
    cpu_cores: int = 1
    perf_cores: int | None = None
    ram_gb: float = 0.0
    gpu_kind: str = "CPU-only"
    gpu_vram_gb: float = 0.0
    disk_free_gb: float = 0.0
    tier: str = "cpu_or_api"  # workstation | balanced | light | cpu_or_api
    tier_label_ru: str = "Только CPU / облачное API"
    backends: dict[str, bool] = Field(default_factory=dict)
    env_keys: dict[str, bool] = Field(default_factory=dict)
    cached_presets: list[str] = Field(default_factory=list)


def _has_mod(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _run_quiet(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def _detect_ram_gb() -> float:
    system = platform.system()
    if system == "Darwin":
        raw = _run_quiet(["sysctl", "-n", "hw.memsize"])
        if raw.isdigit():
            return round(int(raw) / (1024 ** 3), 1)
    elif system == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(int(parts[1]) / (1024 ** 2), 1)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024 ** 3), 1)
    except Exception:
        pass
    return 8.0


def _detect_chip_and_cores() -> tuple[str, int, int | None]:
    system = platform.system()
    cores = os.cpu_count() or 1
    perf_cores: int | None = None
    chip = platform.processor() or platform.machine() or "Unknown CPU"

    if system == "Darwin":
        brand = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            chip = brand
        p_raw = _run_quiet(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
        if p_raw.isdigit():
            perf_cores = int(p_raw)
    elif system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "model name" in line and ":" in line:
                    chip = line.split(":", 1)[1].strip()
                    break
    return chip, cores, perf_cores


def _detect_gpu(system: str, arch: str, ram_gb: float, chip: str) -> tuple[str, float]:
    # 1. Apple Silicon Unified Memory
    if system == "Darwin" and arch == "arm64":
        # macOS обычно отдаёт ~75% Unified Memory под Metal/MLX
        usable_vram = round(ram_gb * 0.75, 1)
        return f"{chip} Unified (Metal / MLX)", usable_vram

    # 2. NVIDIA CUDA via nvidia-smi
    nv = _run_quiet(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if nv:
        first = nv.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 2:
            name = parts[0]
            try:
                vram_gb = round(float(parts[1]) / 1024.0, 1)
            except ValueError:
                vram_gb = 0.0
            return f"NVIDIA {name} (CUDA)", vram_gb

    return "CPU (без GPU-ускорителя)", 0.0


def _detect_cached_presets() -> list[str]:
    """Проверить, какие встроенные пресеты уже скачаны в ~/.cache/huggingface/hub."""
    hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    if not hub_dir.exists():
        return []
    cached: list[str] = []
    for pid, spec in BUILTIN_PRESETS.items():
        if spec.adapter != "mlx_vlm":
            continue
        folder_name = "models--" + spec.model_id.replace("/", "--")
        if (hub_dir / folder_name).exists():
            cached.append(pid)
    return cached


def _classify_tier(system: str, arch: str, ram_gb: float, gpu_vram_gb: float, has_mlx: bool) -> tuple[str, str]:
    is_apple = system == "Darwin" and arch == "arm64"
    if (is_apple and ram_gb >= 24.0) or (not is_apple and gpu_vram_gb >= 16.0):
        return "workstation", "Мощная станция (влезают модели до 12B)"
    if (is_apple and ram_gb >= 16.0) or (not is_apple and gpu_vram_gb >= 8.0):
        return "balanced", "Сбалансированный ПК (оптимум 0.5B-4B локально)"
    if (is_apple and ram_gb >= 8.0) or (not is_apple and gpu_vram_gb >= 4.0):
        return "light", "Лёгкий ПК / 8 GB (компактные модели 0.5B-0.9B)"
    if has_mlx and ram_gb >= 8.0:
        return "light", "Лёгкий Apple Silicon (компактные модели)"
    return "cpu_or_api", "CPU-режим (рекомендуется Vision API или облако)"


def profile_hardware() -> HardwareProfile:
    """Снять полный паспорт компьютера и установленных бэкендов."""
    system = platform.system()
    arch = platform.machine()
    ram_gb = _detect_ram_gb()
    chip, cores, perf_cores = _detect_chip_and_cores()
    gpu_kind, gpu_vram_gb = _detect_gpu(system, arch, ram_gb, chip)
    try:
        disk_free_gb = round(shutil.disk_usage(Path.home()).free / (1024 ** 3), 1)
    except Exception:
        disk_free_gb = 0.0

    backends = {
        "mlx": _has_mod("mlx_vlm"),
        "mlx_lm": _has_mod("mlx_lm"),
        "torch_dla": all(_has_mod(name) for name in ("torch", "torchvision", "transformers")),
        "opencv_quad": _has_mod("cv2"),
        "onnx_cpu": _has_mod("onnxruntime") and _has_mod("cv2"),
        "openai_compat_api": _has_mod("httpx"),
    }
    env_keys = {
        "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
        "OPENROUTER_API_KEY": bool(os.environ.get("OPENROUTER_API_KEY")),
        "PARSEBENCH_API_KEY": bool(os.environ.get("PARSEBENCH_API_KEY")),
    }
    tier, tier_label_ru = _classify_tier(system, arch, ram_gb, gpu_vram_gb, backends["mlx"])

    return HardwareProfile(
        version=__version__,
        python=sys.version.split()[0],
        os=system,
        arch=arch,
        chip=chip,
        cpu_cores=cores,
        perf_cores=perf_cores,
        ram_gb=ram_gb,
        gpu_kind=gpu_kind,
        gpu_vram_gb=gpu_vram_gb,
        disk_free_gb=disk_free_gb,
        tier=tier,
        tier_label_ru=tier_label_ru,
        backends=backends,
        env_keys=env_keys,
        cached_presets=_detect_cached_presets(),
    )
