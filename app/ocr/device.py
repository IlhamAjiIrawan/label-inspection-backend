"""
app/ocr/device.py — Deteksi & konfigurasi device GPU/CPU terpusat untuk OCR (G2).

Menangani:
1. Resolusi backend ONNX Runtime (`auto | cuda | dml | cpu`) beserta injeksi
   direktori DLL `nvidia/*/bin` di Windows saat CUDA Toolkit global tidak ada.
2. Resolusi backend PyTorch (`cuda | cpu` + dtype `float16/float32`) untuk Surya/ViTSTR.
3. Caching info GPU (`nvidia-smi` / `torch.cuda`) agar `/health` cepat tanpa overhead.
4. Fallback otomatis aman ke CPU jika driver/provider gagal saat startup atau inisialisasi sesi.
"""

from __future__ import annotations

import logging
import os
import site
import subprocess
import sys
import sysconfig
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_VALID_DEVICES = {"auto", "cuda", "dml", "cpu"}
_VALID_GPU_MODES = {"hybrid", "full"}

_state_lock = threading.RLock()
_dlls_initialized = False
_registered_dll_dirs: list[str] = []
_dll_dir_handles: list[Any] = []
_gpu_info_cache: dict[str, Any] | None = None
_ort_failed_backends: dict[str, str] = {}


def _cfg_get(name: str, default: Any) -> Any:
    try:
        from app import config as _cfg

        return getattr(_cfg, name, default)
    except Exception:
        return default


def _normalize_device(value: str | None) -> str:
    raw = (value or "auto").strip().lower()
    if raw in _VALID_DEVICES:
        return raw
    logger.warning(f"[OCR DEVICE] Nilai OCR_DEVICE tidak dikenal ({value!r}), fallback ke 'auto'.")
    return "auto"


def _normalize_gpu_mode(value: str | None) -> str:
    raw = (value or "hybrid").strip().lower()
    if raw in _VALID_GPU_MODES:
        return raw
    logger.warning(f"[OCR DEVICE] Nilai OCR_RAPIDOCR_GPU_MODE tidak dikenal ({value!r}), fallback ke 'hybrid'.")
    return "hybrid"


def _candidate_site_packages() -> list[Path]:
    """Kumpulkan kandidat direktori site-packages untuk mencari `nvidia/*/bin`."""
    candidates: list[Path] = []
    try:
        for p in site.getsitepackages():
            candidates.append(Path(p))
    except Exception:
        pass
    try:
        paths = sysconfig.get_paths()
        for key in ("purelib", "platlib"):
            if paths.get(key):
                candidates.append(Path(paths[key]))
    except Exception:
        pass
    candidates.append(Path(sys.prefix) / "Lib" / "site-packages")

    seen: set[str] = set()
    unique: list[Path] = []
    for c in candidates:
        s = str(c)
        if s not in seen and c.is_dir():
            seen.add(s)
            unique.append(c)
    return unique


def ensure_nvidia_dll_paths(preload_ort: bool = True) -> list[str]:
    """
    Di Windows, daftarkan folder `nvidia/*/bin` dari site-packages ke `PATH` &
    `os.add_dll_directory()` lalu panggil `onnxruntime.preload_dlls()`.
    Idempoten dan aman dipanggil berkali-kali.
    """
    global _dlls_initialized, _registered_dll_dirs

    if os.name != "nt":
        return []

    with _state_lock:
        if _dlls_initialized:
            return list(_registered_dll_dirs)

        found_bins: list[str] = []
        current_path_parts = {p.strip().lower() for p in os.environ.get("PATH", "").split(os.pathsep) if p.strip()}
        to_prepend: list[str] = []

        for sp in _candidate_site_packages():
            nvidia_root = sp / "nvidia"
            if not nvidia_root.is_dir():
                continue
            for bin_dir in sorted(nvidia_root.glob("*/bin")):
                if not bin_dir.is_dir():
                    continue
                bstr = str(bin_dir.resolve())
                if bstr not in found_bins:
                    found_bins.append(bstr)
                if bstr.lower() not in current_path_parts:
                    to_prepend.append(bstr)
                    current_path_parts.add(bstr.lower())
                if hasattr(os, "add_dll_directory"):
                    try:
                        _dll_dir_handles.append(os.add_dll_directory(bstr))
                    except OSError:
                        pass

        if to_prepend:
            existing = os.environ.get("PATH", "")
            os.environ["PATH"] = os.pathsep.join(to_prepend) + (os.pathsep + existing if existing else "")

        if preload_ort and found_bins:
            try:
                import onnxruntime as ort

                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
            except Exception as e:
                logger.warning(f"[OCR DEVICE] onnxruntime.preload_dlls() gagal: {e}")

        _registered_dll_dirs = found_bins
        _dlls_initialized = True
        if found_bins:
            logger.info(f"[OCR DEVICE] Registered {len(found_bins)} NVIDIA DLL directory(s) for ONNX Runtime.")
        return list(_registered_dll_dirs)


def _probe_nvidia_smi() -> dict[str, Any]:
    """Query nama GPU, total VRAM (MiB), dan versi driver via nvidia-smi (1x cached)."""
    empty = {
        "has_nvidia_gpu": False,
        "gpu_name": None,
        "vram_total_mb": None,
        "driver_version": None,
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return empty
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return empty
        try:
            vram_mb = int(float(parts[1]))
        except Exception:
            vram_mb = None
        return {
            "has_nvidia_gpu": True,
            "gpu_name": parts[0] or None,
            "vram_total_mb": vram_mb,
            "driver_version": parts[2] or None,
        }
    except Exception:
        return empty


def get_gpu_info(force_refresh: bool = False) -> dict[str, Any]:
    """Ambil info hardware GPU (di-cache agar endpoint /health bebas overhead)."""
    global _gpu_info_cache
    with _state_lock:
        if _gpu_info_cache is not None and not force_refresh:
            return dict(_gpu_info_cache)

        info = _probe_nvidia_smi()
        # Jika torch sudah ter-import sebelumnya, sinkronkan fallback bila nvidia-smi tidak ada di PATH
        if not info["has_nvidia_gpu"] and "torch" in sys.modules:
            try:
                import torch

                if torch.cuda.is_available():
                    props = torch.cuda.get_device_properties(0)
                    info = {
                        "has_nvidia_gpu": True,
                        "gpu_name": torch.cuda.get_device_name(0),
                        "vram_total_mb": int(props.total_memory // (1024 * 1024)),
                        "driver_version": None,
                    }
            except Exception:
                pass

        _gpu_info_cache = info
        return dict(info)


def mark_ort_gpu_fallback(backend: str, reason: str) -> None:
    """Tandai backend GPU gagal saat runtime agar inisialisasi berikutnya jatuh ke CPU."""
    with _state_lock:
        _ort_failed_backends[(backend or "").strip().lower()] = reason


def reset_device_caches() -> None:
    """Reset cache internal modul device (berguna untuk unit test)."""
    global _gpu_info_cache
    with _state_lock:
        _gpu_info_cache = None
        _ort_failed_backends.clear()


def _select_ort_backend(
    requested: str,
    providers: list[str],
    ort_device: str,
    failed_backends: dict[str, str],
) -> tuple[str, str | None]:
    cuda_ok = ("CUDAExecutionProvider" in providers) and (ort_device == "GPU") and ("cuda" not in failed_backends)
    dml_ok = ("DmlExecutionProvider" in providers) and ("dml" not in failed_backends)

    if requested == "cpu":
        return "cpu", None

    if requested == "cuda":
        if cuda_ok:
            return "cuda", None
        reason = failed_backends.get("cuda") or (
            f"CUDAExecutionProvider tidak siap (providers={providers}, ort_device={ort_device})"
        )
        return "cpu", reason

    if requested == "dml":
        if dml_ok:
            return "dml", None
        reason = failed_backends.get("dml") or f"DmlExecutionProvider tidak tersedia (providers={providers})"
        return "cpu", reason

    # requested == "auto"
    if cuda_ok:
        return "cuda", None
    if dml_ok:
        return "dml", None
    return "cpu", failed_backends.get("cuda") or failed_backends.get("dml")


def resolve_ort_device(
    requested_device: str | None = None,
    gpu_device_id: int | None = None,
    gpu_mem_limit_mb: int | None = None,
    rapidocr_gpu_mode: str | None = None,
) -> dict[str, Any]:
    """
    Resolve konfigurasi execution provider untuk ONNX Runtime / RapidOCR.

    Tidak pernah raise; jika backend GPU yang diminta tidak tersedia, mencatat
    warning dan melakukan fallback aman ke CPU.
    """
    requested = _normalize_device(
        requested_device if requested_device is not None else str(_cfg_get("OCR_DEVICE", "auto"))
    )
    dev_id = max(0, int(gpu_device_id if gpu_device_id is not None else _cfg_get("OCR_GPU_DEVICE_ID", 0) or 0))
    mem_mb = max(0, int(gpu_mem_limit_mb if gpu_mem_limit_mb is not None else _cfg_get("OCR_GPU_MEM_LIMIT_MB", 2048) or 0))
    gpu_mode = _normalize_gpu_mode(
        rapidocr_gpu_mode if rapidocr_gpu_mode is not None else str(_cfg_get("OCR_RAPIDOCR_GPU_MODE", "hybrid"))
    )

    if requested != "cpu":
        ensure_nvidia_dll_paths(preload_ort=True)

    providers: list[str] = []
    ort_device = "CPU"
    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        ort_device = str(ort.get_device() or "CPU")
    except Exception as e:
        return {
            "requested_device": requested,
            "active_backend": "cpu",
            "rapidocr_gpu_mode": "cpu",
            "gpu_device_id": dev_id,
            "gpu_mem_limit_mb": mem_mb,
            "ort_providers": providers,
            "ort_device": ort_device,
            "fallback_reason": f"onnxruntime tidak tersedia: {e}",
        }

    with _state_lock:
        failed_copy = dict(_ort_failed_backends)

    active, fallback_reason = _select_ort_backend(requested, providers, ort_device, failed_copy)
    if fallback_reason and requested in ("cuda", "dml"):
        logger.warning(f"[OCR DEVICE] OCR_DEVICE={requested} fallback ke CPU: {fallback_reason}")

    effective_mode = gpu_mode if active != "cpu" else "cpu"
    return {
        "requested_device": requested,
        "active_backend": active,
        "rapidocr_gpu_mode": effective_mode,
        "gpu_device_id": dev_id,
        "gpu_mem_limit_mb": mem_mb,
        "ort_providers": providers,
        "ort_device": ort_device,
        "fallback_reason": fallback_reason,
    }


def resolve_torch_device(
    requested_device: str | None = None,
    gpu_device_id: int | None = None,
    preferred_dtype: str | None = None,
) -> dict[str, Any]:
    """
    Resolve device PyTorch (`cuda:N` atau `cpu`) + dtype (`float16` / `float32`).
    Dipakai oleh Surya OCR dan ViTSTR (G4). Aman dipanggil di env tanpa torch.
    """
    requested = _normalize_device(
        requested_device if requested_device is not None else str(_cfg_get("OCR_DEVICE", "auto"))
    )
    dev_id = max(0, int(gpu_device_id if gpu_device_id is not None else _cfg_get("OCR_GPU_DEVICE_ID", 0) or 0))
    dtype_cfg = (
        preferred_dtype if preferred_dtype is not None else str(_cfg_get("SURYA_TORCH_DTYPE", "float16"))
    ).strip().lower()
    if dtype_cfg not in {"float16", "bfloat16", "float32"}:
        dtype_cfg = "float16"

    if requested == "cpu":
        return {
            "requested_device": requested,
            "active_backend": "cpu",
            "device": "cpu",
            "torch_dtype": "float32",
            "cuda_available": False,
            "gpu_name": None,
            "vram_total_mb": None,
            "fallback_reason": None,
        }

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception as e:
        reason = f"torch CUDA tidak tersedia: {e}"
        if requested == "cuda":
            logger.warning(f"[OCR DEVICE] {reason}, fallback ke CPU.")
        return {
            "requested_device": requested,
            "active_backend": "cpu",
            "device": "cpu",
            "torch_dtype": "float32",
            "cuda_available": False,
            "gpu_name": None,
            "vram_total_mb": None,
            "fallback_reason": reason,
        }

    if requested == "dml":
        reason = "PyTorch CUDA dipilih lewat fallback CPU karena OCR_DEVICE=dml hanya untuk ONNX DirectML."
        return {
            "requested_device": requested,
            "active_backend": "cpu",
            "device": "cpu",
            "torch_dtype": "float32",
            "cuda_available": cuda_ok,
            "gpu_name": None,
            "vram_total_mb": None,
            "fallback_reason": reason,
        }

    if cuda_ok:
        count = torch.cuda.device_count()
        idx = dev_id if dev_id < count else 0
        try:
            name = torch.cuda.get_device_name(idx)
            vram_mb = int(torch.cuda.get_device_properties(idx).total_memory // (1024 * 1024))
        except Exception:
            name, vram_mb = None, None
        return {
            "requested_device": requested,
            "active_backend": "cuda",
            "device": f"cuda:{idx}",
            "torch_dtype": dtype_cfg,
            "cuda_available": True,
            "gpu_name": name,
            "vram_total_mb": vram_mb,
            "fallback_reason": None,
        }

    reason = "torch.cuda.is_available() == False"
    if requested == "cuda":
        logger.warning(f"[OCR DEVICE] OCR_DEVICE=cuda fallback ke CPU untuk PyTorch: {reason}")
    return {
        "requested_device": requested,
        "active_backend": "cpu",
        "device": "cpu",
        "torch_dtype": "float32",
        "cuda_available": False,
        "gpu_name": None,
        "vram_total_mb": None,
        "fallback_reason": reason,
    }


def is_cuda_oom_error(exc: Exception) -> bool:
    """Deteksi apakah exception merupakan CUDA Out-Of-Memory error."""
    try:
        import torch

        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls and isinstance(exc, oom_cls):
            return True
    except Exception:
        pass
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def effective_ocr_workers() -> int:
    """Jumlah worker OCR efektif: dibatasi OCR_GPU_WORKERS bila GPU aktif."""
    cpu_workers = max(1, int(_cfg_get("OCR_WORKERS", 2) or 2))
    gpu_workers = max(1, int(_cfg_get("OCR_GPU_WORKERS", 1) or 1))
    ort_info = resolve_ort_device()
    if ort_info["active_backend"] != "cpu":
        return gpu_workers
    return cpu_workers


def get_ocr_device_status() -> dict[str, Any]:
    """Ringkasan lengkap status GPU & backend OCR untuk `/health` dan dashboard."""
    ort_info = resolve_ort_device()
    gpu_info = get_gpu_info()
    return {
        "requested_device": ort_info["requested_device"],
        "active_backend": ort_info["active_backend"],
        "rapidocr_gpu_mode": ort_info["rapidocr_gpu_mode"],
        "gpu_device_id": ort_info["gpu_device_id"],
        "gpu_mem_limit_mb": ort_info["gpu_mem_limit_mb"],
        "effective_workers": effective_ocr_workers(),
        "gpu_name": gpu_info.get("gpu_name"),
        "vram_total_mb": gpu_info.get("vram_total_mb"),
        "driver_version": gpu_info.get("driver_version"),
        "ort_providers": ort_info["ort_providers"],
        "fallback_reason": ort_info.get("fallback_reason"),
    }
