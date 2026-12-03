"""
app/ocr/surya_engine.py — Engine Surya OCR (Multilingual Document & Apparel Label OCR).

Model berkemampuan tinggi membaca teks label multi-baris, kode RN, nomor serial,
serta mendukung 90+ bahasa.

G4:
- Memakai `resolve_torch_device()` untuk menentukan `cuda:N` vs `cpu` & `float16` vs `float32`.
- Menerapkan `SURYA_DET_BATCH_SIZE` & `SURYA_REC_BATCH_SIZE` untuk batas aman VRAM 4 GB.
- Serialisasi inferensi GPU via `_infer_lock` & `unload_surya_models()` saat ganti profil.
- Penanganan `torch.cuda.OutOfMemoryError` dengan `empty_cache()` + fallback aman ke CPU.
"""

from __future__ import annotations

import gc
import io
import logging
import os
import threading
import time
from pathlib import Path
from PIL import Image

logger = logging.getLogger(__name__)

_det_model = None
_det_processor = None
_rec_model = None
_rec_processor = None
_active_device: str | None = None
_active_dtype: str | None = None
_model_lock = threading.Lock()
_infer_lock = threading.RLock()


def is_surya_available() -> bool:
    """Cek apakah library surya-ocr terpasang."""
    try:
        from surya.ocr import run_ocr  # noqa: F401
        return True
    except ImportError:
        return False


def _dtype_from_str(dtype_name: str):
    import torch

    name = (dtype_name or "float32").strip().lower()
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def _batch_sizes(is_gpu: bool) -> tuple[int, int]:
    try:
        from app import config as _cfg

        det_bs = max(1, int(getattr(_cfg, "SURYA_DET_BATCH_SIZE", 2) or 2))
        rec_bs = max(1, int(getattr(_cfg, "SURYA_REC_BATCH_SIZE", 16) or 16))
    except Exception:
        det_bs, rec_bs = 2, 16
    if not is_gpu:
        return min(det_bs, 2), min(rec_bs, 8)
    return det_bs, rec_bs


def _resolve_surya_runtime(force_cpu: bool = False) -> tuple[str, str]:
    """Resolve (torch_device, dtype_str) untuk Surya OCR."""
    try:
        from app.ocr.device import resolve_torch_device

        info = resolve_torch_device(requested_device="cpu" if force_cpu else None)
        return info["device"], info["torch_dtype"]
    except Exception:
        return "cpu", "float32"


def unload_surya_models() -> bool:
    """Lepaskan bobot model Surya dari RAM/VRAM (misal saat Admin pindah ke RapidOCR)."""
    global _det_model, _det_processor, _rec_model, _rec_processor, _active_device, _active_dtype

    had_models = any(m is not None for m in (_det_model, _det_processor, _rec_model, _rec_processor))
    with _model_lock:
        _det_model = None
        _det_processor = None
        _rec_model = None
        _rec_processor = None
        _active_device = None
        _active_dtype = None

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    if had_models:
        logger.info("[Surya] Model Surya dilepaskan dari memori/VRAM.")
    return had_models


def _load_surya_bundle(target_device: str, dtype_str: str):
    """Muat (det_model, det_processor, rec_model, rec_processor) pada device & dtype target."""
    os.environ["TORCH_DEVICE"] = target_device
    try:
        from surya.settings import settings as surya_settings

        surya_settings.TORCH_DEVICE = target_device
    except Exception:
        pass

    try:
        from surya.model.detection.model import load_model as load_det_model, load_processor as load_det_processor
    except ImportError:
        from surya.model.detection.segformer import load_model as load_det_model, load_processor as load_det_processor

    from surya.model.recognition.model import load_model as load_rec_model
    from surya.model.recognition.processor import load_processor as load_rec_processor

    torch_dtype = _dtype_from_str(dtype_str)
    det_proc = load_det_processor()
    try:
        det_mod = load_det_model(device=target_device, dtype=torch_dtype)
    except TypeError:
        det_mod = load_det_model()

    try:
        rec_mod = load_rec_model(device=target_device, dtype=torch_dtype)
    except TypeError:
        rec_mod = load_rec_model()
    rec_proc = load_rec_processor()
    return det_mod, det_proc, rec_mod, rec_proc


def get_surya_models(force_cpu: bool = False):
    """Lazy loader singleton untuk model deteksi dan rekognisi Surya OCR."""
    global _det_model, _det_processor, _rec_model, _rec_processor, _active_device, _active_dtype

    target_device, dtype_str = _resolve_surya_runtime(force_cpu=force_cpu)
    if _rec_model is not None and (not force_cpu or _active_device == "cpu"):
        return _det_model, _det_processor, _rec_model, _rec_processor

    with _model_lock:
        if _rec_model is not None and (not force_cpu or _active_device == "cpu"):
            return _det_model, _det_processor, _rec_model, _rec_processor

        if force_cpu and _rec_model is not None and _active_device != "cpu":
            unload_surya_models()

        logger.info(f"[Surya] Memuat model Surya OCR (device={target_device}, dtype={dtype_str})...")
        try:
            _det_model, _det_processor, _rec_model, _rec_processor = _load_surya_bundle(target_device, dtype_str)
            _active_device = target_device
            _active_dtype = dtype_str
        except Exception as e:
            if target_device == "cpu":
                raise
            logger.warning(f"[Surya] Gagal memuat model pada {target_device} ({e}); fallback ke CPU.")
            unload_surya_models()
            _det_model, _det_processor, _rec_model, _rec_processor = _load_surya_bundle("cpu", "float32")
            _active_device = "cpu"
            _active_dtype = "float32"

        logger.info(f"[Surya] Seluruh model Surya OCR siap digunakan (device={_active_device}, dtype={_active_dtype}).")
        return _det_model, _det_processor, _rec_model, _rec_processor


def _resolve_surya_langs(langs: list[str] | None = None) -> list[str]:
    """Ambil daftar bahasa Surya dari argumen atau SURYA_OCR_LANGS_LIST (tanpa hardcode 'en')."""
    if langs:
        cleaned = [str(l).strip().lower() for l in langs if str(l).strip()]
        if cleaned:
            return cleaned
    try:
        from app.config import SURYA_OCR_LANGS_LIST

        if SURYA_OCR_LANGS_LIST:
            return list(SURYA_OCR_LANGS_LIST)
    except Exception:
        pass
    return ["en", "tr", "sl", "hr", "sr", "el", "ru", "bg", "kk", "ar"]


def _run_surya_once(img: Image.Image, active_langs: list[str], force_cpu: bool = False):
    from surya.ocr import run_ocr

    t0 = time.perf_counter()
    det_model, det_processor, rec_model, rec_processor = get_surya_models(force_cpu=force_cpu)
    t_load = time.perf_counter() - t0
    is_gpu = (_active_device or "cpu") != "cpu"
    det_bs, rec_bs = _batch_sizes(is_gpu)

    t_inf0 = time.perf_counter()
    try:
        predictions = run_ocr(
            [img],
            [active_langs],
            det_model,
            det_processor,
            rec_model,
            rec_processor,
            detection_batch_size=det_bs,
            recognition_batch_size=rec_bs,
        )
    except TypeError:
        predictions = run_ocr([img], [active_langs], det_model, det_processor, rec_model, rec_processor)
    t_infer = time.perf_counter() - t_inf0
    return predictions, t_load, t_infer


def extract_from_bytes(image_bytes: bytes, langs: list[str] | None = None) -> dict:
    """Ekstrak teks dari raw bytes gambar menggunakan Surya OCR (GPU fp16 / CPU + OOM fallback)."""
    t0 = time.perf_counter()

    t_dec0 = time.perf_counter()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    t_decode = time.perf_counter() - t_dec0

    active_langs = _resolve_surya_langs(langs)

    with _infer_lock:
        try:
            predictions, t_load, t_infer = _run_surya_once(img, active_langs, force_cpu=False)
        except Exception as e:
            from app.ocr.device import is_cuda_oom_error

            if (_active_device or "cpu") != "cpu" and is_cuda_oom_error(e):
                logger.warning(f"[Surya] CUDA OOM ({e}); kosongkan cache VRAM dan retry di CPU.")
                unload_surya_models()
                predictions, t_load, t_infer = _run_surya_once(img, active_langs, force_cpu=True)
            else:
                raise

    lines = []
    confidences = []
    if predictions and len(predictions) > 0:
        page = predictions[0]
        text_lines = getattr(page, "text_lines", None)
        if text_lines is None and isinstance(page, dict):
            text_lines = page.get("text_lines", [])

        if text_lines:
            for line in text_lines:
                text = getattr(line, "text", None) if not isinstance(line, dict) else line.get("text")
                conf = getattr(line, "confidence", None) if not isinstance(line, dict) else line.get("confidence")
                if text and text.strip():
                    lines.append(text.strip())
                    if conf is not None:
                        confidences.append(float(conf))

    avg_conf = sum(confidences) / len(confidences) if confidences else 1.0

    return {
        "lines": lines,
        "confidence": avg_conf,
        "langs": active_langs,
        "device": _active_device or "cpu",
        "dtype": _active_dtype or "float32",
        "timings": {
            "load_s": round(t_load, 4),
            "decode_s": round(t_decode, 4),
            "infer_s": round(t_infer, 4),
            "total_s": round(time.perf_counter() - t0, 4),
        },
    }


def extract_from_path(image_path: str | Path, langs: list[str] | None = None) -> dict:
    """Ekstrak teks dari file gambar path."""
    with open(image_path, "rb") as f:
        return extract_from_bytes(f.read(), langs=langs)
