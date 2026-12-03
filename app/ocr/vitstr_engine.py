"""
app/ocr/vitstr_engine.py — Engine OCR ViTSTR (Vision Transformer for Scene Text Recognition).

Model Vision Transformer cepat, ringan (~25 MB), khusus untuk rekognisi teks label.
Dimuat via STR Hub (PyTorch) dengan resolusi device terpusat (`resolve_torch_device()`)
serta OOM fallback aman ke CPU (G4).
"""

from __future__ import annotations

import gc
import io
import logging
import threading
import time
from pathlib import Path
from PIL import Image

logger = logging.getLogger(__name__)

_model = None
_model_lock = threading.Lock()
_infer_lock = threading.RLock()
_device: str | None = None


def is_vitstr_available() -> bool:
    """Cek apakah PyTorch dan dependensi ViTSTR tersedia."""
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _resolve_vitstr_device(force_cpu: bool = False) -> str:
    try:
        from app.ocr.device import resolve_torch_device

        info = resolve_torch_device(requested_device="cpu" if force_cpu else None)
        return info["device"]
    except Exception:
        return "cpu"


def unload_vitstr_model() -> bool:
    """Lepaskan model ViTSTR dari RAM/VRAM."""
    global _model, _device
    had_model = _model is not None
    with _model_lock:
        _model = None
        _device = None
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return had_model


def get_vitstr_model(force_cpu: bool = False):
    """Lazy loader singleton untuk model ViTSTR-Tiny."""
    global _model, _device
    target_device = _resolve_vitstr_device(force_cpu=force_cpu)
    if _model is not None and (not force_cpu or _device == "cpu"):
        return _model, _device

    with _model_lock:
        if _model is not None and (not force_cpu or _device == "cpu"):
            return _model, _device

        import torch

        if force_cpu and _model is not None and _device != "cpu":
            unload_vitstr_model()

        logger.info(f"[ViTSTR] Memuat model ViTSTR pada perangkat: {target_device}")
        try:
            _model = torch.hub.load("baudm/parseq", "vitstr", pretrained=True, trust_repo=True).eval().to(target_device)
            _device = target_device
        except Exception as e:
            if target_device == "cpu":
                raise
            logger.warning(f"[ViTSTR] Gagal memuat pada {target_device} ({e}); fallback ke CPU.")
            unload_vitstr_model()
            _model = torch.hub.load("baudm/parseq", "vitstr", pretrained=True, trust_repo=True).eval().to("cpu")
            _device = "cpu"

        logger.info(f"[ViTSTR] Model berhasil dimuat (device={_device}). img_size: {_model.hparams.img_size}")
        return _model, _device


def _get_image_transform(model):
    """Ambil transform preprocessing resmi dari STR Hub atau fallback torchvision."""
    try:
        from strhub.data.module import SceneTextDataModule
        return SceneTextDataModule.get_transform(model.hparams.img_size)
    except Exception:
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize(model.hparams.img_size),
            transforms.ToTensor(),
            transforms.Normalize(0.5, 0.5),
        ])


def extract_from_bytes(image_bytes: bytes) -> dict:
    """Ekstrak teks dari raw bytes gambar menggunakan ViTSTR."""
    import torch

    t0 = time.perf_counter()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    with _infer_lock:
        t_load0 = time.perf_counter()
        model, device = get_vitstr_model(force_cpu=False)
        t_load = time.perf_counter() - t_load0

        t_dec0 = time.perf_counter()
        transform = _get_image_transform(model)
        img_tensor = transform(img).unsqueeze(0).to(device)
        t_decode = time.perf_counter() - t_dec0

        t_inf0 = time.perf_counter()
        try:
            with torch.inference_mode():
                logits = model(img_tensor)
                pred_probs = logits.softmax(-1)
                pred_text, confidence = model.tokenizer.decode(pred_probs)
        except Exception as e:
            from app.ocr.device import is_cuda_oom_error

            if (device or "cpu") != "cpu" and is_cuda_oom_error(e):
                logger.warning(f"[ViTSTR] CUDA OOM ({e}); kosongkan cache VRAM dan retry di CPU.")
                unload_vitstr_model()
                model, device = get_vitstr_model(force_cpu=True)
                img_tensor = transform(img).unsqueeze(0).to("cpu")
                with torch.inference_mode():
                    logits = model(img_tensor)
                    pred_probs = logits.softmax(-1)
                    pred_text, confidence = model.tokenizer.decode(pred_probs)
            else:
                raise
        t_infer = time.perf_counter() - t_inf0

    text = pred_text[0] if pred_text else ""
    conf_val = float(confidence[0].mean().item()) if confidence is not None and len(confidence) > 0 and hasattr(confidence[0], "mean") else 1.0

    return {
        "text": text,
        "confidence": conf_val,
        "device": device or "cpu",
        "lines": [text] if text.strip() else [],
        "timings": {
            "load_s": round(t_load, 4),
            "decode_s": round(t_decode, 4),
            "infer_s": round(t_infer, 4),
            "total_s": round(time.perf_counter() - t0, 4),
        },
    }


def extract_from_path(image_path: str | Path) -> dict:
    """Ekstrak teks dari file gambar path."""
    with open(image_path, "rb") as f:
        return extract_from_bytes(f.read())
