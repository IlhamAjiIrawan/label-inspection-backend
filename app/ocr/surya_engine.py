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
from typing import Any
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
        # Tuning care label kain satin: turunkan sedikit agar huruf tepi tidak terpotong
        # namun tetap di atas noise bleed-through.
        surya_settings.DETECTOR_TEXT_THRESHOLD = 0.50
        surya_settings.DETECTOR_BLANK_THRESHOLD = 0.28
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


def _resolve_surya_langs(
    langs: list[str] | None = None,
    reference_text: str | None = None,
    script_hints: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """
    Ambil daftar bahasa Surya dari argumen atau SURYA_OCR_LANGS_LIST, lalu
    persempit secara aman jika `script_hints` / `reference_text` tersedia.

    Return `(active_langs, scripts_used)`.
    """
    if langs:
        configured = [str(l).strip().lower() for l in langs if str(l).strip()]
    else:
        try:
            from app.config import SURYA_OCR_LANGS_LIST

            configured = list(SURYA_OCR_LANGS_LIST) if SURYA_OCR_LANGS_LIST else []
        except Exception:
            configured = []
    if not configured:
        configured = ["en", "tr", "sl", "hr", "sr", "el", "ru", "bg", "kk", "ar"]

    hints: set[str] | None = set(script_hints) if script_hints else None
    if not hints and reference_text:
        try:
            from app.ocr.script_router import detect_scripts_in_text

            detected = detect_scripts_in_text(reference_text)
            if detected:
                hints = detected
        except Exception:
            hints = None

    if not hints:
        return configured, ["latin", "el", "cyrillic", "arabic"]

    script_lang_map = {
        "latin": {"en", "tr", "sl", "hr", "sr", "de", "fr", "es", "pt", "it", "pl", "cs", "sk", "ro", "nl", "fi", "sv", "da", "no", "hu"},
        "el": {"el"},
        "cyrillic": {"ru", "bg", "kk", "uk", "sr"},
        "arabic": {"ar", "fa", "ur"},
    }
    allowed_codes: set[str] = set()
    used_scripts: list[str] = []
    for sk in sorted(hints):
        if sk in script_lang_map:
            allowed_codes.update(script_lang_map[sk])
            used_scripts.append(sk)

    if not allowed_codes:
        return configured, ["latin"]

    filtered = [ln for ln in configured if ln in allowed_codes]
    if not filtered:
        filtered = [ln for ln in configured if ln in script_lang_map["latin"]] or [configured[0]]
    return filtered, (used_scripts or ["latin"])


def _normalize_surya_box(line: Any) -> list[list[float]] | None:
    """Konversi `line.polygon` atau `line.bbox` Surya menjadi poligon 4 titik standar."""
    poly = getattr(line, "polygon", None) if not isinstance(line, dict) else line.get("polygon")
    if poly and isinstance(poly, (list, tuple)) and len(poly) >= 4:
        try:
            return [[float(p[0]), float(p[1])] for p in poly[:4]]
        except Exception:
            pass

    bbox = getattr(line, "bbox", None) if not isinstance(line, dict) else line.get("bbox")
    if bbox and isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        except Exception:
            pass
    return None


def _crop_bgr_box(img_bgr, box: list[list[float]] | None, pad: int = 4):
    """Crop region BGR berdasarkan kotak poligon 4 titik dengan padding aman."""
    import numpy as np

    if img_bgr is None or not box:
        return img_bgr
    try:
        pts = np.asarray(box, dtype=np.int32)
        x0 = max(0, int(pts[:, 0].min()) - pad)
        y0 = max(0, int(pts[:, 1].min()) - pad)
        h, w = img_bgr.shape[:2]
        x1 = min(w, int(pts[:, 0].max()) + pad)
        y1 = min(h, int(pts[:, 1].max()) + pad)
        if x1 <= x0 or y1 <= y0:
            return img_bgr
        return img_bgr[y0:y1, x0:x1]
    except Exception:
        return img_bgr


def _decode_bgr_and_pil(image_bytes: bytes):
    """Decode bytes ke BGR ndarray + PIL RGB dengan batas sisi & pre-upscale adaptif."""
    import cv2

    from app import config as _cfg
    from app.ocr.paddle_engine import _assess_image_quality, decode_and_limit

    max_side = int(getattr(_cfg, "OCR_MAX_SIDE_PX", 2600) or 2600)
    small_up = float(getattr(_cfg, "OCR_SMALL_IMG_UPSCALE", 1.5) or 1.0)
    small_min = int(getattr(_cfg, "OCR_SMALL_IMG_MIN_SIDE", 800) or 0)
    img_bgr, scale = decode_and_limit(
        image_bytes,
        max_side=max_side,
        small_img_upscale=small_up,
        small_img_min_side=small_min,
    )
    img_quality = _assess_image_quality(img_bgr, scale=scale)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    return img_bgr, img_pil, scale, img_quality


def _expand_surya_polygons(det_pred, img_w: int, img_h: int) -> None:
    """
    Perluas poligon hasil deteksi Surya sedikit ke kiri/kanan (±32% tinggi baris, min 6 px)
    dan ±2 px vertikal agar huruf paling pinggir tidak ter-mask putih sebelum rekognisi.
    """
    bboxes = getattr(det_pred, "bboxes", None) or []
    if not bboxes:
        return
    raw_bounds = []
    for p in bboxes:
        poly = getattr(p, "polygon", None)
        if not poly or len(poly) < 4:
            raw_bounds.append(None)
            continue
        xs = [float(pt[0]) for pt in poly]
        ys = [float(pt[1]) for pt in poly]
        raw_bounds.append((min(xs), min(ys), max(xs), max(ys)))

    for idx, p in enumerate(bboxes):
        b = raw_bounds[idx]
        if b is None:
            continue
        x0, y0, x1, y1 = b
        bh = max(8.0, y1 - y0)
        pad_x = max(6.0, min(22.0, 0.32 * bh))
        pad_y = 2.0

        left_limit = 0.0
        right_limit = float(img_w)
        # Jangan menabrak kotak tetangga pada baris vertikal yang sama
        for j, ob in enumerate(raw_bounds):
            if j == idx or ob is None:
                continue
            ox0, oy0, ox1, oy1 = ob
            ov_y = min(y1, oy1) - max(y0, oy0)
            if ov_y <= 0.3 * min(bh, max(8.0, oy1 - oy0)):
                continue
            if ox1 <= x0:
                left_limit = max(left_limit, ox1 + 1.0)
            elif ox0 >= x1:
                right_limit = min(right_limit, ox0 - 1.0)

        nx0 = max(left_limit, x0 - pad_x)
        nx1 = min(right_limit, x1 + pad_x)
        ny0 = max(0.0, y0 - pad_y)
        ny1 = min(float(img_h), y1 + pad_y)

        # Pertahankan kemiringan asli poligon dengan menggeser sudut kiri/kanan proporsional
        poly = p.polygon
        dx_left = x0 - nx0
        dx_right = nx1 - x1
        dy_top = y0 - ny0
        dy_bot = ny1 - y1
        new_poly = []
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        for pt in poly[:4]:
            px, py = float(pt[0]), float(pt[1])
            px = max(left_limit, px - dx_left) if px <= cx else min(right_limit, px + dx_right)
            py = max(0.0, py - dy_top) if py <= cy else min(float(img_h), py + dy_bot)
            new_poly.append([int(round(px)), int(round(py))])
        p.polygon = new_poly


def _run_surya_once(img: Image.Image, active_langs: list[str], force_cpu: bool = False):
    t0 = time.perf_counter()
    det_model, det_processor, rec_model, rec_processor = get_surya_models(force_cpu=force_cpu)
    t_load = time.perf_counter() - t0
    is_gpu = (_active_device or "cpu") != "cpu"
    det_bs, rec_bs = _batch_sizes(is_gpu)

    t_inf0 = time.perf_counter()
    try:
        from surya.detection import batch_text_detection
        from surya.input.processing import convert_if_not_rgb, slice_polys_from_image
        from surya.postprocessing.text import sort_text_lines
        from surya.recognition import batch_recognition
        from surya.schema import OCRResult, TextLine

        rgb_imgs = convert_if_not_rgb([img])
        det_preds = batch_text_detection(rgb_imgs, det_model, det_processor, batch_size=det_bs)
        det_pred = det_preds[0]
        _expand_surya_polygons(det_pred, rgb_imgs[0].size[0], rgb_imgs[0].size[1])
        polygons = [p.polygon for p in det_pred.bboxes]
        slices = slice_polys_from_image(rgb_imgs[0], polygons)
        if not slices:
            predictions = [OCRResult(text_lines=[], languages=active_langs, image_bbox=det_pred.image_bbox)]
        else:
            rec_preds, conf_scores = batch_recognition(
                slices,
                [active_langs] * len(slices),
                rec_model,
                rec_processor,
                batch_size=rec_bs,
            )
            lines_out = [
                TextLine(text=txt, polygon=bbox.polygon, bbox=bbox.bbox, confidence=conf)
                for txt, conf, bbox in zip(rec_preds, conf_scores, det_pred.bboxes)
            ]
            lines_out = sort_text_lines(lines_out)
            predictions = [OCRResult(text_lines=lines_out, languages=active_langs, image_bbox=det_pred.image_bbox)]
    except Exception:
        from surya.ocr import run_ocr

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


def extract_from_bytes(
    image_bytes: bytes,
    langs: list[str] | None = None,
    reference_text: str | None = None,
    script_hints: set[str] | None = None,
) -> dict:
    """
    Ekstrak teks, gaya huruf bold, dan ikon care label dari raw bytes gambar
    menggunakan Surya OCR (GPU fp16 / CPU + OOM fallback) + OpenCV vision pipeline.
    """
    from app import config as _cfg

    t0 = time.perf_counter()

    t_dec0 = time.perf_counter()
    img_bgr, img, scale, img_quality = _decode_bgr_and_pil(image_bytes)
    t_decode = time.perf_counter() - t_dec0

    active_langs, scripts_used = _resolve_surya_langs(
        langs=langs,
        reference_text=reference_text,
        script_hints=script_hints,
    )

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

    rows: list[dict] = []
    if predictions and len(predictions) > 0:
        page = predictions[0]
        text_lines = getattr(page, "text_lines", None)
        if text_lines is None and isinstance(page, dict):
            text_lines = page.get("text_lines", [])

        if text_lines:
            for line in text_lines:
                text = getattr(line, "text", None) if not isinstance(line, dict) else line.get("text")
                conf = getattr(line, "confidence", None) if not isinstance(line, dict) else line.get("confidence")
                t_clean = (text or "").strip()
                if not t_clean:
                    continue
                box = _normalize_surya_box(line)
                if box is not None:
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    x_min, y_min = float(min(xs)), float(min(ys))
                else:
                    x_min, y_min = 0.0, float(len(rows) * 20)
                score_val = float(conf) if conf is not None else 1.0
                rows.append(
                    {
                        "text": t_clean,
                        "box": box,
                        "x_min": x_min,
                        "y_min": y_min,
                        "score": round(max(0.0, min(1.0, score_val)), 4),
                        "crop": _crop_bgr_box(img_bgr, box, pad=4) if box is not None else img_bgr,
                    }
                )

    img_h = int(img_bgr.shape[0]) if img_bgr is not None else 0
    if rows:
        try:
            from app.ocr.script_router import (
                _CUT_LINE_RE,
                is_edge_scissors_artifact,
                reorder_left_margin_headers,
            )

            rows.sort(key=lambda r: (round(r["y_min"] / 10.0), r["x_min"]))
            rows = reorder_left_margin_headers(rows)
            min_len = int(getattr(_cfg, "OCR_MIN_TEXT_LEN", 1) or 1)
            rows = [
                r
                for r in rows
                if len(r["text"]) >= min_len
                and not _CUT_LINE_RE.match(r["text"])
                and not is_edge_scissors_artifact(r["text"], r.get("box"), img_h)
                and not (len(r["text"]) == 1 and not r["text"].isalnum() and r["score"] < 0.75)
            ]
        except Exception as e:
            logger.warning(f"[Surya] Post-filter/reorder dilewati: {e}")

    lines = [r["text"] for r in rows]
    line_scores = [r["score"] for r in rows]
    confidences = [r["score"] for r in rows]
    avg_conf = (sum(confidences) / len(confidences)) if confidences else 1.0

    # Fase 1: Deteksi teks bold per baris / prefix dari crop BGR
    t_bold0 = time.perf_counter()
    bold_lines: list[dict] = []
    if bool(getattr(_cfg, "BOLD_DETECT_ENABLED", True)) and rows:
        try:
            from app.vision.bold_detector import detect_bold_lines

            bold_lines = detect_bold_lines(
                rows,
                stroke_mult=float(getattr(_cfg, "BOLD_STROKE_MULT", 1.25) or 1.25),
                density_mult=float(getattr(_cfg, "BOLD_DENSITY_MULT", 1.12) or 1.12),
            )
        except Exception as e:
            logger.warning(f"[Surya] Bold detection gagal (diabaikan): {e}")
    t_bold = time.perf_counter() - t_bold0

    # Fase 2A + 2B: Deteksi & klasifikasi care symbols / icon ISO 3758
    t_icon0 = time.perf_counter()
    icon_summary: dict = {"icon_count": 0, "icons": [], "icon_boxes": [], "labels": [], "formatted_text": "[]"}
    if bool(getattr(_cfg, "ICON_DETECT_ENABLED", True)):
        try:
            from app.vision.icon_classifier import detect_and_classify_icons

            ocr_rows_for_icon = [r for r in rows if r.get("box") is not None]
            icon_summary = detect_and_classify_icons(img_bgr, ocr_rows=ocr_rows_for_icon)
        except Exception as e:
            logger.warning(f"[Surya] Icon detection gagal (diabaikan): {e}")
    t_icon = time.perf_counter() - t_icon0

    return {
        "lines": lines,
        "line_scores": line_scores,
        "bold_lines": bold_lines,
        "icon_summary": icon_summary,
        "scripts_used": scripts_used,
        "confidence": avg_conf,
        "langs": active_langs,
        "device": _active_device or "cpu",
        "dtype": _active_dtype or "float32",
        "image_scale": round(float(scale), 4),
        "image_quality": img_quality,
        "timings": {
            "load_s": round(t_load, 4),
            "decode_s": round(t_decode, 4),
            "infer_s": round(t_infer, 4),
            "bold_s": round(t_bold, 4),
            "icon_s": round(t_icon, 4),
            "total_s": round(time.perf_counter() - t0, 4),
        },
    }


def extract_from_path(
    image_path: str | Path,
    langs: list[str] | None = None,
    reference_text: str | None = None,
    script_hints: set[str] | None = None,
) -> dict:
    """Ekstrak teks dari file gambar path."""
    with open(image_path, "rb") as f:
        return extract_from_bytes(
            f.read(),
            langs=langs,
            reference_text=reference_text,
            script_hints=script_hints,
        )
