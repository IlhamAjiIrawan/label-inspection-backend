"""
app/ocr/paddle_engine.py — Engine OCR RapidOCR ONNX (PP-OCR CPU / GPU CUDA / DirectML).

Menggantikan Tesseract sebagai engine default (2026-09-11 / OCR_ENGINE_UPGRADE).
- Deteksi teks (DB) + recognisi (CRNN) dalam 1 panggilan.
- Input = file ORIGINAL atau bytes (R3: bytes tanpa tempfile).
- Gambar blank/object-only → lines_raw=[] (aturan 'none' ada di parser, bukan di sini).
- R1/G3: pada mode CPU, engine thread-local per worker + warm-up; pada mode GPU
  (CUDA/DML), gunakan shared engine + inference lock agar VRAM tidak digandakan.
- R2: pre-resize sisi terpanjang (OCR_MAX_SIDE_PX) + Det.limit_side_len.
- R6: tuning thread ONNX (intra/inter_op).
- R7: cascade rec small -> medium selektif (default OFF).
- R8: angle classifier opsional (Global.use_cls).
- G3: dukungan GPU CUDA (HEURISTIC + gpu_mem_limit + DLL Windows) / DirectML / Hybrid (Det GPU + Rec CPU) + fallback CPU aman.
- Fase 0: timings per tahap (decode/infer/det/cls/rec) + image_scale.

API: RapidOCR()(path|ndarray|bytes) -> RapidOCROutput(boxes, txts, scores, elapse_list).
"""

import contextlib
import logging
import re
import threading
import time
from pathlib import Path

from app.config import (
    OCR_MIN_TEXT_LEN,
    OCR_MODEL_DIR,
    RAPIDOCR_BOX_THRESH,
    RAPIDOCR_DET_MODEL,
    RAPIDOCR_DET_VERSION,
    RAPIDOCR_REC_LANG,
    RAPIDOCR_REC_MODEL,
    RAPIDOCR_REC_VERSION,
    RAPIDOCR_TEXT_SCORE,
    RAPIDOCR_UNCLIP_RATIO,
)

logger = logging.getLogger(__name__)

# Legacy global singleton & shared GPU registry.
_engine = None
_engine_lock = threading.RLock()
_gpu_infer_lock = threading.RLock()

# R1: engine per-thread (dipakai saat mode CPU agar paralel tanpa lock).
_tls = threading.local()

# G3: engine shared antar-thread saat GPU aktif agar VRAM tidak digandakan.
_shared_engines_by_model: dict[str, object] = {}
_shared_ms_base_engines: dict[str, object] = {}
_shared_ms_rec_engines: dict[str, object] = {}


def reset_engine_caches() -> None:
    """Bersihkan cache engine shared + TLS (khusus pengujian atau re-init)."""
    global _engine
    with _engine_lock:
        _engine = None
        _shared_engines_by_model.clear()
        _shared_ms_base_engines.clear()
        _shared_ms_rec_engines.clear()
    for attr in ("engines_by_model", "ms_base_engines", "ms_rec_engines", "fast", "acc"):
        if hasattr(_tls, attr):
            try:
                delattr(_tls, attr)
            except Exception:
                pass


def _current_ort_info() -> dict:
    try:
        from app.ocr.device import resolve_ort_device

        return resolve_ort_device()
    except Exception:
        return {
            "requested_device": "cpu",
            "active_backend": "cpu",
            "rapidocr_gpu_mode": "cpu",
            "gpu_device_id": 0,
            "gpu_mem_limit_mb": 0,
            "ort_providers": ["CPUExecutionProvider"],
            "fallback_reason": None,
        }


def _is_gpu_shared() -> bool:
    return _current_ort_info().get("active_backend", "cpu") != "cpu"


@contextlib.contextmanager
def _infer_guard(use_lock: bool):
    if use_lock:
        with _gpu_infer_lock:
            yield
    else:
        yield


# Mapping nilai .env (string) -> Enum rapidocr. Diluar ini = fallback default aman.
_VERSION_MAP = {"PP-OCRv4": "PPOCRV4", "PP-OCRv5": "PPOCRV5", "PP-OCRv6": "PPOCRV6"}
_MODEL_MAP = {
    "tiny": "TINY",
    "small": "SMALL",
    "medium": "MEDIUM",
    "mobile": "MOBILE",
    "server": "SERVER",
}


def _apply_ort_ep_params(params: dict, ort_info: dict | None = None, force_cpu: bool = False) -> None:
    """Set konfigurasi execution provider ONNX Runtime (CUDA / DirectML / CPU)."""
    info = ort_info or _current_ort_info()
    backend = "cpu" if force_cpu else info.get("active_backend", "cpu")
    if backend == "cuda":
        params["EngineConfig.onnxruntime.use_cuda"] = True
        params["EngineConfig.onnxruntime.use_dml"] = False
        params["EngineConfig.onnxruntime.cuda_ep_cfg.device_id"] = int(info.get("gpu_device_id", 0) or 0)
        # G1 finding: "DEFAULT" di ORT 1.24.4 + cuDNN 9.29 memicu fallback conv lambat 12.89s; "HEURISTIC" bersih.
        params["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] = "HEURISTIC"
        params["EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy"] = "kSameAsRequested"
        mem_mb = int(info.get("gpu_mem_limit_mb", 0) or 0)
        if mem_mb > 0:
            params["EngineConfig.onnxruntime.cuda_ep_cfg.gpu_mem_limit"] = mem_mb * 1024 * 1024
    elif backend == "dml":
        params["EngineConfig.onnxruntime.use_cuda"] = False
        params["EngineConfig.onnxruntime.use_dml"] = True
        # Catatan ProviderConfig.dml_ep_cfg(): biarkan default None agar tidak kena bug DictConfig cast.
    else:
        params["EngineConfig.onnxruntime.use_cuda"] = False
        params["EngineConfig.onnxruntime.use_dml"] = False


def _apply_ort_threads(params: dict) -> None:
    """Isikan tuning jumlah thread CPU ONNX Runtime."""
    from app import config as _cfg

    try:
        intra = int(getattr(_cfg, "OCR_ORT_INTRA_THREADS", 0) or 0)
        inter = int(getattr(_cfg, "OCR_ORT_INTER_THREADS", 1) or 1)
    except Exception:
        intra, inter = 0, 1
    if intra and intra > 0:
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = intra
    if inter and inter > 0:
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = inter


def _apply_common_onnx_params(
    params: dict,
    ort_info: dict | None = None,
    force_cpu: bool = False,
) -> None:
    """Isikan parameter deteksi, cls, model_dir, thread, dan provider ONNX standar."""
    from rapidocr.utils.typings import ModelType, OCRVersion
    from app import config as _cfg

    det_v = _VERSION_MAP.get((RAPIDOCR_DET_VERSION or "").upper(), "PPOCRV6")
    det_m = _MODEL_MAP.get((RAPIDOCR_DET_MODEL or "").lower(), "SMALL")
    params["Det.ocr_version"] = OCRVersion[det_v]
    params["Det.model_type"] = ModelType[det_m]

    try:
        det_limit = int(getattr(_cfg, "OCR_DET_LIMIT_SIDE", 0) or 0)
    except Exception:
        det_limit = 0
    if det_limit and det_limit > 0:
        params["Det.limit_side_len"] = det_limit
        params["Det.limit_type"] = "max"

    try:
        use_cls = bool(getattr(_cfg, "OCR_USE_CLS", True))
    except Exception:
        use_cls = True
    params["Global.use_cls"] = use_cls

    _apply_ort_threads(params)
    _apply_ort_ep_params(params, ort_info=ort_info, force_cpu=force_cpu)

    if OCR_MODEL_DIR:
        p = Path(OCR_MODEL_DIR)
        if p.is_dir():
            params["Det.model_dir"] = str(p)
            params["Rec.model_dir"] = str(p)
        else:
            logger.warning(f"OCR_MODEL_DIR diabaikan (bukan folder): {OCR_MODEL_DIR}")


def _build_engine_params(
    rec_model_override: str | None = None,
    ort_info: dict | None = None,
    force_cpu: bool = False,
) -> dict:
    """
    Susun params dotted-key untuk RapidOCR(params={...}) dari ENV + GPU config.

    Return {} bila config tak valid / rapidocr tak mendukung → pemanggil pakai
    default bawaan paket (perilaku lama). TIDAK PERNAH raise.
    """
    try:
        from rapidocr.utils.typings import ModelType, OCRVersion

        params: dict = {}
        _apply_common_onnx_params(params, ort_info=ort_info, force_cpu=force_cpu)

        rec_model_name = (rec_model_override or RAPIDOCR_REC_MODEL or "small").lower()
        rec_v = _VERSION_MAP.get((RAPIDOCR_REC_VERSION or "").upper(), "PPOCRV6")
        rec_m = _MODEL_MAP.get(rec_model_name, "SMALL")
        params["Rec.ocr_version"] = OCRVersion[rec_v]
        params["Rec.model_type"] = ModelType[rec_m]
        if RAPIDOCR_REC_LANG:
            params["Rec.lang_type"] = RAPIDOCR_REC_LANG.strip().lower()
        return params
    except Exception as e:
        logger.warning(f"Gagal susun RapidOCR params, pakai default bawaan: {e}")
        return {}


def _expected_provider(backend: str) -> str | None:
    if backend == "cuda":
        return "CUDAExecutionProvider"
    if backend == "dml":
        return "DmlExecutionProvider"
    return None


def _verify_session_provider(session_wrap, expected_ep: str, stage: str) -> None:
    sess = getattr(session_wrap, "session", None)
    if sess is None or not hasattr(sess, "get_providers"):
        return
    provs = list(sess.get_providers())
    if not provs or provs[0] != expected_ep:
        raise RuntimeError(f"{stage} gagal memakai {expected_ep}, aktif={provs}")


def _instantiate_rapidocr_safe(
    params: dict,
    ort_info: dict,
    load_det: bool = True,
    load_rec: bool = True,
    rec_force_cpu_in_hybrid: bool = True,
):
    """
    Bangun RapidOCR dan muat sesi secara eager agar provider GPU terverifikasi;
    otomatis fallback ke CPU bila inisialisasi CUDA/DML gagal.
    """
    from rapidocr import RapidOCR

    backend = ort_info.get("active_backend", "cpu")
    hybrid = rec_force_cpu_in_hybrid and backend != "cpu" and ort_info.get("rapidocr_gpu_mode") == "hybrid"

    def _init_with(p: dict, use_backend: str, use_hybrid: bool):
        eng = RapidOCR(params=p) if p else RapidOCR()
        exp_ep = _expected_provider(use_backend)
        if load_det:
            det_mod = eng._load_det_model()
            if exp_ep:
                _verify_session_provider(det_mod.session, exp_ep, "Det")
        if load_rec:
            if use_hybrid and hasattr(eng.cfg, "EngineConfig") and hasattr(eng.cfg.EngineConfig, "onnxruntime"):
                eng.cfg.EngineConfig.onnxruntime.use_cuda = False
                eng.cfg.EngineConfig.onnxruntime.use_dml = False
            rec_mod = eng._load_rec_model()
            if exp_ep and not use_hybrid:
                _verify_session_provider(rec_mod.session, exp_ep, "Rec")
        if getattr(eng, "use_cls", False):
            if hasattr(eng.cfg, "EngineConfig") and hasattr(eng.cfg.EngineConfig, "onnxruntime"):
                if use_hybrid:
                    eng.cfg.EngineConfig.onnxruntime.use_cuda = False
                    eng.cfg.EngineConfig.onnxruntime.use_dml = False
            eng._load_cls_model()
        return eng

    try:
        return _init_with(params, backend, hybrid), backend, ("hybrid" if hybrid else backend)
    except Exception as e:
        if backend == "cpu":
            raise
        logger.warning(f"[OCR ENGINE] RapidOCR gagal pada backend={backend} ({e}); fallback otomatis ke CPU.")
        try:
            from app.ocr.device import mark_ort_gpu_fallback

            mark_ort_gpu_fallback(backend, str(e))
        except Exception:
            pass
        cpu_params = dict(params)
        _apply_ort_ep_params(cpu_params, ort_info=ort_info, force_cpu=True)
        return _init_with(cpu_params, "cpu", False), "cpu", "cpu"


def active_model_label(rec_model_override: str | None = None) -> dict:
    """Label konfigurasi model aktif (untuk JSON/health, aditif, bukan path file)."""
    rec_m = (rec_model_override or RAPIDOCR_REC_MODEL or "small").lower()
    if rec_m == "multiscript":
        from app import config as _cfg

        base = getattr(_cfg, "RAPIDOCR_MULTISCRIPT_BASE", "latin") or "latin"
        fbs = getattr(_cfg, "RAPIDOCR_MULTISCRIPT_FALLBACKS_LIST", ["cyrillic", "el", "arabic"])
        return {
            "det_model": f"{RAPIDOCR_DET_VERSION}_det_{RAPIDOCR_DET_MODEL}",
            "rec_model": f"PP-OCRv5_multiscript({base}+{'+'.join(fbs)})",
            "rec_lang": base,
            "box_thresh": RAPIDOCR_BOX_THRESH,
            "text_score": RAPIDOCR_TEXT_SCORE,
            "unclip_ratio": RAPIDOCR_UNCLIP_RATIO,
        }
    return {
        "det_model": f"{RAPIDOCR_DET_VERSION}_det_{RAPIDOCR_DET_MODEL}",
        "rec_model": f"{RAPIDOCR_REC_VERSION}_rec_{rec_m}",
        "rec_lang": RAPIDOCR_REC_LANG,
        "box_thresh": RAPIDOCR_BOX_THRESH,
        "text_score": RAPIDOCR_TEXT_SCORE,
        "unclip_ratio": RAPIDOCR_UNCLIP_RATIO,
    }


def _build_engine(rec_model: str):
    """Bangun 1 instance RapidOCR untuk model rec tertentu (CPU / GPU / Hybrid)."""
    try:
        __import__("rapidocr")
    except ImportError as e:
        raise RuntimeError(
            "rapidocr/onnxruntime belum install. Jalankan: pip install rapidocr onnxruntime"
        ) from e
    ort_info = _current_ort_info()
    params = _build_engine_params(rec_model_override=rec_model, ort_info=ort_info)
    eng, active_backend, mode_label = _instantiate_rapidocr_safe(
        params,
        ort_info=ort_info,
        load_det=True,
        load_rec=True,
        rec_force_cpu_in_hybrid=True,
    )
    logger.info(
        f"[OCR ENGINE] RapidOCR ({rec_model}) siap: backend={active_backend}, mode={mode_label}"
    )
    return eng


def _get_tls_engine(rec_model: str):
    """Ambil/muat RapidOCR (shared saat GPU aktif, thread-local saat CPU)."""
    model_key = (rec_model or "small").strip().lower()
    if _is_gpu_shared():
        if model_key not in _shared_engines_by_model:
            with _engine_lock:
                if model_key not in _shared_engines_by_model:
                    _shared_engines_by_model[model_key] = _build_engine(model_key)
                    logger.info(f"[OCR ENGINE] Loaded shared GPU RapidOCR ({model_key})")
        return _shared_engines_by_model[model_key]

    if not hasattr(_tls, "engines_by_model"):
        _tls.engines_by_model = {}
    if model_key not in _tls.engines_by_model:
        with _engine_lock:
            if model_key not in _tls.engines_by_model:
                _tls.engines_by_model[model_key] = _build_engine(model_key)
                logger.info(f"[OCR ENGINE] Loaded thread-local RapidOCR ({model_key})")
    return _tls.engines_by_model[model_key]


_MS_REC_LANG_MAP = {
    "latin": "LATIN",
    "cyrillic": "CYRILLIC",
    "eslav": "ESLAV",
    "el": "EL",
    "arabic": "ARABIC",
    "ch": "CH",
    "korean": "KOREAN",
    "japan": "JAPAN",
    "th": "TH",
}


def _build_multiscript_base_engine(key: str, force_cpu: bool = False):
    """Bangun engine Det + Rec basis untuk mode multi-aksara."""
    from rapidocr.utils.typings import LangRec, ModelType, OCRVersion

    ort_info = _current_ort_info()
    params: dict = {
        "Global.use_det": True,
        "Global.use_rec": True,
    }
    _apply_common_onnx_params(params, ort_info=ort_info, force_cpu=force_cpu)
    if key == "en":
        params["Rec.ocr_version"] = OCRVersion[_VERSION_MAP.get((RAPIDOCR_REC_VERSION or "").upper(), "PPOCRV6")]
        params["Rec.model_type"] = ModelType.SMALL
        params["Rec.lang_type"] = LangRec.EN
    else:
        enum_name = _MS_REC_LANG_MAP.get(key, "LATIN")
        params["Rec.ocr_version"] = OCRVersion.PPOCRV5
        params["Rec.model_type"] = ModelType.MOBILE
        params["Rec.lang_type"] = LangRec[enum_name]

    eng, active_backend, mode_label = _instantiate_rapidocr_safe(
        params,
        ort_info={"cpu": True, "active_backend": "cpu", "rapidocr_gpu_mode": "hybrid"} if force_cpu else ort_info,
        load_det=True,
        load_rec=True,
        rec_force_cpu_in_hybrid=True,
    )
    logger.info(
        f"[OCR ENGINE] RapidOCR multiscript base ({key}) siap: backend={active_backend}, mode={mode_label}"
    )
    return eng


def _get_tls_multiscript_base(base_lang: str = "latin"):
    """Ambil/muat engine Det + Rec basis (shared saat GPU, per-thread saat CPU)."""
    key = (base_lang or "latin").strip().lower()
    if _is_gpu_shared():
        if key not in _shared_ms_base_engines:
            with _engine_lock:
                if key not in _shared_ms_base_engines:
                    _shared_ms_base_engines[key] = _build_multiscript_base_engine(key)
        return _shared_ms_base_engines[key]

    if not hasattr(_tls, "ms_base_engines"):
        _tls.ms_base_engines = {}
    if key not in _tls.ms_base_engines:
        with _engine_lock:
            if key not in _tls.ms_base_engines:
                _tls.ms_base_engines[key] = _build_multiscript_base_engine(key)
    return _tls.ms_base_engines[key]


def _get_tls_multiscript_base_cpu(base_lang: str = "latin"):
    """Ambil/muat engine Det + Rec basis khusus CPU (fallback saat GPU OOM)."""
    key = (base_lang or "latin").strip().lower()
    if not hasattr(_tls, "ms_base_cpu_engines"):
        _tls.ms_base_cpu_engines = {}
    if key not in _tls.ms_base_cpu_engines:
        with _engine_lock:
            if key not in _tls.ms_base_cpu_engines:
                _tls.ms_base_cpu_engines[key] = _build_multiscript_base_engine(key, force_cpu=True)
    return _tls.ms_base_cpu_engines[key]


def _is_ort_runtime_error(err: Exception) -> bool:
    """True bila exception adalah error runtime/VRAM ONNX Runtime (bukan sekadar kosong)."""
    msg = f"{type(err).__name__}: {err}"
    return any(
        tok in msg
        for tok in ("BFCArena", "AllocateRaw", "Available memory", "ONNXRuntimeError", "RuntimeException", "CUDA", "Dml")
    )


def _build_rec_only_engine(key: str, enum_name: str):
    """Bangun sesi Rec-only (tanpa Det & tanpa Cls) per skrip aksara."""
    from rapidocr.utils.typings import LangRec, ModelType, OCRVersion

    ort_info = _current_ort_info()
    # Pada mode hybrid (Det GPU + Rec CPU), Rec-only dijalankan di CPU untuk kecepatan & hemat VRAM.
    use_cpu_rec = ort_info.get("active_backend", "cpu") == "cpu" or ort_info.get("rapidocr_gpu_mode") == "hybrid"
    params: dict = {
        "Global.use_det": False,
        "Global.use_cls": False,
        "Global.use_rec": True,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.lang_type": LangRec[enum_name],
    }
    _apply_ort_threads(params)
    _apply_ort_ep_params(params, ort_info=ort_info, force_cpu=use_cpu_rec)
    if OCR_MODEL_DIR and Path(OCR_MODEL_DIR).is_dir():
        params["Rec.model_dir"] = str(Path(OCR_MODEL_DIR))

    eng_ort = dict(ort_info)
    if use_cpu_rec:
        eng_ort["active_backend"] = "cpu"
        eng_ort["rapidocr_gpu_mode"] = "cpu"
    eng, active_backend, _ = _instantiate_rapidocr_safe(
        params,
        ort_info=eng_ort,
        load_det=False,
        load_rec=True,
        rec_force_cpu_in_hybrid=False,
    )
    logger.info(f"[OCR ENGINE] Lazy-loaded RapidOCR Rec-only PP-OCRv5 ({key}, backend={active_backend})")
    return eng.text_rec


def _get_tls_rec_only(script_key: str):
    """
    Ambil/muat lazy sesi Rec-only (tanpa Det & tanpa Cls) per skrip aksara.
    Shared saat GPU aktif agar tidak menggandakan sesi; per-thread saat CPU.
    """
    key = (script_key or "").strip().lower()
    enum_name = _MS_REC_LANG_MAP.get(key)
    if not enum_name:
        return None

    if _is_gpu_shared():
        if key in _shared_ms_rec_engines:
            return _shared_ms_rec_engines[key]
        with _engine_lock:
            if key in _shared_ms_rec_engines:
                return _shared_ms_rec_engines[key]
            try:
                rec_mod = _build_rec_only_engine(key, enum_name)
                _shared_ms_rec_engines[key] = rec_mod
                return rec_mod
            except Exception as e:
                logger.warning(f"[OCR ENGINE] Gagal memuat Rec-only ({key}): {e}")
                _shared_ms_rec_engines[key] = None
                return None

    if not hasattr(_tls, "ms_rec_engines"):
        _tls.ms_rec_engines = {}
    if key in _tls.ms_rec_engines:
        return _tls.ms_rec_engines[key]

    with _engine_lock:
        if key in _tls.ms_rec_engines:
            return _tls.ms_rec_engines[key]
        try:
            rec_mod = _build_rec_only_engine(key, enum_name)
            _tls.ms_rec_engines[key] = rec_mod
            return rec_mod
        except Exception as e:
            logger.warning(f"[OCR ENGINE] Gagal memuat Rec-only ({key}): {e}")
            _tls.ms_rec_engines[key] = None
            return None


def get_ocr_engine():
    """Load singleton RapidOCR sekali (lazy, thread-safe) — LEGACY API."""
    fast, _ = _engines()
    return fast


def _engines(rec_model_override: str | None = None, cascade_override: bool | None = None):
    """
    Engine per thread dinamis — R1.
    Mendukung pergantian profil runtime tanpa reload jika model sudah ter-cache di thread.
    """
    try:
        from app.runtime_config import runtime_config
        rc = runtime_config.get_config()
        cascade_on = rc.get("ocr_cascade_enabled", False) if cascade_override is None else cascade_override
        default_rec = rc.get("rapidocr_rec_model", "small")
    except Exception:
        cascade_on = bool(OCR_CASCADE_ENABLED) if cascade_override is None else cascade_override
        default_rec = RAPIDOCR_REC_MODEL or "small"

    fast_model = (rec_model_override or default_rec).strip().lower()
    fast_engine = _get_tls_engine(fast_model)

    acc_engine = None
    if cascade_on:
        acc_engine = _get_tls_engine("medium")

    _tls.fast = fast_engine
    _tls.acc = acc_engine
    return fast_engine, acc_engine


def is_paddle_available() -> bool:
    """Cek apakah rapidocr + onnxruntime bisa diimport (tanpa load model)."""
    try:
        __import__("rapidocr")
        __import__("onnxruntime")
        return True
    except ImportError:
        return False


def warmup_engine() -> bool:
    """Pre-load model saat startup agar inferensi pertama tidak lambat. Return True jika OK."""
    try:
        _engines()
        return True
    except Exception as e:
        logger.warning(f"RapidOCR warmup failed: {e}")
        return False


def warmup_engines() -> bool:
    """
    Warm-up di tiap worker thread OCR (R1) — dipanggil dari lifespan.

    Menjalankan inferensi dummy agar sesi ONNX + model terinisialisasi penuh,
    bukan sekadar load objek. Aman dipanggil walau OCR_EXECUTOR belum siap
    (fallback ke thread ini saja).
    """
    try:
        import cv2
        import numpy as np

        dummy = np.full((320, 640, 3), 255, dtype=np.uint8)
        try:
            cv2.putText(dummy, "WARMUP 123", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
        except Exception:
            pass
        def _warmup_one_worker():
            from app import config as _cfg

            is_ms = False
            try:
                from app.runtime_config import runtime_config

                rc = runtime_config.get_config()
                is_ms = (rc.get("ocr_engine") == "paddle" and rc.get("rapidocr_rec_model") == "multiscript")
            except Exception:
                is_ms = bool(getattr(_cfg, "RAPIDOCR_MULTISCRIPT_ENABLED", False))

            if is_ms:
                base_lang = getattr(_cfg, "RAPIDOCR_MULTISCRIPT_BASE", "latin") or "latin"
                fb_langs = list(getattr(_cfg, "RAPIDOCR_MULTISCRIPT_FALLBACKS_LIST", ["cyrillic", "el", "arabic"]))
                with _infer_guard(_is_gpu_shared()):
                    eng = _get_tls_multiscript_base(base_lang)
                    try:
                        eng(dummy)
                    except Exception as e:
                        logger.warning(f"Warmup inferensi multiscript gagal: {e}")
                    for skey in fb_langs:
                        _get_tls_rec_only(skey)
                return

            with _infer_guard(_is_gpu_shared()):
                fast, _ = _engines()
                try:
                    fast(dummy)
                except Exception as e:
                    logger.warning(f"Warmup inferensi gagal: {e}")

        # Coba warm-up di worker thread bila executor tersedia (1x saja bila shared GPU).
        try:
            from app.ocr.executor import OCR_EXECUTOR
            from app import config as _cfg

            if _is_gpu_shared():
                n = 1
            else:
                n = max(1, int(getattr(_cfg, "OCR_WORKERS", 1) or 1))
            futs = [OCR_EXECUTOR.submit(_warmup_one_worker) for _ in range(n)]
            for f in futs:
                try:
                    f.result(timeout=120)
                except Exception as e:
                    logger.warning(f"Warmup worker gagal: {e}")
            mode = "shared-gpu" if _is_gpu_shared() else "cpu-tls"
            print(f"[OCR ENGINE] Warmup done on {n} worker(s) ({mode})")
            return True
        except Exception:
            # Fallback: warm-up thread ini saja.
            _warmup_one_worker()
            return True
    except Exception as e:
        logger.warning(f"RapidOCR warmup_engines failed: {e}")
        return False


def decode_and_limit(
    image_bytes: bytes,
    max_side: int,
    small_img_upscale: float = 1.0,
    small_img_min_side: int = 0,
):
    """
    Decode bytes → BGR ndarray + batasi sisi terpanjang (R2) + pre-upscale opsional
    untuk gambar label kecil (`min(h, w) < small_img_min_side`).

    Return (img, scale).
    """
    import cv2
    import numpy as np

    if not image_bytes:
        raise ValueError("image_decode_failed: empty bytes")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("image_decode_failed")
    h, w = img.shape[:2]
    m = max(h, w)
    scale = 1.0
    try:
        ms = int(max_side or 0)
    except Exception:
        ms = 0
    if ms and m > ms:
        scale = ms / float(m)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    elif small_img_upscale > 1.01 and small_img_min_side > 0 and min(h, w) < small_img_min_side:
        up = min(float(small_img_upscale), 2.0)
        if not ms or int(m * up) <= ms:
            scale = up
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return img, float(scale)


def _assess_image_quality(img, scale: float = 1.0) -> dict:
    """Telemetri ringan kualitas foto (resolusi asli & kontras) untuk observability."""
    try:
        import cv2
        import numpy as np

        h, w = img.shape[:2]
        orig_w = int(round(w / scale)) if scale and scale > 0 else int(w)
        orig_h = int(round(h / scale)) if scale and scale > 0 else int(h)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
        return {
            "width": orig_w,
            "height": orig_h,
            "contrast": round(contrast, 1),
            "low_contrast": bool(contrast < 80.0),
            "low_res": bool(min(orig_w, orig_h) < 600),
        }
    except Exception:
        return {}


def _crop_box(img, box, pad: int = 4):
    """Crop region box + padding, aman terhadap batas gambar."""
    import numpy as np

    try:
        pts = np.array(box, dtype=np.int32)
        x0, y0 = int(pts[:, 0].min()) - pad, int(pts[:, 1].min()) - pad
        x1, y1 = int(pts[:, 0].max()) + pad, int(pts[:, 1].max()) + pad
        h, w = img.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return img
        return img[y0:y1, x0:x1]
    except Exception:
        return img


_PERCENT_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*%")


def looks_critical(text: str) -> bool:
    """True bila baris berpola kritis (batch/expiry/ukuran/angka non-persen) — R7."""
    try:
        t = (text or "").lower()
        if any(k in t for k in ("batch", "exp", "mfg", "lot", "rn#", "ca#", "ml", "gr", "kg", "g ", "l ", "pcs")):
            return True
        if not any(c.isdigit() for c in t):
            return False
        from app import config as _cfg

        if getattr(_cfg, "RAPIDOCR_CASCADE_SKIP_PERCENT_NUMS", True):
            t_no_pct = _PERCENT_RE.sub("", t)
            return any(c.isdigit() for c in t_no_pct)
        return True
    except Exception:
        return False


def _parse_output(output, timings_extra: dict | None = None) -> dict:
    """Ubah RapidOCROutput → {boxes, lines_raw, timings} + sorting atas→bawah."""
    boxes = getattr(output, "boxes", None)
    txts = getattr(output, "txts", None)
    scores = getattr(output, "scores", None)
    elapse = list(getattr(output, "elapse_list", None) or [])

    def _f(v):
        try:
            return round(float(v), 4) if isinstance(v, (int, float)) and v else None
        except Exception:
            return None

    timings = {
        "det_s": _f(elapse[0]) if len(elapse) > 0 else None,
        "cls_s": _f(elapse[1]) if len(elapse) > 1 else None,
        "rec_s": _f(elapse[2]) if len(elapse) > 2 else None,
    }
    if timings_extra:
        timings.update(timings_extra)

    if boxes is None or txts is None or scores is None:
        return {"boxes": [], "lines_raw": [], "timings": timings}

    rows = []
    try:
        n = len(txts)
    except TypeError:
        return {"boxes": [], "lines_raw": [], "timings": timings}

    for i in range(n):
        try:
            text = str(txts[i]).strip() if txts[i] is not None else ""
        except Exception:
            text = ""
        if len(text) < OCR_MIN_TEXT_LEN:
            continue
        try:
            rec_score = float(scores[i])
        except Exception:
            rec_score = 0.0
        try:
            pts = boxes[i]
            y_min = float(min(p[1] for p in pts))
            x_min = float(min(p[0] for p in pts))
            box_list = [[float(x), float(y)] for x, y in pts]
        except Exception:
            y_min, x_min, box_list = 0.0, 0.0, []
        rows.append(
            {
                "text": text,
                "det_score": None,
                "rec_score": rec_score,
                "y_min": y_min,
                "x_min": x_min,
                "box": box_list,
            }
        )

    rows.sort(key=lambda r: (round(r["y_min"] / 10), r["x_min"]))

    # R7 cascade: verifikasi selektif dengan model medium (hanya bila acc tersedia).
    try:
        from app import config as _cfg

        cascade_conf = float(getattr(_cfg, "OCR_CASCADE_CONF", 0.88) or 0.88)
    except Exception:
        cascade_conf = 0.88

    # acc diambil dari thread-local (dibuat saat _engines).
    acc = getattr(_tls, "acc", None)
    if acc is not None and rows:
        # Butuh img untuk crop — disimpan di _tls sementara oleh extract_from_bytes.
        img_ref = getattr(_tls, "_last_img", None)
        for r in rows:
            try:
                sc = float(r.get("rec_score") or 0.0)
            except Exception:
                sc = 0.0
            if sc >= cascade_conf and not looks_critical(r.get("text", "")):
                continue
            if img_ref is None:
                continue
            try:
                crop = _crop_box(img_ref, r["box"], pad=4)
                if crop is None or getattr(crop, "size", 0) == 0:
                    continue
                rr = acc(crop, use_det=False, use_cls=False, use_rec=True)
                rtxts = list(getattr(rr, "txts", None) or [])
                rscores = list(getattr(rr, "scores", None) or [])
                if rtxts and rscores:
                    try:
                        ns = float(rscores[0])
                    except Exception:
                        ns = sc
                    nt = str(rtxts[0]).strip() if rtxts[0] is not None else ""
                    # Pakai hasil medium hanya bila tidak lebih buruk.
                    if nt and ns >= sc:
                        r["text"] = nt
                        r["rec_score"] = ns
            except Exception as e:
                logger.warning(f"Cascade verify gagal: {e}")
                continue
        # Bersihkan referensi sementara.
        try:
            _tls._last_img = None
        except Exception:
            pass

    lines_raw = [
        {"text": r["text"], "det_score": r["det_score"], "rec_score": r["rec_score"]}
        for r in rows
    ]
    boxes_out = [r["box"] for r in rows]
    return {"boxes": boxes_out, "lines_raw": lines_raw, "timings": timings}


def extract_from_bytes(
    image_bytes: bytes,
    rec_model: str | None = None,
    cascade: bool | None = None,
) -> dict:
    """
    Jalankan deteksi + recognisi dari bytes (R2+R3) — entry utama baru.

    Return {"boxes","lines_raw","image_scale","timings":{decode_s,infer_s,det_s,cls_s,rec_s}}.
    """
    from app import config as _cfg

    t0 = time.perf_counter()
    max_side = int(getattr(_cfg, "OCR_MAX_SIDE_PX", 0) or 0)
    small_up = float(getattr(_cfg, "OCR_SMALL_IMG_UPSCALE", 1.5) or 1.0)
    small_min = int(getattr(_cfg, "OCR_SMALL_IMG_MIN_SIDE", 800) or 0)
    img, scale = decode_and_limit(
        image_bytes,
        max_side,
        small_img_upscale=small_up,
        small_img_min_side=small_min,
    )
    img_quality = _assess_image_quality(img, scale=scale)
    t_decode = time.perf_counter() - t0

    use_lock = _is_gpu_shared()
    with _infer_guard(use_lock):
        fast, _ = _engines(rec_model_override=rec_model, cascade_override=cascade)
        # Simpan ref untuk cascade crop (dibersihkan di _parse_output).
        try:
            _tls._last_img = img
        except Exception:
            pass
        t1 = time.perf_counter()
        out = fast(
            img,
            box_thresh=RAPIDOCR_BOX_THRESH,
            text_score=RAPIDOCR_TEXT_SCORE,
            unclip_ratio=RAPIDOCR_UNCLIP_RATIO,
        )
        t_infer = time.perf_counter() - t1

        parsed = _parse_output(out, {"decode_s": round(t_decode, 4), "infer_s": round(t_infer, 4)})
    t_icon0 = time.perf_counter()
    icon_summary: dict = {"icon_count": 0, "icons": [], "icon_boxes": [], "labels": [], "formatted_text": "[]"}
    if getattr(_cfg, "ICON_DETECT_ENABLED", True):
        try:
            from app.vision.icon_classifier import detect_and_classify_icons

            _rows_for_icon = [
                {"box": b, "text": l.get("text", ""), "rec_score": l.get("rec_score", 1.0)}
                for l, b in zip(parsed.get("lines_raw") or [], parsed.get("boxes") or [])
            ]
            icon_summary = detect_and_classify_icons(img, ocr_rows=_rows_for_icon)
        except Exception as e:
            logger.warning(f"Icon detection gagal (diabaikan): {e}")
    t_icon = time.perf_counter() - t_icon0
    if isinstance(parsed.get("timings"), dict):
        parsed["timings"]["icon_s"] = round(t_icon, 4)
    parsed["icon_summary"] = icon_summary
    parsed["image_scale"] = round(float(scale), 4)
    return parsed


def extract_text_paddle(
    image_path: str | Path,
    rec_model: str | None = None,
    cascade: bool | None = None,
) -> dict:
    """
    Jalankan deteksi + recognisi pada file gambar.

    Dipertahankan untuk kompatibilitas (dispatch lama, check batch).
    Implementasi kini: baca bytes → decode_and_limit → engine(ndarray),
    sehingga R1+R2 otomatis berlaku juga untuk jalur path.
    Return {"boxes","lines_raw","image_scale","timings"} (aditif).
    """
    # Baca bytes sekali (R3) agar decode terpusat + kena resize R2.
    try:
        data = Path(image_path).read_bytes()
    except Exception:
        with _infer_guard(_is_gpu_shared()):
            fast, _ = _engines(rec_model_override=rec_model, cascade_override=cascade)
            t1 = time.perf_counter()
            output = fast(
                str(image_path),
                box_thresh=RAPIDOCR_BOX_THRESH,
                text_score=RAPIDOCR_TEXT_SCORE,
                unclip_ratio=RAPIDOCR_UNCLIP_RATIO,
            )
            t_infer = time.perf_counter() - t1
            parsed = _parse_output(output, {"decode_s": None, "infer_s": round(t_infer, 4)})
        parsed["image_scale"] = 1.0
        return parsed
    parsed = extract_from_bytes(data, rec_model=rec_model, cascade=cascade)
    return parsed


_ARABIC_INDIC_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _merge_arabic_missing_percents(latin_text: str, arabic_text: str) -> str:
    """Pertahankan token % dari Pass-1 Latin bila hilang di output Arab tanpa duplikasi."""
    lat_pcts = list(dict.fromkeys(re.findall(r"\b\d{1,3}%", latin_text or "")))
    if not lat_pcts:
        return arabic_text
    arab_ascii = (arabic_text or "").translate(_ARABIC_INDIC_TRANS)
    missing = [p for p in lat_pcts if p.rstrip("%") not in arab_ascii]
    if not missing:
        return arabic_text
    return " ".join(missing) + " " + arabic_text


def _pad_one_rec_crop(crop, pad_left: int, pad_right: int):
    """Tambah padding latar tipis di tepi crop agar karakter ujung (mis. '/') tak menempel batas kotak."""
    if crop is None or not hasattr(crop, "shape") or len(crop.shape) < 2:
        return crop
    if pad_left <= 0 and pad_right <= 0:
        return crop
    import cv2

    return cv2.copyMakeBorder(
        crop,
        1,
        1,
        max(0, int(pad_left)),
        max(0, int(pad_right)),
        cv2.BORDER_REPLICATE,
    )


def _prepare_rec_crops(
    crops: list,
    skey: str,
    arabic_upscale: float,
    pad_left: int = 0,
    pad_right: int = 0,
) -> list:
    """Siapkan crop pengenalan: upscale Arab kecil bila perlu + padding horizontal tepi."""
    if not crops:
        return crops
    do_arab_up = (skey == "arabic" and arabic_upscale > 1.01)
    do_pad = (pad_left > 0 or pad_right > 0)
    if not do_arab_up and not do_pad:
        return crops
    try:
        import cv2

        scale = min(float(arabic_upscale), 2.0) if do_arab_up else 1.0
        out = []
        for crop in crops:
            if crop is None or not hasattr(crop, "shape") or len(crop.shape) < 2:
                out.append(crop)
                continue
            cur = crop
            h, w = cur.shape[:2]
            if do_arab_up and 0 < h < 44 and w <= 1200:
                cur = cv2.resize(cur, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
            if do_pad:
                cur = _pad_one_rec_crop(cur, pad_left, pad_right)
            out.append(cur)
        return out
    except Exception:
        return crops


def extract_multiscript_from_bytes(
    image_bytes: bytes,
    reference_text: str | None = None,
    script_hints: set[str] | None = None,
) -> dict:
    """
    Ekstrak teks multi-aksara cepat: 1x Deteksi (PP-OCRv6_det_small) + Pass-1 Latin
    (latin_PP-OCRv5_rec_mobile) + Smart Script Routing ke PP-OCRv5 Rec-only
    (cyrillic, el, arabic).

    Jika `reference_text` atau `script_hints` diberikan (saat tahap /check),
    hanya model skrip yang relevan yang dijalankan.
    """
    from app import config as _cfg
    from app.ocr.script_router import (
        _CUT_LINE_RE,
        detect_scripts_in_text,
        is_edge_scissors_artifact,
        plan_multiscript_routes,
        plan_post_fallback_propagation,
        reorder_left_margin_headers,
        select_best_fallback_candidate,
    )
    from rapidocr.ch_ppocr_rec import TextRecInput
    from rapidocr.utils.process_img import map_boxes_to_original

    t0 = time.perf_counter()
    max_side = int(getattr(_cfg, "OCR_MAX_SIDE_PX", 0) or 0)
    small_up = float(getattr(_cfg, "OCR_SMALL_IMG_UPSCALE", 1.5) or 1.0)
    small_min = int(getattr(_cfg, "OCR_SMALL_IMG_MIN_SIDE", 800) or 0)
    img, scale = decode_and_limit(
        image_bytes,
        max_side,
        small_img_upscale=small_up,
        small_img_min_side=small_min,
    )
    img_quality = _assess_image_quality(img, scale=scale)
    t_decode = time.perf_counter() - t0

    base_lang = getattr(_cfg, "RAPIDOCR_MULTISCRIPT_BASE", "latin") or "latin"
    fallback_langs = list(getattr(_cfg, "RAPIDOCR_MULTISCRIPT_FALLBACKS_LIST", ["cyrillic", "el", "arabic"]))
    score_min = float(getattr(_cfg, "RAPIDOCR_SCRIPT_SCORE_MIN", 0.82) or 0.82)
    arabic_upscale = float(getattr(_cfg, "RAPIDOCR_ARABIC_UPSCALE", 1.5) or 1.5)
    pad_left = int(getattr(_cfg, "RAPIDOCR_CROP_PAD_LEFT", 2) or 0)
    pad_right = int(getattr(_cfg, "RAPIDOCR_CROP_PAD_RIGHT", 5) or 0)
    cut_mask_on = bool(getattr(_cfg, "OCR_CUT_LINE_MASK_ENABLED", True))

    det_img = img
    if cut_mask_on:
        try:
            from app.ocr.cut_line_mask import mask_scissors_cut_lines

            det_img, _cut_bands = mask_scissors_cut_lines(img)
        except Exception as cm_err:
            logger.debug(f"[OCR CUT MASK] skipped: {cm_err}")
            det_img = img

    hints = script_hints
    if hints is None and reference_text is not None:
        hints = detect_scripts_in_text(reference_text)

    with _infer_guard(_is_gpu_shared()):
        det_eng = _get_tls_multiscript_base(base_lang)
        det_eng.update_params(
            box_thresh=RAPIDOCR_BOX_THRESH,
            text_score=RAPIDOCR_TEXT_SCORE,
            unclip_ratio=RAPIDOCR_UNCLIP_RATIO,
        )

        t1 = time.perf_counter()
        try:
            ori_img = det_eng.load_img(det_img)
            prep_img, op_record = det_eng.preprocess_img(ori_img)
            crops, det_res = det_eng.detect_and_crop(prep_img, op_record)
        except Exception as e:
            if _is_ort_runtime_error(e):
                logger.warning(f"[OCR MULTISCRIPT] Det GPU runtime/VRAM error, mencoba fallback CPU: {e}")
                try:
                    cpu_eng = _get_tls_multiscript_base_cpu(base_lang)
                    cpu_eng.update_params(
                        box_thresh=RAPIDOCR_BOX_THRESH,
                        text_score=RAPIDOCR_TEXT_SCORE,
                        unclip_ratio=RAPIDOCR_UNCLIP_RATIO,
                    )
                    ori_img = cpu_eng.load_img(det_img)
                    prep_img, op_record = cpu_eng.preprocess_img(ori_img)
                    crops, det_res = cpu_eng.detect_and_crop(prep_img, op_record)
                    det_eng = cpu_eng
                    e = None
                except Exception as cpu_err:
                    e = cpu_err
            if e is not None:
                t_det = time.perf_counter() - t1
                logger.debug(f"[OCR MULTISCRIPT] Tidak ada box terdeteksi: {e}")
                t_icon0 = time.perf_counter()
                icon_summary: dict = {"icon_count": 0, "icons": [], "icon_boxes": [], "labels": [], "formatted_text": "[]"}
                if getattr(_cfg, "ICON_DETECT_ENABLED", True):
                    try:
                        from app.vision.icon_classifier import detect_and_classify_icons

                        icon_summary = detect_and_classify_icons(img, ocr_rows=[])
                    except Exception as ie:
                        logger.warning(f"Icon detection gagal (diabaikan): {ie}")
                t_icon = time.perf_counter() - t_icon0
                return {
                    "boxes": [],
                    "lines_raw": [],
                    "bold_lines": [],
                    "icon_summary": icon_summary,
                    "image_scale": round(float(scale), 4),
                    "scripts_used": [base_lang],
                    "timings": {
                        "decode_s": round(t_decode, 4),
                        "det_s": round(t_det, 4),
                        "cls_s": 0.0,
                        "rec_s": 0.0,
                        "route_s": 0.0,
                        "bold_s": 0.0,
                        "icon_s": round(t_icon, 4),
                        "infer_s": round(t_det, 4),
                    },
                }
        t_det = time.perf_counter() - t1

        t_cls0 = time.perf_counter()
        if getattr(det_eng, "use_cls", False):
            try:
                crops, _ = det_eng.cls_and_rotate(crops)
            except Exception:
                pass
        t_cls = time.perf_counter() - t_cls0

        t_rec0 = time.perf_counter()
        base_rec_crops = _prepare_rec_crops(crops, base_lang, 1.0, pad_left=pad_left, pad_right=pad_right)
        rec_lat = det_eng.recognize_txt(base_rec_crops)
        t_rec_base = time.perf_counter() - t_rec0

        ori_h, ori_w = ori_img.shape[:2]
        boxes_arr = (
            map_boxes_to_original(det_res.boxes, op_record, ori_h, ori_w)
            if det_res.boxes is not None
            else []
        )

        rows = []
        for i, (txt, sc) in enumerate(zip(rec_lat.txts, rec_lat.scores)):
            pts = boxes_arr[i] if i < len(boxes_arr) else [[0.0, 0.0]]
            y_min = float(min(p[1] for p in pts))
            x_min = float(min(p[0] for p in pts))
            rows.append(
                {
                    "idx": i,
                    "crop": crops[i],
                    "box": [[float(x), float(y)] for x, y in pts],
                    "y_min": y_min,
                    "x_min": x_min,
                    "text": str(txt or "").strip(),
                    "score": float(sc or 0.0),
                    "script": base_lang,
                }
            )
        rows.sort(key=lambda r: (round(r["y_min"] / 10), r["x_min"]))
        rows = reorder_left_margin_headers(rows)

        t_route0 = time.perf_counter()
        scripts_used = {base_lang}
        if getattr(_cfg, "RAPIDOCR_MULTISCRIPT_ENABLED", True) and rows:
            section_buckets, fallback_rows = plan_multiscript_routes(
                rows,
                available_fallbacks=fallback_langs,
                script_hints=hints,
                score_min=score_min,
            )

            def _run_section_batch(sec_rows: list[dict], skey: str) -> None:
                if not sec_rows:
                    return
                rec_mod = _get_tls_rec_only(skey)
                if rec_mod is None:
                    return
                scripts_used.add(skey)
                rec_crops = _prepare_rec_crops(
                    [r["crop"] for r in sec_rows],
                    skey,
                    arabic_upscale,
                    pad_left=pad_left,
                    pad_right=pad_right,
                )
                out = rec_mod(TextRecInput(img=rec_crops))
                for r, nt, ns in zip(sec_rows, out.txts, out.scores):
                    nt_s = str(nt or "").strip()
                    ns_f = float(ns or 0.0)
                    if not nt_s:
                        continue
                    if skey == "arabic":
                        nt_s = _merge_arabic_missing_percents(r["text"], nt_s)
                    r["text"] = nt_s
                    r["score"] = ns_f
                    r["script"] = skey

            # Jalankan 1 batched call per blok bahasa yang sudah pasti
            for skey, sec_rows in section_buckets.items():
                _run_section_batch(sec_rows, skey)

            # Jalankan selective fallback hanya untuk baris tak ber-header yang mencurigakan.
            # Soft-priority script_hints: coba aksara dari reference_text lebih dulu (cepat),
            # lalu jika masih ada baris yang belum terselesaikan (skor < score_min / kosong),
            # coba aksara tersisa agar kegagalan baca di Reference tidak membutakan Check Label.
            if fallback_rows:
                cands_by_idx: dict[int, list[tuple[str, float, str]]] = {r["idx"]: [] for r in fallback_rows}
                raw_fb_crops = [r["crop"] for r in fallback_rows]
                fb_scripts = [s for s in fallback_langs if (hints is None or s in hints)]
                extra_fb_scripts = [s for s in fallback_langs if s not in fb_scripts]
                for skey in fb_scripts:
                    rec_mod = _get_tls_rec_only(skey)
                    if rec_mod is None:
                        continue
                    scripts_used.add(skey)
                    fb_crops = _prepare_rec_crops(
                        raw_fb_crops,
                        skey,
                        arabic_upscale,
                        pad_left=pad_left,
                        pad_right=pad_right,
                    )
                    out = rec_mod(TextRecInput(img=fb_crops))
                    for r, nt, ns in zip(fallback_rows, out.txts, out.scores):
                        nt_s = str(nt or "").strip()
                        ns_f = float(ns or 0.0)
                        if nt_s:
                            cands_by_idx[r["idx"]].append((nt_s, ns_f, skey))

                fb_idxs = {r["idx"] for r in fallback_rows}
                pos_by_idx = {r["idx"]: pos for pos, r in enumerate(rows)}

                def _resolve_fb_row(r: dict) -> tuple[str, float, str]:
                    pos = pos_by_idx.get(r["idx"], -1)
                    neighbor_sc = None
                    for npos in (pos - 1, pos + 1):
                        if 0 <= npos < len(rows):
                            n_sk = rows[npos].get("script")
                            if n_sk and n_sk != base_lang:
                                neighbor_sc = n_sk
                                break
                    return select_best_fallback_candidate(
                        r["text"],
                        r["score"],
                        cands_by_idx[r["idx"]],
                        neighbor_script=neighbor_sc,
                    )

                unresolved_rows: list[dict] = []
                prelim_resolved: dict[int, tuple[str, float, str]] = {}
                for r in fallback_rows:
                    res_t = _resolve_fb_row(r)
                    prelim_resolved[r["idx"]] = res_t
                    if extra_fb_scripts and (not res_t[0] or res_t[1] < score_min):
                        unresolved_rows.append(r)

                if unresolved_rows and extra_fb_scripts:
                    unres_crops = [r["crop"] for r in unresolved_rows]
                    for skey in extra_fb_scripts:
                        rec_mod = _get_tls_rec_only(skey)
                        if rec_mod is None:
                            continue
                        scripts_used.add(skey)
                        fb_crops = _prepare_rec_crops(
                            unres_crops,
                            skey,
                            arabic_upscale,
                            pad_left=pad_left,
                            pad_right=pad_right,
                        )
                        out = rec_mod(TextRecInput(img=fb_crops))
                        for r, nt, ns in zip(unresolved_rows, out.txts, out.scores):
                            nt_s = str(nt or "").strip()
                            ns_f = float(ns or 0.0)
                            if nt_s:
                                cands_by_idx[r["idx"]].append((nt_s, ns_f, skey))
                    for r in unresolved_rows:
                        prelim_resolved[r["idx"]] = _resolve_fb_row(r)

                for r in fallback_rows:
                    best_txt, best_sc, best_sk = prelim_resolved[r["idx"]]
                    if best_sk == "arabic":
                        best_txt = _merge_arabic_missing_percents(r["text"], best_txt)
                    r["text"] = best_txt
                    r["score"] = best_sc
                    r["script"] = best_sk

                # Jika tie-break berhasil mengungkap header non-Latin (mis. "КК: ..."),
                # propagasikan 1 batch ke baris isi di bawahnya yang belum di-route.
                extra_buckets = plan_post_fallback_propagation(
                    rows,
                    fallback_resolved_idxs=fb_idxs,
                    available_fallbacks=fallback_langs,
                    script_hints=hints,
                )
                for skey, sec_rows in extra_buckets.items():
                    _run_section_batch(sec_rows, skey)

        t_route = time.perf_counter() - t_route0

    # Filter panjang minimal, garis potong gunting (K3 + artefak gunting tepi), & skor akhir
    final_rows = [
        r for r in rows
        if len(r["text"]) >= OCR_MIN_TEXT_LEN
        and not _CUT_LINE_RE.match(r["text"])
        and not is_edge_scissors_artifact(r["text"], r.get("box"), ori_h)
        and not (len(r["text"]) == 1 and not r["text"].isalnum() and r["score"] < 0.75)
        and (r["score"] >= RAPIDOCR_TEXT_SCORE or r["script"] != base_lang)
    ]

    lines_raw = [
        {"text": r["text"], "det_score": None, "rec_score": r["score"]}
        for r in final_rows
    ]
    boxes_out = [r["box"] for r in final_rows]

    # Fase 1: Deteksi teks bold per baris / prefix dari crop yang sudah ada (~1-5 ms)
    t_bold0 = time.perf_counter()
    bold_lines: list[dict] = []
    if getattr(_cfg, "BOLD_DETECT_ENABLED", True) and final_rows:
        try:
            from app.vision.bold_detector import detect_bold_lines

            bold_lines = detect_bold_lines(
                final_rows,
                stroke_mult=float(getattr(_cfg, "BOLD_STROKE_MULT", 1.25) or 1.25),
                density_mult=float(getattr(_cfg, "BOLD_DENSITY_MULT", 1.12) or 1.12),
            )
        except Exception as e:
            logger.warning(f"Bold detection gagal (diabaikan): {e}")
    t_bold = time.perf_counter() - t_bold0

    # Fase 2A + 2B: Deteksi & klasifikasi care symbols / icon ISO 3758
    t_icon0 = time.perf_counter()
    icon_summary: dict = {"icon_count": 0, "icons": [], "icon_boxes": [], "labels": [], "formatted_text": "[]"}
    if getattr(_cfg, "ICON_DETECT_ENABLED", True):
        try:
            from app.vision.icon_classifier import detect_and_classify_icons

            icon_summary = detect_and_classify_icons(img, ocr_rows=final_rows)
        except Exception as e:
            logger.warning(f"Icon detection gagal (diabaikan): {e}")
    t_icon = time.perf_counter() - t_icon0

    t_total_infer = time.perf_counter() - t1

    return {
        "boxes": boxes_out,
        "lines_raw": lines_raw,
        "bold_lines": bold_lines,
        "icon_summary": icon_summary,
        "image_scale": round(float(scale), 4),
        "image_quality": img_quality,
        "scripts_used": sorted(scripts_used),
        "timings": {
            "decode_s": round(t_decode, 4),
            "det_s": round(t_det, 4),
            "cls_s": round(t_cls, 4),
            "rec_s": round(t_rec_base + t_route, 4),
            "route_s": round(t_route, 4),
            "bold_s": round(t_bold, 4),
            "icon_s": round(t_icon, 4),
            "infer_s": round(t_total_infer, 4),
        },
    }


def extract_multiscript_paddle(
    image_path: str | Path,
    reference_text: str | None = None,
    script_hints: set[str] | None = None,
) -> dict:
    """Wrapper path untuk extract_multiscript_from_bytes."""
    data = Path(image_path).read_bytes()
    return extract_multiscript_from_bytes(
        data,
        reference_text=reference_text,
        script_hints=script_hints,
    )
