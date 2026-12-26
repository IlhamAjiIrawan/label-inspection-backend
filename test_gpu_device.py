"""Unit test untuk modul GPU device (G2) dan integrasi RapidOCR GPU/Hybrid/Fallback (G3)."""

import sys
import threading
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ocr import device as ocr_device  # noqa: E402
from app.ocr import paddle_engine  # noqa: E402


def test_resolve_ort_device_modes():
    ocr_device.reset_device_caches()
    with mock.patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]), \
         mock.patch("onnxruntime.get_device", return_value="GPU"), \
         mock.patch.object(ocr_device, "ensure_nvidia_dll_paths", return_value=[]):
        res_auto = ocr_device.resolve_ort_device(requested_device="auto", rapidocr_gpu_mode="hybrid")
        assert res_auto["active_backend"] == "cuda"
        assert res_auto["rapidocr_gpu_mode"] == "hybrid"

        res_cpu = ocr_device.resolve_ort_device(requested_device="cpu")
        assert res_cpu["active_backend"] == "cpu"
        assert res_cpu["rapidocr_gpu_mode"] == "cpu"

    with mock.patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]), \
         mock.patch("onnxruntime.get_device", return_value="CPU"), \
         mock.patch.object(ocr_device, "ensure_nvidia_dll_paths", return_value=[]):
        res_fallback = ocr_device.resolve_ort_device(requested_device="cuda")
        assert res_fallback["active_backend"] == "cpu"
        assert res_fallback["fallback_reason"]

        res_dml_fb = ocr_device.resolve_ort_device(requested_device="dml")
        assert res_dml_fb["active_backend"] == "cpu"
        assert res_dml_fb["fallback_reason"]

        res_invalid = ocr_device.resolve_ort_device(requested_device="tpu_unknown")
        assert res_invalid["requested_device"] == "auto"
        assert res_invalid["active_backend"] == "cpu"


def test_runtime_gpu_fallback_marks_cpu():
    ocr_device.reset_device_caches()
    with mock.patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]), \
         mock.patch("onnxruntime.get_device", return_value="GPU"), \
         mock.patch.object(ocr_device, "ensure_nvidia_dll_paths", return_value=[]):
        assert ocr_device.resolve_ort_device(requested_device="cuda")["active_backend"] == "cuda"
        ocr_device.mark_ort_gpu_fallback("cuda", "simulated CUDNN load failure")
        res = ocr_device.resolve_ort_device(requested_device="cuda")
        assert res["active_backend"] == "cpu"
        assert "simulated CUDNN load failure" in (res["fallback_reason"] or "")
    ocr_device.reset_device_caches()


def test_resolve_torch_device_cpu_or_missing():
    res_cpu = ocr_device.resolve_torch_device(requested_device="cpu")
    assert res_cpu["active_backend"] == "cpu"
    assert res_cpu["device"] == "cpu"
    assert res_cpu["torch_dtype"] == "float32"

    with mock.patch.dict(sys.modules, {"torch": None}):
        res_no_torch = ocr_device.resolve_torch_device(requested_device="cuda")
        assert res_no_torch["active_backend"] == "cpu"
        assert res_no_torch["device"] == "cpu"


def test_shared_engine_in_gpu_vs_tls_in_cpu():
    paddle_engine.reset_engine_caches()
    built = []

    def _fake_build(model_key: str):
        obj = object()
        built.append((threading.get_ident(), model_key, obj))
        return obj

    # GPU mode -> shared singleton across worker threads
    with mock.patch.object(paddle_engine, "_is_gpu_shared", return_value=True), \
         mock.patch.object(paddle_engine, "_build_engine", side_effect=_fake_build):
        objs = []
        t1 = threading.Thread(target=lambda: objs.append(paddle_engine._get_tls_engine("small")))
        t2 = threading.Thread(target=lambda: objs.append(paddle_engine._get_tls_engine("small")))
        t1.start(); t2.start(); t1.join(); t2.join()
        assert len(objs) == 2
        assert objs[0] is objs[1], "GPU mode harus memakai shared engine yang sama antar thread"
        assert len(built) == 1

    paddle_engine.reset_engine_caches()
    built.clear()

    # CPU mode -> per-thread TLS instances
    with mock.patch.object(paddle_engine, "_is_gpu_shared", return_value=False), \
         mock.patch.object(paddle_engine, "_build_engine", side_effect=_fake_build):
        objs = []
        t1 = threading.Thread(target=lambda: objs.append(paddle_engine._get_tls_engine("small")))
        t2 = threading.Thread(target=lambda: objs.append(paddle_engine._get_tls_engine("small")))
        t1.start(); t2.start(); t1.join(); t2.join()
        assert len(objs) == 2
        assert objs[0] is not objs[1], "CPU mode harus memakai TLS engine per thread"
        assert len(built) == 2

    paddle_engine.reset_engine_caches()


def test_instantiate_rapidocr_safe_falls_back_to_cpu_on_provider_drop():
    ocr_device.reset_device_caches()
    calls = []

    class _FakeSess:
        def __init__(self, provs):
            self._provs = provs
            self.session = self

        def get_providers(self):
            return self._provs

    class _FakeMod:
        def __init__(self, provs):
            self.session = _FakeSess(provs)

    class _FakeEngineCfg:
        def __init__(self, cuda):
            self.use_cuda = cuda
            self.use_dml = False

    class _FakeRapid:
        def __init__(self, params=None):
            use_cuda = bool((params or {}).get("EngineConfig.onnxruntime.use_cuda", False))
            calls.append(use_cuda)
            self.use_cls = False
            self.cfg = mock.MagicMock()
            self.cfg.EngineConfig.onnxruntime = _FakeEngineCfg(use_cuda)

        def _load_det_model(self):
            # Simulasikan ORT diam-diam fallback ke CPU walau CUDA diminta
            return _FakeMod(["CPUExecutionProvider"])

        def _load_rec_model(self):
            return _FakeMod(["CPUExecutionProvider"])

    ort_info = {
        "requested_device": "cuda",
        "active_backend": "cuda",
        "rapidocr_gpu_mode": "hybrid",
        "gpu_device_id": 0,
        "gpu_mem_limit_mb": 2048,
    }
    params = {"EngineConfig.onnxruntime.use_cuda": True}

    with mock.patch("rapidocr.RapidOCR", side_effect=_FakeRapid):
        eng, backend, mode = paddle_engine._instantiate_rapidocr_safe(params, ort_info)
        assert calls == [True, False], "Harus mencoba CUDA lalu rebuild bersih di CPU"
        assert backend == "cpu"
        assert mode == "cpu"
        assert ocr_device.resolve_ort_device(requested_device="cuda")["active_backend"] == "cpu"

    ocr_device.reset_device_caches()


def test_surya_oom_fallback_and_unload():
    import io
    from PIL import Image
    from app.ocr import surya_engine

    # Simulasikan CUDA OOM saat inferensi GPU, lalu fallback sukses ke CPU
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), (255, 255, 255)).save(buf, format="PNG")
    img_bytes = buf.getvalue()

    seen_force_cpu = []

    class _FakeLine:
        text = "MADE IN INDONESIA"
        confidence = 0.99

    class _FakePage:
        text_lines = [_FakeLine()]

    def _fake_run_surya(img, langs, force_cpu=False):
        seen_force_cpu.append(force_cpu)
        if not force_cpu:
            surya_engine._active_device = "cuda:0"
            surya_engine._active_dtype = "float16"
            raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
        surya_engine._active_device = "cpu"
        surya_engine._active_dtype = "float32"
        return [_FakePage()], 0.01, 0.05

    with mock.patch.object(surya_engine, "_run_surya_once", side_effect=_fake_run_surya):
        out = surya_engine.extract_from_bytes(img_bytes)
        assert seen_force_cpu == [False, True], "Harus retry di CPU setelah CUDA OOM"
        assert out["device"] == "cpu"
        assert out["lines"] == ["MADE IN INDONESIA"]

    # Uji helper batch_sizes
    assert surya_engine._batch_sizes(is_gpu=True) == (2, 16)
    assert surya_engine._batch_sizes(is_gpu=False)[1] <= 8
    surya_engine.unload_surya_models()


def test_runtime_config_exposes_ocr_device_and_unloads_on_switch():
    from app.runtime_config import RuntimeConfigManager
    from app.ocr import surya_engine, vitstr_engine

    with mock.patch.object(RuntimeConfigManager, "_load_from_disk"), \
         mock.patch.object(RuntimeConfigManager, "_save_to_disk"):
        mgr = RuntimeConfigManager()
        caps = mgr.check_capabilities()
        assert "ocr_device" in caps
        assert "active_backend" in caps["ocr_device"]
        assert "gpu_name" in caps["ocr_device"]

        # Pindah ke surya -> rapidocr_multiscript harus memanggil unload_surya_models()
        mgr._current_config["ocr_profile"] = "surya"
        with mock.patch.object(surya_engine, "unload_surya_models", return_value=True) as mock_unload_s:
            mgr.set_config(ocr_profile="rapidocr_multiscript", updated_by="test")
            assert mock_unload_s.call_count == 1

        # Pindah dari vitstr -> rapidocr_small harus memanggil unload_vitstr_model()
        mgr._current_config["ocr_profile"] = "vitstr"
        with mock.patch.object(vitstr_engine, "unload_vitstr_model", return_value=True) as mock_unload_v:
            mgr.set_config(ocr_profile="rapidocr_small", updated_by="test")
            assert mock_unload_v.call_count == 1


def test_surya_lang_routing_bold_and_icon_dispatch():
    import io
    import cv2
    import numpy as np
    from app.ocr import dispatch, surya_engine

    # 1. Dynamic lang routing berdasarkan reference_text / script_hints
    latin_langs, latin_scripts = surya_engine._resolve_surya_langs(reference_text="70% POLYESTER / 30% COTTON")
    assert "en" in latin_langs
    assert "ar" not in latin_langs and "ru" not in latin_langs and "el" not in latin_langs
    assert latin_scripts == ["latin"]

    multi_langs, multi_scripts = surya_engine._resolve_surya_langs(
        reference_text="EL: ΠΛΥΣΙΜΟ\nAR: بوليستر"
    )
    assert "el" in multi_langs and "ar" in multi_langs
    assert "el" in multi_scripts and "arabic" in multi_scripts

    # 2. Pipeline Surya -> Bold + Icon via dispatch.extract_label_text_from_bytes
    canvas = np.full((840, 840, 3), 245, dtype=np.uint8)
    # Baris 1 tebal (thickness=4), Baris 2-3 tipis (thickness=1) di area interior label
    cv2.putText(canvas, "IMPORTADO POR:", (160, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 4, cv2.LINE_8)
    cv2.putText(canvas, "70% polyester regular", (160, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (10, 10, 10), 1, cv2.LINE_8)
    cv2.putText(canvas, "30% cotton lining", (160, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (10, 10, 10), 1, cv2.LINE_8)
    # Gambar simbol bak cuci sederhana di area bawah agar icon_detector menangkap 1 icon
    cv2.polylines(canvas, [np.array([[180, 480], [195, 545], [275, 545], [290, 480]])], False, (10, 10, 10), 3)
    cv2.line(canvas, (184, 496), (286, 496), (10, 10, 10), 2)

    ok, enc = cv2.imencode(".png", canvas)
    assert ok
    img_bytes = enc.tobytes()

    class _FakePolyLine:
        def __init__(self, text, confidence, polygon):
            self.text = text
            self.confidence = confidence
            self.polygon = polygon

    class _FakePage:
        text_lines = [
            _FakePolyLine("IMPORTADO POR:", 0.98, [[150, 182], [500, 182], [500, 236], [150, 236]]),
            _FakePolyLine("70% polyester regular", 0.95, [[150, 265], [560, 265], [560, 316], [150, 316]]),
            _FakePolyLine("30% cotton lining", 0.95, [[150, 345], [520, 345], [520, 396], [150, 396]]),
        ]

    def _fake_surya_once(img, langs, force_cpu=False):
        surya_engine._active_device = "cuda:0"
        surya_engine._active_dtype = "float16"
        return [_FakePage()], 0.01, 0.08

    with mock.patch.object(surya_engine, "_run_surya_once", side_effect=_fake_surya_once):
        out = dispatch.extract_label_text_from_bytes(
            img_bytes,
            ocr_profile="surya",
            reference_text="IMPORTADO POR:\n70% polyester regular\n30% cotton lining",
        )
        assert out["engine"] == "surya"
        assert out["lines"] == ["IMPORTADO POR:", "70% polyester regular", "30% cotton lining"]
        assert len(out["line_scores"]) == 3
        assert len(out["bold_lines"]) == 3
        assert out["bold_lines"][0]["is_bold"] is True
        assert out["bold_lines"][1]["is_bold"] is False
        assert out["bold_lines"][2]["is_bold"] is False
        assert isinstance(out["icon_summary"], dict)
        assert out["icon_summary"]["icon_count"] >= 1


if __name__ == "__main__":
    test_resolve_ort_device_modes()
    test_runtime_gpu_fallback_marks_cpu()
    test_resolve_torch_device_cpu_or_missing()
    test_shared_engine_in_gpu_vs_tls_in_cpu()
    test_instantiate_rapidocr_safe_falls_back_to_cpu_on_provider_drop()
    test_surya_oom_fallback_and_unload()
    test_runtime_config_exposes_ocr_device_and_unloads_on_switch()
    test_surya_lang_routing_bold_and_icon_dispatch()
    print("ALL 8 GPU DEVICE, RAPIDOCR & SURYA G2-G4 UNIT TESTS PASSED!")
