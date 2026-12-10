"""
test_bold_detector.py — Unit test untuk app/vision/bold_detector.py (Fase 1).

Menguji:
1. Synthetic crops: baris bold vs baris reguler (termasuk anti bleed-through samar).
2. Prefix bold detection (`MX: Adidas Industrial S.A.` -> `bold_prefix='MX:'`).
3. Komparasi bold Reference vs Check (`compare_bold_lines`).
4. Graceful handling untuk input kosong / crop rusak.
"""

import cv2
import numpy as np

from app.vision.bold_detector import (
    compare_bold_lines,
    detect_bold_lines,
    measure_crop_boldness,
)


def _render_text_crop(
    text: str,
    thickness: int = 1,
    font_scale: float = 0.7,
    bg: int = 238,
    fg: int = 25,
    bleed_text: str | None = None,
) -> np.ndarray:
    img = np.full((42, 420, 3), bg, dtype=np.uint8)
    if bleed_text:
        # Simulasi bleed-through samar dari sisi belakang kain satin (delta ~ 20)
        cv2.putText(
            img,
            bleed_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (bg - 20, bg - 20, bg - 20),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        img,
        text,
        (8, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (fg, fg, fg),
        thickness,
        cv2.LINE_AA,
    )
    return img


def _render_prefix_bold_crop(prefix: str, body: str) -> np.ndarray:
    img = np.full((42, 460, 3), 238, dtype=np.uint8)
    cv2.putText(img, prefix, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(img, body, (75, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (30, 30, 30), 1, cv2.LINE_AA)
    return img


def test_measure_crop_boldness_distinguishes_stroke():
    reg = measure_crop_boldness(_render_text_crop("MADE IN INDONESIA", thickness=1))
    bld = measure_crop_boldness(_render_text_crop("IMPORTADO POR:", thickness=3))
    assert reg is not None and bld is not None
    assert bld["stroke_px"] > reg["stroke_px"] * 1.25
    assert bld["ink_density"] > reg["ink_density"]


def test_anti_bleed_through_only_crop_returns_none():
    # Crop hanya berisi bleed-through samar (delta 20 < threshold 42)
    img = np.full((42, 240, 3), 238, dtype=np.uint8)
    cv2.putText(img, "CO: FAINT BACK", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (218, 218, 218), 2, cv2.LINE_AA)
    assert measure_crop_boldness(img) is None


def test_detect_bold_lines_whole_line_and_prefix():
    rows = [
        {"text": "IMPORTADO POR:", "crop": _render_text_crop("IMPORTADO POR:", thickness=3, bleed_text="BLEED")},
        {"text": "MX: Adidas Industrial S.A.", "crop": _render_prefix_bold_crop("MX:", "Adidas Industrial S.A.")},
        {"text": "de C.V. Avenida", "crop": _render_text_crop("de C.V. Avenida", thickness=1, bleed_text="BLEED")},
        {"text": "Insurgentes Sur 2475,", "crop": _render_text_crop("Insurgentes Sur 2475,", thickness=1)},
        {"text": "Piso 11, Barrio Loreto,", "crop": _render_text_crop("Piso 11, Barrio Loreto,", thickness=1)},
        {"text": "RFC: AIN7902166C7", "crop": _render_text_crop("RFC: AIN7902166C7", thickness=1)},
        {"text": "CO: adidas Colombia Ltda.", "crop": _render_prefix_bold_crop("CO:", "adidas Colombia Ltda.")},
    ]
    res = detect_bold_lines(rows)
    assert len(res) == len(rows)
    assert res[0]["is_bold"] is True
    assert res[1]["is_bold"] is False and res[1]["bold_prefix"] == "MX:"
    assert res[2]["is_bold"] is False and res[2]["bold_prefix"] is None
    assert res[3]["is_bold"] is False and res[3]["bold_prefix"] is None
    assert res[4]["is_bold"] is False and res[4]["bold_prefix"] is None
    assert res[5]["is_bold"] is False and res[5]["bold_prefix"] is None
    assert res[6]["is_bold"] is False and res[6]["bold_prefix"] == "CO:"


def test_compare_bold_lines():
    ref = [
        {"text": "IMPORTADO POR:", "is_bold": True, "bold_prefix": None},
        {"text": "MX: Adidas Industrial S.A.", "is_bold": False, "bold_prefix": "MX:"},
        {"text": "de C.V. Avenida", "is_bold": False, "bold_prefix": None},
    ]
    chk_ok = [
        {"text": "IMPORTADO POR:", "is_bold": True, "bold_prefix": None},
        {"text": "MX: Adidas Industrial S.A.", "is_bold": False, "bold_prefix": "MX:"},
        {"text": "de C.V. Avenida", "is_bold": False, "bold_prefix": None},
    ]
    chk_diff = [
        {"text": "IMPORTADO POR:", "is_bold": False, "bold_prefix": None},
        {"text": "MX: Adidas Industrial S.A.", "is_bold": False, "bold_prefix": "MX:"},
    ]
    c1 = compare_bold_lines(ref, chk_ok)
    assert c1["bold_match"] is True
    assert c1["ref_bold_count"] == 2 and c1["check_bold_count"] == 2

    c2 = compare_bold_lines(ref, chk_diff)
    assert c2["bold_match"] is False
    assert c2["missing_bold"] == ["IMPORTADO POR:"]
    assert c2["extra_bold"] == []


def test_detect_bold_lines_empty_and_none_crop():
    assert detect_bold_lines([]) == []
    res = detect_bold_lines([{"text": "TEST", "crop": None}])
    assert len(res) == 1 and res[0]["is_bold"] is False and res[0]["bold_prefix"] is None


if __name__ == "__main__":
    tests = [
        test_measure_crop_boldness_distinguishes_stroke,
        test_anti_bleed_through_only_crop_returns_none,
        test_detect_bold_lines_whole_line_and_prefix,
        test_compare_bold_lines,
        test_detect_bold_lines_empty_and_none_crop,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} BOLD DETECTOR TESTS PASSED")
