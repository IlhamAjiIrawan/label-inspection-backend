"""
test_icon_detector.py — Unit test untuk Fase 2A (icon_detector.py) & Fase 2B (icon_classifier.py).

Menguji:
1. Deteksi 5 simbol ISO 3758 pada citra sintetis ber-teks, lengkap dengan garis pemisah
   horizontal, bleed-through samar, angka `30` di dalam bak cuci, dan garis potong `- - ✂ -`.
2. Klasifikasi & format output terstandar:
   `[Machine Wash Cold Delicate, Do Not Bleach, Tumble Dry Low, Cool Iron, Do Not Dry Clean]`.
3. Disambiguasi detail halus (0/1/2 garis bawah bak cuci, 0/1/2/3 titik setrika & pengering,
   silang X vs kosong pada bleach & dry clean).
4. Komparasi ikon Reference vs Check (`compare_icons`): cocok vs hilang/berubah.
5. Graceful handling untuk citra kosong / label polos / tanpa ikon.
6. Verifikasi empiris opsional (`--real`) pada sampel nyata 20261210 (`715`, `719`, `716`, `713`, `695`).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.vision.icon_classifier import (  # noqa: E402
    classify_icon_patch,
    detect_and_classify_icons,
    format_icon_labels,
)
from app.vision.icon_detector import compare_icons, detect_icons  # noqa: E402
from app.vision.icon_templates.build_templates import _render_by_code  # noqa: E402


def _paste_icon(canvas: np.ndarray, code: str, x: int, y: int, target_size: int = 56, fg: int = 28) -> None:
    patch = _render_by_code(code)
    resized = cv2.resize(patch, (target_size, target_size), interpolation=cv2.INTER_AREA)
    mask = resized > 96
    roi = canvas[y : y + target_size, x : x + target_size]
    roi[mask] = fg


def _build_synthetic_715_like_label() -> tuple[np.ndarray, list[dict]]:
    h, w = 680, 440
    img = np.full((h, w, 3), 232, dtype=np.uint8)

    # Margin meja gelap kiri & kanan seperti foto label asli
    img[:, :28] = 115
    img[:, -26:] = 115

    # Bleed-through samar dari belakang kain (delta ~20)
    cv2.putText(img, "MADE IN INDONESIA", (65, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (212, 212, 212), 2, cv2.LINE_AA)

    ocr_rows = []
    # Teks bagian atas + kotak OCR
    top_lines = [
        ("PT: TRONCO MATERIAL", 80),
        ("70% POLIESTER/", 120),
        ("NON-COMPRISE", 160),
    ]
    for txt, y in top_lines:
        cv2.putText(img, txt, (55, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
        ocr_rows.append(
            {
                "text": txt,
                "rec_score": 0.99,
                "box": [[50, y - 24], [375, y - 24], [375, y + 6], [50, y + 6]],
            }
        )

    # Garis pemisah horizontal atas & bawah strip ikon
    cv2.line(img, (55, 195), (385, 195), (40, 40, 40), 2)
    cv2.line(img, (55, 295), (385, 295), (40, 40, 40), 2)

    # 5 ikon ISO 3758
    codes = ["wash_30_delicate", "no_bleach", "tumble_dry_low", "cool_iron", "no_dry_clean"]
    for idx, code in enumerate(codes):
        _paste_icon(img, code, 62 + idx * 64, 215, target_size=56, fg=24)

    # Simulasi kasus nyata RapidOCR: "30" terbaca di dalam bak cuci & strip ikon terbaca skor rendah "1X08"
    ocr_rows.append(
        {
            "text": "30",
            "rec_score": 0.99,
            "box": [[78, 232], [102, 232], [102, 256], [78, 256]],
        }
    )
    ocr_rows.append(
        {
            "text": "1X08",
            "rec_score": 0.54,
            "box": [[125, 210], [375, 210], [375, 280], [125, 280]],
        }
    )

    # Teks bagian bawah + kotak OCR
    bot_lines = [
        ("EN: MACHINE WASH COLD", 345),
        ("DELICATE CYCLE / DO NOT", 385),
    ]
    for txt, y in bot_lines:
        cv2.putText(img, txt, (55, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
        ocr_rows.append(
            {
                "text": txt,
                "rec_score": 0.99,
                "box": [[50, y - 24], [385, y - 24], [385, y + 6], [50, y + 6]],
            }
        )

    # Garis potong "- - - - - ✂ -" di bagian bawah
    for dx in range(45, 395, 36):
        if 300 <= dx <= 345:
            # Simulasi ikon gunting pada garis potong
            cv2.circle(img, (320, 610), 6, (30, 30, 30), 2)
            cv2.circle(img, (336, 610), 6, (30, 30, 30), 2)
            cv2.line(img, (295, 606), (320, 612), (30, 30, 30), 2)
            cv2.line(img, (295, 616), (320, 608), (30, 30, 30), 2)
        else:
            cv2.line(img, (dx, 610), (dx + 18, 610), (35, 35, 35), 2)

    return img, ocr_rows


def test_detect_and_classify_synthetic_715():
    img, ocr_rows = _build_synthetic_715_like_label()
    res = detect_and_classify_icons(img, ocr_rows=ocr_rows)
    assert res["icon_count"] == 5, f"Expected 5 icons, got {res['icon_count']}: {res}"
    expected_labels = [
        "Machine Wash Cold Delicate",
        "Do Not Bleach",
        "Tumble Dry Low",
        "Cool Iron",
        "Do Not Dry Clean",
    ]
    assert res["labels"] == expected_labels, f"Got labels: {res['labels']}"
    assert res["formatted_text"] == (
        "[Machine Wash Cold Delicate, Do Not Bleach, Tumble Dry Low, Cool Iron, Do Not Dry Clean]"
    )


def test_fine_grained_disambiguation():
    cases = [
        ("wash_30", None, "wash_30"),
        ("wash_30_delicate", "30", "wash_30_delicate"),
        ("wash_30_very_delicate", "30", "wash_30_very_delicate"),
        ("bleach_allowed", None, "bleach_allowed"),
        ("no_bleach", None, "no_bleach"),
        ("tumble_dry_normal", None, "tumble_dry_normal"),
        ("tumble_dry_low", None, "tumble_dry_low"),
        ("tumble_dry_medium", None, "tumble_dry_medium"),
        ("iron", None, "iron"),
        ("cool_iron", None, "cool_iron"),
        ("warm_iron", None, "warm_iron"),
        ("hot_iron", None, "hot_iron"),
        ("dry_clean", None, "dry_clean"),
        ("no_dry_clean", None, "no_dry_clean"),
    ]
    for code, inner, expected in cases:
        patch = _render_by_code(code)
        pred = classify_icon_patch(patch, inner_text=inner)
        assert pred["code"] == expected, f"Expected {expected} for {code}, got {pred}"


def test_compare_icons_match_and_mismatch():
    img_ref, rows_ref = _build_synthetic_715_like_label()
    ref_sum = detect_and_classify_icons(img_ref, ocr_rows=rows_ref)

    # 1) Gambar sama / geser tipis -> harus cocok
    chk_same = detect_and_classify_icons(img_ref, ocr_rows=rows_ref)
    cmp_ok = compare_icons(ref_sum, chk_same)
    assert cmp_ok["icon_match"] is True
    assert cmp_ok["icon_score"] >= 0.95
    assert cmp_ok["icon_count_ref"] == 5 and cmp_ok["icon_count_check"] == 5

    # 2) Simulasi 1 simbol berubah (Cool Iron -> Do Not Iron)
    img_diff = img_ref.copy()
    cv2.rectangle(img_diff, (250, 210), (314, 275), (232, 232, 232), -1)
    _paste_icon(img_diff, "no_iron", 62 + 3 * 64, 215, target_size=56, fg=24)
    chk_diff = detect_and_classify_icons(img_diff, ocr_rows=rows_ref)
    cmp_diff = compare_icons(ref_sum, chk_diff)
    assert cmp_diff["icon_match"] is False
    assert any(d["index"] == 3 for d in cmp_diff["icon_label_diffs"])

    # 3) Simulasi 1 simbol hilang
    img_miss = img_ref.copy()
    cv2.rectangle(img_miss, (315, 210), (380, 275), (232, 232, 232), -1)
    chk_miss = detect_and_classify_icons(img_miss, ocr_rows=rows_ref)
    cmp_miss = compare_icons(ref_sum, chk_miss)
    assert cmp_miss["icon_match"] is False
    assert cmp_miss["icon_count_check"] == 4


def test_blank_and_text_only_labels_have_zero_icons():
    blank = np.full((300, 220, 3), 235, dtype=np.uint8)
    assert detect_icons(blank)["icon_count"] == 0
    assert format_icon_labels([]) == "[]"

    # Label dengan teks saja + garis potong
    txt_only = np.full((400, 320, 3), 235, dtype=np.uint8)
    cv2.putText(txt_only, "EN: DO NOT BLEACH", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 2)
    rows = [{"text": "EN: DO NOT BLEACH", "rec_score": 0.99, "box": [[25, 76], [280, 76], [280, 108], [25, 108]]}]
    for dx in range(25, 290, 30):
        cv2.line(txt_only, (dx, 340), (dx + 15, 340), (30, 30, 30), 2)
    assert detect_and_classify_icons(txt_only, ocr_rows=rows)["icon_count"] == 0


def test_tilted_ocr_quads_and_icon_bottom_bars():
    """Quad teks miring (~3 deg) + strip bawah ikon tidak boleh memicu cut-band atau membuang ikon."""
    img_ref, rows_ref = _build_synthetic_715_like_label()
    # Geser sudut kanan quad OCR agar tinggi axis-aligned tampak > 1.35x tinggi tegak lurus
    tilted_rows = []
    for r in rows_ref:
        pts = [list(p) for p in r["box"]]
        if abs(pts[1][0] - pts[0][0]) > 150:
            pts[1][1] += 28
            pts[2][1] += 28
        tilted_rows.append({**r, "box": pts})

    # Simulasi garis pemisah/slice tipis di tepi bawah baris ikon agar bagian bawah ikon terpisah 2 px
    img_bars = img_ref.copy()
    cv2.line(img_bars, (60, 266), (382, 266), (232, 232, 232), 2)

    res = detect_and_classify_icons(img_bars, ocr_rows=tilted_rows)
    assert res["icon_count"] == 5, f"Expected 5 icons on tilted label with bottom bars, got {res['icon_count']} ({res['formatted_text']})"
    assert res["formatted_text"] == "[Machine Wash Cold Delicate, Do Not Bleach, Tumble Dry Low, Cool Iron, Do Not Dry Clean]", f"Got {res['formatted_text']}"


def run_real_samples() -> None:
    from app import config as _cfg
    from app.ocr.paddle_engine import decode_and_limit, extract_multiscript_paddle

    base = Path(__file__).resolve().parent.parent / "label-inspection-frontend" / "storage" / "app" / "reference"
    targets = [
        ("715", "20261210/715/20261210-715-label-ref-auto-20261210-141240-back2.png", 5),
        ("719", "20261210/719/20261210-719-label-ref-auto-20261210-145746-back2.png", 5),
        ("716", "20261210/716/20261210-716-label-ref-auto-20261210-141240-back2.png", 0),
        ("713", "20261210/713/20261210-713-label-ref-auto-20261210-141240-front1.png", 0),
        ("695", "20261210/695/20261210-695-label-ref-auto-20261210-090631-back2.png", 0),
        ("750", "20261214/750/20261214-750-label-ref-auto-20261214-133838-front1.png", 0),
        ("751", "20261214/751/20261214-751-label-ref-auto-20261214-133838-front1.png", 5),
        ("752", "20261214/752/20261214-752-label-ref-auto-20261214-133838-back2.png", 0),
        ("753", "20261214/753/20261214-753-label-ref-auto-20261214-133838-back2.png", 0),
        ("758", "20261214/758/20261214-758-label-ref-auto-20261214-141610-front1.png", 0),
        ("759", "20261214/759/20261214-759-label-ref-auto-20261214-141610-front1.png", 5),
        ("760", "20261214/760/20261214-760-label-ref-auto-20261214-141610-back2.png", 0),
        ("761", "20261214/761/20261214-761-label-ref-auto-20261214-141610-back2.png", 0),
        ("1341", "20261218/1341/20261218-1341-label-ref-tl-20261218-133047-back2.png", 5),
    ]
    for sid, rel, expected_count in targets:
        fpath = base / rel
        if not fpath.is_file():
            print(f"SKIP {sid}: not found at {fpath}")
            continue
        raw = extract_multiscript_paddle(fpath)
        rows = [{"box": b, "text": l["text"], "rec_score": l["rec_score"]} for l, b in zip(raw["lines_raw"], raw["boxes"])]
        img, _ = decode_and_limit(
            fpath.read_bytes(),
            int(getattr(_cfg, "OCR_MAX_SIDE_PX", 0) or 0),
            float(getattr(_cfg, "OCR_SMALL_IMG_UPSCALE", 1.5) or 1.0),
            int(getattr(_cfg, "OCR_SMALL_IMG_MIN_SIDE", 800) or 0),
        )
        t0 = time.perf_counter()
        res = detect_and_classify_icons(img, ocr_rows=rows)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"[{sid}] count={res['icon_count']} (exp={expected_count}) | {ms:.1f} ms | {res['formatted_text']}")
        for ic in res["icons"]:
            print(f"   #{ic['index']} box={ic['box']} code={ic['code']} label={ic['label']!r} conf={ic['confidence']} inner={ic['inner_text']}")
        assert res["icon_count"] == expected_count, f"[{sid}] Expected {expected_count} icons, got {res['icon_count']}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="Jalankan verifikasi sampel nyata 20261210 (butuh RapidOCR)")
    args = parser.parse_args()

    tests = [
        test_detect_and_classify_synthetic_715,
        test_fine_grained_disambiguation,
        test_compare_icons_match_and_mismatch,
        test_blank_and_text_only_labels_have_zero_icons,
        test_tilted_ocr_quads_and_icon_bottom_bars,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} SYNTHETIC ICON TESTS PASSED")

    if args.real:
        print("\n--- Running real sample verification (20261210) ---")
        run_real_samples()
        print("ALL REAL SAMPLE ICON TESTS PASSED")
