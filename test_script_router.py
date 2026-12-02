"""Unit test untuk Smart Multi-Script Router (M3) & looks_critical (M2)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ocr.paddle_engine import looks_critical  # noqa: E402
from app.ocr.script_router import (  # noqa: E402
    detect_scripts_in_text,
    infer_header_tag,
    plan_multiscript_routes,
    select_best_fallback_candidate,
)


def _row(idx: int, text: str, score: float = 0.95, aspect: float = 8.0):
    w = 40.0 * aspect
    h = 40.0
    box = [[0.0, idx * 50.0], [w, idx * 50.0], [w, idx * 50.0 + h], [0.0, idx * 50.0 + h]]
    return {
        "idx": idx,
        "crop": None,
        "box": box,
        "y_min": idx * 50.0,
        "x_min": 0.0,
        "text": text,
        "score": score,
        "script": "latin",
    }


def test_detect_scripts_in_text():
    assert detect_scripts_in_text("MADE IN INDONESIA") == {"latin"}
    assert detect_scripts_in_text("none") == {"latin"}
    assert detect_scripts_in_text("RU: СДЕЛАНО В ИНДОНЕЗИИ") == {"latin", "cyrillic"}
    assert detect_scripts_in_text("EL: ΠΟΛΥΑΜΙΔΙΟ AR: نايلون") == {"latin", "el", "arabic"}


def test_looks_critical_skips_plain_percent():
    assert looks_critical("87% POLIAMID (100% RECYKLOVANY) 13% ELASTAN") is False
    assert looks_critical("RN# 88387 CA# 40312") is True
    assert looks_critical("BATCH 12345") is True
    assert looks_critical("Page 2/4") is True


def test_disambiguate_ar_argentina_vs_arabic():
    # Kasus 524: AR = adidas Argentina (Latin, jangan route ke arabic)
    rows_arg = [
        _row(0, "AR: adidas Argentina S.A.", 0.96),
        _row(1, "Cuyo 3532/3512- Edificio I", 0.95),
        _row(2, "Buenos Aires, Argentina", 0.97),
    ]
    sec, fb = plan_multiscript_routes(rows_arg, ["cyrillic", "el", "arabic"])
    assert sec["arabic"] == []
    assert fb == []

    # Kasus 511/519: AR = Arab
    # 1) Tag sempit ("AR:") dipertahankan ASCII + 2 baris isi ke arabic
    rows_ar_narrow = [
        _row(0, "AR:", 0.94, aspect=1.8),
        _row(1, "87% (100% )", 0.89),
        _row(2, "", 0.0),
    ]
    sec_ar, _ = plan_multiscript_routes(rows_ar_narrow, ["cyrillic", "el", "arabic"])
    assert len(sec_ar["arabic"]) == 2

    # 2) Tag lebar ("AR" + kata Arab yang hilang di Pass-1) ikut direrouting ke arabic
    rows_ar_wide = [
        _row(0, "AR", 0.99, aspect=6.0),
        _row(1, "", 0.0),
    ]
    sec_ar_w, _ = plan_multiscript_routes(rows_ar_wide, ["cyrillic", "el", "arabic"])
    assert len(sec_ar_w["arabic"]) == 2


def test_disambiguate_uk_limited_vs_ukrainian():
    # Kasus 519: UK = United Kingdom Limited (Latin, jangan route ke cyrillic)
    rows_uk_en = [
        _row(0, "UK: adidas (UK) Limited", 0.97),
        _row(1, "Pepper Road, Hazel Grove", 0.96),
        _row(2, "United Kingdom", 0.98),
    ]
    sec, fb = plan_multiscript_routes(rows_uk_en, ["cyrillic", "el", "arabic"])
    assert sec["cyrillic"] == []
    assert fb == []

    # Kasus 504: UK = Ukraina (Pass-1 Latin kosong / korup / rendah -> SEMUA baris isi ke cyrillic)
    rows_uk_ua = [
        _row(0, "UK:", 0.95, aspect=1.8),
        _row(1, "", 0.75),
        _row(2, "K", 0.59),
    ]
    sec_ua, _ = plan_multiscript_routes(rows_uk_ua, ["cyrillic", "el", "arabic"])
    assert len(sec_ua["cyrillic"]) == 2


def test_el_paragraph_not_rejected_by_greek_lookalike():
    # Kasus 510: Pass-1 Latin membaca huruf Yunani sebagai lookalike ASCII dengan skor 0.90+,
    # namun tag "EL:" tetap harus mengunci blok ke recognizer Yunani (el).
    rows_el = [
        _row(0, "EL: MH XPHEIMONOIEITE MANAKTIKA", 0.97),
        _row(1, "ANIANO ARTOPYTIANTIKO MONO!", 0.90),
    ]
    sec_el, _ = plan_multiscript_routes(rows_el, ["cyrillic", "el", "arabic"])
    assert len(sec_el["el"]) == 2


def test_finnish_and_italian_not_hijacked_by_el():
    tag, rem = infer_header_tag("Fl: EIHUUHTELUAINETTA")
    assert tag == "FI"

    # Paragraf Finlandia ("Fl:" alias "FI:") tetap berada di Latin dan tidak masuk ke el
    rows_fi = [
        _row(0, "Fl: EIHUUHTELUAINETTA", 0.94),
        _row(1, "PESE KIINNITTIMET SULJETTUINA", 0.95),
    ]
    sec, fb = plan_multiscript_routes(rows_fi, ["cyrillic", "el", "arabic"])
    assert sec["el"] == []
    assert fb == []

    # Selektif fallback: "IT:" jangan pernah ditimpa "Π:"
    best_txt, _, best_sk = select_best_fallback_candidate(
        "IT:",
        0.92,
        [("Π:", 0.93, "el")],
    )
    assert best_txt == "IT:"
    assert best_sk == "latin"


def test_reference_hints_filter_fallbacks():
    # Kasus 519: AR + wide header box & 2 baris kosong -> semua ikut
    rows_mixed = [
        _row(0, "EL:", 0.95, aspect=1.8),
        _row(1, "MH XPHIMONOIEITE", 0.65),
        _row(2, "AR:", 0.95, aspect=1.8),
        _row(3, "87% (100%)", 0.85),
    ]
    # Bila Reference hanya Latin+Yunani, arabic tidak dijalankan sama sekali
    sec, _ = plan_multiscript_routes(rows_mixed, ["cyrillic", "el", "arabic"], script_hints={"latin", "el"})
    assert len(sec["el"]) == 1
    assert sec.get("arabic", []) == []


if __name__ == "__main__":
    test_detect_scripts_in_text()
    test_looks_critical_skips_plain_percent()
    test_disambiguate_ar_argentina_vs_arabic()
    test_disambiguate_uk_limited_vs_ukrainian()
    test_el_paragraph_not_rejected_by_greek_lookalike()
    test_finnish_and_italian_not_hijacked_by_el()
    test_reference_hints_filter_fallbacks()
    print("ALL 7 SCRIPT ROUTER & CRITICAL TESTS PASSED!")
