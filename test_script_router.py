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
    # Soft-hint policy:
    # 1. Header eksplisit terkonfirmasi (EL:/AR:/:AR) TETAP dirutekan meski reference_text
    #    tidak memuat aksara tersebut (mencegah Reference yang gagal baca melumpuhkan Check).
    # 2. Baris tanpa header (unheaded suspect) tetap disaring oleh script_hints:
    #    bila script_hints={"latin"} saja, unheaded fallback tidak dijalankan.
    rows_mixed = [
        _row(0, "EL:", 0.95, aspect=1.8),
        _row(1, "MH XPHIMONOIEITE", 0.65),
        _row(2, "AR:", 0.95, aspect=1.8),
        _row(3, "87% (100%)", 0.85),
    ]
    sec, _ = plan_multiscript_routes(rows_mixed, ["cyrillic", "el", "arabic"], script_hints={"latin", "el"})
    assert len(sec["el"]) == 1
    assert len(sec["arabic"]) == 1

    # Unheaded suspect tanpa header eksplisit disaring saat hints={"latin"}
    rows_unheaded = [_row(0, "XPHIMONOIEITE", 0.60, aspect=6.0)]
    sec_u, fb_u = plan_multiscript_routes(rows_unheaded, ["cyrillic", "el", "arabic"], script_hints={"latin"})
    assert all(len(v) == 0 for v in sec_u.values())
    assert fb_u == []

    # Header RTL Arab (":AR", "as :AR") langsung mengunci section arabic
    assert infer_header_tag(":AR") == ("AR", "")
    assert infer_header_tag("as :AR") == ("AR", "as")
    rows_rtl_ar = [
        _row(0, "as :AR", 0.68, aspect=6.5),
        _row(1, "(100%)87%", 0.94, aspect=7.0),
        _row(2, "Sy 13%", 0.75, aspect=5.0),
        _row(3, "UK: adidas (UK) Limited", 0.99, aspect=8.0),
    ]
    sec_rtl, _ = plan_multiscript_routes(rows_rtl_ar, ["cyrillic", "el", "arabic"], script_hints={"latin"})
    assert {r["idx"] for r in sec_rtl["arabic"]} == {0, 1, 2}


def test_wide_sparse_percent_and_lookalike_headers():
    from app.ocr.script_router import plan_post_fallback_propagation

    # Normalisasi lookalike header Sirilik/Yunani
    assert infer_header_tag("КК: АЛДЫНГЫ БӨЛИП")[0] == "KK"
    assert infer_header_tag("ЕЛ: ΜΗ ΧΡΗΣΙΜΟΠΟΙΕΙΤΕ")[0] == "EL"
    assert infer_header_tag("ВG: ПРЕДНИЦА")[0] == "BG"

    # Kasus 518: Pass-1 header korup ("K: H N:") + baris persentase lebar ("87%  13% ")
    rows_518_kk = [
        _row(16, "K: H N:", 0.67, aspect=8.0),
        _row(17, "87%  13% ", 0.88, aspect=11.3),
        _row(18, "TOMbIKTbIPFBIUI. CbIPTKbI:", 0.82, aspect=10.4),
        _row(19, "100%  :", 0.90, aspect=10.5),
        _row(20, "1% O/ :", 0.70, aspect=10.2),
        _row(21, "10% ", 0.78, aspect=7.2),
        _row(22, "SR: PREDNJI DEO POSTAVE:", 0.99, aspect=9.7),
    ]
    sec, fb = plan_multiscript_routes(rows_518_kk, ["cyrillic", "el", "arabic"])
    fb_ids = {r["idx"] for r in fb}
    assert {16, 17, 19, 20, 21}.issubset(fb_ids), f"Baris lebar % harus masuk fallback_rows, got {fb_ids}"
    assert 22 not in fb_ids

    # Tie-break zero-alpha pada baris 17 ("87%  13% " 0.88 vs "87% ПОЛИАМИДУ 13% ЭЛАСТАН/" 0.90)
    txt17, sc17, sk17 = select_best_fallback_candidate(
        "87%  13% ",
        0.88,
        [("87% ПОЛИАМИДУ 13% ЭЛАСТАН/", 0.90, "cyrillic")],
    )
    assert sk17 == "cyrillic"
    assert "ПОЛИАМИДУ" in txt17

    # Angka pendek / meta RN# tidak boleh nyasar ke fallback
    rows_num = [
        _row(0, "RN# 88387 CA# 40312", 0.95, aspect=8.0),
        _row(1, "30", 0.95, aspect=1.5),
    ]
    _, fb_num = plan_multiscript_routes(rows_num, ["cyrillic", "el", "arabic"])
    assert fb_num == []

    # Propagasi section pasca-fallback bila baris 16 terungkap sebagai "КК: ..."
    rows_prop = [
        {**_row(16, "КК: АЛДЫНГЫ БӨЛИП", 0.81, aspect=8.0), "script": "cyrillic"},
        {**_row(17, "TOMbIKTbIPFBIUI", 0.90, aspect=8.0), "script": "latin"},
        {**_row(18, "SR: PREDNJI DEO", 0.99, aspect=8.0), "script": "latin"},
    ]
    extra = plan_post_fallback_propagation(rows_prop, {16}, ["cyrillic", "el", "arabic"])
    assert [r["idx"] for r in extra["cyrillic"]] == [17]


def test_mitigation_k1_k4_consistency():
    from app.ocr.paddle_engine import _merge_arabic_missing_percents
    from app.ocr.script_router import (
        _CUT_LINE_RE,
        has_dominant_script,
        looks_non_latin_suspect,
        reorder_left_margin_headers,
    )

    def _box(x0: float, y0: float, w: float, h: float):
        return [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]]

    # K1: tag margin kiri bergeser ke bawah 8px dari baris ke-1 ("HR:" setelah "NE KORISTITI...") harus dipindah ke depan
    r_line1 = {"idx": 35, "text": "NE KORISTITI OMEKSIVAC/", "score": 0.90, "y_min": 400.0, "x_min": 80.0, "box": _box(80, 400, 260, 32)}
    r_tag = {"idx": 36, "text": "HR:", "score": 0.95, "y_min": 408.0, "x_min": 28.0, "box": _box(28, 408, 42, 32)}
    r_line2 = {"idx": 37, "text": "KORISTITI BLAGI DETERGENT", "score": 0.95, "y_min": 438.0, "x_min": 80.0, "box": _box(80, 438, 260, 32)}
    reordered = reorder_left_margin_headers([r_line1, r_tag, r_line2])
    assert [r["text"] for r in reordered] == ["HR:", "NE KORISTITI OMEKSIVAC/", "KORISTITI BLAGI DETERGENT"]

    # K1 guard: tag pada baris baru berikutnya (dy=21px, ov_next > ov_prev seperti kasus 504 LT:) TIDAK boleh geser ke paragraf atas
    r_prev_end = {"idx": 17, "text": "DREBEM LIDZIGAS KRASAS", "score": 0.95, "y_min": 200.0, "x_min": 80.0, "box": _box(80, 200, 260, 30)}
    r_lt_tag = {"idx": 18, "text": "LT:", "score": 0.95, "y_min": 229.0, "x_min": 26.0, "box": _box(26, 229, 40, 32)}
    r_lt_line1 = {"idx": 19, "text": "NENAUDOTI AUDINIU MINKSTIKLIO", "score": 0.95, "y_min": 230.0, "x_min": 80.0, "box": _box(80, 230, 260, 32)}
    kept = reorder_left_margin_headers([r_prev_end, r_lt_tag, r_lt_line1])
    assert [r["text"] for r in kept] == ["DREBEM LIDZIGAS KRASAS", "LT:", "NENAUDOTI AUDINIU MINKSTIKLIO"]

    # K2: tolak false-switch 1 huruf lookalike
    assert has_dominant_script("πT:", "el") is False
    assert has_dominant_script("ΕIHUUHTELUAINETTA KAYTA", "el") is False
    assert has_dominant_script("ΕΛ: ΜΗ ΧΡΗΣΙΜΟΠΟΙΕΙΤΕ", "el") is True
    best_txt, _, best_sk = select_best_fallback_candidate("IT:", 0.78, [("πT:", 0.85, "el")])
    assert best_sk == "latin" and best_txt == "IT:"

    # K3: "Fl:" skor 0.797 dikenali sebagai FI (Latin) sehingga tidak masuk fallback, dan "—X"/"—Y"/"–Y-" terdeteksi cut-line
    assert looks_non_latin_suspect("Fl:", 0.797, _box(20, 100, 42, 30), score_min=0.82) is False
    assert _CUT_LINE_RE.match("—X") is not None
    assert _CUT_LINE_RE.match("_ ____×") is not None
    assert _CUT_LINE_RE.match("—Y") is not None
    assert _CUT_LINE_RE.match("–Y-") is not None
    assert _CUT_LINE_RE.match("Y") is None  # huruf tunggal 'Y' hanya dibuang bila di pita tepi gunting
    from app.ocr.script_router import is_edge_scissors_artifact
    assert is_edge_scissors_artifact("Y", _box(600, 40, 30, 35), 1500) is True
    assert is_edge_scissors_artifact("Y", _box(600, 1440, 30, 35), 1500) is True
    assert is_edge_scissors_artifact("L", _box(600, 1440, 30, 35), 1500) is False
    assert is_edge_scissors_artifact("Y", _box(600, 750, 30, 35), 1500) is False

    # K4: deduplikasi % + pengenalan angka Arab-Timur
    assert _merge_arabic_missing_percents("100% 100%", "بوليستر المعاد تدويره") == "100% بوليستر المعاد تدويره"
    assert _merge_arabic_missing_percents("100%", "١٠٠% بوليستر") == "١٠٠% بوليستر"

    # K1/507 guard: "El HUUHTELUAINETTA/ KAYTA" di bawah "Fl:" tidak boleh memicu section Yunani ('el')
    rows_fi_507 = [
        _row(21, "Fl:", 0.976, aspect=1.5),
        _row(22, "El HUUHTELUAINETTA/ KAYTA", 0.972, aspect=8.0),
        _row(23, "VAIN HIENOPESUAINETTA PESE", 0.992, aspect=8.0),
    ]
    sec_fi, fb_fi = plan_multiscript_routes(rows_fi_507, ["cyrillic", "el", "arabic"])
    assert sec_fi["el"] == []
    assert fb_fi == []


def test_tilted_margin_and_truncated_header_recovery():
    from app.ocr.script_router import looks_non_latin_suspect, reorder_left_margin_headers

    # Kasus REF_683: label miring -> tepi kiri (p0, p3) kotak paragraf berada di y~132/175,
    # sedangkan y_min keseluruhan berada di ujung kanan (24.8/77.9). EL: di margin kiri harus mundur ke index 0.
    r0 = {"idx": 0, "text": "MH XPHEIMONIOIEITE MAAAKTIKA", "score": 0.945, "y_min": 24.8, "x_min": 242.8,
          "box": [[242.8, 102.0], [1028.4, 24.8], [1028.4, 85.0], [242.8, 161.7]]}
    r1 = {"idx": 1, "text": "YOAEMATON/ XPHZIMONOIEITE", "score": 0.932, "y_min": 77.9, "x_min": 245.1,
          "box": [[245.1, 146.0], [981.7, 77.9], [981.7, 134.0], [245.1, 202.9]]}
    r_el = {"idx": 2, "text": "EL:", "score": 0.965, "y_min": 112.1, "x_min": 134.2,
            "box": [[134.2, 114.0], [224.1, 112.1], [224.1, 168.0], [134.2, 172.3]]}
    r2 = {"idx": 3, "text": "ANANO ANOPYTIANTIKO MONOI", "score": 0.919, "y_min": 120.4, "x_min": 244.0,
          "box": [[244.0, 190.0], [981.7, 120.4], [981.7, 180.0], [244.0, 250.1]]}
    reordered = reorder_left_margin_headers([r0, r1, r_el, r2])
    assert reordered[0]["text"] == "EL:"

    # Kasus REF_691 & CHK_slot2: tag 1 huruf terpotong ("G: LA: 87%", "R: :") harus masuk fallback & menang ke Sirilik
    box_691 = [[91.0, 86.0], [595.0, 86.0], [595.0, 157.0], [91.0, 157.0]]
    assert looks_non_latin_suspect("G: LA: 87%", 0.884, box_691, score_min=0.82) is True
    assert looks_non_latin_suspect("R:  :", 0.941, box_691, score_min=0.82) is True

    best_bg, _, sk_bg = select_best_fallback_candidate(
        "G: LA: 87%", 0.884, [("ВG: ПРЕДНИЦА: 87% НАЙЛОН", 0.950, "cyrillic")]
    )
    assert sk_bg == "cyrillic" and "ПРЕДНИЦА" in best_bg

    best_ru, _, sk_ru = select_best_fallback_candidate(
        "R:  :", 0.941, [("РU: ПЕРЕДНЯЯ СТОРОНА:", 0.961, "cyrillic")]
    )
    assert sk_ru == "cyrillic" and "ПЕРЕДНЯЯ" in best_ru

    best_uk_colon, _, sk_uk_colon = select_best_fallback_candidate(
        ":", 0.985, [("UК: НЕ ВИКОРИСТОВУВАТИ", 0.865, "cyrillic")]
    )
    assert sk_uk_colon == "cyrillic" and "ВИКОРИСТОВУВАТИ" in best_uk_colon

    # Tag ukuran margin kiri ("TALLA:", "TAM:") dipindahkan tepat sebelum nilainya
    r_val1 = {"idx": 7, "text": "EXCH/EXTRA", "score": 0.95, "y_min": 210.0, "x_min": 140.0,
              "box": [[140.0, 210.0], [360.0, 210.0], [360.0, 240.0], [140.0, 240.0]]}
    r_talla = {"idx": 8, "text": "TALLA:", "score": 0.98, "y_min": 214.0, "x_min": 40.0,
               "box": [[40.0, 214.0], [120.0, 214.0], [120.0, 242.0], [40.0, 242.0]]}
    r_val2 = {"idx": 9, "text": "CHICA/EXP/EXTRA", "score": 0.95, "y_min": 244.0, "x_min": 140.0,
              "box": [[140.0, 244.0], [380.0, 244.0], [380.0, 274.0], [140.0, 274.0]]}
    reord_sz = reorder_left_margin_headers([r_val1, r_talla, r_val2])
    assert [r["text"] for r in reord_sz] == ["TALLA:", "EXCH/EXTRA", "CHICA/EXP/EXTRA"]


def test_cut_line_mask_and_crop_padding():
    import cv2
    import numpy as np
    from app.ocr.cut_line_mask import mask_scissors_cut_lines
    from app.ocr.paddle_engine import _prepare_rec_crops
    from app.ocr.script_router import is_edge_scissors_artifact

    # Gambar sintetis 600x400 terang + garis potong putus-putus di y=540 (90%) + teks di tengah y=300
    img = np.full((600, 400, 3), 230, dtype=np.uint8)
    for x in range(20, 380, 45):
        cv2.rectangle(img, (x, 538), (x + 25, 542), (30, 30, 30), -1)
    cv2.putText(img, "TEST LINE", (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)

    cleaned, bands = mask_scissors_cut_lines(img)
    assert len(bands) == 1
    assert bands[0][0] <= 540 <= bands[0][1]
    assert int(cleaned[540, 30].mean()) > 180  # pita garis potong dibersihkan ke warna latar
    assert int(cleaned[295:305, 40:150].min()) < 80  # teks tengah tidak tersentuh

    assert is_edge_scissors_artifact("8", [[300, 880], [320, 880], [320, 910], [300, 910]], 1000) is True
    assert is_edge_scissors_artifact("8", [[300, 490], [320, 490], [320, 510], [300, 510]], 1000) is False

    crop = np.full((24, 100, 3), 210, dtype=np.uint8)
    padded = _prepare_rec_crops([crop], "latin", 1.0, pad_left=2, pad_right=5)
    assert padded[0].shape == (26, 107, 3)
    assert crop.shape == (24, 100, 3)


if __name__ == "__main__":
    test_detect_scripts_in_text()
    test_looks_critical_skips_plain_percent()
    test_disambiguate_ar_argentina_vs_arabic()
    test_disambiguate_uk_limited_vs_ukrainian()
    test_el_paragraph_not_rejected_by_greek_lookalike()
    test_finnish_and_italian_not_hijacked_by_el()
    test_reference_hints_filter_fallbacks()
    test_wide_sparse_percent_and_lookalike_headers()
    test_mitigation_k1_k4_consistency()
    test_tilted_margin_and_truncated_header_recovery()
    test_cut_line_mask_and_crop_padding()
    print("ALL 11 SCRIPT ROUTER & CRITICAL TESTS PASSED!")
