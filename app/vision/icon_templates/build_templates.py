"""
app/vision/icon_templates/build_templates.py — Generator kamus template ISO 3758 (Opsi A).

Menghasilkan `catalog.json` dan file PNG biner canonical `64x64` (ink=255 pada bg=0)
untuk simbol perawatan pakaian standar ISO 3758. Template PNG tambahan untuk variasi
brand cukup diletakkan di folder ini dengan nama `<code*>__variant.png`.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from app.vision.icon_detector import normalize_icon_patch

SIZE = 64
OUT_DIR = Path(__file__).resolve().parent


def _blank() -> np.ndarray:
    return np.zeros((SIZE, SIZE), dtype=np.uint8)


def _draw_tub(canvas: np.ndarray, y_top: int = 16, y_bot: int = 44, t: int = 3) -> None:
    # Garis miring kiri, bawah, miring kanan (bak cuci terbuka di atas)
    pts = np.array([[6, y_top], [13, y_bot], [51, y_bot], [58, y_top]], dtype=np.int32)
    cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=t, lineType=cv2.LINE_AA)
    # Gelombang air di bagian atas
    wave = []
    for x in range(8, 57, 2):
        wy = int(round((y_top + 4) + 2.0 * np.sin((x - 8) * 0.35)))
        wave.append([x, wy])
    cv2.polylines(canvas, [np.array(wave, dtype=np.int32)], isClosed=False, color=255, thickness=max(2, t - 1), lineType=cv2.LINE_AA)


def _draw_underlines(canvas: np.ndarray, count: int, y_start: int = 51, t: int = 3, step: int = 8) -> None:
    for i in range(count):
        y = y_start + i * step
        if y < SIZE - 2:
            cv2.line(canvas, (13, y), (51, y), 255, t, lineType=cv2.LINE_AA)


def _draw_cross(canvas: np.ndarray, x0: int = 8, y0: int = 10, x1: int = 56, y1: int = 54, t: int = 3) -> None:
    cv2.line(canvas, (x0, y0), (x1, y1), 255, t, lineType=cv2.LINE_AA)
    cv2.line(canvas, (x1, y0), (x0, y1), 255, t, lineType=cv2.LINE_AA)


def _draw_text_center(canvas: np.ndarray, text: str, cy: int = 36, scale: float = 0.48, t: int = 2) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    x = max(2, (SIZE - tw) // 2)
    y = min(SIZE - 2, cy + th // 2)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, t, cv2.LINE_AA)


def _draw_dots(canvas: np.ndarray, count: int, cy: int = 32, r: int = 3) -> None:
    if count == 1:
        offsets = [0]
    elif count == 2:
        offsets = [-7, 7]
    elif count == 3:
        offsets = [-10, 0, 10]
    else:
        return
    for dx in offsets:
        cv2.circle(canvas, (32 + dx, cy), r, 255, -1, lineType=cv2.LINE_AA)


def _make_wash(
    temp: str | None = None,
    underlines: int = 0,
    cross: bool = False,
    t: int = 3,
    tight_underline: bool = False,
) -> np.ndarray:
    c = _blank()
    if tight_underline and underlines == 1:
        # Gaya Adidas/Euro: bak cuci besar + garis bawah delicate rapat tepat di bawah dasar bak
        y_top, y_bot = 10, 45
    else:
        y_bot = 52 if underlines == 0 else (38 if underlines == 1 else 32)
        y_top = 14 if underlines == 0 else (10 if underlines == 1 else 7)
    if cross and t <= 2:
        # Gaya Adidas/Euro: bak cuci sedikit lebih ramping agar silang X menonjol di sudut
        y_top, y_bot = 16, 46
    _draw_tub(c, y_top=y_top, y_bot=y_bot, t=t)
    if temp:
        sc = 0.50 if (underlines == 0 or tight_underline) else (0.44 if underlines == 1 else 0.38)
        _draw_text_center(c, temp, cy=int((y_top + y_bot) * 0.58), scale=sc, t=1)
    if underlines == 1:
        y_u = (y_bot + 7) if tight_underline else (y_bot + (9 if t <= 2 else 12))
        _draw_underlines(c, 1, y_start=y_u, t=t)
    elif underlines == 2:
        _draw_underlines(c, 2, y_start=y_bot + (8 if t <= 2 else 11), t=2, step=9)
    if cross:
        _draw_cross(c, 6, 6, 58, 58, t=t) if t <= 2 else _draw_cross(c, 8, 10, 56, 54, t=t)
    return normalize_icon_patch(c, SIZE)


def _make_hand_wash(t: int = 3) -> np.ndarray:
    c = _blank()
    _draw_tub(c, y_top=22, y_bot=52, t=t)
    # Bentuk tangan sederhana masuk ke bak cuci
    cv2.line(c, (26, 8), (26, 36), 255, 2, lineType=cv2.LINE_AA)
    cv2.line(c, (31, 6), (31, 38), 255, 2, lineType=cv2.LINE_AA)
    cv2.line(c, (36, 8), (36, 36), 255, 2, lineType=cv2.LINE_AA)
    cv2.ellipse(c, (31, 38), (7, 5), 0, 0, 180, 255, 2, lineType=cv2.LINE_AA)
    return normalize_icon_patch(c, SIZE)


def _make_bleach(mode: str = "allow", wide_x: bool = False, t: int = 3) -> np.ndarray:
    c = _blank()
    if wide_x and mode == "no":
        # Varian label garmen bergaris tipis dengan silang X memanjang ke keempat sudut
        tri = np.array([[32, 16], [13, 49], [51, 49]], dtype=np.int32)
        cv2.polylines(c, [tri], isClosed=True, color=255, thickness=t, lineType=cv2.LINE_AA)
        _draw_cross(c, 7, 7, 57, 57, t=t)
    else:
        tri = np.array([[32, 8], [7, 54], [57, 54]], dtype=np.int32)
        cv2.polylines(c, [tri], isClosed=True, color=255, thickness=t, lineType=cv2.LINE_AA)
        if mode == "no":
            _draw_cross(c, 9, 14, 55, 55, t=t)
        elif mode == "non_chlorine":
            cv2.line(c, (24, 53), (38, 28), 255, 2, lineType=cv2.LINE_AA)
            cv2.line(c, (34, 53), (44, 35), 255, 2, lineType=cv2.LINE_AA)
    return normalize_icon_patch(c, SIZE)


def _make_tumble_dry(
    dots: int = 0,
    cross: bool = False,
    wide_x: bool = False,
    t: int = 3,
    inset: bool = False,
) -> np.ndarray:
    c = _blank()
    if wide_x and cross:
        cv2.rectangle(c, (12, 12), (52, 52), 255, t)
        cv2.circle(c, (32, 32), 18, 255, t, lineType=cv2.LINE_AA)
        _draw_cross(c, 6, 6, 58, 58, t=t)
    elif inset and not cross:
        # Gaya Adidas/Euro: bingkai persegi tipis dengan lingkaran lebih kompak + jeda jelas
        cv2.rectangle(c, (8, 8), (56, 56), 255, 2)
        cv2.circle(c, (32, 32), 18, 255, 3, lineType=cv2.LINE_AA)
        if dots > 0:
            _draw_dots(c, dots, cy=32, r=4 if dots == 1 else 3)
    else:
        cv2.rectangle(c, (8, 8), (56, 56), 255, t)
        cv2.circle(c, (32, 32), 21, 255, t, lineType=cv2.LINE_AA)
        if dots > 0:
            _draw_dots(c, dots, cy=32, r=3 if t >= 3 else 2)
        if cross:
            _draw_cross(c, 6, 6, 58, 58, t=t)
    return normalize_icon_patch(c, SIZE)


def _make_natural_dry(mode: str) -> np.ndarray:
    c = _blank()
    cv2.rectangle(c, (8, 8), (56, 56), 255, 3)
    if mode == "line":
        cv2.ellipse(c, (32, 10), (20, 10), 0, 15, 165, 255, 2, lineType=cv2.LINE_AA)
    elif mode == "drip":
        for x in (22, 32, 42):
            cv2.line(c, (x, 18), (x, 46), 255, 3, lineType=cv2.LINE_AA)
    elif mode == "flat":
        cv2.line(c, (16, 32), (48, 32), 255, 3, lineType=cv2.LINE_AA)
    elif mode == "shade":
        cv2.line(c, (8, 28), (28, 8), 255, 2, lineType=cv2.LINE_AA)
        cv2.line(c, (8, 40), (40, 8), 255, 2, lineType=cv2.LINE_AA)
    return normalize_icon_patch(c, SIZE)


def _make_iron(dots: int = 0, cross: bool = False, tall: bool = True, t: int = 3) -> np.ndarray:
    c = _blank()
    if tall:
        # Proporsi setrika ISO 3758 standar pada label garmen (hampir persegi 1:1)
        body = np.array([[7, 55], [56, 55], [52, 26], [20, 26], [12, 39]], dtype=np.int32)
        cv2.polylines(c, [body], isClosed=True, color=255, thickness=t, lineType=cv2.LINE_AA)
        handle = np.array([[18, 9], [50, 9], [52, 26]], dtype=np.int32)
        cv2.polylines(c, [handle], isClosed=False, color=255, thickness=t, lineType=cv2.LINE_AA)
        dot_cy = 41
    else:
        body = np.array([[7, 48], [56, 48], [53, 28], [26, 28], [13, 38]], dtype=np.int32)
        cv2.polylines(c, [body], isClosed=True, color=255, thickness=t, lineType=cv2.LINE_AA)
        handle = np.array([[22, 16], [50, 16], [53, 28]], dtype=np.int32)
        cv2.polylines(c, [handle], isClosed=False, color=255, thickness=t, lineType=cv2.LINE_AA)
        dot_cy = 39
    if dots > 0:
        _draw_dots(c, dots, cy=dot_cy, r=3 if t >= 3 else 2)
    if cross:
        _draw_cross(c, 8, 12, 56, 55, t=t)
    return normalize_icon_patch(c, SIZE)


def _make_dry_clean(letter: str | None = None, cross: bool = False, wide_x: bool = False, t: int = 3) -> np.ndarray:
    c = _blank()
    if wide_x and cross:
        # Lingkaran kompak di dalam silang X lebar (umum pada label cetak tipis)
        cv2.circle(c, (32, 32), 15, 255, t, lineType=cv2.LINE_AA)
        _draw_cross(c, 7, 7, 57, 57, t=t)
    else:
        r = 21 if cross else 23
        cv2.circle(c, (32, 32), r, 255, t, lineType=cv2.LINE_AA)
        if letter:
            _draw_text_center(c, letter, cy=33, scale=0.65, t=2)
        if cross:
            _draw_cross(c, 7, 7, 57, 57, t=t)
    return normalize_icon_patch(c, SIZE)


CATALOG = [
    # --- Wash ---
    {"code": "wash_30", "label": "Machine Wash Cold", "family": "wash", "underlines": 0, "dots": 0, "has_cross": False, "temp": "30"},
    {"code": "wash_30_delicate", "label": "Machine Wash Cold Delicate", "family": "wash", "underlines": 1, "dots": 0, "has_cross": False, "temp": "30"},
    {"code": "wash_30_very_delicate", "label": "Machine Wash Cold Very Delicate", "family": "wash", "underlines": 2, "dots": 0, "has_cross": False, "temp": "30"},
    {"code": "wash_40", "label": "Machine Wash Warm", "family": "wash", "underlines": 0, "dots": 0, "has_cross": False, "temp": "40"},
    {"code": "wash_40_delicate", "label": "Machine Wash Warm Delicate", "family": "wash", "underlines": 1, "dots": 0, "has_cross": False, "temp": "40"},
    {"code": "wash_60", "label": "Machine Wash Hot", "family": "wash", "underlines": 0, "dots": 0, "has_cross": False, "temp": "60"},
    {"code": "wash_normal", "label": "Machine Wash", "family": "wash", "underlines": 0, "dots": 0, "has_cross": False, "temp": None},
    {"code": "hand_wash", "label": "Hand Wash", "family": "wash", "underlines": 0, "dots": 0, "has_cross": False, "temp": None},
    {"code": "do_not_wash", "label": "Do Not Wash", "family": "wash", "underlines": 0, "dots": 0, "has_cross": True, "temp": None},
    # --- Bleach ---
    {"code": "bleach_allowed", "label": "Bleach Allowed", "family": "bleach", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "non_chlorine_bleach", "label": "Non-Chlorine Bleach Only", "family": "bleach", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "no_bleach", "label": "Do Not Bleach", "family": "bleach", "underlines": 0, "dots": 0, "has_cross": True},
    # --- Dry ---
    {"code": "tumble_dry_normal", "label": "Tumble Dry Normal", "family": "tumble_dry", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "tumble_dry_low", "label": "Tumble Dry Low", "family": "tumble_dry", "underlines": 0, "dots": 1, "has_cross": False},
    {"code": "tumble_dry_medium", "label": "Tumble Dry Medium", "family": "tumble_dry", "underlines": 0, "dots": 2, "has_cross": False},
    {"code": "tumble_dry_high", "label": "Tumble Dry High", "family": "tumble_dry", "underlines": 0, "dots": 3, "has_cross": False},
    {"code": "do_not_tumble_dry", "label": "Do Not Tumble Dry", "family": "tumble_dry", "underlines": 0, "dots": 0, "has_cross": True},
    {"code": "line_dry", "label": "Line Dry", "family": "natural_dry", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "drip_dry", "label": "Drip Dry", "family": "natural_dry", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "dry_flat", "label": "Dry Flat", "family": "natural_dry", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "dry_in_shade", "label": "Dry In Shade", "family": "natural_dry", "underlines": 0, "dots": 0, "has_cross": False},
    # --- Iron ---
    {"code": "iron", "label": "Iron", "family": "iron", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "cool_iron", "label": "Cool Iron", "family": "iron", "underlines": 0, "dots": 1, "has_cross": False},
    {"code": "warm_iron", "label": "Warm Iron", "family": "iron", "underlines": 0, "dots": 2, "has_cross": False},
    {"code": "hot_iron", "label": "Hot Iron", "family": "iron", "underlines": 0, "dots": 3, "has_cross": False},
    {"code": "no_iron", "label": "Do Not Iron", "family": "iron", "underlines": 0, "dots": 0, "has_cross": True},
    # --- Dry Clean ---
    {"code": "dry_clean", "label": "Dry Clean", "family": "dry_clean", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "dry_clean_p", "label": "Dry Clean (PCE)", "family": "dry_clean", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "dry_clean_f", "label": "Dry Clean (Petroleum)", "family": "dry_clean", "underlines": 0, "dots": 0, "has_cross": False},
    {"code": "no_dry_clean", "label": "Do Not Dry Clean", "family": "dry_clean", "underlines": 0, "dots": 0, "has_cross": True},
]


def _render_by_code(code: str) -> np.ndarray:
    mapping = {
        "wash_30": lambda: _make_wash("30", 0, False),
        "wash_30_delicate": lambda: _make_wash("30", 1, False),
        "wash_30_very_delicate": lambda: _make_wash("30", 2, False),
        "wash_40": lambda: _make_wash("40", 0, False),
        "wash_40_delicate": lambda: _make_wash("40", 1, False),
        "wash_60": lambda: _make_wash("60", 0, False),
        "wash_normal": lambda: _make_wash(None, 0, False),
        "hand_wash": _make_hand_wash,
        "do_not_wash": lambda: _make_wash(None, 0, True),
        "bleach_allowed": lambda: _make_bleach("allow"),
        "non_chlorine_bleach": lambda: _make_bleach("non_chlorine"),
        "no_bleach": lambda: _make_bleach("no"),
        "tumble_dry_normal": lambda: _make_tumble_dry(0, False),
        "tumble_dry_low": lambda: _make_tumble_dry(1, False),
        "tumble_dry_medium": lambda: _make_tumble_dry(2, False),
        "tumble_dry_high": lambda: _make_tumble_dry(3, False),
        "do_not_tumble_dry": lambda: _make_tumble_dry(0, True),
        "line_dry": lambda: _make_natural_dry("line"),
        "drip_dry": lambda: _make_natural_dry("drip"),
        "dry_flat": lambda: _make_natural_dry("flat"),
        "dry_in_shade": lambda: _make_natural_dry("shade"),
        "iron": lambda: _make_iron(0, False),
        "cool_iron": lambda: _make_iron(1, False),
        "warm_iron": lambda: _make_iron(2, False),
        "hot_iron": lambda: _make_iron(3, False),
        "no_iron": lambda: _make_iron(0, True),
        "dry_clean": lambda: _make_dry_clean(None, False),
        "dry_clean_p": lambda: _make_dry_clean("P", False),
        "dry_clean_f": lambda: _make_dry_clean("F", False),
        "no_dry_clean": lambda: _make_dry_clean(None, True),
    }
    return mapping[code]()


VARIANTS: dict[str, np.ndarray] = {}


def _build_variants() -> dict[str, np.ndarray]:
    """Bangun varian proporsi/ketebalan garis agar tahan perbedaan gaya cetak brand."""
    return {
        "wash_30__thin": _make_wash("30", 0, False, t=2),
        "wash_30_delicate__thin": _make_wash("30", 1, False, t=2),
        "wash_30_delicate__tight": _make_wash("30", 1, False, t=3, tight_underline=True),
        "wash_30_delicate__thin_tight": _make_wash("30", 1, False, t=2, tight_underline=True),
        "wash_30_very_delicate__thin": _make_wash("30", 2, False, t=2),
        "wash_40__thin": _make_wash("40", 0, False, t=2),
        "wash_40_delicate__thin": _make_wash("40", 1, False, t=2),
        "wash_40_delicate__tight": _make_wash("40", 1, False, t=3, tight_underline=True),
        "wash_60__thin": _make_wash("60", 0, False, t=2),
        "wash_normal__thin": _make_wash(None, 0, False, t=2),
        "do_not_wash__widex": _make_wash(None, 0, True, t=2),
        "bleach_allowed__thin": _make_bleach("allow", wide_x=False, t=2),
        "non_chlorine_bleach__thin": _make_bleach("non_chlorine", wide_x=False, t=2),
        "no_bleach__widex": _make_bleach("no", wide_x=True, t=2),
        "tumble_dry_normal__thin": _make_tumble_dry(0, False, t=2),
        "tumble_dry_low__thin": _make_tumble_dry(1, False, t=2),
        "tumble_dry_medium__thin": _make_tumble_dry(2, False, t=2),
        "tumble_dry_high__thin": _make_tumble_dry(3, False, t=2),
        "tumble_dry_normal__inset": _make_tumble_dry(0, False, inset=True),
        "tumble_dry_low__inset": _make_tumble_dry(1, False, inset=True),
        "tumble_dry_medium__inset": _make_tumble_dry(2, False, inset=True),
        "tumble_dry_high__inset": _make_tumble_dry(3, False, inset=True),
        "do_not_tumble_dry__widex": _make_tumble_dry(0, True, wide_x=True, t=2),
        "iron__flat": _make_iron(0, False, tall=False, t=2),
        "cool_iron__flat": _make_iron(1, False, tall=False, t=2),
        "warm_iron__flat": _make_iron(2, False, tall=False, t=2),
        "hot_iron__flat": _make_iron(3, False, tall=False, t=2),
        "no_iron__flat": _make_iron(0, True, tall=False, t=2),
        "dry_clean__thin": _make_dry_clean(None, False, t=2),
        "dry_clean_p__thin": _make_dry_clean("P", False, t=2),
        "dry_clean_f__thin": _make_dry_clean("F", False, t=2),
        "no_dry_clean__widex": _make_dry_clean(None, True, wide_x=True, t=2),
    }


def build_all(out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for entry in CATALOG:
        code = entry["code"]
        fname = f"{code}.png"
        img = _render_by_code(code)
        cv2.imwrite(str(out_dir / fname), img)
        item = dict(entry)
        item["file"] = fname
        items.append(item)
    for vname, vimg in _build_variants().items():
        cv2.imwrite(str(out_dir / f"{vname}.png"), vimg)
    payload = {"version": "1.0", "standard": "ISO-3758", "size": SIZE, "symbols": items}
    (out_dir / "catalog.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = build_all()
    print(f"Generated {len(res['symbols'])} ISO 3758 templates in {OUT_DIR}")
