"""
app/vision/icon_classifier.py — Klasifikasi Simbol Perawatan ISO 3758 Offline (Fase 2B / Opsi A).

Mencocokkan patch biner `64x64` hasil `icon_detector.py` ke kamus template ISO 3758
di `app/vision/icon_templates/` dengan:
1. Alignment-tolerant template matching (`TM_CCOEFF_NORMED` ±3 px + soft-IoU).
2. Disambiguasi fitur detail halus (*fine-grained*):
   - Jumlah garis bawah bak cuci (`0` = normal, `1` = delicate, `2` = very delicate)
   - Jumlah titik internal pada setrika & pengering (`0`, `1`, `2`, `3`)
   - Keberadaan silang diagonal `X` (`Do Not ...`)
   - Petunjuk angka suhu OCR di dalam bak cuci (mis. `"30"`, `"40"`, `"60"`)
3. Format output terstandar untuk user:
   `[Machine Wash Cold Delicate, Do Not Bleach, Tumble Dry Low, Cool Iron, Do Not Dry Clean]`
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.vision.icon_detector import decode_patch_b64, detect_icons

_CATALOG_LOCK = threading.RLock()
_CATALOG_CACHE: dict[str, list[dict[str, Any]]] = {}


def _load_classifier_config() -> tuple[bool, float, Path]:
    try:
        from app import config as _cfg

        enabled = bool(getattr(_cfg, "ICON_CLASSIFY_ENABLED", True))
        threshold = float(getattr(_cfg, "ICON_CLASSIFY_THRESHOLD", 0.72) or 0.72)
        tdir = Path(getattr(_cfg, "ICON_TEMPLATE_DIR", Path(__file__).resolve().parent / "icon_templates"))
        return enabled, threshold, tdir
    except Exception:
        return True, 0.72, Path(__file__).resolve().parent / "icon_templates"


def _prep_blur(mask: np.ndarray, ksize: int = 5, sigma: float = 1.1) -> np.ndarray:
    return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (ksize, ksize), sigma)


def _load_catalog(template_dir: Path | None = None) -> list[dict[str, Any]]:
    _, _, cfg_dir = _load_classifier_config()
    tdir = (template_dir or cfg_dir).resolve()
    key = str(tdir)

    with _CATALOG_LOCK:
        if key in _CATALOG_CACHE:
            return _CATALOG_CACHE[key]

        cat_file = tdir / "catalog.json"
        if not cat_file.is_file():
            _CATALOG_CACHE[key] = []
            return []

        raw = json.loads(cat_file.read_text(encoding="utf-8"))
        entries: list[dict[str, Any]] = []
        dil_k = np.ones((3, 3), np.uint8)

        for sym in raw.get("symbols") or []:
            code = str(sym.get("code", "")).strip()
            fname = str(sym.get("file", f"{code}.png")).strip()
            if not code:
                continue

            # Muat file utama + varian opsional `<code*>__*.png` tanpa ubah kode
            candidate_files = [tdir / fname]
            candidate_files.extend(sorted(tdir.glob(f"{code}__*.png")))

            for fpath in candidate_files:
                if not fpath.is_file():
                    continue
                img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
                if img is None or img.size == 0:
                    continue
                if img.shape != (64, 64):
                    img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
                bin_mask = (img > 127).astype(np.uint8)
                blur_64 = _prep_blur(bin_mask * 255)
                blur_32 = cv2.resize(blur_64, (32, 32), interpolation=cv2.INTER_AREA)
                sharp_64 = _prep_blur(bin_mask * 255, ksize=3, sigma=0.7)
                entries.append(
                    {
                        "code": code,
                        "label": str(sym.get("label", code)),
                        "family": str(sym.get("family", "")),
                        "underlines": int(sym.get("underlines", 0) or 0),
                        "dots": int(sym.get("dots", 0) or 0),
                        "has_cross": bool(sym.get("has_cross", False)),
                        "temp": sym.get("temp"),
                        "bin": bin_mask,
                        "dil": cv2.dilate(bin_mask, dil_k),
                        "blur": blur_64,
                        "blur32": blur_32,
                        "sharp": sharp_64,
                        "ink_sum": float(bin_mask.sum()),
                    }
                )

        _CATALOG_CACHE[key] = entries
        return entries


def reset_template_cache() -> None:
    """Bersihkan cache kamus template (berguna saat pengujian atau reload template baru)."""
    with _CATALOG_LOCK:
        _CATALOG_CACHE.clear()


def _count_underline_bars(patch_64: np.ndarray) -> int:
    """
    Hitung jumlah garis horizontal delicate (`0`, `1`, `2`) di sepertiga bawah simbol.
    """
    bin_m = (patch_64 > 127).astype(np.uint8)
    # 1. Cek komponen horizontal terpisah di bawah y=40
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    cc_bars = 0
    for lbl in range(1, num_lbl):
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if y >= 38 and bw >= 18 and bh <= 9 and (bw / float(max(bh, 1))) >= 2.5:
            cc_bars += 1

    # 2. Fallback proyeksi baris di bawah (untuk garis tipis di bawah jeda putih)
    row_counts = bin_m[:, 10:54].sum(axis=1)
    proj_bars = 0
    in_bar = False
    saw_gap = False
    for y in range(34, 63):
        val = int(row_counts[y])
        if val <= 5:
            if in_bar:
                in_bar = False
            saw_gap = True
        elif val >= 16 and saw_gap:
            if not in_bar:
                proj_bars += 1
                in_bar = True

    return min(2, max(cc_bars, proj_bars))


def _count_interior_dots(patch_64: np.ndarray) -> int:
    """Hitung jumlah titik padat terisolasi di bagian tengah (setrika / pengering)."""
    bin_m = (patch_64 > 127).astype(np.uint8)
    total_ink = max(1, int(bin_m.sum()))
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    dots = 0
    for lbl in range(1, num_lbl):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if x < 10 or (x + bw) > 54 or y < 16 or (y + bh) > 54:
            continue
        if 4 <= area <= 95 and bw <= 14 and bh <= 14 and area < total_ink * 0.14:
            aspect = bw / float(max(bh, 1))
            if 0.45 <= aspect <= 2.2:
                dots += 1
    return min(3, dots)


def _is_center_hollow(patch_64: np.ndarray) -> bool:
    """True jika bagian dalam tengah simbol kosong (mis. `Bleach Allowed` atau `Dry Clean` tanpa isi/X)."""
    bin_m = (patch_64 > 127).astype(np.uint8)
    return float(bin_m[30:44, 26:38].mean()) < 0.045


def _has_outer_square(patch_64: np.ndarray) -> bool:
    """
    Bedakan simbol bingkai persegi (`tumble_dry` / `natural_dry`) dari lingkaran (`dry_clean`)
    berdasarkan kontinyuitas dinding vertikal lurus di tepi paling kiri & kanan.
    """
    bin_m = (patch_64 > 127).astype(np.uint8)
    ys, xs = np.where(bin_m > 0)
    if ys.size < 20:
        return False
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    if (y1 - y0) < 20 or (x1 - x0) < 20:
        return False
    pad_y = max(3, (y1 - y0) // 8)
    ya = y0 + pad_y
    yb = y1 - pad_y
    if yb <= ya:
        return False
    left_strip = bin_m[ya:yb, x0 : min(64, x0 + 4)].any(axis=1)
    right_strip = bin_m[ya:yb, max(0, x1 - 3) : x1 + 1].any(axis=1)
    return float(left_strip.mean()) >= 0.78 and float(right_strip.mean()) >= 0.78


def _extract_symbol_features(patch_64: np.ndarray, inner_text: str | None = None) -> dict[str, Any]:
    inner_temp = None
    if inner_text:
        digits = "".join(ch for ch in str(inner_text) if ch.isdigit())
        if digits in {"30", "40", "50", "60", "70", "95"}:
            inner_temp = digits
    return {
        "inner_temp": inner_temp,
        "underlines": _count_underline_bars(patch_64),
        "dots": _count_interior_dots(patch_64),
        "center_hollow": _is_center_hollow(patch_64),
        "has_square": _has_outer_square(patch_64),
    }


def _match_template_score(
    q_bin: np.ndarray,
    q_dil: np.ndarray,
    q_blur_pad: np.ndarray,
    q_ink_sum: float,
    tmpl: dict[str, Any],
) -> float:
    res = cv2.matchTemplate(q_blur_pad, tmpl["blur"], cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    dx = max_loc[0] - 3
    dy = max_loc[1] - 3

    if dx == 0 and dy == 0:
        q_aligned = q_bin
        q_dil_aligned = q_dil
    else:
        mat = np.float32([[1, 0, -dx], [0, 1, -dy]])
        q_aligned = cv2.warpAffine(q_bin, mat, (64, 64))
        q_dil_aligned = cv2.warpAffine(q_dil, mat, (64, 64))

    inter1 = float(np.logical_and(q_aligned > 0, tmpl["dil"] > 0).sum())
    inter2 = float(np.logical_and(tmpl["bin"] > 0, q_dil_aligned > 0).sum())
    soft_iou = (inter1 + inter2) / max(q_ink_sum + tmpl["ink_sum"], 1.0)

    return 0.55 * max(0.0, float(max_val)) + 0.45 * soft_iou


def classify_icon_patch(
    patch_64: np.ndarray,
    inner_text: str | None = None,
    threshold: float | None = None,
    template_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Klasifikasikan 1 patch biner ikon `64x64` ke kamus ISO 3758.

    Return:
      {"code": str, "label": str, "confidence": float, "raw_score": float}
    """
    _, cfg_th, cfg_dir = _load_classifier_config()
    th = float(threshold if threshold is not None else cfg_th)
    catalog = _load_catalog(template_dir or cfg_dir)
    if not catalog or patch_64 is None or patch_64.size == 0:
        return {"code": "unknown", "label": "Unknown Symbol", "confidence": 0.0, "raw_score": 0.0}

    q_bin = (patch_64 > 127).astype(np.uint8)
    q_ink_sum = float(q_bin.sum())
    if q_ink_sum < 10.0:
        return {"code": "unknown", "label": "Unknown Symbol", "confidence": 0.0, "raw_score": 0.0}

    q_dil = cv2.dilate(q_bin, np.ones((3, 3), np.uint8))
    q_blur = _prep_blur(q_bin * 255)
    q_sharp = _prep_blur(q_bin * 255, ksize=3, sigma=0.7)
    q_blur32 = cv2.resize(q_blur, (32, 32), interpolation=cv2.INTER_AREA)
    q_blur32_pad = cv2.copyMakeBorder(q_blur32, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0.0)
    q_blur_pad = cv2.copyMakeBorder(q_blur, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0.0)
    # Zona interior angka suhu pada bak cuci (untuk bedakan 30 vs 40 vs 60 saat OCR inner_text kosong)
    q_wash_roi = q_sharp[14:40, 17:47]
    q_wash_roi_pad = cv2.copyMakeBorder(q_wash_roi, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0.0)

    feats = _extract_symbol_features(patch_64, inner_text=inner_text)

    # Tahap cepat 32x32 untuk saring ke top-16 kandidat (termasuk varian) sebelum match 64x64 penuh
    prelim: list[tuple[float, dict[str, Any]]] = []
    for tmpl in catalog:
        r32 = cv2.matchTemplate(q_blur32_pad, tmpl["blur32"], cv2.TM_CCOEFF_NORMED)
        _, s32, _, _ = cv2.minMaxLoc(r32)
        prelim.append((float(s32), tmpl))
    prelim.sort(key=lambda x: x[0], reverse=True)
    candidates = [t for _, t in prelim[:16]]

    best_entry: dict[str, Any] | None = None
    best_adj = -1.0
    best_raw = 0.0

    for tmpl in candidates:
        raw_sc = _match_template_score(q_bin, q_dil, q_blur_pad, q_ink_sum, tmpl)
        adj = raw_sc

        fam = tmpl["family"]
        # Disambiguasi 1: petunjuk angka suhu di dalam bak cuci
        if feats["inner_temp"] is not None:
            if fam == "wash" and tmpl.get("temp") == feats["inner_temp"]:
                adj += 0.12
            elif fam == "wash" and tmpl.get("temp") is not None:
                adj -= 0.12
            elif fam != "wash":
                adj -= 0.15
        elif fam == "wash" and tmpl.get("temp") is not None and not tmpl["has_cross"]:
            # Cocokkan zona angka suhu tajam agar '30' tidak tertukar '40'/'60'
            t_roi = tmpl["sharp"][14:40, 17:47]
            if t_roi.std() > 0.01 and q_wash_roi.std() > 0.01:
                r_temp = cv2.matchTemplate(q_wash_roi_pad, t_roi, cv2.TM_CCOEFF_NORMED)
                _, sc_temp, _, _ = cv2.minMaxLoc(r_temp)
                adj += 0.14 * max(0.0, float(sc_temp))

        # Disambiguasi 2: garis bawah delicate pada bak cuci
        if fam == "wash" and not tmpl["has_cross"]:
            if feats["underlines"] == tmpl["underlines"]:
                adj += 0.08
            else:
                adj -= 0.14

        # Disambiguasi 3: titik internal pada setrika & pengering
        if fam in ("iron", "tumble_dry") and not tmpl["has_cross"]:
            if feats["dots"] == tmpl["dots"]:
                adj += 0.08
            else:
                adj -= 0.14

        # Disambiguasi 4: simbol kosong di tengah (bleach_allowed / dry_clean) vs berisi (P/F/garis/X)
        if fam in ("bleach", "dry_clean"):
            is_empty_tmpl = tmpl["code"] in ("bleach_allowed", "dry_clean")
            if feats["center_hollow"] and not is_empty_tmpl:
                adj -= 0.14
            elif not feats["center_hollow"] and is_empty_tmpl:
                adj -= 0.12

        # Disambiguasi 5: bingkai persegi (tumble/natural dry) vs lingkaran (dry clean)
        if fam in ("tumble_dry", "natural_dry"):
            adj += 0.06 if feats["has_square"] else -0.14
        elif fam == "dry_clean":
            adj += 0.06 if not feats["has_square"] else -0.14

        if adj > best_adj:
            best_adj = adj
            best_raw = raw_sc
            best_entry = tmpl

    conf = round(min(1.0, max(0.0, best_adj)), 4)
    raw_out = round(min(1.0, max(0.0, best_raw)), 4)

    if best_entry is None or max(best_raw, conf) < th:
        return {
            "code": "unknown",
            "label": "Unknown Symbol",
            "confidence": conf,
            "raw_score": raw_out,
        }

    return {
        "code": best_entry["code"],
        "label": best_entry["label"],
        "confidence": conf,
        "raw_score": raw_out,
    }


def format_icon_labels(labels: list[str] | None) -> str:
    """
    Format daftar label simbol menjadi string:
    `[Machine Wash Cold Delicate, Do Not Bleach, Tumble Dry Low, ...]`
    """
    clean = [str(x).strip() for x in (labels or []) if str(x).strip()]
    if not clean:
        return "[]"
    return "[" + ", ".join(clean) + "]"


def classify_icons(
    detected: dict[str, Any],
    threshold: float | None = None,
    template_dir: Path | None = None,
    keep_patches: bool = False,
) -> dict[str, Any]:
    """
    Klasifikasikan seluruh ikon pada output `detect_icons(...)` dan tambahkan
    `labels` serta `formatted_text`.
    """
    enabled, cfg_th, cfg_dir = _load_classifier_config()
    icons_in = list((detected or {}).get("icons") or [])
    out_icons: list[dict[str, Any]] = []
    labels: list[str] = []

    for ic in icons_in:
        item = dict(ic)
        patch = item.pop("patch", None) if not keep_patches else item.get("patch")
        if enabled:
            p64 = patch if isinstance(patch, np.ndarray) else decode_patch_b64(str(item.get("patch_b64", "")))
            pred = classify_icon_patch(
                p64,
                inner_text=item.get("inner_text"),
                threshold=threshold if threshold is not None else cfg_th,
                template_dir=template_dir or cfg_dir,
            )
            item["code"] = pred["code"]
            item["label"] = pred["label"]
            item["confidence"] = pred["confidence"]
            labels.append(pred["label"])
        out_icons.append(item)

    return {
        "icon_count": len(out_icons),
        "icons": out_icons,
        "icon_boxes": [ic["box"] for ic in out_icons],
        "labels": labels,
        "formatted_text": format_icon_labels(labels),
    }


def detect_and_classify_icons(
    image: np.ndarray,
    ocr_rows: list[dict[str, Any]] | None = None,
    ocr_boxes: list[Any] | None = None,
    min_area_px: int | None = None,
    classify_threshold: float | None = None,
    template_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Entry point gabungan Fase 2A + 2B: deteksi region ikon lalu klasifikasi ISO 3758.
    Output sepenuhnya JSON-serializable (`icon_summary`).
    """
    detected = detect_icons(
        image,
        ocr_rows=ocr_rows,
        ocr_boxes=ocr_boxes,
        min_area_px=min_area_px,
        include_patches=True,
    )
    return classify_icons(
        detected,
        threshold=classify_threshold,
        template_dir=template_dir,
        keep_patches=False,
    )
