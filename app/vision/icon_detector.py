"""
app/vision/icon_detector.py — Deteksi & Ekstraksi Region Icon / Care Symbols (Fase 2A).

Menggunakan pendekatan Residual Region Detection (100% offline, CPU OpenCV):
1. Isolasi area kain label (abaikan tepi latar meja gelap) & kompensasi pencahayaan
   lokal dengan thresholding anti bleed-through kain satin.
2. Smart Text Box Masking: tutup kotak teks hasil RapidOCR, namun pertahankan
   angka suhu pendek di dalam simbol (mis. `30`, `40`) serta deteksi OCR ber-skor
   rendah yang keliru membaca deretan ikon (mis. `"1X08"`).
3. Penyaringan garis pemisah horizontal, garis tepi lipatan, dan baris garis
   potong (`- - - ✂ -`).
4. Penggabungan sub-komponen dalam satu ikon (mis. bak cuci + `30` + garis bawah
   delicate, atau setrika + titik internal), lalu normalisasi patch `64x64`.
5. Komparasi visual Reference vs Check berbasis patch `64x64` (toleran geser ±3 px).
"""

from __future__ import annotations

import base64
import re
from typing import Any

import cv2
import numpy as np

# Angka suhu pencucian di dalam ikon (jangan ikut di-mask sebagai teks biasa)
_TEMP_TOKEN_RE = re.compile(r"^\d{2,3}[°ºC]?$", re.IGNORECASE)
_LETTERS_RE = re.compile(r"[A-Za-zÀ-ÿ\u0400-\u04FF\u0370-\u03FF\u0600-\u06FF]+")

_PATCH_SIZE = 64
_PATCH_INNER = 54


def _load_icon_config() -> tuple[bool, int, float]:
    try:
        from app import config as _cfg

        enabled = bool(getattr(_cfg, "ICON_DETECT_ENABLED", True))
        min_area = int(getattr(_cfg, "ICON_MIN_AREA_PX", 180) or 180)
        sim_th = float(getattr(_cfg, "ICON_SIMILARITY_THRESHOLD", 0.82) or 0.82)
        return enabled, min_area, sim_th
    except Exception:
        return True, 180, 0.82


def _to_gray(image: np.ndarray) -> np.ndarray | None:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return None


def _extract_fabric_and_ink(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Ekstrak `(ink_mask, fabric_mask)` tahan bleed-through & tahan latar meja gelap.
    """
    h, w = gray.shape[:2]
    # Estimasi kecerahan kain dari bagian tengah agar pinggiran meja tidak mendominasi
    cx0, cx1 = int(w * 0.15), max(int(w * 0.15) + 1, int(w * 0.85))
    center_slice = gray[:, cx0:cx1] if (cx1 - cx0) >= 8 else gray
    bg_luma = float(np.percentile(center_slice, 82))

    # Estimasi area kain & latar lokal pada resolusi 1/4 agar cepat (~1-2 ms)
    sw = max(16, w // 4)
    sh = max(16, h // 4)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)

    fabric_thresh = max(95.0, bg_luma - 68.0)
    bright_small = (small >= fabric_thresh).astype(np.uint8)
    bright_small = cv2.morphologyEx(bright_small, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    fabric_mask = np.ones((h, w), dtype=np.uint8)
    if float(bright_small.mean()) < 0.97:
        contours, _ = cv2.findContours(bright_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 0.20 * float(sw * sh):
                tmp_small = np.zeros((sh, sw), dtype=np.uint8)
                cv2.drawContours(tmp_small, [largest], -1, 1, thickness=cv2.FILLED)
                tmp_small = cv2.erode(tmp_small, np.ones((3, 3), np.uint8), iterations=1)
                fabric_mask = cv2.resize(tmp_small, (w, h), interpolation=cv2.INTER_NEAREST)

    local_small = cv2.dilate(small, np.ones((9, 9), np.uint8))
    local_small = cv2.GaussianBlur(local_small, (9, 9), 0)
    local_bg = cv2.resize(local_small, (w, h), interpolation=cv2.INTER_LINEAR)

    diff = np.clip(local_bg.astype(np.float32) - gray.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    diff = diff * fabric_mask

    max_diff = int(diff.max())
    if max_diff < 42:
        return np.zeros((h, w), dtype=np.uint8), fabric_mask

    strong_vals = diff[diff >= 18]
    if strong_vals.size >= 32:
        otsu_th, _ = cv2.threshold(strong_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = max(44.0, min(float(otsu_th) * 0.90, float(max_diff) * 0.65))
    else:
        th = max(44.0, float(max_diff) * 0.55)

    ink_mask = ((diff >= th) & (fabric_mask > 0)).astype(np.uint8)
    return ink_mask, fabric_mask


def _quad_text_height(pts: np.ndarray, aabb_h: float) -> float:
    """Estimasi tinggi baris teks tegak lurus dari quad OCR agar kemiringan tidak menggelembungkan h."""
    if pts.shape[0] != 4:
        return aabb_h
    e01 = float(np.linalg.norm(pts[1] - pts[0]))
    e12 = float(np.linalg.norm(pts[2] - pts[1]))
    e23 = float(np.linalg.norm(pts[3] - pts[2]))
    e30 = float(np.linalg.norm(pts[0] - pts[3]))
    horiz_span = 0.5 * (e01 + e23)
    vert_span = 0.5 * (e12 + e30)
    if horiz_span > 1.0 and vert_span > 1.0:
        est = min(vert_span, horiz_span) if vert_span > horiz_span * 1.6 else vert_span
        return max(1.0, min(aabb_h, est))
    return aabb_h


def _normalize_ocr_entries(
    ocr_rows: list[dict[str, Any]] | None,
    ocr_boxes: list[Any] | None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if ocr_rows:
        for r in ocr_rows:
            if not isinstance(r, dict) or not r.get("box"):
                continue
            pts = np.asarray(r["box"], dtype=np.float32)
            if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
                continue
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            aabb_h = max(1.0, y1 - y0)
            score = r.get("rec_score")
            if score is None:
                score = r.get("score")
            entries.append(
                {
                    "pts": pts,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "w": max(1.0, x1 - x0),
                    "h": aabb_h,
                    "text_h": _quad_text_height(pts, aabb_h),
                    "text": str(r.get("text") or "").strip(),
                    "score": float(score) if score is not None else 1.0,
                }
            )
    elif ocr_boxes:
        for b in ocr_boxes:
            pts = np.asarray(b, dtype=np.float32)
            if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
                continue
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            aabb_h = max(1.0, y1 - y0)
            entries.append(
                {
                    "pts": pts,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "w": max(1.0, x1 - x0),
                    "h": aabb_h,
                    "text_h": _quad_text_height(pts, aabb_h),
                    "text": "",
                    "score": 1.0,
                }
            )
    return entries


def _estimate_median_text_h(entries: list[dict[str, Any]], img_h: int) -> float:
    def _eh(e: dict[str, Any]) -> float:
        return float(e.get("text_h") or e["h"])

    heights = [
        _eh(e)
        for e in entries
        if 8.0 <= _eh(e) <= 0.15 * float(img_h)
        and (e["score"] >= 0.75 or len(e["text"]) >= 5)
    ]
    if not heights:
        heights = [_eh(e) for e in entries if 8.0 <= _eh(e) <= 0.15 * float(img_h)]
    if not heights:
        return 0.0
    return float(np.median(heights))


def _should_mask_ocr_entry(entry: dict[str, Any], median_text_h: float) -> bool:
    """
    Tentukan apakah box OCR adalah teks nyata yang harus ditutup.
    Pertahankan angka suhu di dalam bak cuci (`30`, `40`, ...) dan deteksi
    ber-skor rendah yang keliru mengelompokkan deretan simbol (mis. `"1X08"`).
    """
    txt = entry["text"]
    w = entry["w"]
    h = float(entry.get("text_h") or entry["h"])
    score = entry["score"]

    # 1. Angka suhu pencucian di dalam ikon (kotak ringkas berisi 2-3 digit)
    if txt and _TEMP_TOKEN_RE.match(txt) and w <= h * 2.0:
        if median_text_h <= 0.0 or h <= median_text_h * 1.45:
            return False

    # 2. Deteksi teks ber-skor rendah yang menyerupai deretan ikon
    if txt and not txt.endswith(":"):
        longest_alpha = max((len(m) for m in _LETTERS_RE.findall(txt)), default=0)
        is_tall = median_text_h > 0.0 and h >= median_text_h * 1.28
        if score < 0.82 and is_tall and longest_alpha <= 4:
            return False
        if score < 0.62 and longest_alpha <= 2:
            return False

    return True


def _apply_smart_text_mask(
    ink_mask: np.ndarray,
    entries: list[dict[str, Any]],
    median_text_h: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Tutup box teks nyata pada `ink_mask`, kembalikan `(masked_ink, preserved_entries)`.
    """
    if not entries:
        return ink_mask, []

    h, w = ink_mask.shape[:2]
    masked = ink_mask.copy()
    preserved: list[dict[str, Any]] = []
    pad = max(3, int(round((median_text_h if median_text_h > 0 else 36.0) * 0.08)))

    for e in entries:
        if not _should_mask_ocr_entry(e, median_text_h):
            preserved.append(e)
            continue

        pts = e["pts"].copy()
        cx = float(pts[:, 0].mean())
        cy = float(pts[:, 1].mean())
        # Perluas ringan terhadap pusat agar aksen/tanda baca di tepi ikut tertutup
        for k in range(len(pts)):
            pts[k, 0] += pad if pts[k, 0] >= cx else -pad
            pts[k, 1] += pad if pts[k, 1] >= cy else -pad
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        cv2.fillPoly(masked, [pts.astype(np.int32)], 0)

    return masked, preserved


def _is_adjacent_to_symbol_body(dash: dict[str, Any], symbol_bodies: list[dict[str, Any]], ref_h: float) -> bool:
    """True bila strip pendek berada tepat di bawah/atas/tumpang-tindih badan simbol besar (mis. garis delicate / alas setrika)."""
    v_tol = max(16.0, ref_h * 0.40)
    for sb in symbol_bodies:
        xo = max(0.0, min(dash["x1"], sb["x1"]) - max(dash["x0"], sb["x0"]))
        if xo < min(dash["w"], sb["w"]) * 0.35:
            continue
        if (sb["y0"] - 8.0) <= dash["cy"] <= (sb["y1"] + v_tol):
            return True
    return False


def _find_cut_line_bands(
    boxes: list[dict[str, Any]],
    img_w: int,
    ref_h: float,
) -> list[tuple[float, float]]:
    """
    Deteksi pita y dari garis potong `- - - - ✂ -` berdasarkan deretan strip horizontal pendek.
    Strip yang menempel langsung pada komponen simbol besar (garis bawah delicate / alas setrika)
    dikecualikan agar barisan ikon perawatan tidak ikut terhapus sebagai garis potong.
    """
    symbol_bodies = [
        b
        for b in boxes
        if b["h"] >= max(24.0, ref_h * 0.55)
        and (b["w"] * b["h"]) >= max(400.0, ref_h * ref_h * 0.30)
    ]
    dash_max_h = max(16.0, ref_h * 0.28)
    dash_max_w = max(40.0, img_w * 0.14)
    dashes = [
        b
        for b in boxes
        if b["h"] <= dash_max_h
        and b["w"] <= dash_max_w
        and (b["w"] / max(b["h"], 1.0)) >= 1.55
        and not _is_adjacent_to_symbol_body(b, symbol_bodies, ref_h)
    ]
    if len(dashes) < 3:
        return []

    dashes.sort(key=lambda d: d["cy"])
    bands: list[tuple[float, float]] = []
    band_tol = max(18.0, ref_h * 0.35)

    cluster: list[dict[str, Any]] = [dashes[0]]
    for d in dashes[1:]:
        if abs(d["cy"] - cluster[-1]["cy"]) <= band_tol:
            cluster.append(d)
        else:
            if len(cluster) >= 3:
                span = max(c["x1"] for c in cluster) - min(c["x0"] for c in cluster)
                if span >= img_w * 0.22:
                    y0 = min(c["y0"] for c in cluster) - max(22.0, ref_h * 0.45)
                    y1 = max(c["y1"] for c in cluster) + max(22.0, ref_h * 0.45)
                    bands.append((y0, y1))
            cluster = [d]

    if len(cluster) >= 3:
        span = max(c["x1"] for c in cluster) - min(c["x0"] for c in cluster)
        if span >= img_w * 0.22:
            y0 = min(c["y0"] for c in cluster) - max(22.0, ref_h * 0.45)
            y1 = max(c["y1"] for c in cluster) + max(22.0, ref_h * 0.45)
            bands.append((y0, y1))

    return bands


def _in_cut_band(cx: float, cy: float, bands: list[tuple[float, float]]) -> bool:
    for y0, y1 in bands:
        if y0 <= cy <= y1:
            return True
    return False


def _merge_symbol_components(
    raw_boxes: list[dict[str, Any]],
    ref_h: float,
) -> list[dict[str, Any]]:
    """
    Gabungkan sub-komponen yang merupakan bagian dari satu ikon yang sama:
    - Kontainmen (mis. `30` di dalam bak cuci, titik di dalam setrika/pengering)
    - Garis bawah delicate tepat di bawah bak cuci (1 atau 2 baris)
    - Fragmen vertikal terputus tipis pada satu simbol
    """
    if not raw_boxes:
        return []

    # Urutkan dari komponen terluas agar komponen induk lebih dulu menyerap anaknya
    comps = [dict(b) for b in sorted(raw_boxes, key=lambda b: b["w"] * b["h"], reverse=True)]

    def _x_overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
        return max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))

    def _union_into(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        x0 = min(a["x0"], b["x0"])
        y0 = min(a["y0"], b["y0"])
        x1 = max(a["x1"], b["x1"])
        y1 = max(a["y1"], b["y1"])
        return {
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "w": x1 - x0,
            "h": y1 - y0,
            "cx": 0.5 * (x0 + x1),
            "cy": 0.5 * (y0 + y1),
            "area": a["area"] + b["area"],
        }

    changed = True
    while changed and len(comps) > 1:
        changed = False
        # Proses dari yang terbesar; serap komponen yang jelas anak/pasangannya
        i = 0
        while i < len(comps):
            a = comps[i]
            merged_any = False
            j = 0
            while j < len(comps):
                if i == j:
                    j += 1
                    continue
                b = comps[j]
                area_b = max(1.0, b["w"] * b["h"])
                ix0 = max(a["x0"], b["x0"])
                iy0 = max(a["y0"], b["y0"])
                ix1 = min(a["x1"], b["x1"])
                iy1 = min(a["y1"], b["y1"])
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)

                # Aturan 1: Kontainmen / overlap tinggi (mis. '30' dalam bak cuci, titik dalam setrika)
                is_contained = (inter / area_b) >= 0.55

                # Aturan 2: Garis bawah delicate di bawah bak cuci (toleransi overlap vertikal ringan akibat kemiringan kamera)
                xo = _x_overlap(a, b)
                min_w = max(1.0, min(a["w"], b["w"]))
                v_gap = b["y0"] - a["y1"]
                is_delicate_bar = (
                    b["w"] / max(b["h"], 1.0) >= 2.2
                    and b["h"] <= max(18.0, a["h"] * 0.30)
                    and -max(6.0, a["h"] * 0.08) <= v_gap <= max(14.0, a["h"] * 0.45)
                    and b["y1"] > a["y1"] - max(2.0, b["h"] * 0.25)
                    and (xo / min_w) >= 0.50
                    and b["w"] <= a["w"] * 1.30
                )

                # Aturan 3: Fragmen terpisah tipis vertikal dalam 1 ikon
                ux0, uy0 = min(a["x0"], b["x0"]), min(a["y0"], b["y0"])
                ux1, uy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
                uw, uh = ux1 - ux0, uy1 - uy0
                v_gap_abs = max(0.0, max(a["y0"], b["y0"]) - min(a["y1"], b["y1"]))
                is_tight_fragment = (
                    (xo / min_w) >= 0.50
                    and v_gap_abs <= max(6.0, max(a["h"], b["h"]) * 0.18)
                    and (uw / max(uh, 1.0)) <= 2.0
                    and uh <= max(150.0, ref_h * 2.5 if ref_h > 0 else 150.0)
                )

                if is_contained or is_delicate_bar or is_tight_fragment:
                    a = _union_into(a, b)
                    comps[i] = a
                    comps.pop(j)
                    if j < i:
                        i -= 1
                    changed = True
                    merged_any = True
                    continue
                j += 1
            if not merged_any:
                i += 1
        comps.sort(key=lambda c: c["w"] * c["h"], reverse=True)

    return comps


def normalize_icon_patch(ink_crop: np.ndarray, size: int = _PATCH_SIZE) -> np.ndarray:
    """
    Normalisasi crop biner ikon (0/1 atau 0/255) ke kanvas `size x size` dengan
    margin seragam sambil mempertahankan rasio aspek.
    """
    if ink_crop is None or ink_crop.size == 0:
        return np.zeros((size, size), dtype=np.uint8)

    mask = (ink_crop > 0).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return np.zeros((size, size), dtype=np.uint8)

    tight = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    th, tw = tight.shape[:2]
    inner = max(8, size - 10)
    scale = min(float(inner) / float(max(th, 1)), float(inner) / float(max(tw, 1)))
    nw = max(1, int(round(tw * scale)))
    nh = max(1, int(round(th * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(tight, (nw, nh), interpolation=interp)
    _, resized = cv2.threshold(resized, 96, 255, cv2.THRESH_BINARY)

    canvas = np.zeros((size, size), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def encode_patch_b64(patch: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", patch)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_patch_b64(patch_b64: str) -> np.ndarray | None:
    if not patch_b64:
        return None
    try:
        raw = base64.b64decode(patch_b64.encode("ascii"))
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        return img
    except Exception:
        return None


def _sort_icons_reading_order(icons: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Kelompokkan per baris horizontal berdasarkan selisih vertikal berurutan, lalu urutkan kiri-ke-kanan."""
    if not icons:
        return []
    med_h = float(np.median([ic["box"][3] for ic in icons]))
    row_tol = max(20.0, med_h * 0.65)
    by_y = sorted(icons, key=lambda ic: ic["box"][1] + 0.5 * ic["box"][3])

    rows: list[list[dict[str, Any]]] = []
    cur_row: list[dict[str, Any]] = []
    row_anchor = 0.0
    for ic in by_y:
        cy = ic["box"][1] + 0.5 * ic["box"][3]
        if cur_row and (cy - row_anchor) > row_tol:
            rows.append(cur_row)
            cur_row = [ic]
            row_anchor = cy
        else:
            cur_row.append(ic)
            row_anchor = sum(x["box"][1] + 0.5 * x["box"][3] for x in cur_row) / float(len(cur_row))
    if cur_row:
        rows.append(cur_row)

    ordered: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda ic: ic["box"][0])
        ordered.extend(row)

    for idx, ic in enumerate(ordered):
        ic["index"] = idx
    return ordered


def _erase_long_horizontal_dividers(masked_ink: np.ndarray, img_w: int) -> np.ndarray:
    """
    Hapus garis pemisah horizontal/miring penuh (panjang >= 28% lebar label, sudut <= 8°)
    sebelum connected-components agar ujung silang simbol (mis. Do Not Dry Clean) yang
    menyentuh garis pembatas 1-2 px tidak ikut terserap dan terbuang bersama garisnya.
    """
    min_len = max(120, int(round(float(img_w) * 0.28)))
    lines = cv2.HoughLinesP(
        (masked_ink > 0).astype(np.uint8) * 255,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(60, int(min_len * 0.45)),
        minLineLength=min_len,
        maxLineGap=14,
    )
    if lines is None or len(lines) == 0:
        return masked_ink

    cleaned = masked_ink.copy()
    for seg in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = [int(v) for v in seg]
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dx < min_len:
            continue
        if (dy / float(max(dx, 1))) > 0.14:
            continue
        cv2.line(cleaned, (x1, y1), (x2, y2), 0, thickness=5)
    return cleaned


def detect_icons(
    image: np.ndarray,
    ocr_rows: list[dict[str, Any]] | None = None,
    ocr_boxes: list[Any] | None = None,
    min_area_px: int | None = None,
    include_patches: bool = False,
) -> dict[str, Any]:
    """
    Deteksi dan ekstrak kandidat region ikon/simbol perawatan pada gambar label.

    Args:
        image: Citra label BGR atau grayscale (`np.ndarray`).
        ocr_rows: Daftar baris hasil OCR (`[{"box": ..., "text": ..., "score": ...}]`).
        ocr_boxes: Alternatif daftar kotak OCR jika `ocr_rows` tidak tersedia.
        min_area_px: Luas minimum bounding-box kandidat (px²).
        include_patches: Jika True, sertakan numpy array `patch` (`64x64`) di tiap item
            (berguna untuk klasifikasi langsung tanpa decode base64 ulang; hapus
            sebelum serialisasi JSON).

    Return dict:
      {
        "icon_count": int,
        "icons": [...],
        "icon_boxes": [[x, y, w, h], ...],
      }
    """
    enabled, cfg_min_area, _ = _load_icon_config()
    if not enabled:
        return {"icon_count": 0, "icons": [], "icon_boxes": []}

    gray = _to_gray(image)
    if gray is None:
        return {"icon_count": 0, "icons": [], "icon_boxes": []}

    h, w = gray.shape[:2]
    if h < 24 or w < 24:
        return {"icon_count": 0, "icons": [], "icon_boxes": []}

    area_thresh = int(min_area_px if min_area_px is not None else cfg_min_area)

    ink_mask, _ = _extract_fabric_and_ink(gray)
    if int(ink_mask.sum()) == 0:
        return {"icon_count": 0, "icons": [], "icon_boxes": []}

    entries = _normalize_ocr_entries(ocr_rows, ocr_boxes)
    median_text_h = _estimate_median_text_h(entries, h)
    ref_h = median_text_h if median_text_h > 0 else max(24.0, float(w) * 0.055)

    masked_ink, preserved_entries = _apply_smart_text_mask(ink_mask, entries, median_text_h)
    masked_ink = _erase_long_horizontal_dividers(masked_ink, w)
    preserved_ids = {id(pe) for pe in preserved_entries}
    masked_entries = [
        e for e in entries if id(e) not in preserved_ids and len(e["text"]) >= 3 and e["score"] >= 0.72
    ]

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(masked_ink, connectivity=8)
    raw_comps: list[dict[str, Any]] = []

    divider_min_w = max(60.0, float(w) * 0.24)
    divider_max_h = max(16.0, ref_h * 0.34)

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])

        # Buang garis pemisah horizontal/miring penuh sebelum penggabungan (agar tidak menelan garis delicate)
        est_thickness = float(area) / float(max(bw, 1))
        est_fill = float(area) / float(max(bw * bh, 1))
        if bw >= divider_min_w and (
            (bh <= divider_max_h and (bw / max(bh, 1)) >= 7.0)
            or (est_thickness <= max(10.0, ref_h * 0.26) and est_fill <= 0.35 and bw >= max(80.0, float(w) * 0.26))
        ):
            continue
        # Buang garis batas pinggir lipatan atas/bawah
        cy = float(centroids[lbl][1])
        if (cy < 0.045 * h or cy > 0.96 * h) and (bw / max(bh, 1) >= 2.8 or bh <= max(12.0, ref_h * 0.26)):
            continue
        # Buang bintik noise super-kecil (mis. halftone bleed-through)
        if area < 8:
            continue

        raw_comps.append(
            {
                "x0": float(x),
                "y0": float(y),
                "x1": float(x + bw),
                "y1": float(y + bh),
                "w": float(bw),
                "h": float(bh),
                "cx": float(centroids[lbl][0]),
                "cy": cy,
                "area": area,
            }
        )

    if not raw_comps:
        return {"icon_count": 0, "icons": [], "icon_boxes": []}

    cut_bands = _find_cut_line_bands(raw_comps, w, ref_h)

    # Saring titik-titik noise terisolasi di luar komponen besar sebelum merging
    large_boxes = [c for c in raw_comps if (c["w"] * c["h"]) >= area_thresh]
    near_pad = max(16.0, ref_h * 0.45)
    filtered_comps: list[dict[str, Any]] = []
    for c in raw_comps:
        if _in_cut_band(c["cx"], c["cy"], cut_bands):
            continue
        bbox_a = c["w"] * c["h"]
        if c["area"] < 18 or bbox_a < max(80.0, area_thresh * 0.45):
            near_large = any(
                c["x1"] >= lb["x0"] - near_pad
                and c["x0"] <= lb["x1"] + near_pad
                and c["y1"] >= lb["y0"] - near_pad
                and c["y0"] <= lb["y1"] + near_pad
                for lb in large_boxes
            )
            if not near_large:
                continue
        filtered_comps.append(c)

    merged = _merge_symbol_components(filtered_comps, ref_h)

    min_dim = max(14, int(round(min(ref_h * 0.45, float(w) * 0.032))))
    icons: list[dict[str, Any]] = []
    for c in merged:
        x0 = max(0, int(round(c["x0"])))
        y0 = max(0, int(round(c["y0"])))
        x1 = min(w, int(round(c["x1"])))
        y1 = min(h, int(round(c["y1"])))
        bw = x1 - x0
        bh = y1 - y0
        if bw < min_dim or bh < min_dim:
            continue
        bbox_area = bw * bh
        if bbox_area < area_thresh:
            continue
        aspect = float(bw) / float(max(bh, 1))
        # Tolak bingkai lebar (mis. kotak alamat), sisa garis tipis, atau fragmen teks memanjang
        if aspect > 2.25 or aspect < 0.40:
            continue
        if bw > float(w) * 0.36:
            continue
        if median_text_h > 0.0 and bh < median_text_h * 0.88 and bw < median_text_h * 1.45:
            continue

        crop_ink = masked_ink[y0:y1, x0:x1]
        ink_px = int(crop_ink.sum())
        if ink_px < max(35, int(area_thresh * 0.22)):
            continue
        ink_ratio = float(ink_px) / float(max(bbox_area, 1))
        if ink_ratio < 0.06:
            continue

        # Tolak bingkai kosong yang membungkus baris teks OCR nyata (mis. kotak alamat/brand)
        if ink_ratio < 0.26 and any(
            (x0 + 4) <= 0.5 * (me["x0"] + me["x1"]) <= (x1 - 4)
            and (y0 + 4) <= 0.5 * (me["y0"] + me["y1"]) <= (y1 - 4)
            for me in masked_entries
        ):
            continue

        # Cari teks angka OCR yang berada di dalam ikon ini (mis. "30")
        inner_texts = [
            pe["text"]
            for pe in preserved_entries
            if pe["text"]
            and _TEMP_TOKEN_RE.match(pe["text"])
            and pe["x0"] >= x0 - 6
            and pe["x1"] <= x1 + 6
            and pe["y0"] >= y0 - 6
            and pe["y1"] <= y1 + 6
        ]

        patch = normalize_icon_patch(crop_ink, size=_PATCH_SIZE)
        item: dict[str, Any] = {
            "index": 0,
            "box": [x0, y0, bw, bh],
            "rel_box": [
                round(x0 / float(w), 4),
                round(y0 / float(h), 4),
                round(bw / float(w), 4),
                round(bh / float(h), 4),
            ],
            "patch_b64": encode_patch_b64(patch),
            "inner_text": inner_texts[0] if inner_texts else None,
            "area_px": ink_px,
            "aspect_ratio": round(aspect, 3),
        }
        if include_patches:
            item["patch"] = patch
        icons.append(item)

    # Buang fragmen noise terisolasi yang jauh lebih kecil dari konsensus ukuran deretan ikon
    if len(icons) >= 3:
        med_max_dim = float(np.median([max(ic["box"][2], ic["box"][3]) for ic in icons]))
        med_box_area = float(np.median([ic["box"][2] * ic["box"][3] for ic in icons]))
        icons = [
            ic
            for ic in icons
            if max(ic["box"][2], ic["box"][3]) >= med_max_dim * 0.48
            and (ic["box"][2] * ic["box"][3]) >= med_box_area * 0.22
        ]

    icons = _sort_icons_reading_order(icons)
    return {
        "icon_count": len(icons),
        "icons": icons,
        "icon_boxes": [ic["box"] for ic in icons],
    }


def _patch_similarity(p1: np.ndarray, p2: np.ndarray) -> float:
    """
    Hitung kemiripan visual 2 patch biner `64x64` dengan toleransi geser ±3 px
    menggunakan blur ringan + normalized cross-correlation & soft-IoU.
    """
    if p1 is None or p2 is None or p1.shape != p2.shape:
        return 0.0
    if int((p1 > 0).sum()) == 0 or int((p2 > 0).sum()) == 0:
        return 0.0

    b1 = cv2.GaussianBlur(p1.astype(np.float32) / 255.0, (5, 5), 1.1)
    b2 = cv2.GaussianBlur(p2.astype(np.float32) / 255.0, (5, 5), 1.1)

    # Toleransi geser ±3 px: pad p1 lalu matchTemplate dengan p2
    pad = 3
    b1_pad = cv2.copyMakeBorder(b1, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    res = cv2.matchTemplate(b1_pad, b2, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    dx = max_loc[0] - pad
    dy = max_loc[1] - pad

    # Geser mask biner sesuai offset terbaik untuk soft-IoU (dilasi 1 px)
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    p1_aligned = cv2.warpAffine((p1 > 127).astype(np.uint8), m, (p1.shape[1], p1.shape[0]))
    p2_bin = (p2 > 127).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    d1 = cv2.dilate(p1_aligned, k)
    d2 = cv2.dilate(p2_bin, k)
    inter1 = float(np.logical_and(p1_aligned > 0, d2 > 0).sum())
    inter2 = float(np.logical_and(p2_bin > 0, d1 > 0).sum())
    denom = float((p1_aligned > 0).sum() + (p2_bin > 0).sum())
    soft_iou = (inter1 + inter2) / max(denom, 1.0)

    score = 0.55 * max(0.0, float(max_val)) + 0.45 * soft_iou
    return round(min(1.0, max(0.0, score)), 4)


def compare_icons(
    ref_summary: dict[str, Any] | None,
    check_summary: dict[str, Any] | None,
    similarity_threshold: float | None = None,
) -> dict[str, Any]:
    """
    Bandingkan hasil deteksi & klasifikasi ikon Reference vs Check.
    """
    _, _, cfg_sim_th = _load_icon_config()
    sim_th = float(similarity_threshold if similarity_threshold is not None else cfg_sim_th)

    ref_s = ref_summary if isinstance(ref_summary, dict) else {}
    chk_s = check_summary if isinstance(check_summary, dict) else {}

    ref_icons = list(ref_s.get("icons") or [])
    chk_icons = list(chk_s.get("icons") or [])
    ref_cnt = len(ref_icons)
    chk_cnt = len(chk_icons)

    ref_labels = list(ref_s.get("labels") or [ic.get("label") for ic in ref_icons if ic.get("label")])
    chk_labels = list(chk_s.get("labels") or [ic.get("label") for ic in chk_icons if ic.get("label")])
    ref_fmt = ref_s.get("formatted_text") or (f"[{', '.join(ref_labels)}]" if ref_labels else "[]")
    chk_fmt = chk_s.get("formatted_text") or (f"[{', '.join(chk_labels)}]" if chk_labels else "[]")

    if ref_cnt == 0 and chk_cnt == 0:
        return {
            "icon_match": True,
            "icon_score": 1.0,
            "icon_count_ref": 0,
            "icon_count_check": 0,
            "icon_labels_ref": ref_fmt,
            "icon_labels_check": chk_fmt,
            "icon_label_diffs": [],
            "icon_notes": None,
        }

    pair_scores: list[float] = []
    label_diffs: list[dict[str, Any]] = []
    pair_count = min(ref_cnt, chk_cnt)

    is_manual_summary = bool(ref_s.get("is_manual"))

    for idx in range(pair_count):
        ri = ref_icons[idx]
        ci = chk_icons[idx]
        rl = ri.get("label")
        cl = ci.get("label")
        is_manual_item = bool(is_manual_summary or (isinstance(ri, dict) and ri.get("manual_symbol")))

        p_ref = ri.get("patch") if isinstance(ri.get("patch"), np.ndarray) else decode_patch_b64(str(ri.get("patch_b64", "")))
        p_chk = ci.get("patch") if isinstance(ci.get("patch"), np.ndarray) else decode_patch_b64(str(ci.get("patch_b64", "")))

        if p_ref is None and is_manual_item and rl:
            rl_norm = str(rl).strip().lower()
            cl_norm = str(cl or "").strip().lower()
            sc = 1.0 if (cl_norm and rl_norm == cl_norm) else 0.0
            pair_scores.append(sc)
            if sc < 1.0:
                label_diffs.append({"index": idx, "ref": rl or "?", "check": cl or "?", "visual_score": sc})
            continue

        sc = _patch_similarity(p_ref, p_chk) if (p_ref is not None and p_chk is not None) else 0.0
        pair_scores.append(sc)

        if rl and cl and rl != cl and rl != "Unknown Symbol" and cl != "Unknown Symbol":
            label_diffs.append({"index": idx, "ref": rl, "check": cl, "visual_score": sc})
        elif sc < sim_th:
            label_diffs.append({"index": idx, "ref": rl or "?", "check": cl or "?", "visual_score": sc})

    if ref_cnt != chk_cnt:
        avg_score = round((sum(pair_scores) / float(max(ref_cnt, chk_cnt))), 4) if pair_scores else 0.0
        notes = f"Jumlah ikon berbeda (Reference={ref_cnt}, Check={chk_cnt})"
        return {
            "icon_match": False,
            "icon_score": avg_score,
            "icon_count_ref": ref_cnt,
            "icon_count_check": chk_cnt,
            "icon_labels_ref": ref_fmt,
            "icon_labels_check": chk_fmt,
            "icon_label_diffs": label_diffs,
            "icon_notes": notes,
        }

    min_pair = min(pair_scores) if pair_scores else 1.0
    avg_pair = round(sum(pair_scores) / float(len(pair_scores)), 4) if pair_scores else 1.0
    visual_ok = min_pair >= sim_th
    labels_ok = len(label_diffs) == 0
    icon_match = bool(visual_ok and labels_ok)

    notes = None
    if not icon_match:
        notes = f"Simbol ke-{label_diffs[0]['index'] + 1} berbeda" if label_diffs else f"Skor visual ikon rendah ({min_pair:.2f} < {sim_th:.2f})"

    return {
        "icon_match": icon_match,
        "icon_score": avg_pair,
        "icon_count_ref": ref_cnt,
        "icon_count_check": chk_cnt,
        "icon_labels_ref": ref_fmt,
        "icon_labels_check": chk_fmt,
        "icon_label_diffs": label_diffs,
        "icon_notes": notes,
    }
