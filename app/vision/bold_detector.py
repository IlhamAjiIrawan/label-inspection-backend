"""
app/vision/bold_detector.py — Deteksi teks BOLD per baris & per prefix (OpenCV).

Fase 1 (RENCANA_DETEKSI_TEKS_BOLD_DAN_ICON_LABEL.md):
- Input : daftar baris hasil RapidOCR (`rows`) yang sudah berisi crop BGR per baris
          serta teks terdeteksi.
- Metode: Distance Transform (ketebalan stroke dalam piksel & rasio terhadap tinggi
          karakter) + kepadatan tinta (`ink_density`) relatif terhadap median label,
          dengan thresholding tahan bleed-through kain satin.
- Fitur :
  1. Deteksi bold satu baris penuh (`is_bold=True`), mis. `IMPORTADO POR:`,
     `TALLA:`, `TAM:`, `EN:`, `ES:`.
  2. Deteksi bold khusus prefix tag (`bold_prefix="MX:"`), untuk baris gabungan
     seperti `MX: Adidas Industrial S.A.` di mana kode negara/bahasa dicetak
     tebal sedangkan isi teks di kanannya reguler.
  3. Komparasi bold Reference vs Check (`compare_bold_lines`) untuk audit.

Performa: ~1-5 ms per label (pure OpenCV/NumPy CPU, tanpa model tambahan).
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

# Pola prefix tag pendek di awal baris, mis. "MX: Adidas...", "EN: BODY SHELL:"
_PREFIX_TAG_RE = re.compile(r"^([A-Z0-9]{2,6}:)\s+(\S.*)$")

# Pola teks yang terlalu pendek/simbol saja untuk dijadikan baseline median
_NON_WORD_RE = re.compile(r"^[\W_]+$")


def _extract_ink_mask(crop_bgr: np.ndarray) -> tuple[np.ndarray, int, int] | None:
    """
    Ekstrak mask tinta gelap foreground (anti bleed-through satin).

    Return `(ink_tight, char_h, char_w)` atau `None` jika crop tidak valid / tinta terlalu tipis.
    """
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return None
    if crop_bgr.ndim == 3:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    elif crop_bgr.ndim == 2:
        gray = crop_bgr
    else:
        return None

    h, w = gray.shape[:2]
    if h < 6 or w < 6:
        return None

    # Latar kain putih/terang diambil dari persentil 85
    bg_luma = float(np.percentile(gray, 85))
    diff = np.clip(bg_luma - gray.astype(np.float32), 0.0, 255.0).astype(np.uint8)

    max_diff = int(diff.max())
    if max_diff < 42:
        return None

    # Otsu pada peta darkness, dikunci minimal 40 agar bleed-through samar terbuang
    otsu_th, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = max(40.0, min(float(otsu_th) * 0.92, float(max_diff) * 0.65))
    ink = (diff >= th).astype(np.uint8)

    row_sums = ink.sum(axis=1)
    col_sums = ink.sum(axis=0)
    ys = np.where(row_sums > 0)[0]
    xs = np.where(col_sums > 0)[0]
    if ys.size == 0 or xs.size == 0:
        return None

    y0, y1 = int(ys[0]), int(ys[-1])
    x0, x1 = int(xs[0]), int(xs[-1])
    char_h = y1 - y0 + 1
    char_w = x1 - x0 + 1
    if char_h < 4 or char_w < 3:
        return None

    ink_tight = ink[y0 : y1 + 1, x0 : x1 + 1]
    if int(ink_tight.sum()) < 8:
        return None

    return ink_tight, char_h, char_w


def measure_crop_boldness(crop_bgr: np.ndarray) -> dict[str, float] | None:
    """
    Ukur metrik ketebalan huruf dari 1 crop baris teks.

    Return dict:
      - `stroke_px`   : estimasi ketebalan stroke (px) via distance transform p80 * 2
      - `stroke_ratio`: `stroke_px / char_h`
      - `ink_density` : rasio piksel tinta pada bounding box ketat
      - `char_h`      : tinggi tinta ketat (px)
      - `char_w`      : lebar tinta ketat (px)
    """
    extracted = _extract_ink_mask(crop_bgr)
    if extracted is None:
        return None
    ink_tight, char_h, char_w = extracted

    dist = cv2.distanceTransform(ink_tight, cv2.DIST_L2, 3)
    nz = dist[dist > 0]
    if nz.size < 4:
        return None

    # Persentil 80 dari distance transform mendekati setengah ketebalan stroke di medial axis
    stroke_px = 2.0 * float(np.percentile(nz, 80))
    stroke_ratio = stroke_px / float(max(char_h, 1))
    ink_density = float(ink_tight.mean())

    return {
        "stroke_px": stroke_px,
        "stroke_ratio": stroke_ratio,
        "ink_density": ink_density,
        "char_h": float(char_h),
        "char_w": float(char_w),
    }


def _split_prefix_crop(crop_bgr: np.ndarray, prefix: str, full_text: str) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Pisahkan crop baris menjadi `(prefix_crop, body_crop)` memakai posisi estimasi
    + celah spasi horizontal pada mask tinta.
    """
    extracted = _extract_ink_mask(crop_bgr)
    if extracted is None:
        return None
    ink_tight, _, char_w = extracted
    if char_w < 24:
        return None

    h, w = crop_bgr.shape[:2]
    # Estimasi lebar prefix secara proporsional terhadap panjang karakter
    est_frac = (len(prefix) + 0.4) / max(len(full_text), 1)
    est_frac = max(0.06, min(0.48, est_frac))
    est_x = int(round(w * est_frac))

    # Cari kolom dengan tinta paling sedikit di sekitar est_x (±35% dari est_x, min ±8px)
    margin = max(8, int(round(est_x * 0.40)))
    lo = max(6, est_x - margin)
    hi = min(w - 10, est_x + margin)
    if hi <= lo:
        return None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    bg_luma = float(np.percentile(gray, 85))
    diff = np.clip(bg_luma - gray.astype(np.float32), 0.0, 255.0)
    col_profile = (diff >= 40.0).sum(axis=0)

    window = col_profile[lo : hi + 1]
    # Cari celah kosong (0 tinta) terdekat ke est_x
    zero_idxs = np.where(window == 0)[0]
    if zero_idxs.size > 0:
        # Pilih titik tengah celah yang paling dekat ke est_x
        abs_zeros = zero_idxs + lo
        best_x = int(abs_zeros[int(np.argmin(np.abs(abs_zeros - est_x)))])
    else:
        best_x = int(lo + int(np.argmin(window)))

    if best_x < 6 or (w - best_x) < 10:
        return None

    return crop_bgr[:, :best_x], crop_bgr[:, best_x:]


def detect_bold_lines(
    rows: list[dict[str, Any]],
    stroke_mult: float = 1.25,
    density_mult: float = 1.12,
) -> list[dict[str, Any]]:
    """
    Klasifikasikan setiap baris OCR sebagai bold, prefix-bold, atau reguler
    relatif terhadap baseline median ketebalan stroke pada label yang sama.

    Setiap item output (urut sama persis dengan `rows`):
      {
        "text": str,
        "is_bold": bool,
        "bold_prefix": str | None,
        "stroke_ratio": float,
        "ink_density": float,
        "bold_score": float,
      }
    """
    if not rows:
        return []

    measurements: list[dict[str, float] | None] = []
    for r in rows:
        crop = r.get("crop")
        measurements.append(measure_crop_boldness(crop) if crop is not None else None)

    # Bangun baseline median dari baris-baris yang punya cukup teks (hindari simbol 1 char)
    valid_ms = [
        m
        for r, m in zip(rows, measurements)
        if m is not None
        and len(str(r.get("text", "")).strip()) >= 3
        and not _NON_WORD_RE.match(str(r.get("text", "")).strip())
    ]
    if not valid_ms:
        valid_ms = [m for m in measurements if m is not None]

    if not valid_ms:
        return [
            {
                "text": str(r.get("text", "")).strip(),
                "is_bold": False,
                "bold_prefix": None,
                "stroke_ratio": 0.0,
                "ink_density": 0.0,
                "bold_score": 0.0,
            }
            for r in rows
        ]

    # Gunakan persentil 45 sebagai baseline teks reguler (lebih aman jika label banyak header bold)
    base_stroke_px = max(1.0, float(np.percentile([m["stroke_px"] for m in valid_ms], 45)))
    base_stroke_ratio = max(0.04, float(np.percentile([m["stroke_ratio"] for m in valid_ms], 45)))
    base_density = max(0.08, float(np.percentile([m["ink_density"] for m in valid_ms], 45)))

    results: list[dict[str, Any]] = []
    for r, m in zip(rows, measurements):
        text = str(r.get("text", "")).strip()
        if m is None:
            results.append(
                {
                    "text": text,
                    "is_bold": False,
                    "bold_prefix": None,
                    "stroke_ratio": 0.0,
                    "ink_density": 0.0,
                    "bold_score": 0.0,
                }
            )
            continue

        px_rel = m["stroke_px"] / base_stroke_px
        ratio_rel = m["stroke_ratio"] / base_stroke_ratio
        dens_rel = m["ink_density"] / base_density

        # Skor gabungan: bobot utama pada ketebalan stroke absolut & rasio, ditambah densitas tinta
        bold_score = 0.45 * px_rel + 0.35 * ratio_rel + 0.20 * dens_rel

        # Syarat whole-line bold:
        # 1) Ketebalan stroke jelas di atas baseline (baik px_rel maupun ratio_rel mendukung), DAN
        # 2) Kepadatan tinta juga meningkat (mencegah teks huruf besar tipis dianggap bold).
        is_bold = bool(
            (
                (px_rel >= stroke_mult and ratio_rel >= 1.12 and dens_rel >= density_mult)
                or (px_rel >= stroke_mult * 1.12 and dens_rel >= 1.05)
                or (bold_score >= stroke_mult * 1.04 and px_rel >= 1.18 and dens_rel >= density_mult)
                or (
                    bold_score >= stroke_mult * 1.04
                    and px_rel >= 1.16
                    and ratio_rel >= 1.25
                    and dens_rel >= density_mult
                )
            )
        )

        # Jika baris belum whole-line bold, cek apakah punya prefix tag pendek yang bold
        # Contoh: "MX: Adidas Industrial S.A." -> bold_prefix="MX:"
        bold_prefix: str | None = None
        if not is_bold:
            pm = _PREFIX_TAG_RE.match(text)
            if pm and r.get("crop") is not None:
                prefix_tok = pm.group(1)
                split_pair = _split_prefix_crop(r["crop"], prefix_tok, text)
                if split_pair is not None:
                    left_crop, right_crop = split_pair
                    lm = measure_crop_boldness(left_crop)
                    rm = measure_crop_boldness(right_crop)
                    if lm is not None and rm is not None:
                        l_px_vs_r = lm["stroke_px"] / max(rm["stroke_px"], 1.0)
                        l_dens_vs_r = lm["ink_density"] / max(rm["ink_density"], 0.08)
                        l_px_vs_base = lm["stroke_px"] / base_stroke_px
                        if (
                            l_px_vs_r >= 1.22
                            and l_px_vs_base >= 1.18
                            and l_dens_vs_r >= 1.10
                        ) or (
                            l_px_vs_r >= 1.32 and l_px_vs_base >= 1.15
                        ) or (
                            l_px_vs_r >= 1.12
                            and l_px_vs_base >= 1.12
                            and l_dens_vs_r >= 1.45
                        ):
                            bold_prefix = prefix_tok

        results.append(
            {
                "text": text,
                "is_bold": is_bold,
                "bold_prefix": bold_prefix,
                "stroke_ratio": round(float(m["stroke_ratio"]), 4),
                "ink_density": round(float(m["ink_density"]), 4),
                "bold_score": round(float(bold_score), 3),
            }
        )

    return results


def _normalize_bold_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).upper()


def _extract_bold_tokens(bold_lines: list[dict[str, Any]] | None) -> set[str]:
    """Ekstrak himpunan teks bold (baris penuh atau prefix bold) yang ternormalisasi."""
    out: set[str] = set()
    if not bold_lines:
        return out
    for item in bold_lines:
        if not isinstance(item, dict):
            continue
        if item.get("is_bold"):
            k = _normalize_bold_key(str(item.get("text", "")))
            if k:
                out.add(k)
        elif item.get("bold_prefix"):
            k = _normalize_bold_key(str(item.get("bold_prefix", "")))
            if k:
                out.add(k)
    return out


def compare_bold_lines(
    ref_bold_lines: list[dict[str, Any]] | None,
    check_bold_lines: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """
    Bandingkan hasil deteksi bold Reference vs Check.

    Return:
      {
        "bold_match": bool,
        "ref_bold_count": int,
        "check_bold_count": int,
        "missing_bold": list[str],   # ada bold di ref, tidak bold di check
        "extra_bold": list[str],     # bold di check, tidak bold di ref
      }
    """
    ref_set = _extract_bold_tokens(ref_bold_lines)
    chk_set = _extract_bold_tokens(check_bold_lines)
    missing = sorted(ref_set - chk_set)
    extra = sorted(chk_set - ref_set)
    return {
        "bold_match": len(missing) == 0 and len(extra) == 0,
        "ref_bold_count": len(ref_set),
        "check_bold_count": len(chk_set),
        "missing_bold": missing,
        "extra_bold": extra,
    }
