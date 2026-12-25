"""
app/ocr/cut_line_mask.py — Deteksi & masking pita garis potong gunting (`- - - ✂ - -`).

Mencegah DBNet (`Det`) menangkap ikon gunting / garis putus-putus tepi label
yang kerap ikut terbaca sebagai artefak `'8'`, `'x'`, `'-×--'`, atau menggabungkan
ikon gunting ke baris teks terakhir (mis. `'КОЛЬОРАМИ 8'`).

Beroperasi ketat pada pita tepi atas (`0..22%`) dan tepi bawah (`78..100%`), serta
hanya memicu masking bila ditemukan minimal 4 segmen garis datar terpisah yang
sejajar secara horizontal melintasi >= 40% lebar gambar (tidak pernah menyentuh
teks normal).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _find_edge_cut_line_bands(gray: np.ndarray) -> list[tuple[int, int, float]]:
    """
    Cari pita vertikal `(y_top, y_bot, y_center)` garis potong gunting pada tepi atas/bawah.
    """
    h, w = gray.shape[:2]
    if h < 120 or w < 120:
        return []

    edge_h = max(30, int(0.22 * h))
    zones = [
        (0, min(h, edge_h)),
        (max(0, h - edge_h), h),
    ]

    min_dash_w = max(10, int(0.015 * w))
    max_dash_w = max(30, int(0.12 * w))
    max_dash_h = max(10, int(0.016 * h))
    y_tol = max(7.0, 0.008 * h)

    found: list[tuple[int, int, float]] = []

    for z_top, z_bot in zones:
        if z_bot - z_top < 24:
            continue
        roi = gray[z_top:z_bot, :]
        # Gunakan adaptive threshold lokal agar tetap tangguh terhadap gradasi pencahayaan kain
        # Background > teks gelap → ADAPTIVE_THRESH_MEAN_C dengan C positif mengambil piksel gelap
        block_sz = max(21, (min(roi.shape[:2]) // 3) | 1)
        if block_sz % 2 == 0:
            block_sz += 1
        dark = cv2.adaptiveThreshold(
            roi,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            block_sz,
            16,
        )

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(dark, connectivity=8)
        dashes: list[tuple[float, float, int, int, int, int]] = []
        for idx in range(1, num_labels):
            x, y, cw, ch, area = [int(v) for v in stats[idx]]
            if cw < min_dash_w or cw > max_dash_w or ch <= 0 or ch > max_dash_h:
                continue
            if cw / float(ch) < 2.0:
                continue
            fill = area / float(cw * ch)
            if fill < 0.35:
                continue
            cx = float(centroids[idx][0])
            cy = float(centroids[idx][1]) + z_top
            dashes.append((cy, cx, x, y + z_top, cw, ch))

        if len(dashes) < 4:
            continue

        # Klasterkan dash berdasarkan kesamaan posisi vertikal cy
        dashes.sort(key=lambda d: d[0])
        clusters: list[list[tuple[float, float, int, int, int, int]]] = []
        for d in dashes:
            if not clusters or abs(d[0] - clusters[-1][-1][0]) > y_tol:
                clusters.append([d])
            else:
                clusters[-1].append(d)

        for cl in clusters:
            if len(cl) < 4:
                continue
            xs_min = min(d[2] for d in cl)
            xs_max = max(d[2] + d[4] for d in cl)
            span = (xs_max - xs_min) / float(w)
            if span < 0.35:
                continue
            yc = float(np.median([d[0] for d in cl]))
            # Pastikan pita cukup tebal untuk menutup ikon gunting pada garis yang sama
            half_band = max(18, int(0.020 * h))
            band_top = max(0, int(round(yc)) - half_band)
            band_bot = min(h, int(round(yc)) + half_band)
            found.append((band_top, band_bot, yc))

    # Gabungkan pita overlap jika ada
    found.sort(key=lambda b: b[0])
    merged: list[tuple[int, int, float]] = []
    for bt, bb, yc in found:
        if merged and bt <= merged[-1][1]:
            pt, pb, py = merged[-1]
            merged[-1] = (pt, max(pb, bb), 0.5 * (py + yc))
        else:
            merged.append((bt, bb, yc))
    return merged


def mask_scissors_cut_lines(img: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """
    Mask pita garis potong gunting (`- - - ✂ - -`) pada gambar BGR dengan warna latar
    kain sekitar sehingga Det/Rec tidak mendeteksi artefak gunting.

    Return: `(img_clean, masked_bands)` — jika tidak ditemukan cut line, kembalikan
    referensi `img` asli tanpa salin ulang memori.
    """
    if img is None or not hasattr(img, "shape") or len(img.shape) < 2:
        return img, []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    bands = _find_edge_cut_line_bands(gray)
    if not bands:
        return img, []

    out = img.copy()
    h = out.shape[0]
    for band_top, band_bot, _yc in bands:
        # Ambil estimasi warna kain bersih tepat di atas/bawah pita (hindari tinta gelap)
        sample_rows = []
        if band_top >= 8:
            sample_rows.append(out[max(0, band_top - 10) : band_top, :])
        if band_bot + 8 <= h:
            sample_rows.append(out[band_bot : min(h, band_bot + 10), :])

        if sample_rows:
            sample = np.concatenate(sample_rows, axis=0).reshape(-1, out.shape[2] if len(out.shape) == 3 else 1)
            bg_val = np.percentile(sample, 70, axis=0).astype(np.uint8)
        else:
            bg_val = np.array([220, 220, 220], dtype=np.uint8) if len(out.shape) == 3 else np.uint8(220)

        out[band_top:band_bot, :] = bg_val

    return out, bands
