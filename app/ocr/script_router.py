"""
app/ocr/script_router.py — Router Multi-Aksara Cepat untuk RapidOCR (M3).

Menjaga proses OCR tetap 1x deteksi kotak + mayoritas 1x pass Latin, lalu
hanya me-route blok/baris non-Latin ke recognizer PP-OCRv5 ONNX yang tepat:
  - latin    : Latin + diakritik Eropa
  - cyrillic : Rusia (RU), Bulgaria (BG), Ukraina (UK), Kazakh (KK)
  - el       : Yunani (EL)
  - arabic   : Arab (AR)

Dilengkapi pengaman hasil audit M1:
  1. Disambiguasi `AR:` (Argentina Latin vs Bahasa Arab) dan `UK:` (United Kingdom vs Ukraina).
  2. Proteksi baris Latin bersih agar `FI:`/`Fl:`/`IT:` tidak salah masuk ke Yunani (`el`).
  3. Dukungan `reference_text` hint saat tahap /check agar tidak melakukan trial-and-error.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

import numpy as np

# Rentang Unicode utama tiap aksara
def _is_cyrillic(ch: str) -> bool:
    return ("\u0400" <= ch <= "\u04ff") or ("\u0500" <= ch <= "\u052f")


def _is_greek(ch: str) -> bool:
    return ("\u0370" <= ch <= "\u03ff") or ("\u1f00" <= ch <= "\u1fff")


def _is_arabic(ch: str) -> bool:
    return (
        ("\u0600" <= ch <= "\u06ff")
        or ("\u0750" <= ch <= "\u077f")
        or ("\u08a0" <= ch <= "\u08ff")
    )


def _is_latin_alpha(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("\u00c0" <= ch <= "\u024f") or ("\u1e00" <= ch <= "\u1eff")


def count_script_chars(text: str) -> dict[str, int]:
    """Hitung sebaran karakter per skrip + digit/simbol korup."""
    counts = {
        "latin": 0,
        "cyrillic": 0,
        "el": 0,
        "arabic": 0,
        "digit": 0,
        "corrupt": 0,
    }
    for ch in text or "":
        if _is_cyrillic(ch):
            counts["cyrillic"] += 1
        elif _is_greek(ch):
            counts["el"] += 1
        elif _is_arabic(ch):
            counts["arabic"] += 1
        elif _is_latin_alpha(ch):
            counts["latin"] += 1
        elif ch.isdigit():
            counts["digit"] += 1
        elif ch in ("=", "∩", "∑", "∆", "¬", "φ"):
            counts["corrupt"] += 1
    return counts


def has_script_chars(text: str, script: str) -> bool:
    """True bila `text` benar-benar mengandung minimal 1 huruf dari skrip target."""
    if not text:
        return False
    if script == "cyrillic":
        return any(_is_cyrillic(ch) for ch in text)
    if script == "el":
        return any(_is_greek(ch) for ch in text)
    if script == "arabic":
        return any(_is_arabic(ch) for ch in text)
    if script == "latin":
        return any(_is_latin_alpha(ch) for ch in text)
    return False


def detect_scripts_in_text(text: Optional[str]) -> set[str]:
    """
    Deteksi himpunan aksara yang ada di teks acuan (`reference_text`).

    Return misalnya `{"latin", "cyrillic", "el"}` atau `{"latin"}`.
    Selalu menyertakan `"latin"` sebagai basis.
    """
    scripts = {"latin"}
    if not text or not str(text).strip() or str(text).strip().lower() == "none":
        return scripts

    s = str(text)
    if any(_is_cyrillic(ch) for ch in s):
        scripts.add("cyrillic")
    if any(_is_greek(ch) for ch in s):
        scripts.add("el")
    if any(_is_arabic(ch) for ch in s):
        scripts.add("arabic")
    return scripts


# Tag kode bahasa ISO 2 huruf di awal paragraf care label
_HEADER_COLON_RE = re.compile(
    r"^\s*([A-Z]{2}(?:\s*\((?:US|EU)\))?|EL|TR|RU|BG|KK|SR|HR|SL|AR|UK|PL|LV|LT|ET|CS|SK|HU|RO|DE|FR|ES|PT|IT|NL|DA|SV|FI|Fl|F|FL|NO|EN|EG|MX|CO|BR)\s*[:.]",
    re.IGNORECASE,
)
_CUT_LINE_RE = re.compile(r"^[\s\-xX×*>_=.|/\\]+$")
_PAGE_LINE_RE = re.compile(r"^\s*page\s*\d+\s*/\s*\d+\s*$", re.IGNORECASE)
_PURE_NUM_META_RE = re.compile(r"^\s*(?:RN#|CA#|\d+(?:[.,/]\d+)?%?)\b", re.IGNORECASE)

# Kode bahasa yang pasti non-Latin bila berpasangan dengan isi non-Latin
_NON_LATIN_TAG_MAP = {
    "EL": "el",
    "RU": "cyrillic",
    "BG": "cyrillic",
    "KK": "cyrillic",
    "UK": "cyrillic",  # ambigu dengan UK (United Kingdom English) — diverifikasi isi barisnya
    "AR": "arabic",    # ambigu dengan AR (Argentina Spanish) — diverifikasi isi barisnya
}

# Kode yang butuh verifikasi isi baris sebelum lock (bisa juga kode negara Latin):
# - UK = Ukraina (Cyrillic) vs United Kingdom (English)
# - AR = Arab (Arabic) vs Argentina (Spanish)
_AMBIGUOUS_NONLATIN_TAGS = {"UK", "AR"}

_DEFINITE_LATIN_TAGS = {
    "EN", "DE", "FR", "ES", "PT", "IT", "NL", "DA", "SV", "FI", "FL", "F", "NO",
    "ET", "LV", "LT", "PL", "CS", "SK", "HU", "RO", "SL", "HR", "SR", "TR",
    "EG", "MX", "CO", "BR",
}


def is_noise_or_cut_line(text: str) -> bool:
    """True bila baris berupa garis potong gunting, nomor halaman, atau angka/tanda baca saja."""
    t = (text or "").strip()
    if not t:
        return True
    if _CUT_LINE_RE.match(t) or _PAGE_LINE_RE.match(t):
        return True
    c = count_script_chars(t)
    total_alpha = c["latin"] + c["cyrillic"] + c["el"] + c["arabic"]
    if total_alpha == 0:
        return True
    # Teks sangat pendek tanpa huruf bermakna (mis. "-X--", "x8", ">8")
    if total_alpha <= 1 and len(t) <= 4:
        return True
    return False


def infer_header_tag(text: str) -> tuple[Optional[str], str]:
    """
    Ambil kode bahasa/negara pembuka baris (jika ada) dan sisa teksnya.

    Return:
      ("__RESET__", "") jika garis potong / penanda halaman.
      (kode_upper, remainder) jika cocok tag (mis. ("RU", "..."), ("FI", "...")).
      (None, text) jika bukan baris header.
    """
    t = (text or "").strip()
    if not t:
        return None, ""
    if _CUT_LINE_RE.match(t) or _PAGE_LINE_RE.match(t):
        return "__RESET__", ""

    m = _HEADER_COLON_RE.match(t)
    if m:
        raw_code = m.group(1).strip()
        # Normalisasi OCR 'Fl:' / 'F:' menjadi 'FI'
        upper_code = raw_code.split("(")[0].strip().upper()
        if upper_code in ("FL", "F"):
            upper_code = "FI"
        if upper_code == "ΕΛ":
            upper_code = "EL"
        rem = t[m.end():].strip()
        if upper_code in _NON_LATIN_TAG_MAP or upper_code in _DEFINITE_LATIN_TAGS:
            return upper_code, rem

    # Toleransi OCR ketika titik dua ':' hilang setelah tag non-Latin (mis. "RU ..." / "EL ...")
    parts = t.split(None, 1)
    head = parts[0].upper().rstrip(":.")
    if head in _NON_LATIN_TAG_MAP:
        rem = parts[1].strip() if len(parts) > 1 else ""
        # Hindari salah tangkap kata biasa seperti "AR" tanpa isi atau angka murni
        if head != "AR" or not rem or (len(rem) <= 4 and "al" in rem.lower()) or "%" in rem:
            return head, rem

    return None, t


def is_clean_latin_line(text: str, score: float, box: Any = None, min_score: float = 0.86) -> bool:
    """
    True jika hasil Pass-1 Latin tampak sahih sebagai teks Latin nyata
    (bukan tebakan homoglyph model Latin atas aksara Sirilik/Yunani/Arab).
    """
    t = (text or "").strip()
    if not t or score < min_score:
        return False

    c = count_script_chars(t)
    if c["corrupt"] > 0:
        return False

    # Jika teks masih mengandung karakter non-Latin, jelas bukan Latin murni
    if c["cyrillic"] > 0 or c["el"] > 0 or c["arabic"] > 0:
        return False

    # Kata-kata terfragmentasi 1 huruf ("A K YP P", "H E A") menandakan Latin gagal baca
    words = [w.strip(".,:/()-") for w in t.split() if w.strip(".,:/()-")]
    alpha_words = [w for w in words if any(_is_latin_alpha(ch) for ch in w)]
    if not alpha_words:
        return False

    single_char_words = sum(1 for w in alpha_words if len(w) == 1)
    if len(alpha_words) >= 3 and (single_char_words / len(alpha_words)) >= 0.5:
        return False

    # Harus punya minimal satu kata Latin >= 3 huruf atau gabungan kata wajar
    has_real_word = any(len(w) >= 3 for w in alpha_words)
    if not has_real_word and c["latin"] < 4:
        return False

    # Cek kepadatan karakter terhadap lebar box (menangkap baris Arab campur "87% 100%" yang kata Arabnya hilang)
    if box is not None:
        try:
            pts = np.asarray(box, dtype=np.float32)
            bw = float(pts[:, 0].max() - pts[:, 0].min())
            bh = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
            aspect = bw / bh
            if aspect > 5.0 and len(t) < max(6, int(aspect * 1.1)):
                return False
        except Exception:
            pass

    return True


def looks_non_latin_suspect(
    text: str,
    score: float,
    box: Any,
    score_min: float = 0.82,
) -> bool:
    """
    Heuristik apakah baris Pass-1 tanpa tag header perlu dicoba ulang ke model non-Latin.
    """
    t = (text or "").strip()
    if not t:
        # Jika Det sudah menemukan box teks tetapi Pass-1 Latin mengembalikan string kosong,
        # kemungkinan besar baris berisi aksara non-Latin murni (mis. kata Arab tanpa angka).
        if box is not None:
            try:
                pts = np.asarray(box, dtype=np.float32)
                bw = float(pts[:, 0].max() - pts[:, 0].min())
                bh = float(pts[:, 1].max() - pts[:, 1].min())
                return bw >= 12.0 and bh >= 8.0
            except Exception:
                return False
        return False

    if is_noise_or_cut_line(t):
        return False

    # Baris sangat pendek seperti "IT:", "DE:", "RN# 88387" jangan masuk fallback non-Latin
    tag, rem = infer_header_tag(t)
    if tag in _DEFINITE_LATIN_TAGS and (not rem or is_clean_latin_line(rem, score, None, min_score=0.82)):
        return False

    c = count_script_chars(t)
    if c["corrupt"] > 0:
        return True

    if score < score_min:
        # Baris pendek 2-3 huruf seperti "IT:" atau "FR:" yang skornya ~0.78 jangan langsung diganti Greek/Cyrillic
        if len(t) <= 4 and t.rstrip(":.") .upper() in _DEFINITE_LATIN_TAGS:
            return False
        return True

    # Fragmentasi 1 huruf saat Latin memaksa membaca Sirilik/Arab ("A K YP P", "AR al", "HE A")
    words = [w.strip(".,:/()-") for w in t.split() if w.strip(".,:/()-")]
    if len(words) >= 2:
        single_alpha = sum(1 for w in words if len(w) == 1 and w.isalpha())
        if single_alpha / len(words) >= 0.5:
            return True

    # Baris komposisi Arab yang hanya terbaca angkanya saja ("87% (100%)", "100%")
    # sehingga box lebar tetapi hurufnya sangat sedikit.
    if box is not None:
        try:
            pts = np.asarray(box, dtype=np.float32)
            bw = float(pts[:, 0].max() - pts[:, 0].min())
            bh = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
            aspect = bw / bh
            if aspect > 4.2 and len(t) <= max(8, int(aspect * 1.15)) and c["latin"] < 4:
                return True
        except Exception:
            pass

    return False


def _confirm_non_latin_section(
    rows: list[dict[str, Any]],
    start_idx: int,
    candidate_script: str,
    header_remainder: str,
    score_min: float,
) -> bool:
    """
    Verifikasi sebelum mengunci paragraf ke skrip non-Latin.

    Menghindari false-lock pada:
      - `AR: adidas Argentina S.A.` (Argentina = Latin, bukan Arab)
      - `UK: adidas (UK) Limited` (United Kingdom = Latin, bukan Ukraina)
      - `FI:` yang salah baca Pass-1 menjadi `EL:` saat isi barisnya jelas Latin bersih.
    """
    header_row = rows[start_idx]

    # Cek sisa baris header itu sendiri (jika ada teks selain tag ISO)
    preview_rows: list[tuple[str, float, Any]] = []
    if header_remainder:
        preview_rows.append((header_remainder, header_row["score"], None))

    # Intip maksimal 2 baris berikutnya hingga ketemu tag baru / garis potong
    for j in range(start_idx + 1, min(len(rows), start_idx + 3)):
        nxt = rows[j]
        nxt_tag, _ = infer_header_tag(nxt["text"])
        if nxt_tag is not None:
            break
        if not is_noise_or_cut_line(nxt["text"]):
            preview_rows.append((nxt["text"], nxt["score"], nxt.get("box")))

    if not preview_rows:
        # Header berdiri sendiri tanpa isi terdeteksi -> aman dicek ke skrip target
        return True

    # Jika mayoritas/semua baris pratinjau terbaca sangat bersih oleh Latin -> jangan switch!
    clean_count = sum(
        1 for txt, sc, bx in preview_rows
        if is_clean_latin_line(txt, sc, bx, min_score=max(0.87, score_min + 0.04))
    )
    suspect_count = sum(
        1 for txt, sc, bx in preview_rows
        if looks_non_latin_suspect(txt, sc, bx, score_min=score_min)
    )

    if clean_count == len(preview_rows) and suspect_count == 0:
        return False

    # Tambahan khusus AR: alamat importir Argentina / kota tidak pernah berisi kata Arab
    if candidate_script == "arabic":
        joined_preview = " ".join(t.lower() for t, _, _ in preview_rows)
        if any(tok in joined_preview for tok in ("argentina", "buenos", "s.a.", "cuit", "cuyo")):
            return False

    return True


def plan_multiscript_routes(
    rows: list[dict[str, Any]],
    available_fallbacks: Sequence[str],
    script_hints: Optional[set[str]] = None,
    score_min: float = 0.82,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """
    Rencanakan rute pengenalan per baris setelah Pass-1 Latin.

    Args:
        rows: list dict {idx, crop, box, y_min, x_min, text, score} yang sudah terurut atas->bawah.
        available_fallbacks: daftar model fallback aktif (mis. ["cyrillic", "el", "arabic"]).
        script_hints: himpunan skrip dari `reference_text` (bila tersedia saat /check).
        score_min: ambang skor Pass-1 untuk selective fallback.

    Returns:
        (section_buckets, fallback_rows)
        - section_buckets: {script_key: [row, ...]} untuk baris yang pasti di-route ke 1 skrip.
        - fallback_rows: [row, ...] baris tanpa header yang mencurigakan & perlu tie-break kandidat.
    """
    allowed = [s for s in available_fallbacks if script_hints is None or s in script_hints]
    allowed_set = set(allowed)

    section_buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in allowed}
    fallback_rows: list[dict[str, Any]] = []

    if not allowed:
        return section_buckets, fallback_rows

    current_section: Optional[str] = None
    in_latin_section: bool = False

    for i, r in enumerate(rows):
        tag, rem = infer_header_tag(r["text"])
        if tag == "__RESET__":
            current_section = None
            in_latin_section = False
            continue

        if tag is not None:
            target = _NON_LATIN_TAG_MAP.get(tag)
            if target and target in allowed_set:
                should_lock = True
                if tag in _AMBIGUOUS_NONLATIN_TAGS:
                    should_lock = _confirm_non_latin_section(rows, i, target, rem, score_min)

                if should_lock:
                    current_section = target
                    in_latin_section = False
                    # Jika kotak hanya berisi tag ISO sempit (mis. "UK:"/"RU:"/"BG:" berdiri sendiri,
                    # bukan wide box seperti "AR: خامة أمامية" yang kata Arabnya tidak terbaca Latin),
                    # pertahankan tag ASCII murni agar kode tidak bergeser.
                    if not rem and r["score"] >= 0.85:
                        narrow_tag_only = False
                        bx = r.get("box")
                        if bx is not None:
                            try:
                                pts = np.asarray(bx, dtype=np.float32)
                                bw = float(pts[:, 0].max() - pts[:, 0].min())
                                bh = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
                                narrow_tag_only = (bw / bh) <= 2.8
                            except Exception:
                                narrow_tag_only = False
                        if narrow_tag_only:
                            continue
                else:
                    current_section = None
                    in_latin_section = True
            else:
                current_section = None
                in_latin_section = tag in _DEFINITE_LATIN_TAGS

        if current_section in section_buckets:
            # Di dalam paragraf non-Latin yang sudah terkunci (RU:/BG:/KK:/UK:/EL:/AR:),
            # JANGAN buang baris walau Pass-1 Latin menghasilkan string kosong "", spasi,
            # atau 1-2 huruf acak ("K", "D C") — justru itulah baris non-Latin aslinya!
            # Hanya lewati garis potong gunting yang sangat jelas.
            t_cur = (r["text"] or "").strip()
            if not (t_cur and _CUT_LINE_RE.match(t_cur) and r["score"] >= 0.85):
                section_buckets[current_section].append(r)
            continue

        # Jika sudah berada di dalam paragraf Latin yang sahih (mis. DE:/FR:/PT:/FI:/IT:)
        # dan baris ini terbaca bersih oleh Latin, hindari selective fallback.
        # Bila tag header berikutnya korup/hilang (mis. UK: di 515 terbaca ": H") atau isi gagal baca
        # oleh Latin, tetap izinkan fallback memeriksa baris tersebut.
        if in_latin_section and is_clean_latin_line(r["text"], r["score"], r.get("box"), min_score=0.84):
            continue

        if looks_non_latin_suspect(r["text"], r["score"], r.get("box"), score_min=score_min):
            fallback_rows.append(r)

    return section_buckets, fallback_rows


def has_arabic_digits_only(text: str, section_script: Optional[str]) -> bool:
    """Pada blok AR:, baris seperti '87%' atau '100%' tetap ikut direrouting ke arabic_PP-OCRv5."""
    if section_script != "arabic":
        return False
    t = (text or "").strip()
    return any(ch.isdigit() for ch in t) and "%" in t


def select_best_fallback_candidate(
    latin_text: str,
    latin_score: float,
    candidates: list[tuple[str, float, str]],
    switch_margin: float = 0.03,
) -> tuple[str, float, str]:
    """
    Pilih hasil terbaik pada baris selective fallback.

    Aturan:
      - Kandidat non-Latin hanya valid jika mengandung karakter aksara targetnya
        (mencegah el mengubah "IT:" menjadi "Π:" tanpa alasan kuat).
      - Jika Pass-1 Latin sangat rendah (< 0.78) atau mengandung simbol korup,
        kandidat non-Latin valid cukup mencapai >= 0.72 untuk menang.
      - Jika Pass-1 Latin cukup baik (>= 0.78), non-Latin harus unggul minimal `switch_margin`.
    """
    best_txt, best_sc, best_sk = latin_text, latin_score, "latin"
    latin_corrupt = count_script_chars(latin_text)["corrupt"] > 0

    for cand_txt, cand_sc, cand_sk in candidates:
        nt = (cand_txt or "").strip()
        if not nt or not has_script_chars(nt, cand_sk):
            continue

        if latin_score < 0.78 or latin_corrupt:
            # Tetap hindari menang jika cuma tebakan 1 huruf acak
            if cand_sc >= max(0.70, best_sc - 0.05) and len(nt) >= len(latin_text.strip()):
                best_txt, best_sc, best_sk = nt, cand_sc, cand_sk
        else:
            if cand_sc >= best_sc + switch_margin:
                best_txt, best_sc, best_sk = nt, cand_sc, cand_sk

    return best_txt, best_sc, best_sk
