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


def has_dominant_script(text: str, script: str) -> bool:
    """
    K2: Pastikan aksara target dominan (cegah false-switch 1 huruf seperti 'πT:' atau 'ΕIHUUH...').
    - Untuk teks >= 3 huruf alfabet: minimal 2 huruf skrip target dan >= 50% total huruf alfabet.
    - Untuk teks <= 2 huruf alfabet: 100% harus dari skrip target (tidak boleh campur).
    """
    if not text:
        return False
    c = count_script_chars(text)
    target_n = c.get(script, 0)
    total_alpha = c["latin"] + c["cyrillic"] + c["el"] + c["arabic"]
    if target_n == 0 or total_alpha == 0:
        return False
    if total_alpha <= 2:
        return target_n == total_alpha
    return target_n >= 2 and (target_n / total_alpha) >= 0.50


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


# Tag kode bahasa / margin (ISO 2 huruf, EN (US)/(EU), atau tag ukuran seperti TALLA/TAM)
_HEADER_COLON_RE = re.compile(
    r"^\s*([^\s:.()]{1,6}(?:\s*\((?:US|EU)\))?)\s*[:.]",
    re.IGNORECASE,
)
# Header Arab RTL ketika Pass-1 Latin membaca titik dua di kiri (":AR", "as :AR")
_RTL_ARABIC_HEADER_END_RE = re.compile(r"(?:^|\s)[:.]\s*(AR|АР|АR)\s*$", re.IGNORECASE)
_RTL_ARABIC_HEADER_START_RE = re.compile(r"^\s*[:.]\s*(AR|АР|АR)(?:\s+(.*))?$", re.IGNORECASE)
_CUT_LINE_RE = re.compile(
    r"^(?:[\s\-xX×*>_=.|/\\\u2013\u2014\u2212\u2700-\u2704]+|(?=.*[\-\u2013\u2014\u2212_])[\s\-xXyY×*>_=.|/\\\u2013\u2014\u2212\u2700-\u2704]+)$"
)
_SCISSORS_SOLO_RE = re.compile(r"^[yY8\u2700-\u2704]$")
_PAGE_LINE_RE = re.compile(r"^\s*page\s*\d+\s*/\s*\d+\s*$", re.IGNORECASE)
_PURE_NUM_META_RE = re.compile(r"^\s*(?:RN#|CA#|\d+(?:[.,/]\d+)?%?)\b", re.IGNORECASE)

# Normalisasi lookalike ASCII / Sirilik / Yunani untuk kode header 2 huruf
_LOOKALIKE_TAG_ALIASES = {
    "ΕΛ": "EL", "ЕЛ": "EL",
    "FL": "FI", "F": "FI",
    "КК": "KK", "ΚΚ": "KK", "КK": "KK", "KК": "KK",
    "ВG": "BG", "БГ": "BG", "ВГ": "BG",
    "РУ": "RU", "РU": "RU",
    "АР": "AR", "АR": "AR",
    "УК": "UK", "УK": "UK",
    "СR": "SR", "ХР": "HR",
    "ΠT": "IT",
}

def _normalize_header_code(raw_code: str) -> str:
    code = (raw_code or "").split("(")[0].strip().upper().rstrip(":.")
    return _LOOKALIKE_TAG_ALIASES.get(code, code)


def _box_aspect_ratio(box: Any) -> float | None:
    if box is None:
        return None
    try:
        pts = np.asarray(box, dtype=np.float32)
        bw = float(pts[:, 0].max() - pts[:, 0].min())
        bh = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
        return bw / bh
    except Exception:
        return None


def _is_wide_sparse_box(text: str, box: Any, counts: dict[str, int] | None = None) -> bool:
    """True bila kotak teks lebar namun huruf Latin sangat minim (indikasi kata non-Latin hilang)."""
    aspect = _box_aspect_ratio(box)
    if aspect is None or aspect <= 4.2:
        return False
    c = counts if counts is not None else count_script_chars(text)
    if c["latin"] > 4:
        return False
    # Izinkan sedikit lebih longgar untuk baris seperti "G: LA: 87%" (10 char di box aspek 7+)
    # asalkan bukan kalimat Latin utuh.
    if len(text) <= max(10, int(aspect * 1.45)):
        return not is_clean_latin_line(text, 0.90, None, min_score=0.86)
    return False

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
    "TALLA", "TAM", "SIZE", "TAILLE", "GR",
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


def is_edge_scissors_artifact(text: str, box: Any, img_h: int) -> bool:
    """
    True bila token tunggal hasil OCR (`'Y'`, `'y'`, `'✂'`) berada di pita tepi atas/bawah
    garis potong (`y <= 18%` atau `y >= 82%` tinggi gambar) sehingga aman disaring sebagai artefak gunting.
    """
    t = (text or "").strip()
    if not _SCISSORS_SOLO_RE.match(t):
        return False
    if box is None or img_h <= 0:
        return False
    try:
        pts = np.asarray(box, dtype=np.float32)
        cy = float(0.5 * (pts[:, 1].min() + pts[:, 1].max()))
        rel_y = cy / float(img_h)
        return rel_y <= 0.18 or rel_y >= 0.82
    except Exception:
        return False


def _is_confirmed_cut_line(text: str, box: Any = None, score: float = 1.0) -> bool:
    """
    Bedakan garis potong gunting nyata (`- - - -`, `---x--`) dari halusinasi 1-2 tanda baca
    Pass-1 Latin (mis. `'-'` pada baris Arab `بلد المنشأ : اندونسيا` di kotak teks biasa).
    """
    t = (text or "").strip()
    if not t or not _CUT_LINE_RE.match(t):
        return False
    compact = "".join(t.split())
    if len(compact) >= 3:
        return True
    if score < 0.85 and box is not None:
        try:
            pts = np.asarray(box, dtype=np.float32)
            if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] >= 2:
                bw = float(pts[:, 0].max() - pts[:, 0].min())
                bh = float(pts[:, 1].max() - pts[:, 1].min())
                if bw >= 60.0 and bh >= 20.0 and (bw / max(bh, 1.0)) < 9.0:
                    return False
        except Exception:
            pass
    return True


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
    if _PAGE_LINE_RE.match(t) or (_CUT_LINE_RE.match(t) and len("".join(t.split())) >= 3):
        return "__RESET__", ""

    m = _HEADER_COLON_RE.match(t)
    if m:
        upper_code = _normalize_header_code(m.group(1))
        rem = t[m.end():].strip()
        if upper_code in _NON_LATIN_TAG_MAP or upper_code in _DEFINITE_LATIN_TAGS:
            return upper_code, rem

    # Pola header Arab RTL (":AR", "as :AR", ":AR ...") saat Pass-1 Latin membalik posisi ':'
    m_rtl_start = _RTL_ARABIC_HEADER_START_RE.match(t)
    if m_rtl_start:
        rem = (m_rtl_start.group(2) or "").strip()
        return "AR", rem

    m_rtl_end = _RTL_ARABIC_HEADER_END_RE.search(t)
    if m_rtl_end:
        rem = t[:m_rtl_end.start()].strip()
        return "AR", rem

    # Toleransi OCR ketika titik dua ':' hilang setelah tag non-Latin (mis. "RU ..." / "EL ..." / "КК ...")
    # Hindari salah tangkap kata Latin campuran seperti "El HUUHTELUAINETTA" (FI) atau "El cuerpo" (ES).
    parts = t.split(None, 1)
    raw_head = parts[0].strip().rstrip(":.")
    if raw_head.isupper() or len(parts) == 1:
        head = _normalize_header_code(raw_head)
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

    # Cek kepadatan karakter terhadap lebar box (menangkap baris Arab/Sirilik campur "87% 100%" yang katanya hilang)
    aspect = _box_aspect_ratio(box)
    if aspect is not None and aspect > 5.0 and len(t) < max(6, int(aspect * 1.1)):
        return False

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

    if _PAGE_LINE_RE.match(t) or _is_confirmed_cut_line(t, box=box, score=score):
        return False
    low = t.lower()
    if "rn#" in low or "ca#" in low:
        return False

    c = count_script_chars(t)
    # Jika Pass-1 Latin hanya membaca 1-2 tanda baca ber-skor rendah pada kotak teks normal
    # (mis. '-' pada baris Arab), wajib masuk fallback non-Latin.
    if _CUT_LINE_RE.match(t) and not _is_confirmed_cut_line(t, box=box, score=score):
        return True
    # Baris komposisi/persentase di kotak lebar ("87%  13%", "100%  :", "10%") sering kehilangan
    # kata Sirilik/Arab di Pass-1 Latin; periksa lebar box SEBELUM filter noise huruf==0.
    if _is_wide_sparse_box(t, box, c):
        return True

    if is_noise_or_cut_line(t):
        return False

    # Baris sangat pendek seperti "IT:", "DE:", "RN# 88387" jangan masuk fallback non-Latin
    tag, rem = infer_header_tag(t)
    if tag in _DEFINITE_LATIN_TAGS and (not rem or is_clean_latin_line(rem, score, None, min_score=0.82)):
        return False

    # Tag 1-huruf tak dikenal di awal baris (mis. "G: A: 87%", "G: LA: 87%", "R: :")
    # sering merupakan tag non-Latin yang terpotong/salah baca Pass-1 ("BG:", "RU:").
    if re.match(r"^\s*[A-Za-z]\s*[:.]", t) and tag is None and not is_clean_latin_line(t, score, None, min_score=0.86):
        return True

    if c["corrupt"] > 0:
        return True

    if score < score_min:
        # Baris pendek 2-3 huruf seperti "IT:", "Fl:", atau "FR:" yang skornya ~0.78 jangan masuk fallback
        if len(t) <= 4 and _normalize_header_code(t) in _DEFINITE_LATIN_TAGS:
            return False
        return True

    # Fragmentasi 1 huruf saat Latin memaksa membaca Sirilik/Arab ("A K YP P", "AR al", "HE A")
    words = [w.strip(".,:/()-") for w in t.split() if w.strip(".,:/()-")]
    if len(words) >= 2:
        single_alpha = sum(1 for w in words if len(w) == 1 and w.isalpha())
        if single_alpha / len(words) >= 0.5:
            return True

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
    # Soft-hint policy:
    # - Header eksplisit terkonfirmasi (RU:/BG:/KK:/UK:/EL:/AR:/:AR) SELALU diizinkan
    #   pada seluruh `available_fallbacks` agar kegagalan baca 1 aksara di Reference
    #   tidak melumpuhkan Check Label.
    # - `script_hints` tetap dipakai untuk menyaring selective `fallback_rows` (baris
    #   tanpa header) sehingga kecepatan & presisi tie-break di /check tetap terjaga.
    all_available = list(available_fallbacks)
    all_available_set = set(all_available)
    fallback_allowed = [s for s in available_fallbacks if script_hints is None or s in script_hints]

    section_buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in all_available}
    fallback_rows: list[dict[str, Any]] = []

    if not all_available:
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
            if target and target in all_available_set:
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
                        aspect = _box_aspect_ratio(r.get("box"))
                        narrow_tag_only = aspect is not None and aspect <= 2.8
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

        if fallback_allowed and looks_non_latin_suspect(r["text"], r["score"], r.get("box"), score_min=score_min):
            fallback_rows.append(r)

    return section_buckets, fallback_rows


def plan_post_fallback_propagation(
    rows: list[dict[str, Any]],
    fallback_resolved_idxs: set[int],
    available_fallbacks: Sequence[str],
    script_hints: Optional[set[str]] = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Propagasikan kunci section bila selective fallback baru saja menemukan header
    non-Latin (mis. "КК: ..." yang di Pass-1 Latin terbaca "K: H N:").
    Baris di bawahnya yang masih berlabel Latin (bukan header baru/cut-line) akan
    direrouting sekali dalam 1 batch ke skrip yang baru terungkap.
    """
    allowed = set(available_fallbacks)
    extra_buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in allowed}
    if not allowed or not fallback_resolved_idxs:
        return extra_buckets

    revealed_section: Optional[str] = None
    for r in rows:
        tag, rem = infer_header_tag(r["text"])
        if tag == "__RESET__":
            revealed_section = None
            continue
        if tag is not None:
            target = _NON_LATIN_TAG_MAP.get(tag)
            if r["idx"] in fallback_resolved_idxs and target in allowed and r.get("script") == target:
                revealed_section = target
                continue
            revealed_section = None
            continue

        if (
            revealed_section in extra_buckets
            and r["idx"] not in fallback_resolved_idxs
            and r.get("script") == "latin"
        ):
            t_cur = (r["text"] or "").strip()
            if not (t_cur and _CUT_LINE_RE.match(t_cur) and r["score"] >= 0.85):
                extra_buckets[revealed_section].append(r)

    return extra_buckets


def has_arabic_digits_only(text: str, section_script: Optional[str]) -> bool:
    """Pada blok AR:, baris seperti '87%' atau '100%' tetap ikut direrouting ke arabic_PP-OCRv5."""
    if section_script != "arabic":
        return False
    t = (text or "").strip()
    return any(ch.isdigit() for ch in t) and "%" in t


def _box_y_bounds(box: Any, left_edge: bool = False) -> tuple[float, float] | None:
    if not box:
        return None
    try:
        pts = np.asarray(box, dtype=np.float32)
        if left_edge and len(pts) >= 4:
            # Pada label miring, posisi vertikal tepi kiri kotak lebar (2 titik paling kiri)
            # jauh lebih akurat dibandingkan min/max seluruh kotak untuk mencocokkan tag margin kiri.
            order = np.argsort(pts[:, 0])
            left_pts = pts[order[:2]]
            return float(left_pts[:, 1].min()), float(left_pts[:, 1].max())
        return float(pts[:, 1].min()), float(pts[:, 1].max())
    except Exception:
        return None


def reorder_left_margin_headers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    K1: Pada label miring/kolom terpisah, tag bahasa margin kiri ("HR:", "TR:", "EL:", "DE:", "UK")
    kadang berposisi y_min sedikit lebih rendah dari baris pertama teks kanannya sehingga
    sorting y_min/10 meletakkannya setelah baris ke-1 (atau ke-2 pada foto miring).
    Pindahkan tag berdiri sendiri mundur ke sebelum baris pasangannya berdasarkan rentang
    vertikal tepi kiri kotak teks (`left_edge=True`).
    """
    if len(rows) < 2:
        return rows

    ordered = list(rows)
    for idx in range(1, len(ordered)):
        j = idx
        while j > 0:
            cur = ordered[j]
            prev = ordered[j - 1]
            tag, rem = infer_header_tag(cur.get("text", ""))
            aspect = _box_aspect_ratio(cur.get("box"))

            if (
                tag is None
                or tag == "__RESET__"
                or rem
                or (aspect is not None and aspect > 3.0)
                or float(cur.get("x_min", 0.0)) >= float(prev.get("x_min", 0.0)) - 12.0
            ):
                break

            cb = _box_y_bounds(cur.get("box"), left_edge=True)
            pb = _box_y_bounds(prev.get("box"), left_edge=True)
            if cb is None or pb is None:
                break

            cy0, cy1 = cb
            py0, py1 = pb
            dy = cy0 - py0
            yc_cur = 0.5 * (cy0 + cy1)
            yc_prev = 0.5 * (py0 + py1)

            if -150.0 <= dy < 0.0 and yc_cur < yc_prev:
                # Pada label miring, posisi tepi kiri tag sudah lebih tinggi dari tepi kiri
                # baris isi sebelumnya (terbalik saat sort global y_min karena sisi kanan miring ke atas).
                should_swap = True
            elif 0.0 <= dy <= 28.0:
                ch = max(1.0, cy1 - cy0)
                ph = max(1.0, py1 - py0)
                ov_prev = max(0.0, min(cy1, py1) - max(cy0, py0)) / min(ch, ph)
                dist_prev = abs(yc_cur - yc_prev)

                ov_next = 0.0
                dist_next = float("inf")
                if j + 1 < len(ordered):
                    nb = _box_y_bounds(ordered[j + 1].get("box"), left_edge=True)
                    if nb is not None:
                        ny0, ny1 = nb
                        nh = max(1.0, ny1 - ny0)
                        ov_next = max(0.0, min(cy1, ny1) - max(cy0, ny0)) / min(ch, nh)
                        dist_next = abs(yc_cur - 0.5 * (ny0 + ny1))

                # Jangan geser jika baris sebelumnya jauh lebih tinggi tanpa overlap yang jelas
                # atau bila baris berikutnya lebih cocok secara vertikal.
                should_swap = (ov_prev > ov_next and dist_prev <= dist_next + 4.0) or (
                    ov_prev == ov_next and ov_prev > 0.25 and dist_prev + 2.0 < dist_next
                )
            else:
                should_swap = False

            if not should_swap:
                break

            ordered[j - 1], ordered[j] = cur, prev
            j -= 1

    return ordered


def select_best_fallback_candidate(
    latin_text: str,
    latin_score: float,
    candidates: list[tuple[str, float, str]],
    switch_margin: float = 0.03,
    neighbor_script: Optional[str] = None,
) -> tuple[str, float, str]:
    """
    Pilih hasil terbaik pada baris selective fallback berbasis konsistensi isi & tetangga
    (bukan sekadar selisih skor mentah, karena 2 model sering sama-sama >= 0.85).

    Aturan:
      - Kandidat non-Latin hanya valid jika aksara target dominan (`has_dominant_script`).
      - Jika Pass-1 Latin sangat rendah (< 0.78) atau mengandung simbol korup,
        kandidat non-Latin valid cukup mencapai >= 0.70 untuk menang.
      - Jika Pass-1 Latin hanya berisi angka/simbol (`latin_zero_alpha`) pada box lebar
        dan kandidat memulihkan kata aksara target, kandidat menang pada >= 0.75.
      - Jika kandidat cocok dengan `neighbor_script` non-Latin, margin switching dilonggarkan
        (cukup `cand_sc >= best_sc - 0.02` bila kemurnian aksara target >= 0.75).
      - Sebaliknya, non-Latin harus unggul minimal `switch_margin` dan kemurnian aksara lebih tinggi.
    """
    best_txt, best_sc, best_sk = latin_text, latin_score, "latin"
    best_rank = -1.0
    latin_counts = count_script_chars(latin_text)
    latin_corrupt = latin_counts["corrupt"] > 0
    latin_alpha = latin_counts["latin"] + latin_counts["cyrillic"] + latin_counts["el"] + latin_counts["arabic"]
    latin_zero_alpha = latin_alpha == 0
    latin_sparse_alpha = latin_alpha <= 4

    for cand_txt, cand_sc, cand_sk in candidates:
        nt = (cand_txt or "").strip()
        if not nt or not has_dominant_script(nt, cand_sk):
            continue

        cc = count_script_chars(nt)
        total_alpha = max(1, cc["latin"] + cc["cyrillic"] + cc["el"] + cc["arabic"])
        purity = cc.get(cand_sk, 0) / total_alpha
        neighbor_bonus = 0.04 if (neighbor_script and cand_sk == neighbor_script) else 0.0
        rank = cand_sc + (0.05 * purity) + neighbor_bonus

        wins = False
        if latin_score < 0.78 or latin_corrupt:
            if cand_sc >= max(0.70, latin_score - 0.05) and len(nt) >= len(latin_text.strip()):
                wins = True
        elif (
            latin_zero_alpha
            and cc.get(cand_sk, 0) >= 4
            and purity >= 0.75
            and len(nt) >= len(latin_text.strip()) + 3
        ):
            if cand_sc >= 0.75:
                wins = True
        elif (
            latin_sparse_alpha
            and cc.get(cand_sk, 0) >= 6
            and purity >= 0.75
            and len(nt) >= len(latin_text.strip()) + 5
        ):
            # Pass-1 Latin hanya membaca <=4 huruf (mis. "R: :", "G: A: 87%", ": 100%")
            # sementara model skrip target memulihkan >=6 huruf murni dengan skor kuat.
            if cand_sc >= 0.80:
                wins = True
        elif neighbor_script and cand_sk == neighbor_script and purity >= 0.75:
            if cand_sc >= latin_score - 0.02:
                wins = True
        else:
            if cand_sc >= latin_score + switch_margin and purity >= 0.65:
                wins = True

        if wins and rank > best_rank:
            best_txt, best_sc, best_sk = nt, cand_sc, cand_sk
            best_rank = rank

    return best_txt, best_sc, best_sk
