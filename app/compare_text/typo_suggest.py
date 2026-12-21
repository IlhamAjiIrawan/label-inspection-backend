"""
app/compare_text/typo_suggest.py — Rekomendasi perbaikan typo OCR multi-aksara (advisory-only).

Mendukung 4 aksara sesuai router OCR (`script_router.py`):
  - latin    : Latin + diakritik Eropa (ES/PT/FR/DE/IT/EN/ID + compound '/')
  - cyrillic : Sirilik (Rusia, Ukraina, Bulgaria, Kazakhstan)
  - el       : Yunani
  - arabic   : Arab

Prinsip keamanan:
  1. Saran per kata saja, tidak pernah mengubah teks secara otomatis.
  2. Token angka, persentase (100%), desimal, dan kode (RN/CA/PO/size) hanya
     ditandai (`flags`: numeric_protected), TIDAK pernah diberi saran.
  3. Tidak melintasi aksara (Latin hanya ke Latin, Sirilik hanya ke Sirilik,
     Yunani hanya ke Yunani, Arab hanya ke Arab).
  4. Token campuran homoglyph (mis. huruf Sirilik/Yunani terselip di kata Latin,
     termasuk yang disertai digit confusable seperti Р0LYESTER) dinormalkan ke
     aksara dominannya terlebih dahulu.
  5. Mode "check" mengabaikan teks/vocab Reference untuk mencegah cacat nyata
     (mis. salah cetak pada label produksi) disarankan menjadi PASS.
"""

from __future__ import annotations

import os
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:
    _rf_fuzz = None

_VOCAB_DIR = Path(__file__).resolve().parent / "vocab"
_VOCAB_FILE = _VOCAB_DIR / "care_label_en.txt"
_SCRIPT_VOCAB_FILES: Dict[str, List[Path]] = {
    "latin": [_VOCAB_DIR / "care_label_en.txt", _VOCAB_DIR / "care_label_latin_intl.txt"],
    "cyrillic": [_VOCAB_DIR / "care_label_cyrillic.txt"],
    "el": [_VOCAB_DIR / "care_label_el.txt"],
    "arabic": [_VOCAB_DIR / "care_label_arabic.txt"],
}

_CONFUSABLE_DIGIT_TO_LATIN = str.maketrans({
    "0": "O",
    "1": "I",
    "5": "S",
    "8": "B",
    "2": "Z",
})

_CONFUSABLE_DIGIT_TO_CYRILLIC = str.maketrans({
    "0": "О",
    "3": "З",
    "6": "Б",
    "1": "І",
})

_CONFUSABLE_DIGIT_TO_GREEK = str.maketrans({
    "0": "Ο",
    "3": "Ξ",
    "8": "Β",
})

# Homoglyph visual Sirilik/Yunani -> Latin (untuk token dominan Latin)
_HOMOGLYPH_TO_LATIN = {
    "\u0410": "A", "\u0430": "a",
    "\u0412": "B",
    "\u0415": "E", "\u0435": "e",
    "\u041a": "K", "\u043a": "k",
    "\u041c": "M",
    "\u041d": "H",
    "\u041e": "O", "\u043e": "o",
    "\u0420": "P", "\u0440": "p",
    "\u0421": "C", "\u0441": "c",
    "\u0422": "T",
    "\u0425": "X", "\u0445": "x",
    "\u0406": "I", "\u0456": "i",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
    "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
    "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
    "\u03a7": "X",
}

# Homoglyph visual Latin -> Sirilik (untuk token dominan Sirilik)
_HOMOGLYPH_TO_CYRILLIC = {
    "A": "\u0410", "a": "\u0430",
    "B": "\u0412",
    "E": "\u0415", "e": "\u0435",
    "K": "\u041a", "k": "\u043a",
    "M": "\u041c",
    "H": "\u041d",
    "O": "\u041e", "o": "\u043e",
    "P": "\u0420", "p": "\u0440",
    "C": "\u0421", "c": "\u0441",
    "T": "\u0422",
    "X": "\u0425", "x": "\u0445",
    "I": "\u0406", "i": "\u0456",
    "y": "\u0443",
}

# Homoglyph visual Latin/Sirilik -> Yunani (untuk token dominan Yunani)
_HOMOGLYPH_TO_GREEK = {
    "A": "\u0391", "B": "\u0392", "E": "\u0395", "Z": "\u0396",
    "H": "\u0397", "I": "\u0399", "K": "\u039a", "M": "\u039c",
    "N": "\u039d", "O": "\u039f", "P": "\u03a1", "T": "\u03a4",
    "X": "\u03a7", "Y": "\u03a5",
    "\u0410": "\u0391", "\u0412": "\u0392", "\u0415": "\u0395", "\u041a": "\u039a",
    "\u041c": "\u039c", "\u041d": "\u0397", "\u041e": "\u039f", "\u0420": "\u03a1",
    "\u0422": "\u03a4", "\u0425": "\u03a7",
}

_TOKEN_RE = re.compile(r"\S+")
_STRIP_EDGE_PUNCT_RE = re.compile(
    r"^[\(\[\{\"',.;:!?\u060c\u061b\u061f/\\]+|[\)\]\}\"',.;:!?\u060c\u061b\u061f/\\]+$"
)
_ARABIC_MARKS_RE = re.compile(r"[\u0640\u064B-\u065F\u0670]")
_CODE_PREFIX_RE = re.compile(r"^(RN|CA|PO|SKU|ART|LOT|STYLE|SZ|ID)[-_#:]?\d+", re.IGNORECASE)
_SLASH_SUB_CHARS = ("V", "I", "L", "|", "\\")

_SCRIPT_VOCAB_CACHE: Dict[str, Set[str]] = {}
_SCRIPT_COMPOUND_CACHE: Dict[str, Set[str]] = {}


def _get_settings() -> Tuple[bool, int, float, float]:
    try:
        from app import config as _cfg

        enabled = bool(getattr(_cfg, "TYPO_SUGGEST_ENABLED", True))
        max_edit = int(getattr(_cfg, "TYPO_SUGGEST_MAX_EDIT", 2))
        min_score = float(getattr(_cfg, "TYPO_SUGGEST_MIN_SCORE", 0.80))
        low_conf = float(getattr(_cfg, "OCR_CASCADE_CONF", 0.88))
        return enabled, max(1, min(3, max_edit)), min_score, low_conf
    except Exception:
        return (
            os.getenv("TYPO_SUGGEST_ENABLED", "true").lower() == "true",
            int(os.getenv("TYPO_SUGGEST_MAX_EDIT", "2")),
            float(os.getenv("TYPO_SUGGEST_MIN_SCORE", "0.80")),
            float(os.getenv("OCR_CASCADE_CONF", "0.88")),
        )


def _char_script(ch: str) -> Optional[str]:
    cp = ord(ch)
    if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "latin"
    if (0x0400 <= cp <= 0x04FF) or (0x0500 <= cp <= 0x052F):
        return "cyrillic"
    if (0x0370 <= cp <= 0x03FF) or (0x1F00 <= cp <= 0x1FFF):
        return "el"
    if (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0x08A0 <= cp <= 0x08FF):
        return "arabic"
    return None


def _count_scripts(token: str) -> Dict[str, int]:
    counts = {"latin": 0, "cyrillic": 0, "el": 0, "arabic": 0}
    for ch in token:
        sc = _char_script(ch)
        if sc in counts:
            counts[sc] += 1
    return counts


def _detect_token_script(token: str) -> str:
    counts = _count_scripts(token)
    present = [k for k, v in counts.items() if v > 0]
    if not present:
        return "other"
    if len(present) == 1:
        return present[0]
    return "mixed"


def _fold_latin_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _strip_diacritics_for_script(text: str, script: str) -> str:
    nfc = unicodedata.normalize("NFC", text)
    if script == "arabic":
        return _ARABIC_MARKS_RE.sub("", nfc)
    if script == "el":
        decomposed = unicodedata.normalize("NFKD", nfc)
        stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
        return stripped.upper()
    return nfc


def _normalize_vocab_token(raw: str, expected_script: Optional[str] = None) -> Optional[Tuple[str, str]]:
    core = _STRIP_EDGE_PUNCT_RE.sub("", unicodedata.normalize("NFC", raw or "")).strip()
    if not core:
        return None
    if any(ch.isdigit() for ch in core):
        return None

    sc = _detect_token_script(core)
    if sc not in ("latin", "cyrillic", "el", "arabic"):
        return None
    if expected_script and sc != expected_script:
        return None

    norm = _strip_diacritics_for_script(core, sc)
    if sc != "arabic":
        norm = norm.upper()
    if len(norm) < 2:
        return None
    if not all((_char_script(ch) == sc or ch == "/") for ch in norm):
        return None
    if norm.startswith("/") or norm.endswith("/") or "//" in norm:
        return None
    return norm, sc


def _load_script_caches(script: str) -> Tuple[Set[str], Set[str]]:
    if script in _SCRIPT_VOCAB_CACHE and script in _SCRIPT_COMPOUND_CACHE:
        return _SCRIPT_VOCAB_CACHE[script], _SCRIPT_COMPOUND_CACHE[script]

    words: Set[str] = set()
    compounds: Set[str] = set()
    vfiles = _SCRIPT_VOCAB_FILES.get(script, [])
    try:
        for vfile in vfiles:
            if not vfile.is_file():
                continue
            for raw_line in vfile.read_text(encoding="utf-8").splitlines():
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue
                for w in line.split():
                    parsed = _normalize_vocab_token(w, expected_script=script)
                    if not parsed:
                        continue
                    norm_tok, _ = parsed
                    if "/" in norm_tok:
                        compounds.add(norm_tok)
                        for part in norm_tok.split("/"):
                            if len(part) >= 2:
                                words.add(part)
                    else:
                        words.add(norm_tok)
    except Exception:
        if script == "latin" and not words:
            words.update({"COTTON", "POLYESTER", "MADE", "INDONESIA", "WASH", "COLD", "BLEACH", "IRON", "DRY"})

    _SCRIPT_VOCAB_CACHE[script] = words
    _SCRIPT_COMPOUND_CACHE[script] = compounds
    return words, compounds


def load_script_vocab(script: str) -> Set[str]:
    words, _ = _load_script_caches(script)
    return words


def load_base_vocab() -> Set[str]:
    return load_script_vocab("latin")


def _normalize_script_list(scripts: Optional[Sequence[str]]) -> Set[str]:
    if not scripts:
        return {"latin", "cyrillic", "el", "arabic"}
    alias = {
        "latin": "latin", "en": "latin", "eng": "latin", "id": "latin", "fr": "latin", "es": "latin", "de": "latin",
        "pt": "latin", "it": "latin",
        "cyrillic": "cyrillic", "cyr": "cyrillic", "ru": "cyrillic", "bg": "cyrillic", "uk": "cyrillic", "kk": "cyrillic",
        "el": "el", "gr": "el", "greek": "el",
        "arabic": "arabic", "ar": "arabic", "arab": "arabic",
    }
    out = {"latin"}
    for item in scripts:
        norm = alias.get(str(item or "").strip().lower())
        if norm:
            out.add(norm)
    return out


def _is_numeric_or_code(core: str) -> bool:
    if not core:
        return True
    if _CODE_PREFIX_RE.match(core):
        return True

    digits = sum(1 for c in core if c.isdigit())
    letters = sum(1 for c in core if _char_script(c) is not None)

    if "%" in core:
        # '100%' -> numeric_protected; namun '35%P0LYESTER' tetap dipecah di loop token
        return digits > 0 and letters < 3
    if any(sep in core for sep in ("/", "\\", "#")):
        # Hanya proteksi slash/simbol bila mengandung digit (mis. 10/12, #123, S/10)
        return digits > 0 or "#" in core
    if re.search(r"\d+\.\d+", core):
        return True
    if digits > 0 and letters == 0:
        return True
    if digits >= 3 or (digits >= 2 and letters < 4):
        return True
    return False


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            ins = curr[j] + 1
            dele = prev[j + 1] + 1
            sub = prev[j] + (0 if ca == cb else 1)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def _ratio_0_1(a: str, b: str) -> float:
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(a, b)) / 100.0
    return float(SequenceMatcher(None, a, b).ratio())


def _match_case(candidate_upper: str, sample: str, script: str) -> str:
    if script == "arabic":
        return candidate_upper
    if sample.islower():
        return candidate_upper.lower()
    if len(sample) > 1 and sample[0].isupper() and sample[1:].islower():
        return candidate_upper.capitalize()
    return candidate_upper


def _prepare_vocab_by_script(
    extra_vocab: Optional[Iterable[str]],
    mode: str,
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    by_script: Dict[str, Set[str]] = {}
    compounds_by_script: Dict[str, Set[str]] = {}
    for sc in ("latin", "cyrillic", "el", "arabic"):
        w, comp = _load_script_caches(sc)
        by_script[sc] = set(w)
        compounds_by_script[sc] = set(comp)

    # Prinsip keamanan 6: mode "check" DILARANG memakai kosakata Reference.
    if mode != "check" and extra_vocab:
        for item in extra_vocab:
            if not item:
                continue
            for raw in str(item).split():
                parsed = _normalize_vocab_token(raw)
                if not parsed:
                    continue
                norm_word, sc = parsed
                if "/" in norm_word:
                    compounds_by_script[sc].add(norm_word)
                    for part in norm_word.split("/"):
                        if len(part) >= 2:
                            by_script[sc].add(part)
                elif len(norm_word) >= 3:
                    by_script[sc].add(norm_word)

    return by_script, compounds_by_script


def _build_latin_fold_index(latin_vocab: Set[str]) -> Dict[str, List[str]]:
    idx: Dict[str, List[str]] = {}
    for vw in latin_vocab:
        folded = _fold_latin_diacritics(vw)
        if folded != vw:
            idx.setdefault(folded, []).append(vw)
    for k in idx:
        idx[k].sort()
    return idx


def _resolve_mixed_or_digit_token(
    core: str,
    tok_script: str,
    vocab_by_script: Dict[str, Set[str]],
    allowed_scripts: Set[str],
) -> Optional[Tuple[str, str, float, str]]:
    """
    Tangani token campur aksara (homoglyph) maupun campur digit confusable
    (mis. INDONES1A -> INDONESIA, ХЛ0ПОК -> ХЛОПОК, Р0LYESTER -> POLYESTER).
    """
    counts = _count_scripts(core)
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    dominant_sc = ranked[0][0] if ranked and ranked[0][1] > 0 else "latin"

    if dominant_sc == "cyrillic":
        order = [("cyrillic", _HOMOGLYPH_TO_CYRILLIC, _CONFUSABLE_DIGIT_TO_CYRILLIC),
                 ("latin", _HOMOGLYPH_TO_LATIN, _CONFUSABLE_DIGIT_TO_LATIN),
                 ("el", _HOMOGLYPH_TO_GREEK, _CONFUSABLE_DIGIT_TO_GREEK)]
    elif dominant_sc == "el":
        order = [("el", _HOMOGLYPH_TO_GREEK, _CONFUSABLE_DIGIT_TO_GREEK),
                 ("latin", _HOMOGLYPH_TO_LATIN, _CONFUSABLE_DIGIT_TO_LATIN),
                 ("cyrillic", _HOMOGLYPH_TO_CYRILLIC, _CONFUSABLE_DIGIT_TO_CYRILLIC)]
    else:
        order = [("latin", _HOMOGLYPH_TO_LATIN, _CONFUSABLE_DIGIT_TO_LATIN),
                 ("cyrillic", _HOMOGLYPH_TO_CYRILLIC, _CONFUSABLE_DIGIT_TO_CYRILLIC),
                 ("el", _HOMOGLYPH_TO_GREEK, _CONFUSABLE_DIGIT_TO_GREEK)]

    has_digit = any(ch.isdigit() for ch in core)
    for target_sc, hmap, dmap in order:
        if target_sc not in allowed_scripts:
            continue
        step1 = "".join(hmap.get(ch, ch) for ch in core) if tok_script == "mixed" else core
        step2 = _strip_diacritics_for_script(step1, target_sc).upper()
        if has_digit and dmap is not None:
            step2_digit = step2.translate(dmap)
        else:
            step2_digit = step2

        if _detect_token_script(step2_digit) != target_sc or any(ch.isdigit() for ch in step2_digit):
            continue

        if step2_digit in vocab_by_script[target_sc] and step2_digit != core.upper():
            diffs: List[str] = []
            for a, b in zip(core.upper(), step2_digit):
                if a != b and f"{a}→{b}" not in diffs:
                    diffs.append(f"{a}→{b}")
            reason = "confusable:" + (",".join(diffs) if diffs else ("homoglyph" if tok_script == "mixed" else "digit_to_letter"))
            score = 0.96 if tok_script == "mixed" and not has_digit else 0.95
            return _match_case(step2_digit, core, target_sc), target_sc, score, reason

    return None


def _suggest_slash_compound(
    core: str,
    tok_script: str,
    vocab_by_script: Dict[str, Set[str]],
    compounds_by_script: Dict[str, Set[str]],
    min_score: float,
) -> Optional[Tuple[List[Dict[str, Any]], str]]:
    """
    Tangani kata majemuk dengan '/' (mis. 'CHICAVEXP/EXTRA' -> 'CHICA/EXP/EXTRA')
    tanpa menyentuh kode numerik.
    """
    if tok_script not in vocab_by_script:
        return None
    cmp_core = _strip_diacritics_for_script(core, tok_script)
    if tok_script != "arabic":
        cmp_core = cmp_core.upper()

    compounds = compounds_by_script.get(tok_script, set())
    if cmp_core in compounds:
        return None  # Sudah valid persis

    # 1. Cocokkan ke daftar compound slash yang ada di vocab/katalog
    cands: List[Tuple[float, int, str, str]] = []
    for cv in compounds:
        if abs(len(cv) - len(cmp_core)) > 2:
            continue
        dist = _levenshtein(cmp_core, cv)
        if dist <= 0 or dist > 2:
            continue
        sc = _ratio_0_1(cmp_core, cv)
        if sc >= min_score:
            cands.append((sc, -dist, cv, "compound"))

    # 2. Coba rekonstruksi 1 karakter V/I/L/|/\ yang terbaca menggantikan '/' antar kata valid
    if not cands:
        vocab_words = vocab_by_script[tok_script]
        parts = cmp_core.split("/")
        repaired_variants: List[str] = []
        for idx, part in enumerate(parts):
            if part in vocab_words or len(part) < 6:
                continue
            for pos in range(2, len(part) - 2):
                if part[pos] not in _SLASH_SUB_CHARS:
                    continue
                left_p, right_p = part[:pos], part[pos + 1:]
                if left_p in vocab_words and right_p in vocab_words:
                    new_parts = list(parts)
                    new_parts[idx] = left_p + "/" + right_p
                    if all((np in vocab_words or "/" in np) for np in new_parts if np):
                        repaired = "/".join(new_parts)
                        if repaired not in repaired_variants:
                            repaired_variants.append(repaired)
                            cands.append((0.94, -1, repaired, f"confusable:{part[pos]}→/"))

    if not cands:
        return None
    cands.sort(reverse=True)
    out = [
        {"text": _match_case(vw, core, tok_script), "score": round(sc, 4), "reason": rsn}
        for sc, _nd, vw, rsn in cands[:3]
    ]
    return out, tok_script


def _iter_line_subtokens(line_str: str) -> Iterable[Tuple[str, int, int, bool]]:
    """
    Yield (core, start, end, from_slash_split) dari baris teks:
    - Token biasa tetap utuh;
    - Jika token memakai '%' diikuti kata >=3 huruf (mis. '35%P0LYESTER'),
      pecah menjadi ('35%', ...) + ('P0LYESTER', ...).
    - Jika token memakai '/' tanpa digit, yield sebagai 1 compound token lebih dulu.
    """
    for m in _TOKEN_RE.finditer(line_str):
        raw_tok = unicodedata.normalize("NFC", m.group(0))
        core = _STRIP_EDGE_PUNCT_RE.sub("", raw_tok)
        if not core:
            continue
        start_offset = raw_tok.find(core)
        tok_start = m.start() + max(0, start_offset)
        tok_end = tok_start + len(core)

        # Kasus '35%P0LYESTER' atau '65%ALGODÓN/35%POLIÉSTER'
        if "%" in core and any(ch.isalpha() for ch in core):
            pct_match = re.match(r"^(\d+(?:[.,]\d+)?%)(.+)$", core)
            if pct_match:
                num_part = pct_match.group(1)
                rest_part = pct_match.group(2).strip("/")
                yield num_part, tok_start, tok_start + len(num_part), False
                if rest_part:
                    r_off = core.find(rest_part, len(num_part))
                    yield rest_part, tok_start + r_off, tok_start + r_off + len(rest_part), False
                continue

        yield core, tok_start, tok_end, False


def suggest_corrections(
    text: str,
    mode: str = "reference",
    line_scores: Optional[Sequence[Optional[float]]] = None,
    scripts: Optional[Sequence[str]] = None,
    extra_vocab: Optional[Iterable[str]] = None,
    max_suggestions: int = 50,
) -> Dict[str, Any]:
    """
    Analisis teks OCR baris per baris dan kembalikan daftar saran typo per kata
    di 4 aksara (latin, cyrillic, el, arabic) tanpa lintas aksara.
    """
    enabled, max_edit, min_score, low_conf_thr = _get_settings()
    if not enabled:
        return {"suggestions": [], "flags": [], "enabled": False}

    clean_mode = "check" if str(mode).strip().lower() == "check" else "reference"
    allowed_scripts = _normalize_script_list(scripts)
    vocab_by_script, compounds_by_script = _prepare_vocab_by_script(extra_vocab, clean_mode)
    latin_fold_idx = _build_latin_fold_index(vocab_by_script["latin"])

    suggestions: List[Dict[str, Any]] = []
    flags: List[Dict[str, Any]] = []

    raw_lines = unicodedata.normalize("NFC", str(text or "")).splitlines()
    for line_idx, line_str in enumerate(raw_lines, start=1):
        # Flag low_confidence berdasarkan rec_score per baris dari engine OCR
        if line_scores and (line_idx - 1) < len(line_scores):
            sc_val = line_scores[line_idx - 1]
            if isinstance(sc_val, (int, float)) and float(sc_val) < low_conf_thr and line_str.strip():
                flags.append({
                    "line": line_idx,
                    "start": 0,
                    "end": len(line_str),
                    "original": line_str.strip(),
                    "score": round(float(sc_val), 4),
                    "reason": "low_confidence",
                })

        for core, tok_start, tok_end, _from_split in _iter_line_subtokens(line_str):
            if len(suggestions) >= max_suggestions:
                break

            if len(core) < 3:
                continue

            if _is_numeric_or_code(core):
                if any(ch.isdigit() for ch in core):
                    flags.append({
                        "line": line_idx,
                        "start": tok_start,
                        "end": tok_end,
                        "original": core,
                        "reason": "numeric_protected",
                    })
                continue

            tok_script = _detect_token_script(core)

            # Kasus Khusus: Token majemuk berpemisah '/' tanpa digit (mis. 'CHICAVEXP/EXTRA' atau 'COTTON/P0LYESTER')
            if "/" in core:
                slash_res = None
                if tok_script in allowed_scripts:
                    slash_res = _suggest_slash_compound(
                        core, tok_script, vocab_by_script, compounds_by_script, min_score
                    )
                if slash_res:
                    cands_out, sc_out = slash_res
                    suggestions.append({
                        "line": line_idx,
                        "start": tok_start,
                        "end": tok_end,
                        "original": core,
                        "script": sc_out,
                        "candidates": cands_out,
                        "severity": "word",
                    })
                    continue

                # Jika compound belum ketemu, periksa tiap segmen di antara '/' (mis. 'COTTON/P0LYESTER')
                seg_offset = 0
                for seg in core.split("/"):
                    seg_len = len(seg)
                    seg_start = tok_start + seg_offset
                    seg_offset += seg_len + 1
                    if len(seg) < 3 or _is_numeric_or_code(seg):
                        continue
                    seg_script = _detect_token_script(seg)
                    if seg_script == "mixed" or any(ch.isdigit() for ch in seg):
                        res_md = _resolve_mixed_or_digit_token(seg, seg_script, vocab_by_script, allowed_scripts)
                        if res_md:
                            ftxt, fsc, fscore, freason = res_md
                            suggestions.append({
                                "line": line_idx,
                                "start": seg_start,
                                "end": seg_start + seg_len,
                                "original": seg,
                                "script": fsc,
                                "candidates": [{"text": ftxt, "score": fscore, "reason": freason}],
                                "severity": "word",
                            })
                        continue
                    if seg_script in allowed_scripts and seg_script in vocab_by_script:
                        seg_cmp = _strip_diacritics_for_script(seg, seg_script)
                        if seg_script != "arabic":
                            seg_cmp = seg_cmp.upper()
                        if seg_cmp not in vocab_by_script[seg_script] and seg_script == "latin":
                            fold_hits = latin_fold_idx.get(_fold_latin_diacritics(seg_cmp), [])
                            if fold_hits:
                                suggestions.append({
                                    "line": line_idx,
                                    "start": seg_start,
                                    "end": seg_start + seg_len,
                                    "original": seg,
                                    "script": "latin",
                                    "candidates": [
                                        {"text": _match_case(fh, seg, "latin"), "score": 0.96, "reason": "diacritic"}
                                        for fh in fold_hits[:3]
                                    ],
                                    "severity": "word",
                                })
                continue

            # Kasus 1 & 2: Token campur angka confusable dan/atau homoglyph (INDONES1A, P0LYESTER, Р0LYESTER, СOTTON)
            has_digit = any(ch.isdigit() for ch in core)
            if has_digit or tok_script == "mixed":
                resolved = _resolve_mixed_or_digit_token(core, tok_script, vocab_by_script, allowed_scripts)
                if resolved:
                    fixed_txt, target_sc, r_score, r_reason = resolved
                    suggestions.append({
                        "line": line_idx,
                        "start": tok_start,
                        "end": tok_end,
                        "original": core,
                        "script": target_sc,
                        "candidates": [{"text": fixed_txt, "score": r_score, "reason": r_reason}],
                        "severity": "word",
                    })
                continue

            # Prinsip 3: Jangan melintasi aksara; lewati jika aksara tidak didukung ('other') atau tidak diizinkan
            if tok_script not in allowed_scripts or tok_script not in vocab_by_script:
                continue

            script_vocab = vocab_by_script[tok_script]
            cmp_core = _strip_diacritics_for_script(core, tok_script)
            if tok_script != "arabic":
                cmp_core = cmp_core.upper()

            if cmp_core in script_vocab:
                continue

            min_alpha_len = 3 if tok_script == "arabic" else 4
            if len(cmp_core) < min_alpha_len or not all(_char_script(ch) == tok_script for ch in cmp_core):
                continue

            # Cek pemulihan diakritik Latin terlebih dahulu (mis. ALVARO -> ÁLVARO, ALGODON -> ALGODÓN)
            if tok_script == "latin":
                folded_core = _fold_latin_diacritics(cmp_core)
                fold_hits = [vw for vw in latin_fold_idx.get(folded_core, []) if vw != cmp_core]
                if fold_hits:
                    suggestions.append({
                        "line": line_idx,
                        "start": tok_start,
                        "end": tok_end,
                        "original": core,
                        "script": "latin",
                        "candidates": [
                            {"text": _match_case(vw, core, "latin"), "score": 0.96, "reason": "diacritic"}
                            for vw in fold_hits[:3]
                        ],
                        "severity": "word",
                    })
                    continue

            eff_max_edit = 1 if len(cmp_core) <= (4 if tok_script == "arabic" else 5) else max_edit

            cands: List[Tuple[float, int, str]] = []
            for vw in script_vocab:
                if abs(len(vw) - len(cmp_core)) > eff_max_edit:
                    continue
                dist = _levenshtein(cmp_core, vw)
                if dist <= 0 or dist > eff_max_edit:
                    continue
                sc = _ratio_0_1(cmp_core, vw)
                if len(cmp_core) <= 3 and dist == 1:
                    eff_min_score = 0.65
                elif len(cmp_core) == 4 and dist == 1:
                    eff_min_score = min(min_score, 0.74)
                else:
                    eff_min_score = min_score

                if sc >= eff_min_score:
                    cands.append((sc, -dist, vw))

            if cands:
                cands.sort(reverse=True)
                top = cands[:3]
                suggestions.append({
                    "line": line_idx,
                    "start": tok_start,
                    "end": tok_end,
                    "original": core,
                    "script": tok_script,
                    "candidates": [
                        {
                            "text": _match_case(vw, core, tok_script),
                            "score": round(sc, 4),
                            "reason": "vocab",
                        }
                        for sc, _nd, vw in top
                    ],
                    "severity": "word",
                })

    return {
        "suggestions": suggestions[:max_suggestions],
        "flags": flags,
        "enabled": True,
        "mode": clean_mode,
        "supported_scripts": ["latin", "cyrillic", "el", "arabic"],
    }
