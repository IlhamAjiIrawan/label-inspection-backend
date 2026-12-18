"""
app/compare_text/typo_suggest.py — Rekomendasi perbaikan typo OCR multi-aksara (advisory-only).

Mendukung 4 aksara sesuai router OCR (`script_router.py`):
  - latin    : Latin + diakritik Eropa
  - cyrillic : Sirilik (Rusia, Ukraina, Bulgaria, Kazakhstan)
  - el       : Yunani
  - arabic   : Arab

Prinsip keamanan:
  1. Saran per kata saja, tidak pernah mengubah teks secara otomatis.
  2. Token angka, persentase (100%), desimal, dan kode (RN/CA/PO/size) hanya
     ditandai (`flags`: numeric_protected), TIDAK pernah diberi saran.
  3. Tidak melintasi aksara (Latin hanya ke Latin, Sirilik hanya ke Sirilik,
     Yunani hanya ke Yunani, Arab hanya ke Arab).
  4. Token campuran homoglyph (mis. huruf Sirilik terselip di kata Latin atau
     sebaliknya) dinormalkan ke aksara dominannya terlebih dahulu.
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
_SCRIPT_VOCAB_FILES: Dict[str, Path] = {
    "latin": _VOCAB_DIR / "care_label_en.txt",
    "cyrillic": _VOCAB_DIR / "care_label_cyrillic.txt",
    "el": _VOCAB_DIR / "care_label_el.txt",
    "arabic": _VOCAB_DIR / "care_label_arabic.txt",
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
_STRIP_EDGE_PUNCT_CHARS = "([{\"'.,;:!?\u060c\u061b\u061f"
_STRIP_EDGE_PUNCT_RE = re.compile(r"^[\(\[\{\"',.;:!?\u060c\u061b\u061f]+|[\)\]\}\"',.;:!?\u060c\u061b\u061f]+$")
_ARABIC_MARKS_RE = re.compile(r"[\u0640\u064B-\u065F\u0670]")
_CODE_PREFIX_RE = re.compile(r"^(RN|CA|PO|SKU|ART|LOT|STYLE|SZ|ID)[-_#:]?\d+", re.IGNORECASE)

_SCRIPT_VOCAB_CACHE: Dict[str, Set[str]] = {}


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


def _strip_diacritics_for_script(text: str, script: str) -> str:
    if script == "arabic":
        return _ARABIC_MARKS_RE.sub("", text)
    if script == "el":
        decomposed = unicodedata.normalize("NFKD", text)
        stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
        return stripped.upper()
    return text


def _normalize_vocab_token(raw: str, expected_script: Optional[str] = None) -> Optional[Tuple[str, str]]:
    core = _STRIP_EDGE_PUNCT_RE.sub("", raw or "").strip()
    if not core:
        return None
    sc = _detect_token_script(core)
    if sc not in ("latin", "cyrillic", "el", "arabic"):
        return None
    if expected_script and sc != expected_script:
        return None
    if any(ch.isdigit() for ch in core):
        return None

    norm = _strip_diacritics_for_script(core, sc)
    if sc != "arabic":
        norm = norm.upper()
    min_len = 2 if sc == "arabic" else 2
    if len(norm) < min_len:
        return None
    if not all(_char_script(ch) == sc for ch in norm):
        return None
    return norm, sc


def load_script_vocab(script: str) -> Set[str]:
    if script in _SCRIPT_VOCAB_CACHE:
        return _SCRIPT_VOCAB_CACHE[script]

    words: Set[str] = set()
    vfile = _SCRIPT_VOCAB_FILES.get(script)
    try:
        if vfile and vfile.is_file():
            for raw_line in vfile.read_text(encoding="utf-8").splitlines():
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue
                for w in line.split():
                    parsed = _normalize_vocab_token(w, expected_script=script)
                    if parsed:
                        words.add(parsed[0])
    except Exception:
        if script == "latin":
            words.update({"COTTON", "POLYESTER", "MADE", "INDONESIA", "WASH", "COLD", "BLEACH", "IRON", "DRY"})

    _SCRIPT_VOCAB_CACHE[script] = words
    return words


def load_base_vocab() -> Set[str]:
    return load_script_vocab("latin")


def _normalize_script_list(scripts: Optional[Sequence[str]]) -> Set[str]:
    if not scripts:
        return {"latin", "cyrillic", "el", "arabic"}
    alias = {
        "latin": "latin", "en": "latin", "eng": "latin", "id": "latin", "fr": "latin", "es": "latin", "de": "latin",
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
    if "%" in core:
        return True
    if _CODE_PREFIX_RE.match(core):
        return True
    if any(sep in core for sep in ("/", "\\", "#")):
        return True
    if re.search(r"\d+\.\d+", core):
        return True

    digits = sum(1 for c in core if c.isdigit())
    letters = sum(1 for c in core if _char_script(c) is not None)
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


def _prepare_vocab_by_script(extra_vocab: Optional[Iterable[str]], mode: str) -> Dict[str, Set[str]]:
    by_script: Dict[str, Set[str]] = {
        sc: set(load_script_vocab(sc))
        for sc in ("latin", "cyrillic", "el", "arabic")
    }
    # Prinsip keamanan 6: mode "check" DILARANG memakai kosakata Reference.
    if mode != "check" and extra_vocab:
        for item in extra_vocab:
            if not item:
                continue
            for raw in str(item).split():
                parsed = _normalize_vocab_token(raw)
                if parsed:
                    norm_word, sc = parsed
                    if len(norm_word) >= 3:
                        by_script[sc].add(norm_word)
    return by_script


def _resolve_mixed_homoglyph(
    core: str,
    vocab_by_script: Dict[str, Set[str]],
    allowed_scripts: Set[str],
) -> Optional[Tuple[str, str]]:
    """
    Coba normalkan token campuran homoglyph ke aksara dominannya:
    - Latin dominan -> coba ganti homoglyph Sirilik/Yunani menjadi Latin.
    - Sirilik dominan -> coba ganti homoglyph Latin menjadi Sirilik.
    - Yunani dominan -> coba ganti homoglyph Latin/Sirilik menjadi Yunani.
    """
    counts = _count_scripts(core)
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    dominant_sc = ranked[0][0] if ranked and ranked[0][1] > 0 else "latin"

    attempts: List[Tuple[str, Dict[str, str]]] = []
    if dominant_sc == "cyrillic":
        attempts = [
            ("cyrillic", _HOMOGLYPH_TO_CYRILLIC),
            ("latin", _HOMOGLYPH_TO_LATIN),
            ("el", _HOMOGLYPH_TO_GREEK),
        ]
    elif dominant_sc == "el":
        attempts = [
            ("el", _HOMOGLYPH_TO_GREEK),
            ("latin", _HOMOGLYPH_TO_LATIN),
            ("cyrillic", _HOMOGLYPH_TO_CYRILLIC),
        ]
    else:
        attempts = [
            ("latin", _HOMOGLYPH_TO_LATIN),
            ("cyrillic", _HOMOGLYPH_TO_CYRILLIC),
            ("el", _HOMOGLYPH_TO_GREEK),
        ]

    for target_sc, hmap in attempts:
        if target_sc not in allowed_scripts:
            continue
        fixed = "".join(hmap.get(ch, ch) for ch in core)
        if fixed == core:
            continue
        if _detect_token_script(fixed) != target_sc:
            continue
        norm = _strip_diacritics_for_script(fixed, target_sc).upper()
        if norm in vocab_by_script[target_sc]:
            return _match_case(norm, core, target_sc), target_sc
    return None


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
    across 4 scripts (latin, cyrillic, el, arabic) tanpa lintas aksara.
    """
    enabled, max_edit, min_score, low_conf_thr = _get_settings()
    if not enabled:
        return {"suggestions": [], "flags": [], "enabled": False}

    clean_mode = "check" if str(mode).strip().lower() == "check" else "reference"
    allowed_scripts = _normalize_script_list(scripts)
    vocab_by_script = _prepare_vocab_by_script(extra_vocab, clean_mode)
    suggestions: List[Dict[str, Any]] = []
    flags: List[Dict[str, Any]] = []

    raw_lines = str(text or "").splitlines()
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

        for m in _TOKEN_RE.finditer(line_str):
            if len(suggestions) >= max_suggestions:
                break

            raw_tok = m.group(0)
            core = _STRIP_EDGE_PUNCT_RE.sub("", raw_tok)
            if not core:
                continue
            start_offset = raw_tok.find(core)
            tok_start = m.start() + max(0, start_offset)
            tok_end = tok_start + len(core)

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

            # Kasus 1: Token huruf bercampur angka confusable (mis. INDONES1A, ХЛ0ПОК, ΒΑΜΒΑΚ1->tidak, dsb.)
            has_digit = any(ch.isdigit() for ch in core)
            if has_digit:
                digit_map = None
                if tok_script == "latin":
                    digit_map = _CONFUSABLE_DIGIT_TO_LATIN
                elif tok_script == "cyrillic":
                    digit_map = _CONFUSABLE_DIGIT_TO_CYRILLIC
                elif tok_script == "el":
                    digit_map = _CONFUSABLE_DIGIT_TO_GREEK

                if digit_map and tok_script in allowed_scripts:
                    fixed_upper = _strip_diacritics_for_script(core, tok_script).upper().translate(digit_map)
                    if fixed_upper in vocab_by_script[tok_script] and fixed_upper != core.upper():
                        diff_desc = []
                        for a, b in zip(core.upper(), fixed_upper):
                            if a != b and f"{a}→{b}" not in diff_desc:
                                diff_desc.append(f"{a}→{b}")
                        reason = "confusable:" + (",".join(diff_desc) if diff_desc else "digit_to_letter")
                        suggestions.append({
                            "line": line_idx,
                            "start": tok_start,
                            "end": tok_end,
                            "original": core,
                            "script": tok_script,
                            "candidates": [{
                                "text": _match_case(fixed_upper, core, tok_script),
                                "score": 0.95,
                                "reason": reason,
                            }],
                            "severity": "word",
                        })
                continue

            # Kasus 2: Token campuran homoglyph (Latin <-> Sirilik <-> Yunani)
            if tok_script == "mixed":
                resolved = _resolve_mixed_homoglyph(core, vocab_by_script, allowed_scripts)
                if resolved:
                    fixed_txt, target_sc = resolved
                    suggestions.append({
                        "line": line_idx,
                        "start": tok_start,
                        "end": tok_end,
                        "original": core,
                        "script": target_sc,
                        "candidates": [{
                            "text": fixed_txt,
                            "score": 0.96,
                            "reason": "confusable:homoglyph",
                        }],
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

            # Pastikan seluruh karakter di core milik skrip target (hindari tanda hubung/simbol tengah)
            min_alpha_len = 3 if tok_script == "arabic" else 4
            if len(cmp_core) < min_alpha_len or not all(_char_script(ch) == tok_script for ch in cmp_core):
                continue

            # Batas edit jarak aman sesuai panjang kata per aksara
            if len(cmp_core) <= (4 if tok_script == "arabic" else 5):
                eff_max_edit = 1
            else:
                eff_max_edit = max_edit

            cands: List[Tuple[float, int, str]] = []
            for vw in script_vocab:
                if abs(len(vw) - len(cmp_core)) > eff_max_edit:
                    continue
                dist = _levenshtein(cmp_core, vw)
                if dist <= 0 or dist > eff_max_edit:
                    continue
                sc = _ratio_0_1(cmp_core, vw)
                # Kata pendek 3-4 huruf dengan 1 edit jarak punya rasio natural ~0.67-0.75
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
