"""
app/compare_text/ref_matcher.py — Multi-Reference Auto-Matching Engine.

Mencocokkan hasil pembacaan OCR 4 slot (front1, front2, back1, back2) + ikon
perawatan dari tahap split-preview terhadap Pool Reference Aktif (1..N kandidat)
menggunakan 3 lapis evaluasi:
  1. Discriminating Tokens (ekstraksi token unik antar kandidat + match_keywords).
  2. Multi-Slot RapidFuzz / Difflib Similarity (via app.compare_text.similarity).
  3. Care Symbol (ISO 3758) Tie-Breaker + Size/Numeric Conflict Guard.

Keputusan akhir:
  - "confident" : skor top-1 >= min_score dan margin terhadap top-2 >= min_margin.
  - "ambiguous" : skor top-1 >= min_score tetapi margin < min_margin (butuh konfirmasi 1-klik).
  - "unknown"   : skor top-1 < min_score (label di luar pool aktif).
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from app.compare_text.similarity import normalize_canonical, score_pair

SLOTS_ORDER = ("front1", "front2", "back1", "back2")

_KW_SPLIT_RE = re.compile(r"[,;|\n]+")
_ICON_BRACKET_RE = re.compile(r"^\[(.*)\]$")

# Token generik care label yang terlalu umum untuk dijadikan pembeda tunggal
_GENERIC_STOPWORDS = {
    "100", "COTTON", "POLYESTER", "MADE", "IN", "WASH", "COLD", "WARM",
    "NOT", "DO", "BLEACH", "IRON", "DRY", "CLEAN", "TUMBLE", "LOW",
    "EN", "ES", "FR", "PT", "DE", "IT", "NL", "TR", "RU", "BG", "EL", "AR",
    "CARE", "LABEL", "SHELL", "LINING", "BODY",
}


def _is_blank(txt: Optional[str]) -> bool:
    t = (txt or "").strip().lower()
    return t in ("", "none")


def _canon_tokens(text: str) -> Set[str]:
    canon = normalize_canonical(text or "", keep_decimal=True)
    if not canon:
        return set()
    return {tok for tok in canon.split() if tok and tok != "NONE"}


def _parse_match_keywords(raw: Optional[str]) -> Tuple[List[str], Set[str]]:
    """
    Parse kolom opsional match_keywords (mis. "SIZE M, POLO-2026") menjadi:
      - phrases: daftar frasa kanonikal (exact phrase match)
      - tokens: himpunan token kanonikal dari keyword
    """
    if not raw or not str(raw).strip():
        return [], set()

    phrases: List[str] = []
    tokens: Set[str] = set()
    for part in _KW_SPLIT_RE.split(str(raw)):
        c = normalize_canonical(part, keep_decimal=True)
        if not c:
            continue
        phrases.append(c)
        for tok in c.split():
            if tok:
                tokens.add(tok)
    return phrases, tokens


def _parse_icon_labels(icon_val: Any) -> Set[str]:
    """Ekstrak daftar nama ikon ISO 3758 uppercase dari dict icon_summary atau string formatted_text."""
    if not icon_val:
        return set()

    formatted = ""
    if isinstance(icon_val, dict):
        formatted = str(icon_val.get("formatted_text") or "")
        if not formatted and isinstance(icon_val.get("labels"), list):
            return {
                normalize_canonical(str(x), keep_decimal=True)
                for x in icon_val["labels"]
                if str(x or "").strip()
            }
    elif isinstance(icon_val, str):
        formatted = icon_val

    formatted = formatted.strip()
    if not formatted or formatted == "[]":
        return set()

    m = _ICON_BRACKET_RE.match(formatted)
    if m:
        formatted = m.group(1)

    labels: Set[str] = set()
    for part in formatted.split(","):
        c = normalize_canonical(part, keep_decimal=True)
        if c and c != "UNKNOWN SYMBOL":
            labels.add(c)
    return labels


def _extract_slot_icons(icons_map: Optional[Dict[str, Any]]) -> Set[str]:
    out: Set[str] = set()
    if not isinstance(icons_map, dict):
        return out
    for slot in SLOTS_ORDER:
        out |= _parse_icon_labels(icons_map.get(slot))
    return out


def _score_icon_sets(scan_icons: Set[str], ref_icons: Set[str]) -> Optional[float]:
    if not scan_icons or not ref_icons:
        return None
    inter = len(scan_icons & ref_icons)
    union = len(scan_icons | ref_icons)
    return (inter / union) if union else None


def _phrase_in_text(phrase: str, canon_text: str, token_set: Set[str]) -> bool:
    if not phrase or not canon_text:
        return False
    p_toks = phrase.split()
    if len(p_toks) == 1:
        return p_toks[0] in token_set
    # Pastikan kecocokan batas kata utuh pada teks kanonikal
    return f" {phrase} " in f" {canon_text} "


def _normalize_slots(raw_slots: Optional[Dict[str, Any]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    src = raw_slots if isinstance(raw_slots, dict) else {}
    for slot in SLOTS_ORDER:
        val = src.get(slot)
        out[slot] = str(val).strip() if val is not None else ""
    return out


def match_reference_candidates(
    slot_texts: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    slot_icons: Optional[Dict[str, Any]] = None,
    min_score: Optional[float] = None,
    min_margin: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Evaluasi dan ranking seluruh kandidat Reference terhadap hasil OCR scan.

    Returns:
        {
          "status": "confident" | "ambiguous" | "unknown",
          "matched_set_key": str | None,
          "confidence": float,
          "margin": float,
          "min_score": float,
          "min_margin": float,
          "candidates": [...],
          "elapsed_ms": float,
        }
    """
    t0 = time.perf_counter()

    if min_score is None:
        try:
            from app.config import AUTO_MATCH_MIN_SCORE
            min_score = float(AUTO_MATCH_MIN_SCORE)
        except Exception:
            min_score = 0.70

    if min_margin is None:
        try:
            from app.config import AUTO_MATCH_MIN_MARGIN
            min_margin = float(AUTO_MATCH_MIN_MARGIN)
        except Exception:
            min_margin = 0.05

    scan_slots = _normalize_slots(slot_texts)
    scan_non_blank_parts = [scan_slots[s] for s in SLOTS_ORDER if not _is_blank(scan_slots[s])]
    scan_all_canon = normalize_canonical(" ".join(scan_non_blank_parts), keep_decimal=True)
    scan_all_tokens = _canon_tokens(" ".join(scan_non_blank_parts))
    scan_icon_set = _extract_slot_icons(slot_icons)

    if not candidates:
        return {
            "status": "unknown",
            "matched_set_key": None,
            "confidence": 0.0,
            "margin": 0.0,
            "min_score": round(min_score, 4),
            "min_margin": round(min_margin, 4),
            "candidates": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Jika hasil scan sama sekali tidak punya teks (semua blank / kosong)
    scan_has_text = bool(scan_non_blank_parts)

    # Pre-ekstrak informasi tiap kandidat untuk menghitung Document Frequency (df) token
    prep_cands: List[Dict[str, Any]] = []
    token_df: Dict[str, int] = {}

    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            continue
        set_key = str(cand.get("set_key") or "").strip()
        if not set_key:
            continue
        c_slots = _normalize_slots(cand.get("slots"))
        c_non_blank = [c_slots[s] for s in SLOTS_ORDER if not _is_blank(c_slots[s])]
        c_tokens = _canon_tokens(" ".join(c_non_blank))
        kw_phrases, kw_tokens = _parse_match_keywords(cand.get("match_keywords"))
        c_icon_set = _extract_slot_icons(cand.get("icons"))

        all_for_df = c_tokens | kw_tokens
        for tok in all_for_df:
            token_df[tok] = token_df.get(tok, 0) + 1

        prep_cands.append({
            "idx": idx,
            "set_key": set_key,
            "name": str(cand.get("name") or set_key),
            "sheet_count": int(cand.get("sheet_count") or 1),
            "slots": c_slots,
            "tokens": c_tokens,
            "has_text": bool(c_non_blank),
            "kw_phrases": kw_phrases,
            "kw_tokens": kw_tokens,
            "icon_set": c_icon_set,
        })

    if not prep_cands:
        return {
            "status": "unknown",
            "matched_set_key": None,
            "confidence": 0.0,
            "margin": 0.0,
            "min_score": round(min_score, 4),
            "min_margin": round(min_margin, 4),
            "candidates": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    num_cands = len(prep_cands)

    # Tentukan anchor tokens unik (df == 1) untuk masing-masing kandidat bila num_cands >= 2
    for pc in prep_cands:
        if num_cands >= 2:
            unique_auto = {
                t for t in pc["tokens"]
                if token_df.get(t, 0) == 1 and t not in _GENERIC_STOPWORDS
            }
            unique_kw = {
                t for t in pc["kw_tokens"]
                if token_df.get(t, 0) == 1
            }
            pc["anchors"] = unique_auto | unique_kw
        else:
            pc["anchors"] = set(pc["kw_tokens"])

    # Evaluasi skor per kandidat
    scored_results: List[Dict[str, Any]] = []

    for i, pc in enumerate(prep_cands):
        # 1. Multi-slot text similarity
        weighted_sum = 0.0
        total_weight = 0.0
        slot_scores: Dict[str, Optional[float]] = {}

        for slot in SLOTS_ORDER:
            s_txt = scan_slots[slot]
            r_txt = pc["slots"][slot]
            s_blank = _is_blank(s_txt)
            r_blank = _is_blank(r_txt)

            if s_blank and r_blank:
                # Kedua slot kosong -> kecocokan struktural ringan
                if scan_has_text or pc["has_text"]:
                    weighted_sum += 0.25 * 1.0
                    total_weight += 0.25
                slot_scores[slot] = None
            elif s_blank != r_blank:
                # Salah satu kosong sedangkan pasangannya berteks -> tidak cocok
                total_weight += 1.0
                slot_scores[slot] = 0.0
            else:
                sp = score_pair(r_txt, s_txt)
                sc = float(sp.get("score") or 0.0)
                weighted_sum += 1.0 * sc
                total_weight += 1.0
                slot_scores[slot] = round(sc, 4)

        text_score = (weighted_sum / total_weight) if total_weight > 0 else (1.0 if (not scan_has_text and not pc["has_text"]) else 0.0)

        # 2. Discriminating anchor tokens & explicit match_keywords
        anchors: Set[str] = pc["anchors"]
        kw_phrases: List[str] = pc["kw_phrases"]
        matched_anchors = sorted(anchors & scan_all_tokens) if anchors else []
        matched_kw_phrases = [p for p in kw_phrases if _phrase_in_text(p, scan_all_canon, scan_all_tokens)]

        has_anchor_signal = bool(anchors) or bool(kw_phrases)
        anchor_score: Optional[float] = None
        if has_anchor_signal:
            denom = len(anchors) + len(kw_phrases)
            hits = len(matched_anchors) + len(matched_kw_phrases)
            anchor_score = (hits / denom) if denom > 0 else 0.0

        # Conflict guard: apakah hasil scan justru cocok dengan anchor EKSKLUSIF milik kandidat lain?
        other_anchors: Set[str] = set()
        for j, other in enumerate(prep_cands):
            if j != i:
                other_anchors |= other["anchors"]
        # Hanya anggap konflik bila token tidak dimiliki kandidat ini
        exclusive_other = other_anchors - pc["tokens"] - pc["kw_tokens"]
        conflicting_anchors = sorted(exclusive_other & scan_all_tokens)
        conflict_penalty = min(0.25, 0.15 * len(conflicting_anchors)) if conflicting_anchors else 0.0

        # 3. Care symbol (ISO 3758) tie-breaker
        icon_score = _score_icon_sets(scan_icon_set, pc["icon_set"])

        # Gabungkan bobot aktif
        w_text = 0.75
        w_anchor = 0.20 if anchor_score is not None else 0.0
        w_icon = 0.05 if icon_score is not None else 0.0
        w_sum = w_text + w_anchor + w_icon
        # Redistribusi sisa bobot ke text_score agar skala selalu 0..1
        if w_sum < 1.0:
            w_text += (1.0 - w_sum)

        raw_combined = (
            w_text * text_score
            + w_anchor * (anchor_score or 0.0)
            + w_icon * (icon_score or 0.0)
        )
        final_score = max(0.0, min(1.0, raw_combined - conflict_penalty))

        scored_results.append({
            "set_key": pc["set_key"],
            "name": pc["name"],
            "sheet_count": pc["sheet_count"],
            "score": round(final_score, 4),
            "text_score": round(text_score, 4),
            "anchor_score": round(anchor_score, 4) if anchor_score is not None else None,
            "icon_score": round(icon_score, 4) if icon_score is not None else None,
            "conflict_penalty": round(conflict_penalty, 4),
            "matched_anchors": matched_anchors,
            "matched_keywords": matched_kw_phrases,
            "conflicting_anchors": conflicting_anchors,
            "slot_scores": slot_scores,
        })

    # Urutkan skor tertinggi; tie-breaker: anchor_score -> text_score -> jumlah matched_anchors
    scored_results.sort(
        key=lambda x: (
            x["score"],
            x["anchor_score"] if x["anchor_score"] is not None else -1.0,
            x["text_score"],
            len(x["matched_anchors"]) + len(x["matched_keywords"]),
        ),
        reverse=True,
    )

    top1 = scored_results[0]
    top2 = scored_results[1] if len(scored_results) > 1 else None
    margin = round(top1["score"] - top2["score"], 4) if top2 else 1.0

    if not scan_has_text:
        # Scan benar-benar kosong: hanya cocok bila top1 juga kosong penuh
        if top1["score"] >= min_score and (top2 is None or margin >= min_margin):
            status = "confident"
        elif top1["score"] >= min_score:
            status = "ambiguous"
        else:
            status = "unknown"
    elif top1["score"] < min_score:
        status = "unknown"
    elif top2 is not None and margin < min_margin:
        status = "ambiguous"
    else:
        status = "confident"

    matched_set_key = top1["set_key"] if status == "confident" else None

    return {
        "status": status,
        "matched_set_key": matched_set_key,
        "confidence": top1["score"],
        "margin": margin,
        "min_score": round(min_score, 4),
        "min_margin": round(min_margin, 4),
        "candidates": scored_results,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
