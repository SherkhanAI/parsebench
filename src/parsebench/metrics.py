"""Reference-based metrics + 4 deterministic zero-label health evaluators."""

from __future__ import annotations

import re
import zlib
from collections import Counter

from rapidfuzz.distance import Levenshtein

from parsebench.schema import EvalScores, PageMeta, RunRecord, ZeroLabelHealth

DIACRITIC_SETS: dict[str, set[str]] = {
    "kk": set("әғқңөұүһі"),
    "tr": set("çğıöşü"),
    "uz": set("ўқғҳ"),
    "uk": set("ґєії"),
}

CYR_ALL = re.compile(r"[а-яёәғқңөұүһіўґєії]")
LAT_ALL = re.compile(r"[a-zçğıöşü]")
CJK_ALL = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
GARBAGE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
REFUSAL_RE = re.compile(r"(i'm sorry|i cannot|as an ai|cannot transcribe|не могу распознать)", re.I)


def strip_markup(txt: str) -> str:
    s = re.sub(r"<!--.*?-->", " ", txt, flags=re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[|#*_`~>]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_for_ned(txt: str) -> str:
    s = strip_markup(txt).lower()
    s = s.replace("ё", "е").replace("\u00a0", " ").replace("—", "-").replace("–", "-")
    s = re.sub(r"[^\w\s.,%+-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokenize(txt: str) -> list[str]:
    return re.findall(r"[a-zа-яәғқңөұүһіўґєіїçğıöşü0-9]+", norm_for_ned(txt))


def extract_numbers(txt: str) -> list[str]:
    """Extract financial numbers & percentages, normalizing accounting negatives (328 647) -> -328647."""
    clean = strip_markup(txt)
    clean = re.sub(r"\(\s*((?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?%?)\s*\)", r"-\1", clean)
    # Число с разрядами через пробел («368 988») или без них («368988», «2023»): оба написания — одно число
    raw = re.findall(r"(?<!\w)-?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?%?(?!\w)", clean)
    out = []
    for n in raw:
        v = re.sub(r"[ \u00a0\u202f]", "", n).replace(",", ".")
        digits = v.lstrip("-").replace(".", "").replace("%", "")
        if len(digits) >= 2:
            out.append(v)
    return out


def multiset_f1(pred: list[str], gt: list[str]) -> float:
    if not pred and not gt:
        return 100.0
    if not pred or not gt:
        return 0.0
    cp, cg = Counter(pred), Counter(gt)
    inter = sum((cp & cg).values())
    p = inter / sum(cp.values())
    r = inter / sum(cg.values())
    return round(200.0 * p * r / (p + r), 1) if (p + r) else 0.0


def score_against_gt(pred_text: str, gt_text: str, languages: list[str]) -> EvalScores:
    """Compute uniform RU/KK/EN Composite + Num-F1 + target diacritic F1."""
    p_ned = norm_for_ned(pred_text)
    g_ned = norm_for_ned(gt_text)
    if not g_ned:
        one_minus_ned = 0.0
    else:
        dist = Levenshtein.distance(p_ned, g_ned)
        one_minus_ned = round(max(0.0, 1.0 - dist / max(len(p_ned), len(g_ned), 1)) * 100.0, 1)

    tok_f1 = multiset_f1(tokenize(pred_text), tokenize(gt_text))
    num_f1 = multiset_f1(extract_numbers(pred_text), extract_numbers(gt_text))
    composite = round(0.40 * tok_f1 + 0.35 * num_f1 + 0.25 * one_minus_ned, 1)

    target_diacritics: set[str] = set()
    for lang in languages:
        target_diacritics |= DIACRITIC_SETS.get(lang.lower(), set())

    diac_f1: float | None = None
    if target_diacritics:
        gt_d = [c for c in strip_markup(gt_text).lower() if c in target_diacritics]
        if gt_d:
            pr_d = [c for c in strip_markup(pred_text).lower() if c in target_diacritics]
            diac_f1 = multiset_f1(pr_d, gt_d)

    return EvalScores(
        composite=composite,
        one_minus_ned=one_minus_ned,
        token_f1=tok_f1,
        num_f1=num_f1,
        diacritic_f1=diac_f1,
    )


def evaluate_zero_label(
    text: str,
    page: PageMeta,
    languages: list[str],
    gen_tokens: int = 0,
    max_tokens: int = 2600,
) -> ZeroLabelHealth:
    """4 deterministic zero-label health checks (work on scanned docs without GT)."""
    clean = strip_markup(text)
    flags: list[str] = []
    penalty = 0.0

    # 1. Loop / Degeneration Detector (zlib compression + 4-gram repetition)
    raw_bytes = clean.encode("utf-8")
    if len(raw_bytes) >= 80:
        zlib_ratio = round(len(zlib.compress(raw_bytes, level=6)) / len(raw_bytes), 3)
    else:
        zlib_ratio = 1.0

    toks = tokenize(clean)
    if len(toks) >= 12:
        ngrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        unique_ratio = len(set(ngrams)) / len(ngrams)
        ngram4_repeat = round(1.0 - unique_ratio, 3)
    else:
        ngram4_repeat = 0.0

    loop_detected = (len(raw_bytes) >= 200 and zlib_ratio < 0.20) or (len(toks) >= 25 and ngram4_repeat > 0.55)
    if loop_detected:
        flags.append(f"loop (zlib={zlib_ratio:.2f}, rep4={ngram4_repeat:.2f})")
        penalty += 45.0

    # 2. Script Purity & Garbage Health
    low = clean.lower()
    cyr_n = len(CYR_ALL.findall(low))
    lat_n = len(LAT_ALL.findall(low))
    cjk_n = len(CJK_ALL.findall(low))
    letters_tot = max(cyr_n + lat_n + cjk_n, 1)

    langs_set = {l.lower() for l in languages}
    expects_cyr = bool(langs_set & {"ru", "kk", "uk", "uz"})
    expects_cjk = bool(langs_set & {"zh", "ja", "ko"})

    if expects_cyr:
        target_ratio = round((cyr_n + 0.5 * lat_n) / letters_tot, 3)
        foreign_ratio = round(cjk_n / letters_tot, 3) if not expects_cjk else 0.0
    else:
        target_ratio = round(lat_n / letters_tot, 3)
        foreign_ratio = round(cjk_n / letters_tot, 3) if not expects_cjk else 0.0

    garbage_n = len(GARBAGE_RE.findall(text))
    garbage_ratio = round(garbage_n / max(len(text), 1), 4)

    if foreign_ratio > 0.02:
        flags.append(f"cjk_leak ({foreign_ratio * 100:.1f}%)")
        penalty += min(35.0, foreign_ratio * 400.0)
    if expects_cyr and len(low) >= 80 and (cyr_n / letters_tot) < 0.35:
        flags.append(f"low_cyrillic ({cyr_n / letters_tot * 100:.0f}%)")
        penalty += 30.0
    if garbage_ratio > 0.005:
        flags.append("garbage_chars")
        penalty += 10.0

    # 3. Ink-to-Chars & Truncation
    dark = max(page.dark_pixel_ratio, 0.01)
    ink_chars_ratio = round(len(clean) / (dark * 10000.0), 3)
    empty_or_refusal = len(clean) < 25 or bool(REFUSAL_RE.search(clean[:200]))
    if empty_or_refusal:
        flags.append("empty_or_refusal")
        penalty += 50.0

    truncated = max_tokens > 0 and gen_tokens >= int(0.98 * max_tokens)
    if truncated:
        flags.append("truncated_max_tokens")
        penalty += 15.0

    nums = extract_numbers(clean)
    health_score = round(max(0.0, 100.0 - penalty), 1)
    return ZeroLabelHealth(
        zlib_ratio=zlib_ratio,
        ngram4_repeat_ratio=ngram4_repeat,
        loop_detected=loop_detected,
        target_script_ratio=min(1.0, target_ratio),
        foreign_leak_ratio=foreign_ratio,
        garbage_char_ratio=garbage_ratio,
        ink_chars_ratio=ink_chars_ratio,
        empty_or_refusal=empty_or_refusal,
        truncated=truncated,
        num_count=len(nums),
        health_score=health_score,
        flags=flags,
    )


def apply_consensus_anomalies(records: list[RunRecord]) -> None:
    """Flag records whose extracted number count deviates sharply from page median across combos."""
    by_page: dict[str, list[RunRecord]] = {}
    for rec in records:
        if rec.status == "ok":
            by_page.setdefault(rec.page_id, []).append(rec)

    for recs in by_page.values():
        if len(recs) < 3:
            continue
        counts = sorted(r.health.num_count for r in recs)
        median = counts[len(counts) // 2]
        if median < 6:
            continue
        for r in recs:
            if r.health.num_count < median * 0.45:
                r.health.consensus_num_anomaly = True
                if "num_drop_vs_consensus" not in r.health.flags:
                    r.health.flags.append(f"num_drop ({r.health.num_count} vs med {median})")
                    r.health.health_score = round(max(0.0, r.health.health_score - 15.0), 1)
