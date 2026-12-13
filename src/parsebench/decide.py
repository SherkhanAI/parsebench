"""Decision Eval: черновая разметка решений и бенч decision-моделей с вероятностями по вариантам.

Протокол: research/decision_models.md, раздел 5.
Задача T3: по выходу OCR (текст + health-флаги + скор) выбрать действие роутинга.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from parsebench.schema import PageMeta, RunRecord

T3_OPTIONS = ["accept", "retry_other_combo", "raise_tokens", "human_review", "unsure"]
T3_DESCRIPTIONS = {
    "accept": "принять результат OCR как есть",
    "retry_other_combo": "перезапустить другой комбинацией (утечка чужого алфавита, потеря цифр, искажены диакритики)",
    "raise_tokens": "перезапустить с большим лимитом токенов (обрезано или зациклилось)",
    "human_review": "отправить человеку (пусто, отказ, нечитаемо, ошибка)",
    "unsure": "не уверен, нужна дополнительная проверка",
}
ABSTAIN = "unsure"
LETTERS = "ABCDEFGHIJ"

_KK_CHARS = re.compile(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІ]")
_CYR = re.compile(r"[а-яёА-ЯЁ]")
_LAT = re.compile(r"[a-zA-Z]")


def detect_lang(text: str) -> str:
    """Грубое определение ru / kk / en по алфавиту (казахские буквы — сильный сигнал)."""
    sample = text[:4000]
    kk = len(_KK_CHARS.findall(sample))
    cyr = len(_CYR.findall(sample)) + kk
    lat = len(_LAT.findall(sample))
    if cyr == 0 and lat == 0:
        return "unknown"
    if cyr >= lat:
        return "kk" if kk / max(cyr, 1) >= 0.03 else "ru"
    return "en"


# ── T3: слабые правила ───────────────────────────────────────────────────────

def weak_label_t3(run: RunRecord) -> tuple[str, str]:
    """Черновая метка T3 по правилам протокола. Возвращает (метка, причина)."""
    h, s = run.health, run.scores
    flags = " ".join(h.flags)
    if run.status == "error":
        return "human_review", f"ошибка прогона: {run.error or '?'}"
    if h.empty_or_refusal:
        return "human_review", "пустой ответ или отказ"
    if h.truncated or h.loop_detected:
        return "raise_tokens", "обрезано по max_tokens" if h.truncated else "зацикливание"
    if any(k in flags for k in ("cjk_leak", "low_cyrillic", "num_drop")):
        return "retry_other_combo", flags
    if s.diacritic_f1 is not None and s.diacritic_f1 < 75:
        return "retry_other_combo", f"diacritic_f1={s.diacritic_f1}"
    if h.health_score >= 95 and ((s.composite is not None and s.composite >= 85) or (s.composite is None and not h.flags)):
        return "accept", f"health={h.health_score}, composite={s.composite}"
    return ABSTAIN, f"пограничный случай: health={h.health_score}, composite={s.composite}, flags={flags or '-'}"


def iter_runs(work_dir: Path) -> Iterable[tuple[PageMeta | None, RunRecord]]:
    pages: dict[str, PageMeta] = {}
    manifest = work_dir / "manifest.json"
    if manifest.exists():
        for p in json.loads(manifest.read_text(encoding="utf-8")):
            pm = PageMeta.model_validate(p)
            pages[pm.page_id] = pm
    for f in sorted((work_dir / "runs").glob("*/*.json")):
        run = RunRecord.model_validate_json(f.read_text(encoding="utf-8"))
        yield pages.get(run.page_id), run


def build_t3_labels(work_dirs: list[Path], max_text_chars: int = 3000) -> list[dict[str, Any]]:
    """Собрать примеры T3 в формате labels.jsonl с черновыми метками (verified=false)."""
    rows: list[dict[str, Any]] = []
    for wd in work_dirs:
        for page, run in iter_runs(wd):
            label, reason = weak_label_t3(run)
            text = run.text or ""
            rows.append({
                "id": f"t3_{run.combo_id}_{run.page_id}",
                "task": "T3",
                "lang": detect_lang(page.gt_text if page and page.gt_text else text),  # язык страницы, не ответа OCR
                "split": "test",
                "source_file": page.source_file if page else None,
                "input": {
                    "text": text[:max_text_chars],
                    "health_flags": list(run.health.flags),
                    "health_score": run.health.health_score,
                    "page_type": page.page_type if page else None,
                    "combo_id": run.combo_id,
                },
                "options": list(T3_OPTIONS),
                "gold": [label],
                "multi_label": False,
                "verified": False,
                "weak_reason": reason,
            })
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


# ── Предикторы: пример → вероятности по вариантам ────────────────────────────

Predictor = Callable[[dict[str, Any]], dict[str, float]]


def build_prompt(ex: dict[str, Any]) -> str:
    inp = ex["input"]
    opts = "\n".join(f"{LETTERS[i]}) {o}: {T3_DESCRIPTIONS.get(o, o)}" for i, o in enumerate(ex["options"]))
    return (
        "Ты — модуль контроля качества OCR. По распознанному тексту страницы и диагностике выбери одно действие.\n\n"
        f"Тип страницы: {inp.get('page_type') or 'неизвестно'}\n"
        f"Комбинация OCR: {inp.get('combo_id') or 'неизвестно'}\n"
        f"Health score (0-100): {inp.get('health_score')}\n"
        f"Флаги: {', '.join(inp.get('health_flags') or []) or 'нет'}\n"
        f"Текст OCR:\n<<<\n{inp.get('text', '')}\n>>>\n\n"
        f"Варианты:\n{opts}\n\n"
        "Ответь одной буквой."
    )


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    z = sum(es)
    return [e / z for e in es]


def rules_predictor() -> Predictor:
    def predict(ex: dict[str, Any]) -> dict[str, float]:
        inp = ex["input"]
        run = RunRecord(
            combo_id=inp.get("combo_id") or "?", combo_hash="", page_id=ex["id"], page_sha256="",
            text=inp.get("text", ""),
        )
        run.health.flags = list(inp.get("health_flags") or [])
        run.health.health_score = float(inp.get("health_score") or 0)
        fl = " ".join(run.health.flags)
        run.health.loop_detected = "loop" in fl
        run.health.truncated = "truncated" in fl
        run.health.empty_or_refusal = "empty_or_refusal" in fl
        label, _ = weak_label_t3(run)
        return {o: (1.0 if o == label else 0.0) for o in ex["options"]}
    return predict


def mlx_predictor(model_id: str) -> Predictor:
    """Локальная causal LM через mlx_lm: одна прямая проходка, вероятности букв вариантов."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    import mlx.core as mx
    from mlx_lm import load

    model, tok = load(model_id)
    letter_ids: dict[str, int] = {}
    for ch in LETTERS:
        ids = tok.encode(ch, add_special_tokens=False)
        letter_ids[ch] = ids[-1]

    def predict(ex: dict[str, Any]) -> dict[str, float]:
        msgs = [{"role": "user", "content": build_prompt(ex)}]
        try:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = tok.encode(prompt, add_special_tokens=False)
        logits = model(mx.array([ids]))[0, -1].astype(mx.float32)
        n = len(ex["options"])
        vals = [logits[letter_ids[LETTERS[i]]].item() for i in range(n)]
        return dict(zip(ex["options"], _softmax(vals)))
    return predict


def openai_predictor(model: str, base_url: str, api_key: str | None) -> Predictor:
    """OpenAI-совместимый API: max_tokens=1 + top_logprobs, вероятности букв вариантов."""
    import httpx

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=120)

    def predict(ex: dict[str, Any]) -> dict[str, float]:
        r = client.post("/chat/completions", json={
            "model": model, "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20,
            "messages": [{"role": "user", "content": build_prompt(ex)}],
        })
        r.raise_for_status()
        top = r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        n = len(ex["options"])
        lp = {LETTERS[i]: -1e9 for i in range(n)}
        for t in top:
            k = t["token"].strip().rstrip(")").upper()
            if k in lp:
                lp[k] = max(lp[k], t["logprob"])
        return dict(zip(ex["options"], _softmax([lp[LETTERS[i]] for i in range(n)])))
    return predict


def decision_request(ex: dict[str, Any]) -> dict[str, Any]:
    """Запрос в общем формате decision-моделей (Perplexity Decider / Cloudflare Clef / Jev SystemOne)."""
    inp = ex["input"]
    return {
        "state": {
            "page_type": inp.get("page_type"),
            "ocr_combo": inp.get("combo_id"),
            "health_score": inp.get("health_score"),
            "health_flags": inp.get("health_flags") or [],
            "ocr_text": inp.get("text", ""),
        },
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "Что делать с результатом OCR этой страницы?",
                "criteria": {o: T3_DESCRIPTIONS.get(o, o) for o in ex["options"]},
            },
        },
    }


def decider_predictor(repo: str) -> Predictor:
    """Нативные decision-чекпоинты на torch (MPS/CUDA/CPU): своя readout-голова, не causal LM."""
    import os
    import sys

    import torch
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    path = Path(snapshot_download(repo))
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    if (path / "joint_schema_model.py").exists():  # Cloudflare Clef
        sys.path.insert(0, str(path))
        from joint_schema_model import load_release_model, systemone

        model, processor = load_release_model(str(path), device=device)

        def call(req: dict[str, Any]) -> dict[str, Any]:
            return systemone(model, processor, {"model": repo, **req})
    elif (path / "source" / "src").exists():  # Perplexity Decider
        sys.path.insert(0, str(path / "source" / "src"))
        import pplx_decider.model as pm
        from pplx_decider import Decider

        if device == "mps":
            # Вне CUDA Decider грузит float32 (~18 GB для 4B). На MPS держим bf16 (~9 GB):
            # авторы оценивают расхождение bf16 с эталоном в |Δp| ≈ 0.002.
            orig_backbone = pm._backbone
            pm._backbone = lambda ckpt, cfg, _dtype: orig_backbone(ckpt, cfg, torch.bfloat16)
            try:
                decider = Decider.from_pretrained(path, device=device)
            finally:
                pm._backbone = orig_backbone
            decider.readout.to(torch.bfloat16)
        else:
            decider = Decider.from_pretrained(path, device=device)
        call = decider.decide
    else:
        raise ValueError(f"{repo}: не похоже на decision-чекпоинт (нет joint_schema_model.py или source/src)")

    def predict(ex: dict[str, Any]) -> dict[str, float]:
        probs = call(decision_request(ex))["answers"]["action"]["probabilities"]
        return {o: float(probs.get(o, 0.0)) for o in ex["options"]}
    return predict


def make_predictor(spec: str, api_key: str | None = None) -> Predictor:
    """spec: rules | mlx:<hf_repo> | decider:<hf_repo> | openai:<model>@<base_url>."""
    if spec == "rules":
        return rules_predictor()
    kind, _, rest = spec.partition(":")
    if kind == "mlx" and rest:
        return mlx_predictor(rest)
    if kind == "decider" and rest:
        return decider_predictor(rest)
    if kind == "openai" and "@" in rest:
        model, _, url = rest.partition("@")
        return openai_predictor(model, url, api_key)
    raise ValueError(f"Неизвестная модель '{spec}'. Формат: rules | mlx:<hf_repo> | decider:<hf_repo> | openai:<model>@<base_url>")


# ── Метрики ──────────────────────────────────────────────────────────────────

def _pctl(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def compute_metrics(preds: list[dict[str, Any]], n_bins: int = 10) -> dict[str, Any]:
    """preds: [{gold, pred, conf, probs, lang, latency_s}] → метрики протокола."""
    n = len(preds)
    if n == 0:
        return {"n": 0}
    correct = [p["pred"] == p["gold"] for p in preds]
    labels = sorted({p["gold"] for p in preds} | {p["pred"] for p in preds})
    f1s = []
    for c in labels:
        tp = sum(1 for p in preds if p["pred"] == c and p["gold"] == c)
        fp = sum(1 for p in preds if p["pred"] == c and p["gold"] != c)
        fn = sum(1 for p in preds if p["pred"] != c and p["gold"] == c)
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    brier = statistics.fmean(
        sum((p["probs"].get(o, 0.0) - (1.0 if o == p["gold"] else 0.0)) ** 2 for o in p["probs"]) for p in preds
    )
    bins: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for p, ok in zip(preds, correct):
        bins[min(n_bins - 1, int(p["conf"] * n_bins))].append((p["conf"], ok))
    ece = sum(len(b) / n * abs(statistics.fmean(c for c, _ in b) - statistics.fmean(1.0 if k else 0.0 for _, k in b)) for b in bins.values())
    # Decision Score AA: 50 × (1 + c − (p − c)²), p — вероятность выбранного ответа, c ∈ {0,1}
    dscore = statistics.fmean(50 * (1 + c - (p["conf"] - c) ** 2) for p, c in ((p, 1.0 if ok else 0.0) for p, ok in zip(preds, correct)))
    answered = [ok for p, ok in zip(preds, correct) if p["pred"] != ABSTAIN]
    lat = [p["latency_s"] for p in preds if p.get("latency_s") is not None]
    return {
        "n": n,
        "accuracy": round(100 * sum(correct) / n, 1),
        "macro_f1": round(100 * statistics.fmean(f1s), 1) if f1s else None,
        "ece": round(ece, 3),
        "brier": round(brier, 3),
        "decision_score": round(dscore, 1),
        "abstention_rate": round(100 * sum(1 for p in preds if p["pred"] == ABSTAIN) / n, 1),
        "selective_accuracy": round(100 * sum(answered) / len(answered), 1) if answered else None,
        "latency_p50_s": round(_pctl(lat, 0.5), 3) if lat else None,
        "latency_p95_s": round(_pctl(lat, 0.95), 3) if lat else None,
    }


def run_bench(
    examples: list[dict[str, Any]],
    spec: str,
    abstain_below: float | None = None,
    api_key: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    predictor = make_predictor(spec, api_key)
    load_s = time.perf_counter() - t0
    preds: list[dict[str, Any]] = []
    for i, ex in enumerate(examples, 1):
        t = time.perf_counter()
        probs = predictor(ex)
        dt = time.perf_counter() - t
        pred, conf = max(probs.items(), key=lambda kv: kv[1])
        if abstain_below is not None and conf < abstain_below and ABSTAIN in probs:
            pred = ABSTAIN
        preds.append({
            "id": ex["id"], "lang": ex.get("lang", "unknown"), "gold": ex["gold"][0], "pred": pred,
            "conf": conf, "probs": {k: round(v, 4) for k, v in probs.items()}, "latency_s": round(dt, 4),
        })
        if on_progress:
            on_progress(i, len(examples))
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in preds:
        by_lang[p["lang"]].append(p)
    return {
        "model": spec,
        "load_s": round(load_s, 2),
        "abstain_below": abstain_below,
        "overall": compute_metrics(preds),
        "by_lang": {lang: compute_metrics(ps) for lang, ps in sorted(by_lang.items())},
        "gold_distribution": dict(Counter(p["gold"] for p in preds)),
        "predictions": preds,
    }
