from parsebench.decide import ABSTAIN, compute_metrics, detect_lang, rules_predictor, weak_label_t3
from parsebench.schema import RunRecord


def _run(**kw):
    r = RunRecord(combo_id="c", combo_hash="", page_id="p", page_sha256="", text="текст")
    for k, v in kw.items():
        setattr(r.health, k, v) if hasattr(r.health, k) else setattr(r.scores, k, v)
    return r


def test_weak_labels():
    assert weak_label_t3(_run(empty_or_refusal=True))[0] == "human_review"
    assert weak_label_t3(_run(truncated=True))[0] == "raise_tokens"
    assert weak_label_t3(_run(flags=["cjk_leak (3.0%)"]))[0] == "retry_other_combo"
    assert weak_label_t3(_run(diacritic_f1=60.0))[0] == "retry_other_combo"
    assert weak_label_t3(_run(health_score=100.0, composite=90.0))[0] == "accept"
    assert weak_label_t3(_run(health_score=100.0, composite=70.0))[0] == ABSTAIN
    assert weak_label_t3(_run(health_score=100.0))[0] == "accept"  # нет эталона и нет флагов


def test_detect_lang():
    assert detect_lang("Қазақстан Республикасының қаржы есебі") == "kk"
    assert detect_lang("Финансовая отчётность компании за 2025 год") == "ru"
    assert detect_lang("Annual report of the company") == "en"


def test_metrics_perfect_and_wrong():
    probs = {"accept": 1.0, "unsure": 0.0}
    m = compute_metrics([{"gold": "accept", "pred": "accept", "conf": 1.0, "probs": probs, "latency_s": 0.1}])
    assert m["accuracy"] == 100.0 and m["ece"] == 0.0 and m["brier"] == 0.0 and m["decision_score"] == 100.0
    m = compute_metrics([{"gold": "unsure", "pred": "accept", "conf": 1.0, "probs": probs, "latency_s": 0.1}])
    assert m["accuracy"] == 0.0 and m["decision_score"] == 0.0 and m["abstention_rate"] == 0.0


def test_rules_predictor_sees_only_reference_free_input():
    ex = {"id": "x", "options": ["accept", "raise_tokens", ABSTAIN],
          "input": {"text": "t", "health_flags": ["truncated_max_tokens"], "health_score": 80}}
    assert rules_predictor()(ex)["raise_tokens"] == 1.0
