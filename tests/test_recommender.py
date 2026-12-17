import pytest

from parsebench.hardware import HardwareProfile, profile_hardware
from parsebench.recommender import Intents, recommend_configuration


@pytest.fixture(scope="module")
def hw() -> HardwareProfile:
    return profile_hardware()


def _i(hw, q, **kw):
    return recommend_configuration(hw, q, explicit=Intents(**kw) if kw else None)


def test_negation_and_privacy(hw):
    p = _i(hw, "не облако! только локально, сканы с телефона")
    assert p.intents["where"] == "local" and p.intents["docs"] == "scanned"
    assert _i(hw, "договоры, интернет нельзя").intents["where"] == "local"


def test_priority_comparison(hw):
    assert _i(hw, "качество важнее скорости").intents["priority"] == "accuracy"
    assert _i(hw, "speed matters more than accuracy").intents["priority"] == "fast"


def test_language_defaults_to_query_language(hw):
    assert _i(hw, "просто текст из договоров").intents["languages"] == ["ru"]
    assert _i(hw, "plain text contracts").intents["languages"] == ["en"]
    assert _i(hw, "Маған шот-фактураларды тану керек").intents["languages"] == ["kk"]


def test_weak_kazakh_laptop(hw):
    hw = hw.model_copy(update={"ram_gb": 24.0})  # «слабый ноутбук» без цифры → 8 GB, даже на раннере с 7 GB
    p = _i(hw, "Маған қазақша шот-фактураларды тану керек, ноутбук әлсіз")
    assert p.intents["ram_gb"] == 8.0 and p.intents["priority"] == "fast"
    assert p.intent_sources["ram_gb"] == "text"


def test_explicit_overrides_text_and_sources(hw):
    p = _i(hw, "облако можно", where="local", languages=["kk"], ram_gb=8)
    assert p.intents["where"] == "local" and p.intents["languages"] == ["kk"]
    assert p.intent_sources["where"] == "flag" and p.intent_sources["ram_gb"] == "flag"


def test_clarify_lists_defaulted_fields(hw):
    p = _i(hw, "что-нибудь посоветуй")
    assert any("документы" in c for c in p.clarify_ru)
    assert not _i(hw, "", languages=["ru"], docs="general", where="any").clarify_ru


def test_kazakh_docs_exclude_models_without_kk(hw, monkeypatch):
    from parsebench import recommender

    monkeypatch.setitem(recommender.MODEL_META["ppocr5_cpu"], "supports_kk", False)
    p = _i(hw, "", languages=["kk"], priority="fast", ram_gb=8)
    assert "ppocr5_cpu" not in [s.combo_id for s in p.selected]
    assert any(e.combo_id == "ppocr5_cpu" and "казах" in e.reason_ru for e in p.excluded)


def test_invalid_values():
    assert Intents(docs="scans").validate_values()
    assert Intents(languages=["de"]).validate_values()
    assert not Intents(docs="scanned", languages=["ru", "kk"]).validate_values()


def test_cloud_from_text_is_never_applied(hw):
    p = _i(hw, "можно через API, документы не секретные, отчёты с таблицами")
    assert p.intents["where"] != "cloud"
    assert any("--where cloud" in c for c in p.clarify_ru)
    assert "openai_gpt4o_mini" not in [s.combo_id for s in p.selected] or not hw.backends.get("mlx")


def test_explicit_cloud_flag_is_applied(hw):
    p = _i(hw, "отчёты", where="cloud")
    assert p.intents["where"] == "cloud" and p.intent_sources["where"] == "flag"
    assert not any("--where cloud" in c for c in p.clarify_ru)


def test_model_catches_indirect_local(hw):
    q = "Только казахский текст. Из-за авторских прав загрузка на чужой сервер исключена."
    assert recommend_configuration(hw, q, use_model=False).intents["where"] != "local"  # regex не видит
    assert _i(hw, q).intents["where"] == "local"


def test_regex_only_mode(hw):
    p = recommend_configuration(hw, "сканы на казахском", use_model=False)
    assert p.engine == "rules" and p.intents["languages"] == ["kk"]


def test_limits_and_emphasis_in_natural_queries(hw):
    p = _i(hw, "Сканы на казахском, главное точность, без облака")
    assert p.intents["priority"] == "accuracy"
    assert _i(hw, "не больше 3,5 секунд на страницу").max_latency_s == 3.5
    p = _i(hw, "до 5 страниц")
    assert p.sample_pages == 5 and p.max_latency_s is None
    assert _i(hw, "100 страниц").sample_pages == 16
    assert "tr" in _i(hw, "турецкие сканы").languages


# ── Тип документа: порядок моделей по измеренному качеству bench_v2 ──────────

@pytest.fixture(scope="module")
def mac(hw) -> HardwareProfile:
    """Мощный Mac со всеми движками — чтобы порядок зависел только от типа документов и приоритета."""
    return hw.model_copy(update={"ram_gb": 24.0, "backends": {**hw.backends, "mlx": True, "mlx_lm": True,
                                 "torch_dla": True, "opencv_quad": True, "onnx_cpu": True}})


def _ids(p):
    return [s.combo_id for s in p.selected]


def test_doc_kind_from_text(mac):
    assert _i(mac, "казахские справки и договоры").intents["docs"] == "forms"
    assert _i(mac, "фото накладных с телефона").intents["docs"] == "photo"
    assert _i(mac, "сканы плохого качества").intents["docs"] == "scanned"
    assert _i(mac, "годовой отчёт с таблицами").intents["docs"] == "financial"
    assert _i(mac, "", docs="forms").intents["docs"] == "forms"


def test_accuracy_on_forms_puts_best_measured_model_first(mac):
    p = _i(mac, "", docs="forms", languages=["kk"], priority="accuracy")
    assert _ids(p)[0] == "qwen35_4b"
    assert p.selected[0].bench_score > p.selected[1].bench_score


def test_fast_prefers_cpu_engine(mac):
    p = _i(mac, "", docs="forms", languages=["kk"], priority="fast")
    assert _ids(p)[0] == "ppocr5_cpu"


def test_photos_drop_paddle_bbox_and_never_pick_both_paddles(mac):
    for q in ("фото договоров с телефона, точность важна", "сканы, качество важнее скорости", "годовые отчёты"):
        ids = _ids(_i(mac, q))
        assert not {"paddle_bbox", "paddle_quad"} <= set(ids), q
    assert "paddle_bbox" not in _ids(_i(mac, "", docs="photo", priority="accuracy", languages=["ru"]))


def test_every_selected_measured_model_reports_its_bench_score(mac):
    p = _i(mac, "", docs="scanned", languages=["ru"])
    assert all(s.bench_score is not None for s in p.selected if s.combo_id in ("qwen35_4b", "ppocr5_cpu"))
    assert any("bench_v2" in n for n in p.notes_ru)
