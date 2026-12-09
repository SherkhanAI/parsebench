"""Decision Engine + опциональная мини-LLM для подбора OCR/VLM конфигурации под ПК и задачу."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from parsebench.hardware import HardwareProfile
from parsebench.presets import BUILTIN_PRESETS
from parsebench.schema import ComboSpec

DEFAULT_TINY_DECISION_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"

# Технические паспорта встроенных комбинаций для честного расчёта под железо
MODEL_META: dict[str, dict[str, Any]] = {
    "paddle_quad": {
        "min_ram_gb": 8.0,
        "est_ram_gb": 2.0,
        "download_gb": 1.4,
        "est_sec_page": 8.0,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": True,
        "supports_tables": True,
        "requires_local_mlx": True,
        "requires_dla": True,
        "requires_quad": True,
        "role_ru": "#1 по скорости и цифрам (96.9% Num-F1), выпрямляет кривые фото, выдаёт bbox",
    },
    "paddle_bbox": {
        "min_ram_gb": 8.0,
        "est_ram_gb": 1.9,
        "download_gb": 1.4,
        "est_sec_page": 8.5,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": False,
        "supports_tables": True,
        "requires_local_mlx": True,
        "requires_dla": True,
        "requires_quad": False,
        "role_ru": "DLA по прямоугольникам (для A/B-сравнения с Quad на сканах)",
    },
    "paddle_whole": {
        "min_ram_gb": 8.0,
        "est_ram_gb": 1.5,
        "download_gb": 1.1,
        "est_sec_page": 6.5,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": False,
        "supports_tables": False,
        "requires_local_mlx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "Базовый прогон без DLA (для измерения прироста от PP-DocLayoutV4)",
    },
    "qwen35_4b": {
        "min_ram_gb": 12.0,
        "est_ram_gb": 4.2,
        "download_gb": 2.8,
        "est_sec_page": 25.0,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": True,
        "supports_tables": True,
        "requires_local_mlx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "#1 по казахским буквам (96.9% KK-F1), сильный end-to-end VLM на таблицах",
    },
    "granite_500m": {
        "min_ram_gb": 6.0,
        "est_ram_gb": 0.9,
        "download_gb": 0.6,
        "est_sec_page": 5.5,
        "supports_ru": True,
        "supports_kk": False,
        "supports_skew": False,
        "supports_tables": True,
        "requires_local_mlx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "Ультра-лёгкий (500M, <1 GB RAM), идеален для слабых машин и EN/RU текстов",
    },
    "gemma4_1120": {
        "min_ram_gb": 20.0,
        "est_ram_gb": 8.5,
        "download_gb": 7.2,
        "est_sec_page": 60.0,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": True,
        "supports_tables": True,
        "requires_local_mlx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "Тяжёлый 12B VLM с флагом max_soft_tokens=1120 (высокое качество, 24+ GB RAM)",
    },
    "gemma4_280": {
        "min_ram_gb": 20.0,
        "est_ram_gb": 8.2,
        "download_gb": 7.2,
        "est_sec_page": 120.0,
        "supports_ru": True,
        "supports_kk": False,
        "supports_skew": False,
        "supports_tables": False,
        "requires_local_mlx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "Дефолтный 280-токенный Gemma 4 (только для A/B-демо петли повторений)",
    },
    "openai_gpt4o_mini": {
        "min_ram_gb": 2.0,
        "est_ram_gb": 0.2,
        "download_gb": 0.0,
        "est_sec_page": 4.5,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": True,
        "supports_tables": True,
        "requires_local_mlx": False,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "Облачный Vision API (OpenAI / OpenRouter / vLLM) — 0 GB локальной памяти",
    },
}


class ComboRecommendation(BaseModel):
    combo_id: str
    label: str
    est_ram_gb: float
    est_sec_page: float
    cached: bool = False
    reason_ru: str


class ExcludedCombo(BaseModel):
    combo_id: str
    reason_ru: str


class RecommendationPlan(BaseModel):
    engine: str = "hybrid-rules"  # hybrid-rules | tiny-llm+guardrails | api-llm+guardrails
    user_query: str = ""
    effective_ram_gb: float
    languages: list[str]
    doc_profile_ru: str
    priority_ru: str
    dpi: int = 150
    sample_pages: int = 4
    max_latency_s: float | None = None
    min_num_f1: float | None = None
    selected: list[ComboRecommendation]
    excluded: list[ExcludedCombo] = Field(default_factory=list)
    notes_ru: list[str] = Field(default_factory=list)
    custom_combos: list[ComboSpec] = Field(default_factory=list)


def _extract_intents(query: str, hw: HardwareProfile, ram_override_gb: float | None = None) -> dict[str, Any]:
    q = (query or "").lower()

    # 1. Переопределение RAM, если человек явно написал "на 8 гб", "16 gb", "для 32гб"
    eff_ram = ram_override_gb if ram_override_gb is not None else hw.ram_gb
    if ram_override_gb is None:
        m_ram = re.search(r"(\d{1,3})\s*(?:гб|gb|гиг)", q)
        if m_ram:
            val = float(m_ram.group(1))
            if 2.0 <= val <= 512.0:
                eff_ram = val

    # 2. Бюджет времени (сек/стр)
    max_latency: float | None = None
    m_lat = re.search(r"(?:до|<|<=|быстрее|under|max)\s*(\d{1,3})\s*(?:сек|с|s|sec)", q)
    if m_lat:
        max_latency = float(m_lat.group(1))

    # 3. Языки
    langs: list[str] = []
    if any(w in q for w in ("казах", "қаз", "kaz", "kk", "қазақ", "теңге", "тенге", "кз")):
        langs.append("kk")
    if any(w in q for w in ("рус", "ru", "кирил", "финотч", "накладн", "счет", "счёт", "договор")):
        langs.append("ru")
    if any(w in q for w in ("англ", "eng", "en", "english")):
        langs.append("en")
    if any(w in q for w in ("турец", "turk", "tr")):
        langs.append("tr")
    if any(w in q for w in ("узбек", "uzbek", "uz")):
        langs.append("uz")
    if not langs:
        langs = ["ru", "kk"]
    # гарантируем порядок ru, kk если оба
    if "kk" in langs and "ru" not in langs and any(w in q for w in ("отчет", "отчёт", "рф", "двуязыч")):
        langs.insert(0, "ru")

    # 4. Тип документов
    is_scan_photo = any(w in q for w in ("скан", "фото", "телефон", "крив", "угл", "поверн", "блик", "scan", "photo", "skew", "mobile"))
    is_financial = any(w in q for w in ("фин", "таблиц", "отчет", "отчёт", "счет", "счёт", "накладн", "акт", "бух", "цифр", "баланс", "invoice", "table", "financial", "ebitda"))
    is_gemma_ab = "gemma" in q and any(w in q for w in ("280", "1120", "токен", "token", "ab", "аб"))

    # 5. Приоритет и приватность
    want_fast = max_latency is not None or any(w in q for w in ("быстр", "скорост", "рилтайм", "realtime", "fast", "edge", "легк", "лёгк", "слаб"))
    want_max_acc = any(w in q for w in ("максим", "точн", "качеств", "лучш", "сложн", "accuracy", "best", "thorough"))
    want_local_only = any(w in q for w in ("локальн", "приват", "без интерн", "оффлайн", "offline", "private", "local", "закрыт", "банк", "ндa", "nda"))
    want_cloud = any(w in q for w in ("api", "облак", "openrouter", "openai", "gpt", "vllm", "сервер без gpu", "без gpu"))

    # 6. Страницы / DPI
    sample_pages = 4
    m_pages = re.search(r"(\d{1,2})\s*(?:стр|page|pages)", q)
    if m_pages:
        sample_pages = max(1, min(16, int(m_pages.group(1))))
    elif want_fast:
        sample_pages = 2
    elif want_max_acc:
        sample_pages = 6

    dpi = 160 if (is_scan_photo or is_financial) else 150
    min_num_f1 = 90.0 if is_financial else None

    return {
        "effective_ram_gb": eff_ram,
        "max_latency_s": max_latency,
        "languages": langs,
        "is_scan_photo": is_scan_photo,
        "is_financial": is_financial,
        "is_gemma_ab": is_gemma_ab,
        "want_fast": want_fast,
        "want_max_acc": want_max_acc,
        "want_local_only": want_local_only,
        "want_cloud": want_cloud,
        "sample_pages": sample_pages,
        "dpi": dpi,
        "min_num_f1": min_num_f1,
    }


def _try_tiny_llm_override(query: str, hw: HardwareProfile, base_intents: dict[str, Any], llm_model: str | None) -> tuple[dict[str, Any], str]:
    """Опционально прогнать запрос через микро-LLM (OpenAI-compat API или локальный mlx_lm) с жёсткой валидацией."""
    system_prompt = (
        "Ты компактный конфигуратор parsebench. По описанию задачи пользователя верни СТРОГО JSON "
        "с ключами: languages (list[str], из ru/kk/en/tr/uz), priority ('fast'|'accuracy'|'balanced'), "
        "doc_type ('financial'|'scanned'|'general'), prefer_cloud (bool), local_only (bool), "
        "max_latency_s (float|null), sample_pages (int 2..8). Только валидный JSON без пояснений."
    )
    user_payload = json.dumps({
        "hardware": {"chip": hw.chip, "ram_gb": hw.ram_gb, "gpu": hw.gpu_kind, "mlx": hw.backends.get("mlx")},
        "request": query,
    }, ensure_ascii=False)

    # Вариант A: OpenAI-compatible API (если есть ключ)
    api_key = os.environ.get("PARSEBENCH_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if api_key and hw.backends.get("openai_compat_api") and not llm_model:
        try:
            import httpx

            base_url = "https://openrouter.ai/api/v1" if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY") else "https://api.openai.com/v1"
            model_name = "openai/gpt-4o-mini" if "openrouter" in base_url else "gpt-4o-mini"
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model_name,
                    "temperature": 0.0,
                    "max_tokens": 220,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_payload},
                    ],
                },
                timeout=12.0,
            )
            resp.raise_for_status()
            txt = resp.json()["choices"][0]["message"]["content"]
            return _merge_llm_json(txt, base_intents), f"api-llm ({model_name}) + hardware guardrails"
        except Exception:
            pass

    # Вариант B: Локальная микро-LLM через mlx_lm (если установлена)
    if hw.backends.get("mlx_lm"):
        try:
            from mlx_lm import generate, load

            model_id = llm_model or DEFAULT_TINY_DECISION_MODEL
            model, tokenizer = load(model_id)
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_payload}],
                tokenize=False,
                add_generation_prompt=True,
            )
            txt = generate(model, tokenizer, prompt=prompt, max_tokens=200, verbose=False)
            return _merge_llm_json(txt, base_intents), f"tiny-llm ({model_id}) + hardware guardrails"
        except Exception:
            pass

    return base_intents, "hybrid-decision-engine"


def _merge_llm_json(raw_text: str, base: dict[str, Any]) -> dict[str, Any]:
    m = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not m:
        return base
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return base
    merged = dict(base)
    if isinstance(data.get("languages"), list) and data["languages"]:
        valid = [str(x).lower() for x in data["languages"] if str(x).lower() in {"ru", "kk", "en", "tr", "uz"}]
        if valid:
            merged["languages"] = valid
    if data.get("doc_type") == "scanned":
        merged["is_scan_photo"] = True
    elif data.get("doc_type") == "financial":
        merged["is_financial"] = True
    if data.get("priority") == "fast":
        merged["want_fast"] = True
    elif data.get("priority") == "accuracy":
        merged["want_max_acc"] = True
    if isinstance(data.get("local_only"), bool):
        merged["want_local_only"] = data["local_only"]
    if isinstance(data.get("prefer_cloud"), bool):
        merged["want_cloud"] = data["prefer_cloud"]
    if isinstance(data.get("max_latency_s"), (int, float)) and data["max_latency_s"] > 0:
        merged["max_latency_s"] = float(data["max_latency_s"])
    if isinstance(data.get("sample_pages"), int) and 1 <= data["sample_pages"] <= 16:
        merged["sample_pages"] = data["sample_pages"]
    return merged


def recommend_configuration(
    hw: HardwareProfile,
    query: str = "",
    ram_override_gb: float | None = None,
    use_llm: bool = False,
    llm_model: str | None = None,
) -> RecommendationPlan:
    """Подобрать оптимальную матрицу моделей и настроек под ПК и текстовый запрос."""
    intents = _extract_intents(query, hw, ram_override_gb=ram_override_gb)
    engine = "hybrid-decision-engine"
    if use_llm and query.strip():
        intents, engine = _try_tiny_llm_override(query, hw, intents, llm_model=llm_model)

    eff_ram = intents["effective_ram_gb"]
    langs: list[str] = intents["languages"]
    needs_kk = "kk" in langs
    max_lat = intents["max_latency_s"]
    has_mlx = hw.backends.get("mlx", False)
    has_dla = hw.backends.get("torch_dla", False)
    has_quad = hw.backends.get("opencv_quad", False)
    has_api_key = any(hw.env_keys.values())
    cached_set = set(hw.cached_presets)

    selected_ids: list[str] = []
    excluded: list[ExcludedCombo] = []
    notes: list[str] = []

    def can_run_local(pid: str) -> tuple[bool, str | None]:
        meta = MODEL_META[pid]
        if meta["requires_local_mlx"] and not has_mlx:
            return False, "нет установленного mlx-vlm (Apple Silicon MLX)"
        if eff_ram < meta["min_ram_gb"]:
            return False, f"требует от {meta['min_ram_gb']:.0f} GB RAM (доступно {eff_ram:.0f} GB)"
        if meta["requires_dla"] and not has_dla:
            return False, "не установлены torch + transformers для PP-DocLayoutV4"
        if meta["requires_quad"] and not has_quad:
            return False, "не установлен OpenCV (cv2) для выпрямления Quad Homography"
        if max_lat is not None and meta["est_sec_page"] > max_lat * 1.35:
            return False, f"оценка ~{meta['est_sec_page']:.0f} с/стр — медленнее лимита {max_lat:.0f} с/стр"
        return True, None

    # Спец-сценарий: A/B-тест Gemma 4 токенов
    if intents["is_gemma_ab"]:
        for pid in ("gemma4_1120", "gemma4_280"):
            ok, reason = can_run_local(pid)
            if ok:
                selected_ids.append(pid)
            else:
                excluded.append(ExcludedCombo(combo_id=pid, reason_ru=reason or "несовместимо"))
    else:
        # Порядок кандидатов зависит от типа документов и приоритета
        if intents["is_scan_photo"]:
            candidate_order = ["paddle_quad", "paddle_bbox", "qwen35_4b", "paddle_whole", "granite_500m", "gemma4_1120"]
            doc_profile = "Сканы и фото с телефона (перекос, перспектива, тени)"
        elif intents["is_financial"]:
            candidate_order = ["paddle_quad", "qwen35_4b", "gemma4_1120", "granite_500m"]
            doc_profile = "Финансовые отчёты и плотные таблицы (точность чисел и знаков)"
        elif intents["want_fast"]:
            candidate_order = ["paddle_quad", "granite_500m", "paddle_whole", "qwen35_4b"]
            doc_profile = "Быстрый локальный парсинг (приоритет скорости и малого RAM)"
        else:
            candidate_order = ["paddle_quad", "qwen35_4b", "granite_500m", "gemma4_1120"]
            doc_profile = "Смешанные бизнес-документы (таблицы, текст, колонки)"

        max_models = 2 if intents["want_fast"] else (4 if (eff_ram >= 24.0 and intents["want_max_acc"]) else 3)

        # Если явно запрошено облако или нет MLX — добавляем API
        if (intents["want_cloud"] or not has_mlx) and not intents["want_local_only"]:
            selected_ids.append("openai_gpt4o_mini")
            if not has_api_key:
                notes.append("Для облачного API задайте переменную OPENAI_API_KEY или OPENROUTER_API_KEY.")

        if not intents["want_cloud"] or has_mlx:
            for pid in candidate_order:
                if len(selected_ids) >= max_models:
                    break
                if pid in selected_ids:
                    continue
                ok, reason = can_run_local(pid)
                if not ok:
                    excluded.append(ExcludedCombo(combo_id=pid, reason_ru=reason or "не подходит под железо"))
                    continue
                # Для казахского языка понижаем приоритет granite_500m, если уже набрали 2 сильных модели
                if pid == "granite_500m" and needs_kk and len(selected_ids) >= 2 and not intents["want_fast"]:
                    excluded.append(ExcludedCombo(combo_id=pid, reason_ru="слабее на казахских буквах (ә, ғ, қ, ң, ө, ұ, ү, һ, і)"))
                    continue
                selected_ids.append(pid)

            # Отдельно проверим gemma4_1120, чтобы показать пользователю причину включения/исключения
            if "gemma4_1120" not in selected_ids and all(e.combo_id != "gemma4_1120" for e in excluded):
                ok_g, reason_g = can_run_local("gemma4_1120")
                if not ok_g:
                    excluded.append(ExcludedCombo(combo_id="gemma4_1120", reason_ru=reason_g or "не влезает по RAM/скорости"))

    # Запасной вариант, если вообще ничего локально не подошло и пользователь запретил облако
    if not selected_ids:
        if intents["want_local_only"]:
            selected_ids = ["mock_fast", "mock_loop"]
            notes.append("Локальный MLX/GPU не обнаружен — выбран безопасный dry-run для проверки пайплайна.")
        else:
            selected_ids = ["openai_gpt4o_mini"]
            notes.append("Локальный MLX не найден — переключились на OpenAI-compatible Vision API.")

    if intents["is_gemma_ab"]:
        doc_profile = "Контролируемый A/B-тест бюджета визуальных токенов Gemma 4 (280 vs 1120)"

    if intents["want_fast"]:
        priority_ru = f"Скорость (цель <= {max_lat:.0f} с/стр)" if max_lat else "Максимальная скорость и малый RAM"
    elif intents["want_max_acc"]:
        priority_ru = "Максимальная точность чисел и текста"
    else:
        priority_ru = "Баланс точности, скорости и памяти"

    if needs_kk:
        notes.append("Включена проверка 9 казахских букв (ә, ғ, қ, ң, ө, ұ, ү, һ, і) — англо-китайские парсеры (TeleOCR) не рекомендуются.")
    if intents["is_scan_photo"] and has_quad:
        notes.append("Активирован режим PP-DocLayoutV4 + Quad Homography (cv2.warpPerspective) для выпрямления перекошенных сканов.")
    if hw.disk_free_gb > 0 and hw.disk_free_gb < 15.0:
        notes.append(f"Свободно всего {hw.disk_free_gb:.1f} GB на диске — избегайте скачивания тяжёлых 12B весов.")

    selected: list[ComboRecommendation] = []
    for pid in selected_ids:
        spec = BUILTIN_PRESETS[pid]
        meta = MODEL_META.get(pid, {"est_ram_gb": 0.1, "est_sec_page": 0.2, "role_ru": spec.label})
        selected.append(
            ComboRecommendation(
                combo_id=pid,
                label=spec.label,
                est_ram_gb=meta["est_ram_gb"],
                est_sec_page=meta["est_sec_page"],
                cached=pid in cached_set,
                reason_ru=meta["role_ru"],
            )
        )

    return RecommendationPlan(
        engine=engine,
        user_query=query.strip(),
        effective_ram_gb=eff_ram,
        languages=langs,
        doc_profile_ru=doc_profile,
        priority_ru=priority_ru,
        dpi=intents["dpi"],
        sample_pages=intents["sample_pages"],
        max_latency_s=max_lat,
        min_num_f1=intents["min_num_f1"],
        selected=selected,
        excluded=excluded,
        notes_ru=notes,
    )


def save_plan_to_yaml(plan: RecommendationPlan, out_path: Path) -> Path:
    """Сохранить подобранную (и опционально кастомную) конфигурацию в parsebench.yaml."""
    combos_dump: list[dict[str, Any]] = []
    for rec in plan.selected:
        if rec.combo_id in BUILTIN_PRESETS:
            combos_dump.append(BUILTIN_PRESETS[rec.combo_id].model_dump(exclude_none=True))
    for custom in plan.custom_combos:
        combos_dump.append(custom.model_dump(exclude_none=True))

    payload: dict[str, Any] = {
        "languages": plan.languages,
        "dpi": plan.dpi,
        "max_side": 1500,
        "sample_pages": plan.sample_pages,
    }
    if plan.max_latency_s is not None:
        payload["max_latency_s"] = plan.max_latency_s
    if plan.min_num_f1 is not None:
        payload["min_num_f1"] = plan.min_num_f1
    payload["combos"] = combos_dump

    header = (
        f"# parsebench.yaml — сгенерировано Decision Engine ({plan.engine})\n"
        f"# Профиль: {plan.doc_profile_ru}\n"
        f"# Приоритет: {plan.priority_ru} | Бюджет RAM: {plan.effective_ram_gb:.0f} GB\n\n"
    )
    out_path.write_text(header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out_path
