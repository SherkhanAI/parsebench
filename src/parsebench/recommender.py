"""Decision Engine + опциональная мини-LLM для подбора OCR/VLM конфигурации под ПК и задачу."""

from __future__ import annotations

import json
import math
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
        "role_ru": "Разметка PP-DocLayoutV4 + PaddleOCR-VL по блокам с выпрямлением Quad: лучший Paddle на фото под углом (88.0 против 72.0 у BBox, bench_v2), ~9 с/стр",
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
        "role_ru": "Разметка PP-DocLayoutV4 + PaddleOCR-VL по прямоугольным блокам; bench_v2: 79.9 в среднем, наравне с лучшими на финотчётах (80.7), слаб на фото под углом (72.0); ~11 с/стр",
    },
    "ppocr5_cpu": {
        "min_ram_gb": 2.0,
        "est_ram_gb": 0.8,
        "download_gb": 0.013,
        "est_sec_page": 2.0,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": True,
        "supports_tables": False,
        "requires_local_mlx": False,
        "requires_onnx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "CPU без GPU на любой ОС, 13 MB весов; bench_v2: 82.9 в среднем, лучшие цифры (91.4%), 1.4 с/стр — в 19 раз быстрее Qwen; слабее в порядке чтения таблиц",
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
        "role_ru": "Самый точный на bench_v2 (86.5; казахские буквы 91.8%), особенно на бланках и плохих сканах, но ~26 с/стр и 4.4 GB RAM",
    },
    "qwen35_9b": {
        "min_ram_gb": 16.0,
        "est_ram_gb": 7.3,
        "download_gb": 6.0,
        "est_sec_page": 60.0,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": True,
        "supports_tables": True,
        "requires_local_mlx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "Старшая версия Qwen3.5-4B, та же схема чтения целой страницы; на bench_v2 ещё не измерена",
    },
    "chandra2": {
        "min_ram_gb": 12.0,
        "est_ram_gb": 6.5,
        "download_gb": 5.1,
        "est_sec_page": 50.0,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": True,
        "supports_tables": True,
        "requires_local_mlx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "OCR-модель Datalab, единственная с опубликованным баллом на казахском (80.5%, данные автора); "
                   "лицензия бесплатна при выручке до $2M",
    },
    "ovisocr3": {
        "min_ram_gb": 8.0,
        "est_ram_gb": 2.3,
        "download_gb": 1.0,
        "est_sec_page": 12.0,
        "supports_ru": True,
        "supports_kk": True,
        "supports_skew": True,
        "supports_tables": True,
        "requires_local_mlx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "Маленькая OCR-модель с OmniDocBench 96.7 и RU 88.3 (MDPBench); казахский не проверен",
    },
    "granite_500m": {
        "min_ram_gb": 6.0,
        "est_ram_gb": 0.9,
        "download_gb": 0.6,
        "est_sec_page": 5.5,
        "supports_ru": True,
        "supports_kk": True,  # bench_v2: казахские буквы 82.2% — на уровне Paddle (83.8%)
        "supports_skew": False,
        "supports_tables": True,
        "requires_local_mlx": True,
        "requires_dla": False,
        "requires_quad": False,
        "role_ru": "Лёгкий VLM (500M); bench_v2: 80.6 в среднем, хорош на чистых документах и фото (89.7), но ~19 с/стр",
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
    bench_score: float | None = Field(None, description="Балл на bench_v2 для этого типа документов (None — не измерено)")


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
    intents: dict[str, Any] = Field(default_factory=dict, description="Итоговые параметры, по которым подобраны модели")
    intent_sources: dict[str, str] = Field(default_factory=dict, description="Откуда каждое поле: flag | text | default | hardware")
    clarify_ru: list[str] = Field(default_factory=list, description="Что стоит уточнить у человека (поле взято по умолчанию)")
    status: str = Field("ok", description="ok | no_compatible_backend (ничего не запустится на этом ПК без нарушения ограничений)")
    cloud_allowed: bool = Field(False, description="Внешний API разрешён явно (--where cloud / intents.where=cloud)")


LANGS = ("ru", "kk", "en", "tr", "uz")
DOCS = ("financial", "scanned", "general", "forms", "photo")
# Тип документа -> группы bench_v2 (src/parsebench/data/doc_quality.json)
DOC_KINDS = {"forms": ("forms",), "scan": ("scan",), "photo": ("photo",), "scan_photo": ("scan", "photo"),
             "financial": ("financial",), "general": ("general",)}
DOC_PROFILE_RU = {
    "forms": "Справки, бланки, письма и договоры",
    "scan": "Сканы, плохое качество, дефекты печати",
    "photo": "Фото документов с телефона (перекос, перспектива)",
    "scan_photo": "Сканы и фото с телефона",
    "financial": "Финансовые отчёты и плотные таблицы (точность чисел)",
    "general": "Смешанные документы",
}
_FORMS_WORDS = ("справк", "бланк", "договор", "письм", "заявлен", "приказ", "доверенн", "служебн", "анкет", "свидетельств",
                "анықтама", "шарт", "хат", "өтініш", "бұйрық", "contract", "letter", "certificate", "form")
_PHOTO_WORDS = ("фото", "телефон", "сфотограф", "камер", "крив", "угл", "перспектив", "сурет", "photo", "mobile", "camera", "skew")
_REPORT_WORDS = ("отчет", "отчёт", "таблиц", "баланс", "ebitda", "есеп", "кесте", "report", "table")
# Чем важнее скорость, тем сильнее штраф за секунды на страницу: score - LAMBDA * log10(с/стр)
SPEED_PENALTY = {"fast": 8.0, "balanced": 3.0, "accuracy": 0.0}


def _load_doc_quality() -> dict[str, Any]:
    import json

    path = Path(__file__).parent / "data" / "doc_quality.json"
    return json.loads(path.read_text(encoding="utf-8"))["models"] if path.exists() else {}


DOC_QUALITY = _load_doc_quality()


def _doc_kind(intents: dict[str, Any], query: str, explicit_docs: str | None) -> str:
    """Тип документов для выбора моделей. Явный --docs главнее; scanned уточняем по словам «фото»/«скан»."""
    q = (query or "").casefold()
    photo, scan = _has(q, _PHOTO_WORDS), _has(q, ("скан", "scan", "ксерокоп", "копи"))
    if explicit_docs in ("forms", "photo", "financial", "general"):
        return explicit_docs
    if explicit_docs == "scanned" or intents["is_scan_photo"]:
        if photo and scan:
            return "scan_photo"
        return "photo" if photo else "scan"
    if _has(q, _FORMS_WORDS) and not _has(q, _REPORT_WORDS):
        return "forms"
    if intents["is_financial"]:
        return "financial"
    return "general"


def bench_score(pid: str, kind: str) -> float | None:
    per = DOC_QUALITY.get(pid)
    if not per:
        return None
    vals = [per[k]["score"] for k in DOC_KINDS[kind] if k in per]
    return round(sum(vals) / len(vals), 1) if vals else None

PRIORITIES = ("fast", "accuracy", "balanced")
WHERE = ("local", "cloud", "any")


class Intents(BaseModel):
    """Структурные параметры запроса. Агент (Claude Code и др.) заполняет их из текста человека;
    незаполненные поля parsebench берёт из текста запроса или из значений по умолчанию."""

    languages: list[str] | None = Field(default=None, description=f"Языки документов: подмножество {list(LANGS)}")
    docs: str | None = Field(default=None, description="financial — отчёты, счета, таблицы; forms — справки, бланки, письма, договоры; "
                             "scanned — сканы; photo — фото с телефона; general — смешанное")
    priority: str | None = Field(default=None, description="fast | accuracy | balanced")
    where: str | None = Field(default=None, description="local — данные нельзя отправлять наружу; cloud — можно API; any — не важно")
    ram_gb: float | None = Field(default=None, description="RAM машины, на которой будет работать OCR (если не эта)")
    max_latency_s: float | None = Field(default=None, description="Допустимые секунды на страницу")
    sample_pages: int | None = Field(default=None, description="Сколько страниц брать для оценки (1..16)")

    def validate_values(self) -> list[str]:
        errs = []
        if self.languages is not None and (not self.languages or any(x not in LANGS for x in self.languages)):
            errs.append(f"languages: допустимо {', '.join(LANGS)}")
        for name, allowed in (("docs", DOCS), ("priority", PRIORITIES), ("where", WHERE)):
            v = getattr(self, name)
            if v is not None and v not in allowed:
                errs.append(f"{name}: допустимо {', '.join(allowed)}")
        if self.ram_gb is not None and not 1 <= self.ram_gb <= 1024:
            errs.append("ram_gb: от 1 до 1024")
        if self.sample_pages is not None and not 1 <= self.sample_pages <= 16:
            errs.append("sample_pages: от 1 до 16")
        return errs


# Поля, без которых совет может промахнуться: агенту стоит уточнить их у человека
CLOUD_CONFIRM_RU = ("Похоже, облачный API разрешён. Подтвердите явно (--where cloud): из текста запроса "
                    "облако автоматически не включается.")

CLARIFY_RU = {
    "languages": "На каком языке документы: русский, казахский, английский?",
    "docs": "Какие документы: финансовые отчёты и таблицы, сканы и фото с телефона или обычный текст?",
    "where": "Можно ли отправлять документы во внешний API или только локально?",
}


def _has(q: str, words: tuple[str, ...]) -> bool:
    return any(w in q for w in words)


_NEG_CLOUD = re.compile(r"(не|без|нельзя|no|not|without)\s+(в\s+)?(облак|api|cloud|интернет|internet)|интернет\w*\s+нельзя|нельзя\s+(отправ|выгруж|в\s+интернет)")
_PRIORITY_CMP = re.compile(r"(\w+)\s+(важнее|приоритетнее|главнее|more important than)\s+(\w+)")


def _extract_intents(query: str, hw: HardwareProfile, ram_override_gb: float | None = None) -> dict[str, Any]:
    q = (query or "").lower()

    # 1. Переопределение RAM, если человек явно написал "на 8 гб", "16 gb", "для 32гб"
    eff_ram = ram_override_gb if ram_override_gb is not None else hw.ram_gb
    found_ram: set[str] = set()
    if ram_override_gb is None:
        m_ram = re.search(r"(\d{1,3})\s*(?:гб|gb|гиг|гигабайт)", q)
        if m_ram:
            val = float(m_ram.group(1))
            if 2.0 <= val <= 512.0:
                eff_ram = val
                found_ram.add("ram_gb")

    # 2. Бюджет времени (сек/стр)
    max_latency: float | None = None
    m_lat = re.search(r"(?:до|<=?|быстрее|не (?:больше|более|дольше)|under|max)\s*(\d{1,3}(?:[.,]\d+)?)\s*(?:сек|с(?!\w)|s\b|sec)", q)
    if m_lat:
        max_latency = float(m_lat.group(1).replace(",", ".")) or None

    # 3. Языки (латинские коды — только целым словом: "en" не должен ловиться внутри "parse english")
    langs: list[str] = []
    if _has(q, ("казах", "қазақ", "қаз", "теңге", "тенге", "кз", "шот-фактур")) or re.search(r"\b(kk|kaz|kazakh)\b", q) or re.search(r"[әғқңөұүһі]", q):
        langs.append("kk")
    if _has(q, ("рус", "кирил", "орыс")) or re.search(r"\b(ru|russian)\b", q):
        langs.append("ru")
    if _has(q, ("англ", "ағылшын")) or re.search(r"\b(en|eng|english)\b", q):
        langs.append("en")
    if _has(q, ("турец", "түрік")) or re.search(r"\b(tr|turkish)\b", q):
        langs.append("tr")
    if _has(q, ("узбек", "өзбек")) or re.search(r"\b(uz|uzbek)\b", q):
        langs.append("uz")
    found: set[str] = set()
    if langs:
        found.add("languages")
    else:
        # Язык документов не назван: берём язык самого запроса, без запроса — ru+kk
        letters = re.findall(r"[a-zа-яёәғқңөұүһі]", q)
        if not letters:
            langs = ["ru", "kk"]
        elif re.search(r"[әғқңөұүһі]", q):
            langs = ["kk"]
        elif sum(1 for c in letters if "a" <= c <= "z") > len(letters) / 2:
            langs = ["en"]
        else:
            langs = ["ru"]
    if "kk" in langs and "ru" not in langs and any(w in q for w in ("отчет", "отчёт", "рф", "двуязыч")):
        langs.insert(0, "ru")

    # 4. Тип документов
    is_scan_photo = _has(q, ("скан", "фото", "телефон", "крив", "угл", "поверн", "блик", "scan", "photo", "skew", "mobile", "сурет", "суретк"))
    is_financial = _has(q, ("фин", "таблиц", "отчет", "отчёт", "счет", "счёт", "накладн", "бух", "цифр", "баланс", "invoice",
                            "table", "financial", "ebitda", "шот-фактур", "есеп", "кесте", "қаржы")) or bool(re.search(r"\bакт", q))
    is_gemma_ab = "gemma" in q and any(w in q for w in ("280", "1120", "токен", "token", "ab", "аб"))
    if is_scan_photo or is_financial:
        found.add("docs")

    # 5. Приоритет: "качество важнее скорости" → accuracy, а не оба сразу
    fast_words = ("быстр", "скорост", "рилтайм", "realtime", "fast", "speed", "жылдам")
    acc_words = ("максим", "точн", "качеств", "лучш", "сложн", "accuracy", "quality", "best", "thorough", "сапа", "дәл")
    weak_hw = _has(q, ("слаб", "әлсіз", "старый", "старом", "старого", "офисн", "рабочий комп", "рабочем комп", "рабочий ноут",
                        "weak", "old laptop", "low-end", "без видеокарт"))
    cmp = _PRIORITY_CMP.search(q)
    if cmp and (_has(cmp.group(1), acc_words) or _has(cmp.group(1), fast_words)):
        want_max_acc = _has(cmp.group(1), acc_words)
        want_fast = not want_max_acc
    else:
        want_fast = max_latency is not None or weak_hw or _has(q, fast_words + ("edge", "легк", "лёгк"))
        want_max_acc = _has(q, acc_words) and not want_fast
    if want_fast or want_max_acc or cmp:
        found.add("priority")
    if weak_hw and ram_override_gb is None and "ram_gb" not in found_ram:
        eff_ram = min(eff_ram, 8.0)  # "слабый ноутбук" без цифры: считаем как 8 GB
        found_ram.add("ram_gb")

    # Приватность: сначала отрицания ("не облако", "интернет нельзя"), потом позитивные слова
    neg_cloud = bool(_NEG_CLOUD.search(q))
    want_local_only = neg_cloud or _has(q, ("локальн", "приват", "без интерн", "оффлайн", "офлайн", "offline", "private", "local",
                                            "закрыт", "банк", "nda", "ндa", "конфиденц", "жергілікті"))
    want_cloud = not neg_cloud and (_has(q, ("облак", "openrouter", "openai", "gpt", "vllm", "сервер без gpu", "без gpu", "without gpu", "no gpu"))
                                    or bool(re.search(r"\bapi\b", q)))
    if want_local_only and want_cloud:
        want_cloud = False
    if want_local_only or want_cloud:
        found.add("where")
    if max_latency is not None:
        found.add("max_latency_s")

    # 6. Страницы / DPI
    sample_pages = 4
    m_pages = re.search(r"\b(\d+)\s*(?:стр|page|бет)", q)
    if m_pages:
        sample_pages = max(1, min(16, int(m_pages.group(1))))
        found.add("sample_pages")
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
        "_found": found | found_ram,
        "_priority_cmp": bool(cmp) and "priority" in found,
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
    # «только локально» в запросе: текст не уходит в облачный API, остаётся локальный mlx_lm
    if api_key and hw.backends.get("openai_compat_api") and not llm_model and not base_intents.get("want_local_only"):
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


def _apply_explicit(intents: dict[str, Any], ex: Intents) -> set[str]:
    """Явные параметры (флаги CLI / JSON от агента) перекрывают разбор текста."""
    given: set[str] = set()
    if ex.languages:
        intents["languages"] = list(dict.fromkeys(ex.languages))
        given.add("languages")
    if ex.docs:
        intents["is_scan_photo"] = ex.docs in ("scanned", "photo")
        intents["is_financial"] = ex.docs == "financial"
        given.add("docs")
    if ex.priority:
        intents["want_fast"] = ex.priority == "fast"
        intents["want_max_acc"] = ex.priority == "accuracy"
        intents["sample_pages"] = {"fast": 2, "accuracy": 6}.get(ex.priority, 4)
        given.add("priority")
    if ex.where:
        intents["want_local_only"] = ex.where == "local"
        intents["want_cloud"] = ex.where == "cloud"
        given.add("where")
    if ex.ram_gb is not None:
        intents["effective_ram_gb"] = float(ex.ram_gb)
        given.add("ram_gb")
    if ex.max_latency_s is not None:
        intents["max_latency_s"] = float(ex.max_latency_s)
        intents["want_fast"] = True
        given.add("max_latency_s")
    if ex.sample_pages is not None:
        intents["sample_pages"] = int(ex.sample_pages)
        given.add("sample_pages")
    if intents["is_scan_photo"] or intents["is_financial"]:
        intents["dpi"] = 160
    intents["min_num_f1"] = 90.0 if intents["is_financial"] else None
    return given


def _apply_model(intents: dict[str, Any], from_text: set[str], query: str, keep_priority: bool = False) -> tuple[set[str], bool]:
    """Локальная модель T1 поверх regex. Возвращает поля, взятые из модели, и флаг «нужно подтвердить облако».

    Правила (research/t1/VERIFY.md):
    - языки берём у модели: на всех трёх наборах она точнее regex по этому полю;
    - тип и приоритет берём у модели, но если модель ответила нейтрально, а regex нашёл слово — у regex;
    - явное сравнение «X важнее Y» разбирает regex: модель не видит порядок слов;
    - «локально» принимаем, если так сказал хоть кто-то (безопасное направление);
    - «облако» из текста не применяем никогда: только вопрос на подтверждение.
    """
    from parsebench.intent_model import load

    pred = load().predict(query)
    used: set[str] = set()
    if not set(intents["languages"]).intersection({"tr", "uz"}):
        intents["languages"] = pred["languages"]
        used.add("languages")
    if pred["docs"] != "general" or "docs" not in from_text:
        intents["is_scan_photo"] = pred["docs"] == "scanned"
        intents["is_financial"] = pred["docs"] == "financial"
        used.add("docs")
    # Explicit emphasis outweighs an inferred preference.
    keep_priority = keep_priority or bool(re.search(
        r"\b(?:главное|приоритет|важн[аоы]?)\s*[-—:,]?\s*(?:точн|качеств|скорост|быстр)", query.casefold()))
    if not keep_priority and (pred["priority"] != "balanced" or "priority" not in from_text):
        if intents["max_latency_s"] is None:  # явный бюджет секунд — всегда «быстро»
            intents["want_fast"] = pred["priority"] == "fast"
            intents["want_max_acc"] = pred["priority"] == "accuracy"
            used.add("priority")
    cloud_hint = intents["want_cloud"] or pred["where"] == "cloud"
    local = intents["want_local_only"] or pred["where"] == "local"
    intents["want_local_only"] = local
    intents["want_cloud"] = False
    if pred["where"] == "local" and "where" not in from_text:
        used.add("where")
    if intents["is_scan_photo"] or intents["is_financial"]:
        intents["dpi"] = 160
    intents["min_num_f1"] = 90.0 if intents["is_financial"] else None
    return used, (cloud_hint and not local)


def _intent_summary(intents: dict[str, Any]) -> dict[str, Any]:
    kind = intents.get("doc_kind")
    if kind in ("forms", "photo", "financial", "general"):
        docs = kind
    elif kind in ("scan", "scan_photo"):
        docs = "scanned"
    else:
        docs = "scanned" if intents["is_scan_photo"] else ("financial" if intents["is_financial"] else "general")
    priority = "fast" if intents["want_fast"] else ("accuracy" if intents["want_max_acc"] else "balanced")
    where = "local" if intents["want_local_only"] else ("cloud" if intents["want_cloud"] else "any")
    return {
        "languages": intents["languages"], "docs": docs, "priority": priority, "where": where,
        "ram_gb": intents["effective_ram_gb"], "max_latency_s": intents["max_latency_s"], "sample_pages": intents["sample_pages"],
    }


def recommend_configuration(
    hw: HardwareProfile,
    query: str = "",
    ram_override_gb: float | None = None,
    use_llm: bool = False,
    llm_model: str | None = None,
    explicit: Intents | None = None,
    use_model: bool = True,
) -> RecommendationPlan:
    """Подобрать оптимальную матрицу моделей и настроек под ПК и запрос (текст и/или явные параметры)."""
    intents = _extract_intents(query, hw, ram_override_gb=ram_override_gb)
    from_text: set[str] = set(intents.pop("_found"))
    priority_cmp = intents.pop("_priority_cmp")
    if ram_override_gb is not None:
        from_text.discard("ram_gb")
    engine = "rules"
    from_model: set[str] = set()
    cloud_to_confirm = False
    if use_llm and query.strip():
        intents, engine = _try_tiny_llm_override(query, hw, intents, llm_model=llm_model)
        intents.pop("_found", None)
    elif use_model and query.strip():
        from_model, cloud_to_confirm = _apply_model(intents, from_text, query, keep_priority=priority_cmp)
        engine = "t1-local-model + rules"
    given = _apply_explicit(intents, explicit) if explicit else set()
    intents["doc_kind"] = _doc_kind(intents, query, explicit.docs if explicit else None)
    if ram_override_gb is not None:
        given.add("ram_gb")
    if given:
        engine = f"{engine} + explicit-intents"

    sources: dict[str, str] = {}
    for f in ("languages", "docs", "priority", "where", "ram_gb", "max_latency_s", "sample_pages"):
        if f in given:
            sources[f] = "flag"
        elif f in from_model:
            sources[f] = "model"
        elif f in from_text:
            sources[f] = "text"
        elif f == "ram_gb":
            sources[f] = "hardware"
        else:
            sources[f] = "default"
    # Уточнять поля, которые никто не назвал: нет ни флага, ни слова в тексте, а модель ответила нейтрально
    neutral = {"docs": "general", "priority": "balanced", "where": "any"}
    summary = _intent_summary(intents)
    clarify = []
    for f, question in CLARIFY_RU.items():
        if sources[f] == "default" or (sources[f] == "model" and f != "languages" and summary[f] == neutral[f]):
            clarify.append(question)
    if cloud_to_confirm and "where" not in given:
        clarify.insert(0, CLOUD_CONFIRM_RU)

    cloud_allowed = bool(intents["want_cloud"]) and sources.get("where") == "flag" and not intents["want_local_only"]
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
        if meta.get("requires_onnx") and not hw.backends.get("onnx_cpu", False):
            return False, "не установлен onnxruntime (pip install onnxruntime opencv-python-headless)"
        if meta["requires_dla"] and not has_dla:
            return False, "проверьте torch, torchvision и transformers для PP-DocLayoutV4"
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
        # Порядок кандидатов: измеренное качество на этом типе документов (bench_v2) минус штраф за скорость.
        # Не измеренные модели идут после измеренных, в прежнем порядке.
        kind = intents["doc_kind"]
        doc_profile = DOC_PROFILE_RU[kind]
        prio = "fast" if intents["want_fast"] else ("accuracy" if intents["want_max_acc"] else "balanced")
        lam = SPEED_PENALTY[prio]

        def utility(pid: str) -> float:
            sec = (DOC_QUALITY.get(pid, {}).get("general", {}) or {}).get("sec_page") or MODEL_META[pid]["est_sec_page"]
            return (bench_score(pid, kind) or 0.0) - lam * math.log10(max(sec, 0.5))

        local_pool = [pid for pid in MODEL_META if pid in BUILTIN_PRESETS and pid not in ("openai_gpt4o_mini", "gemma4_280")]
        measured = sorted((p for p in local_pool if bench_score(p, kind) is not None), key=utility, reverse=True)
        fallback = [p for p in ("paddle_whole", "gemma4_1120") if p in local_pool and p not in measured]
        candidate_order = measured + fallback
        max_models = 2 if intents["want_fast"] else (4 if (eff_ram >= 24.0 and intents["want_max_acc"]) else 3)

        # Документы уходят наружу только с явного разрешения: желание из текста или отсутствие MLX — не разрешение
        if cloud_allowed:
            selected_ids.append("openai_gpt4o_mini")
            if not has_api_key:
                notes.append("Для облачного API задайте переменную OPENAI_API_KEY или OPENROUTER_API_KEY.")

        if True:  # локальные кандидаты есть на любом ПК: CPU-движок ppocr5_cpu не требует MLX/GPU
            for pid in candidate_order:
                if len(selected_ids) >= max_models:
                    break
                if pid in selected_ids:
                    continue
                twin = {"paddle_quad": "paddle_bbox", "paddle_bbox": "paddle_quad"}.get(pid)
                if twin in selected_ids:
                    continue  # одна и та же модель Paddle дважды не даёт сравнению новой информации
                ok, reason = can_run_local(pid)
                if not ok:
                    excluded.append(ExcludedCombo(combo_id=pid, reason_ru=reason or "не подходит под железо"))
                    continue
                # Казахские документы: модели без поддержки kk не предлагаем
                if needs_kk and not MODEL_META[pid].get("supports_kk", True):
                    excluded.append(ExcludedCombo(combo_id=pid, reason_ru="не поддерживает казахские буквы (ә, ғ, қ, ң, ө, ұ, ү, һ, і)"))
                    continue
                selected_ids.append(pid)

            # Отдельно проверим gemma4_1120, чтобы показать пользователю причину включения/исключения
            if "gemma4_1120" not in selected_ids and all(e.combo_id != "gemma4_1120" for e in excluded):
                ok_g, reason_g = can_run_local("gemma4_1120")
                if not ok_g:
                    excluded.append(ExcludedCombo(combo_id="gemma4_1120", reason_ru=reason_g or "не влезает по RAM/скорости"))

    # Ничего не подошло: честный отказ с объяснением, без подмены моками или облаком
    status = "ok"
    if not selected_ids:
        status = "no_compatible_backend"
        if not has_mlx and hw.arch == "arm64" and hw.os == "Darwin":
            notes.append("Локальные модели не запустятся: не установлен mlx-vlm. Установите: pip install 'parsebench[mlx]'.")
        elif not hw.backends.get("onnx_cpu", False):
            notes.append("Не установлен CPU-движок: pip install onnxruntime opencv-python-headless "
                         "(или переустановите parsebench — он входит в базовую установку).")
        else:
            notes.append("Ни одна локальная модель не проходит ограничения по памяти или времени — ослабьте --ram / --max-latency.")
        if not cloud_allowed and not intents["want_local_only"]:
            notes.append("Если документы можно отправлять во внешний сервис, разрешите это явно: --where cloud.")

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
    if not intents["is_gemma_ab"]:
        n_pages = sum((DOC_QUALITY.get("ppocr5_cpu", {}).get(k, {}) or {}).get("pages", 0) for k in DOC_KINDS[intents["doc_kind"]])
        if n_pages:
            notes.append(f"Порядок моделей — по измеренному качеству на похожих документах (bench_v2, {n_pages} стр.: "
                         f"{DOC_PROFILE_RU[intents['doc_kind']].lower()}). На ваших документах проверьте через eval run.")
    if intents["doc_kind"] in ("photo", "scan_photo") and has_quad:
        q, b = bench_score("paddle_quad", "photo"), bench_score("paddle_bbox", "photo")
        if q is not None and b is not None:
            notes.append(f"Фото под углом: выпрямление Quad даёт {q} против {b} у BBox (bench_v2) — поэтому Paddle только в варианте Quad.")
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
                bench_score=None if intents["is_gemma_ab"] else bench_score(pid, intents["doc_kind"]),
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
        intents=_intent_summary(intents),
        intent_sources=sources,
        clarify_ru=clarify,
        status=status,
        cloud_allowed=cloud_allowed,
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
        "max_side": 3200,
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
