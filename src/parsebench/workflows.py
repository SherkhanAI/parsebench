"""Готовые сценарии оценки (workflows) для parsebench."""

from __future__ import annotations

from pydantic import BaseModel, Field


class WorkflowSpec(BaseModel):
    id: str
    name: str
    description: str
    languages: list[str]
    sample_pages: int = 6
    dpi: int = 150
    combos: list[str]
    recommended_constraints: dict[str, float] = Field(default_factory=dict)


BUILTIN_WORKFLOWS: dict[str, WorkflowSpec] = {
    "financial-ru-kk": WorkflowSpec(
        id="financial-ru-kk",
        name="Финотчёты RU + KK (таблицы и цифры)",
        description="Годовые отчёты на русском и казахском, плотные таблицы, отрицательные суммы в скобках и 9 казахских букв.",
        languages=["ru", "kk"],
        sample_pages=6,
        dpi=150,
        combos=["paddle_quad", "qwen35_4b", "granite_500m", "gemma4_1120"],
        recommended_constraints={"min_num_f1": 90.0},
    ),
    "scanned-mobile": WorkflowSpec(
        id="scanned-mobile",
        name="Кривые сканы и фото с телефона (без эталона)",
        description="Сравнение без DLA vs BBox vs Quad-выпрямление на сканах через zero-label проверки и слепую A/B-арену.",
        languages=["ru", "kk"],
        sample_pages=6,
        dpi=160,
        combos=["paddle_whole", "paddle_bbox", "paddle_quad", "qwen35_4b"],
    ),
    "fast-edge": WorkflowSpec(
        id="fast-edge",
        name="Быстрый локальный режим (<15 с/стр, <=4 GB RAM)",
        description="Оптимизировано для ноутбуков Apple Silicon и лёгких серверов с жёстким лимитом памяти и скорости.",
        languages=["ru", "kk"],
        sample_pages=4,
        dpi=150,
        combos=["paddle_quad", "granite_500m"],
        recommended_constraints={"max_latency_s": 15.0},
    ),
    "gemma-tokens-ab": WorkflowSpec(
        id="gemma-tokens-ab",
        name="A/B-тест токенов Gemma-4 (280 vs 1120)",
        description="Контролируемый тест одного флага max_soft_tokens, который лечит цикл повторений на плотных таблицах.",
        languages=["ru", "kk"],
        sample_pages=4,
        dpi=150,
        combos=["gemma4_280", "gemma4_1120"],
    ),
    "dry-run": WorkflowSpec(
        id="dry-run",
        name="Быстрая проверка без GPU (тестовые заглушки)",
        description="Мгновенная проверка детектора петель, утечки CJK, HTML-арены и экспорта кода без скачивания весов.",
        languages=["ru", "kk"],
        sample_pages=4,
        dpi=150,
        combos=["mock_fast", "mock_loop", "mock_cjk_leak"],
    ),
}
