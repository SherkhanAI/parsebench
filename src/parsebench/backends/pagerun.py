"""Единый исполнитель одной страницы: DLA → вырезание (bbox/quad) → чтение.

Этот файл используют и `eval run` (worker), и экспортированный сервис: `pipeline export`
кладёт его копию в `ocr_service/parsebench_runtime/`. Поэтому прогон и экспорт выполняют
одни и те же стадии на одном коде. Не импортируйте отсюда ничего, кроме dla/readers/schema.
"""

from __future__ import annotations

import time
from typing import Any

from PIL import Image

from parsebench.backends.dla import DLARunner, rectify_crop
from parsebench.backends.readers import BaseReader
from parsebench.schema import ComboSpec, PageMeta


# Меняйте при любом изменении стадий: старые результаты из кэша тогда пересчитаются.
# 2 — Quad действительно выпрямляет блоки (раньше polygon_points терялись и шёл BBox).
EXECUTOR_VERSION = "4"  # 3 — фильтр блоков по knobs; 4 — max_call_tokens для честного флага обрезки

IMAGE_LABELS = {"image", "figure", "picture"}
TEXTISH = {"text", "paragraph_title", "figure_title", "vision_footnote"}
CONTAINERS = {"table", "chart", "text"}


def filter_blocks(els: list[dict], knobs: dict) -> list[dict]:
    """Какие блоки разметки читать. Настройки (knobs):
    - ocr_images: читать картинки/рисунки (в инфографике там цифры), по умолчанию нет;
    - dedupe_nested: не читать текстовый блок, лежащий внутри таблицы/графика/текста (иначе текст дублируется).
    """
    if not knobs.get("ocr_images", False):
        els = [e for e in els if e["label"].lower() not in IMAGE_LABELS]
    if not knobs.get("dedupe_nested", False):
        return els

    def area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def inside(a, b):  # доля a внутри b
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max(area(a), 1e-6)

    kept = []
    for i, el in enumerate(els):
        dup = el["label"].lower() in TEXTISH and any(
            j != i and o["label"].lower() in CONTAINERS and inside(el["box"], o["box"]) > 0.78
            and area(o["box"]) > area(el["box"]) * 1.15
            for j, o in enumerate(els)
        )
        if not dup:
            kept.append(el)
    return kept


def prompt_for_block(spec: ComboSpec, label: str) -> str:
    if "prompt" in spec.knobs:
        return str(spec.knobs["prompt"])
    low = label.lower()
    if "table" in low:
        return "Table Recognition:"
    if "formula" in low:
        return "Formula Recognition:"
    if "chart" in low:
        return str(spec.knobs.get("chart_task", "Chart Recognition:"))
    if "seal" in low:
        return "Seal Recognition:"
    return "OCR:"


def run_page(
    img: Image.Image,
    combo: ComboSpec,
    dla: DLARunner,
    reader: BaseReader,
    page: PageMeta | None = None,
) -> dict[str, Any]:
    """Обработать одну страницу. Возвращает текст, метрики времени и список реально выполненных стадий."""
    t_all = time.perf_counter()
    stages: list[str] = []
    if combo.dla != "none":
        els, dla_ms = dla.detect(img, threshold=float(combo.knobs.get("dla_threshold", 0.45)))
        els = filter_blocks(els, combo.knobs)
        stages.append(f"dla:{combo.dla}")
        parts: list[str] = []
        tot_tok = 0
        max_call = 0
        peak_rams: list[float] = []
        costs: list[float] = []
        pad = int(combo.knobs.get("pad", 8))
        chart_pad_top = int(combo.knobs.get("chart_pad_top", pad))
        for el in els:
            pt = chart_pad_top if el["label"].lower() == "chart" else pad
            crop = rectify_crop(img, el, combo.rectify, pad=pad, pad_top=pt)
            stages.append(f"crop:{combo.rectify if combo.rectify == 'quad' and el.get('polygon') else 'bbox'}")
            out = reader.read_image(crop, prompt_for_block(combo, el["label"]), page=page)
            stages.append("read")
            if out["text"]:
                parts.append(out["text"])
            tot_tok += int(out["gen_tokens"])
            max_call = max(max_call, int(out["gen_tokens"]))
            if out["peak_ram_gb"] is not None:
                peak_rams.append(float(out["peak_ram_gb"]))
            if out.get("cost_usd") is not None:
                costs.append(float(out["cost_usd"]))
        elapsed = round(time.perf_counter() - t_all, 2)
        return {
            "text": "\n\n".join(parts),
            "elapsed_s": elapsed,
            "dla_ms": dla_ms,
            "gen_tokens": tot_tok,
            "gen_tps": round(tot_tok / max(elapsed, 1e-6), 1),
            "peak_ram_gb": round(max(peak_rams), 2) if peak_rams else None,
            "blocks": len(els),
            "max_call_tokens": max_call,
            "stages": stages,
            "cost_usd": round(sum(costs), 6) if costs else None,
        }
    out = reader.read_image(img, str(combo.knobs.get("prompt", "OCR:")), page=page)
    return {
        "text": out["text"],
        "elapsed_s": float(out["elapsed_s"]),
        "dla_ms": 0.0,
        "gen_tokens": int(out["gen_tokens"]),
        "gen_tps": float(out["gen_tps"]),
        "peak_ram_gb": out["peak_ram_gb"],
        "blocks": 1,
        "max_call_tokens": int(out["gen_tokens"]),
        "stages": ["read"],
        "cost_usd": out.get("cost_usd"),
    }
