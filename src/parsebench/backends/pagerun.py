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
EXECUTOR_VERSION = "2"


def prompt_for_block(spec: ComboSpec, label: str) -> str:
    if "prompt" in spec.knobs:
        return str(spec.knobs["prompt"])
    low = label.lower()
    if "table" in low:
        return "Table Recognition:"
    if "formula" in low:
        return "Formula Recognition:"
    if "chart" in low:
        return "Chart Recognition:"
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
        stages.append(f"dla:{combo.dla}")
        parts: list[str] = []
        tot_tok = 0
        peak_rams: list[float] = []
        pad = int(combo.knobs.get("pad", 8))
        for el in els:
            crop = rectify_crop(img, el, combo.rectify, pad=pad)
            stages.append(f"crop:{combo.rectify if combo.rectify == 'quad' and el.get('polygon') else 'bbox'}")
            out = reader.read_image(crop, prompt_for_block(combo, el["label"]), page=page)
            stages.append("read")
            if out["text"]:
                parts.append(out["text"])
            tot_tok += int(out["gen_tokens"])
            if out["peak_ram_gb"] is not None:
                peak_rams.append(float(out["peak_ram_gb"]))
        elapsed = round(time.perf_counter() - t_all, 2)
        return {
            "text": "\n\n".join(parts),
            "elapsed_s": elapsed,
            "dla_ms": dla_ms,
            "gen_tokens": tot_tok,
            "gen_tps": round(tot_tok / max(elapsed, 1e-6), 1),
            "peak_ram_gb": round(max(peak_rams), 2) if peak_rams else None,
            "blocks": len(els),
            "stages": stages,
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
        "stages": ["read"],
    }
