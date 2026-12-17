"""Presentation of a local recommendation. The catalog owns all pipeline choices."""
from __future__ import annotations

from rich.cells import set_cell_size
from rich.text import Text

from parsebench.presets import BUILTIN_PRESETS
from parsebench.recommender import RecommendationPlan
from parsebench.ui import AMBER, BORDER, CREAM, MINT, ORANGE, STONE

EXAMPLES = (
    "Сканы на русском и казахском, качество важнее скорости",
    "Счета на русском, важна точность цифр, 3 страницы",
    "Қазақша құжаттар, ноутбук әлсіз, жылдам керек",
)
DOCS = {"scanned": "Сканы", "photo": "Фото с телефона", "forms": "Справки и договоры", "financial": "Финансы", "general": "Документы"}
PRIORITY = {"balanced": "Баланс", "fast": "Скорость", "accuracy": "Точность"}
# A single explanatory sweep. Selection never waits for these cues.
CUES = (0.0, .150, .275, .375)
PULSE = .200
SWEEP = CUES[-1] + PULSE
LOGO_TIME = .600
# First recommendation only. These are reading cues, not simulated work.
REVEAL = (0.0, .500, .950)
INTRO_TIME = REVEAL[-1] + .500


def limits(plan: RecommendationPlan) -> str:
    values = []
    if plan.max_latency_s is not None:
        values.append(f"≤ {plan.max_latency_s:g} с/стр")
    if plan.min_num_f1 is not None:
        values.append(f"Num-F1 ≥ {plan.min_num_f1:g}%")
    return "  ·  ".join(values)


def pipeline_nodes(model: str, dpi: int, pdf: bool | None) -> tuple[str, ...]:
    spec = BUILTIN_PRESETS[model]
    source = "PDF / фото" if pdf is None else f"PDF {dpi} DPI" if pdf else "Изображение"
    if spec.adapter == "onnx_cpu":
        return source, "Поиск строк", "PP-OCRv5 CPU", "Оценка"
    reader = {"paddle": "PaddleOCR-VL", "qwen35": "Qwen 3.5", "granite": "Granite",
              "gemma4": "Gemma 4"}.get(model.split("_")[0], model)
    if spec.dla == "none":
        return source, "Вся страница", reader, "Оценка"
    return source, "LayoutV4", spec.rectify.upper(), reader, "Оценка"


def pipeline(nodes: tuple[str, ...], width: int, elapsed: float) -> Text:
    """Fixed terminal cells keep the stages legible even while the highlight passes."""
    count = len(nodes)
    space = width - 3 * (count - 1)
    sizes = [len(name) + 2 for name in nodes]
    if sum(sizes) > space:
        return Text(" → ".join(nodes), AMBER)
    for _ in range(space - sum(sizes)):
        sizes[sizes.index(min(sizes))] += 1
    top, middle, bottom = Text(), Text(), Text()
    for i, name in enumerate(nodes):
        box = sizes[i]
        start = CUES[i] if count == 4 else CUES[-1] * i / (count - 1)
        hot = start <= elapsed < start + PULSE
        color = AMBER if hot else (MINT if i == count - 1 else ORANGE if i == 0 else BORDER)
        if i:
            top.append("   ")
            middle.append("──›", AMBER if hot else STONE)
            bottom.append("   ")
        top.append("╭" + "─" * (box - 2) + "╮", color)
        middle.append("│", color)
        title = set_cell_size(name.center(box - 2), box - 2)
        middle.append(title, "bold reverse" if hot else f"bold {MINT if i == count - 1 else CREAM}")
        middle.append("│", color)
        bottom.append("╰" + "─" * (box - 2) + "╯", color)
    return Text("\n").join((top, middle, bottom))


def eval_args(plan: RecommendationPlan, doc, chosen: list[str], sample: int, root) -> list[str]:
    args = ["eval", "run", str(doc), "--combos", ",".join(chosen), "--sample", str(sample),
            "--lang", ",".join(plan.languages), "--dpi", str(plan.dpi), "--out", str(root), "--json"]
    for flag, value in (("--max-latency", plan.max_latency_s), ("--min-num-f1", plan.min_num_f1)):
        if value is not None:
            args.extend((flag, str(value)))
    return args
