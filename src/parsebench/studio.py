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
    source = "PDF или фото" if pdf is None else "Страницы PDF" if pdf else "Фото"
    if spec.adapter == "onnx_cpu":
        return source, "Поиск строк", "Чтение строк", "Сравнение"
    reader = {"paddle": "PaddleOCR-VL", "qwen35": "Qwen 3.5", "granite": "Granite",
              "gemma4": "Gemma 4"}.get(model.split("_")[0], model)
    if spec.dla == "none":
        return source, "Вся страница", reader, "Сравнение"
    return source, "Разметка", "Выпрямление" if spec.rectify == "quad" else "Рамки блоков", reader, "Сравнение"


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


# Plain-language names for people who do not know model ids. The id stays visible, dimmed.
MODEL_INFO = {
    "ppocr5_cpu": ("Быстрый OCR на процессоре",
                   "Классический распознаватель. Работает на любом компьютере, весит 13 MB."),
    "qwen35_4b": ("Умная модель Qwen 3.5",
                  "Нейросеть смотрит на страницу целиком и пишет текст. Точнее, но медленнее."),
    "paddle_quad": ("Paddle с выпрямлением",
                    "Находит блоки страницы, выпрямляет перекос и читает каждый блок."),
    "paddle_bbox": ("Paddle по блокам",
                    "Находит блоки страницы (текст, таблицы) и читает каждый отдельно."),
    "paddle_whole": ("Paddle целой страницей", "Нейросеть PaddleOCR-VL читает страницу целиком, без разметки."),
    "granite_500m": ("Лёгкая модель Granite",
                     "Маленькая нейросеть IBM для документов: быстрее Qwen, точнее простого OCR."),
    "qwen35_9b": ("Большая модель Qwen 3.5",
                  "Старшая версия умной модели Qwen: точнее на сложных страницах, но медленнее и тяжелее."),
    "chandra2": ("OCR-модель Chandra",
                 "Нейросеть для документов от Datalab, умеет таблицы. Заявлена поддержка казахского."),
    "ovisocr3": ("Компактная OCR-модель Ovis",
                 "Маленькая нейросеть для документов, лидер открытых тестов. Быстрая, весит около 1 GB."),
    "gemma4_1120": ("Большая модель Gemma 4", "Универсальная нейросеть Google. На наших тестах ещё не измерена."),
    "gemma4_280": ("Gemma 4, быстрый режим", "Универсальная нейросеть Google в облегчённом режиме."),
    "openai_gpt4o_mini": ("GPT-4o mini, облако", "Облачная модель OpenAI. Страницы уйдут во внешний API."),
}


def plural(n: int, one: str, few: str, many: str) -> str:
    """1 модель, 3 модели, 9 моделей, 21 модель."""
    tail = n % 100
    if 11 <= tail <= 14:
        return many
    return one if n % 10 == 1 else few if n % 10 in (2, 3, 4) else many


def model_name(model: str) -> str:
    return MODEL_INFO.get(model, (model, ""))[0]


def model_about(model: str) -> str:
    return MODEL_INFO.get(model, ("", "Модель из каталога parsebench."))[1]


def why(model, models, doc_kind: str) -> str:
    """Why this model is on the list, compared with the other shown models."""
    scored = [m for m in models if m.bench_score is not None]
    if model.bench_score is None:
        return "на наших тестах ещё не измерена. Проверим её прямо на вашем документе."
    best = max(scored, key=lambda m: m.bench_score)
    fastest = min(models, key=lambda m: m.est_sec_page)
    if model is best and model is fastest:
        return f"лучшая и самая быстрая на типе «{doc_kind}», {model.bench_score:.0f} из 100."
    if model is best:
        slow = f" Зато медленнее: ~{model.est_sec_page:g} с на страницу." if model.est_sec_page >= 10 else ""
        return f"самая точная на типе «{doc_kind}», {model.bench_score:.0f} из 100.{slow}"
    if model is fastest:
        times = best.est_sec_page / max(model.est_sec_page, .1)
        faster = f", в {times:.0f} раз быстрее, чем {model_name(best.combo_id)}" if times >= 2 else ""
        return f"самая быстрая, ~{model.est_sec_page:g} с на страницу{faster}. Точность {model.bench_score:.0f} из 100."
    return f"читает другим способом, полезно сравнить. Точность {model.bench_score:.0f} из 100."


KIND_SHORT = {"forms": "справки и договоры", "scanned": "сканы", "photo": "фото с телефона",
              "financial": "финансовые отчёты", "general": "обычные документы"}


def kind_label(plan: RecommendationPlan) -> str:
    return KIND_SHORT.get(plan.intents.get("docs", "general"), "документы")
