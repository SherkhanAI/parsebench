"""Русскоязычный Mac-safe Rich UI для parsebench (ноль кривых half-block символов)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, RenderableType
from rich.markup import escape
from rich.constrain import Constrain
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from parsebench import __version__

ORANGE = "#f08329"
AMBER = "#ffb066"
CREAM = "#f3ece2"
MINT = "#7de09e"
CORAL = "#ff8a73"
STONE = "#9e958b"
BORDER = "#524c47"

THEME = Theme({
    "brand": f"bold {ORANGE}",
    "amber": AMBER,
    "cream": CREAM,
    "mint": MINT,
    "coral": CORAL,
    "stone": STONE,
})

# highlight=False: Rich не раскрашивает случайные числа в тексте
console = Console(theme=THEME, highlight=False)

# ---------------------------------------------------------------------------
# Система отступов (одна на весь CLI):
#   * заголовки (шаги, разделы, вопросы мастера) — колонка 0;
#   * содержимое под ними — колонка GUTTER (2), вложенное — 2 * GUTTER (4);
#   * ровно одна пустая строка ПЕРЕД каждым блоком, внутри блока пустых строк нет;
#   * содержимое не шире MAX_W, панели не шире PANEL_W.
# ---------------------------------------------------------------------------
GUTTER = 2
MAX_W = 100  # текст и панели
TABLE_MAX_W = 140  # таблицам можно шире, чтобы ID моделей не резались
PANEL_W = 88
SLOGAN = "Подбор и A/B-тест парсинга документов  ·  DLA x Выпрямление x OCR/VLM"


def gap() -> None:
    """Одна пустая строка перед новым блоком."""
    console.print()


def avail(indent: int = GUTTER) -> int:
    return max(40, min(console.width, MAX_W) - indent)


def out(renderable: RenderableType | str, indent: int = GUTTER) -> None:
    """Напечатать блок с отступом слева; переносы строк сохраняют отступ."""
    if isinstance(renderable, str):
        renderable = Text.from_markup(renderable)
    console.print(Padding(renderable, (0, 0, 0, indent)))


def heading(title: str, sub: str = "") -> None:
    """Заголовок раздела в колонке 0 (с пустой строкой перед ним)."""
    gap()
    t = Text.from_markup(f"[bold {CREAM}]{title}[/]")
    if sub:
        t.append("  ")
        t.append(sub, style=STONE)
    console.print(t)


def item(marker: str, text: str, marker_style: str = MINT, indent: int = GUTTER) -> None:
    """Пункт списка с висячим отступом: перенос текста идёт под текст, а не под маркер."""
    grid = Table.grid(padding=(0, 1))
    grid.add_column(no_wrap=True)
    grid.add_column(overflow="fold")
    grid.add_row(Text(marker, style=f"bold {marker_style}"), Text.from_markup(text))
    out(grid, indent)


def command_hint(label: str, cmd: str, indent: int = GUTTER) -> None:
    """Подпись + команда для копирования отдельной строкой (длинная команда переносится, не ломая отступ)."""
    out(Text(label, style=STONE), indent)
    out(Text(cmd, style=f"bold {ORANGE}", overflow="fold"), indent + GUTTER)


def short_path(p: Path | str) -> str:
    """Путь относительно текущей папки, иначе с ~ вместо домашней."""
    path = Path(p).expanduser().resolve()
    try:
        rel = path.relative_to(Path.cwd().resolve())
        return f"./{rel}" if str(rel) != "." else "."
    except ValueError:
        home = str(Path.home())
        s = str(path)
        return "~" + s[len(home):] if s.startswith(home) else s


def make_table() -> Table:
    """Единый стиль таблиц: одна линия под заголовком, без рамок и курсива."""
    return Table(
        box=box.SIMPLE_HEAD,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
    )


def print_table(tbl: Table) -> None:
    out(Constrain(tbl, max(40, min(console.width, TABLE_MAX_W) - GUTTER)))


def print_panel(body: RenderableType, title: str | None = None, border: str = ORANGE) -> None:
    panel = Panel(
        body,
        title=f"[bold {border}]{title}[/]" if title else None,
        title_align="left",
        border_style=border,
        box=box.ROUNDED,
        padding=(0, 1),
        expand=False,
    )
    gap()
    out(Constrain(panel, min(avail(), PANEL_W)))


def kv_grid(rows: list[tuple[str, str]]) -> Table:
    """Сетка «ключ: значение» вместо строк, склеенных через |."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=f"bold {CREAM}", no_wrap=True)
    grid.add_column(overflow="fold")
    for k, v in rows:
        grid.add_row(k, Text.from_markup(v))
    return grid


def fail(message: str, hint: str | None = None, as_json: bool = False, code: int = 2) -> None:
    """Единый вывод ошибки: JSON для агентов или короткое сообщение в стиле CLI."""
    import json
    import sys

    import typer

    if as_json:
        sys.stdout.write(json.dumps({"error": {"message": message, "hint": hint, "code": code}}, ensure_ascii=False) + "\n")
    else:
        err = Console(theme=THEME, highlight=False, stderr=True)
        err.print()
        err.print(Text.from_markup(f"[bold {CORAL}]x[/] [{CREAM}]{message}[/]"))
        if hint:
            err.print(Padding(Text.from_markup(f"[{STONE}]{hint}[/]"), (0, 0, 0, GUTTER)))
    raise typer.Exit(code)


# Строго одноширинный ASCII-баннер — одинаково ровно рендерится в Terminal.app, iTerm2, Warp, VS Code
ASCII_LOGO = [
    (" ____   _    ____  ____  _____ ", " ____  _____ _   _  ____ _   _ "),
    ("|  _ \\ / \\  |  _ \\/ ___|| ____|", "| __ )| ____| \\ | |/ ___| | | |"),
    ("| |_) / _ \\ | |_) \\___ \\|  _|  ", "|  _ \\|  _| |  \\| | |   | |_| |"),
    ("|  __/ ___ \\|  _ < ___) | |___ ", "| |_) | |___| |\\  | |___|  _  |"),
    ("|_| /_/   \\_\\_| \\_\\____/|_____|", "|____/|_____|_| \\_|\\____|_| |_|"),
]


def render_banner(compact: bool = False) -> None:
    """Баннер: большой только на высоком и широком терминале, иначе одна строка."""
    big = not compact and console.width >= 90 and console.height >= 40
    gap()
    if big:
        for i, (left, right) in enumerate(ASCII_LOGO):
            line = Text()
            line.append(left, style=f"bold {ORANGE if i < 3 else AMBER}")
            line.append(right, style=f"bold {CREAM if i < 3 else STONE}")
            out(line)
        gap()
    else:
        t = Text()
        t.append("> ", style=f"bold {ORANGE}")
        t.append("PARSE", style=f"bold {ORANGE}")
        t.append("BENCH", style=f"bold {CREAM}")
        t.append(f"  v{__version__}", style=STONE)
        out(t)
        out(Text(SLOGAN, style=STONE))
        return
    out(Text.from_markup(f"[{STONE}]{SLOGAN}  ·  v{__version__}[/]"))


def render_hardware_line(hw: dict[str, Any]) -> None:
    """Компактная строка паспорта ПК."""
    b = hw["backends"]
    t = Text()
    chip = hw.get("chip", f"{hw.get('os')} {hw.get('arch')}")
    ram = hw.get("ram_gb", 0.0)
    t.append(f"{chip} ({ram:.0f} GB RAM)", style=f"bold {CREAM}")
    for name, key in [("MLX", "mlx"), ("DLA", "torch_dla"), ("Quad", "opencv_quad"), ("API", "openai_compat_api")]:
        t.append("  ")
        if b.get(key):
            t.append(f"+{name}", style=f"bold {MINT}")
        else:
            t.append(f"-{name}", style=STONE)
    gap()
    out(t)
    if hw.get("tier_label_ru"):
        out(f"[{STONE}]Класс ПК:[/] [{AMBER}]{hw['tier_label_ru']}[/]")


def render_bar(score: float | None, width: int = 8) -> Text:
    """Mac-safe прогресс-бар из ASCII # и - (ноль сдвигов ширины)."""
    if score is None:
        return Text("   скан", style=STONE)
    clamped = max(0.0, min(100.0, float(score)))
    filled = round((clamped / 100.0) * width)
    clr = MINT if clamped >= 85 else (ORANGE if clamped >= 65 else CORAL)
    t = Text()
    t.append("#" * filled, style=f"bold {clr}")
    t.append("-" * (width - filled), style=BORDER)
    t.append(f" {clamped:5.1f}", style=f"bold {clr}")
    return t


def step_header(step: int, total: int, title: str) -> None:
    gap()
    console.print(Text.from_markup(f"[bold {ORANGE}][{step}/{total}][/] [bold {CREAM}]{title}[/]"))


def render_combo_header(idx: int, total: int, label: str, pipeline: str, model_id: str) -> None:
    pipe_s = f"{pipeline} | " if pipeline != "none/none" else ""
    t = Text.from_markup(f"[bold {AMBER}]> [{idx}/{total}][/] [bold {CREAM}]{label}[/] [{STONE}]({pipe_s}{model_id})[/]")
    t.overflow = "fold"
    out(t)


def _page_grid() -> Table:
    grid = Table.grid(padding=(0, 1))
    grid.add_column(no_wrap=True, width=1)  # маркер
    grid.add_column(no_wrap=True, width=20, overflow="ellipsis")  # страница
    grid.add_column(no_wrap=True, width=6, justify="right")  # время
    grid.add_column(no_wrap=True, width=10)  # балл
    grid.add_column(no_wrap=True, width=7, justify="right")  # health
    grid.add_column(overflow="fold")  # флаги
    return grid


def render_page_event(ev: dict[str, Any]) -> None:
    page = str(ev.get("page", ""))
    grid = _page_grid()
    if ev.get("event") == "cached":
        sc = f"балл {ev['score']}" if ev.get("score") is not None else "скан"
        grid.add_row(Text("~", style=STONE), Text(page, style=STONE), Text("кэш", style=STONE), Text(sc, style=STONE), Text(f"H {ev.get('health')}", style=STONE), Text(""))
        out(grid, 2 * GUTTER)
        return
    if ev.get("status") != "ok":
        item("x", f"[{CREAM}]{page}[/]  [{CORAL}]{ev.get('error')}[/]", CORAL, 2 * GUTTER)
        return
    elapsed = f"{float(ev.get('elapsed_s', 0.0)):.2f}с"
    sc = Text(f"балл {ev['score']:.1f}", style=CREAM) if ev.get("score") is not None else Text("скан", style=STONE)
    hlth = float(ev.get("health", 0.0))
    hlth_clr = MINT if hlth >= 85 else (AMBER if hlth >= 60 else CORAL)
    flags = ev.get("flags") or []
    fl = Text(", ".join(flags), style=CORAL) if flags else Text("ok", style=MINT)
    grid.add_row(Text("+", style=f"bold {MINT}"), Text(page, style=CREAM), Text(elapsed, style=STONE), sc, Text(f"H {hlth:.0f}", style=hlth_clr), fl)
    out(grid, 2 * GUTTER)


def render_worker_line(line: str) -> None:
    out(Text(line, style=CORAL, overflow="fold"), 3 * GUTTER)


def _ok(v: bool) -> str:
    return f"[{MINT}]готов[/]" if v else f"[{AMBER}]нет[/]"


def render_doctor_table(hw: dict[str, Any]) -> None:
    render_banner(compact=True)
    heading("Паспорт компьютера и бэкендов")
    tbl = make_table()
    tbl.add_column("Компонент", style=f"bold {CREAM}", no_wrap=True)
    tbl.add_column("Состояние", no_wrap=True)
    tbl.add_column("Детали", style=STONE, overflow="fold", min_width=20)

    cores_txt = f"{hw['cpu_cores']} ядер" + (f" ({hw['perf_cores']}P)" if hw.get("perf_cores") else "")
    tbl.add_row("Процессор / чип", f"[{MINT}]{hw['chip']}[/]", f"{cores_txt}, Python {hw['python']}")
    tbl.add_row("Память (RAM)", f"[{MINT}]{hw['ram_gb']:.0f} GB[/]", hw.get("tier_label_ru", ""))
    tbl.add_row("GPU / ускоритель", f"[{MINT}]{hw['gpu_vram_gb']:.0f} GB[/]" if hw["gpu_vram_gb"] > 0 else f"[{AMBER}]CPU[/]", hw["gpu_kind"])
    disk_clr = MINT if hw["disk_free_gb"] >= 15 else AMBER
    tbl.add_row("Свободно на диске", f"[{disk_clr}]{hw['disk_free_gb']:.0f} GB[/]", "Место под локальные веса моделей")

    b = hw["backends"]
    tbl.add_row("CPU OCR (ONNX)", _ok(b.get("onnx_cpu")), "PP-OCRv5 на процессоре, любая ОС" if b.get("onnx_cpu") else escape("uv pip install onnxruntime opencv-python-headless"))
    tbl.add_row("Apple MLX (mlx-vlm)", _ok(b.get("mlx")), "Локальные VLM на Apple Silicon" if b.get("mlx") else escape("uv pip install 'parsebench[mlx]'"))
    tbl.add_row("DLA (torch)", _ok(b.get("torch_dla")), "Разметка страниц PP-DocLayoutV4" if b.get("torch_dla") else escape("uv pip install 'parsebench[torch]'"))
    tbl.add_row("Выпрямление (OpenCV)", _ok(b.get("opencv_quad")), "Quad Homography для кривых фото" if b.get("opencv_quad") else escape("uv pip install 'parsebench[cv]'"))
    tbl.add_row("Vision API (httpx)", _ok(b.get("openai_compat_api")), "OpenAI / OpenRouter / vLLM" if b.get("openai_compat_api") else escape("uv pip install 'parsebench[api]'"))

    cached = hw.get("cached_presets") or []
    tbl.add_row(
        "Локальный кэш HF",
        f"[{MINT}]{len(cached)} шт.[/]" if cached else f"[{STONE}]пусто[/]",
        ", ".join(cached) if cached else "Веса скачаются при первом запуске",
    )
    keys_set = [k for k, v in hw["env_keys"].items() if v]
    tbl.add_row("API-ключи", f"[{MINT}]{len(keys_set)} задано[/]" if keys_set else f"[{STONE}]не заданы[/]", ", ".join(keys_set) if keys_set else "Нужны только для облачных VLM")
    print_table(tbl)
    gap()
    command_hint("Подбор моделей под этот ПК:", "parsebench recommend")


def render_recommendation_panel(hw: dict[str, Any], plan: Any) -> None:
    """Карточка решения Decision Engine: запрос, ПК, профиль, затем таблица моделей и заметки."""
    src = getattr(plan, "intent_sources", {}) or {}
    intents = getattr(plan, "intents", {}) or {}

    def mark(field: str) -> str:
        label = {"default": "по умолчанию", "model": "догадка модели"}.get(src.get(field, ""))
        return f"  [{STONE}]{label}[/]" if label else ""

    where_ru = {"local": "только локально", "cloud": "можно облачный API", "any": "не важно"}.get(intents.get("where", "any"), "не важно")
    ram_note = "  [" + STONE + "]из запроса[/]" if src.get("ram_gb") in ("text", "flag") else ""
    rows: list[tuple[str, str]] = []
    if plan.user_query:
        rows.append(("Запрос", f"[{AMBER}]«{plan.user_query}»[/]"))
    rows += [
        ("Компьютер", f"{hw['chip']}, [bold {MINT}]{plan.effective_ram_gb:.0f} GB[/] RAM{ram_note}"),
        ("Документы", plan.doc_profile_ru + mark("docs")),
        ("Языки", f"[bold {MINT}]{', '.join(plan.languages)}[/]" + mark("languages")),
        ("Приоритет", f"[{AMBER}]{plan.priority_ru}[/]" + mark("priority")),
        ("Где запускать", where_ru + mark("where")),
        ("Выборка", f"{plan.sample_pages} стр., DPI {plan.dpi}"),
    ]
    print_panel(kv_grid(rows), title="Подбор конфигурации под ваш ПК")

    n = len(plan.selected) + len(plan.custom_combos)
    if n == 0:
        heading("Подходящих комбинаций нет", "на этом ПК с этими ограничениями ничего не запустится")
    else:
        heading("Рекомендованные комбинации", f"{n} шт.")
    tbl = make_table()
    tbl.add_column("ID", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("Балл", justify="right", no_wrap=True)
    tbl.add_column("RAM", justify="right", no_wrap=True)
    tbl.add_column("Скор.", justify="right", no_wrap=True)
    tbl.add_column("Кэш", no_wrap=True)
    tbl.add_column("Почему выбрана", style=CREAM, overflow="fold", min_width=24)

    for r in plan.selected:
        cache_s = f"[{MINT}]готов[/]" if r.cached else f"[{STONE}]скачать[/]"
        score = getattr(r, "bench_score", None)
        score_s = f"[bold {MINT}]{score:.1f}[/]" if score is not None else f"[{STONE}]—[/]"
        tbl.add_row(r.combo_id, score_s, f"~{r.est_ram_gb:.1f}G", f"~{r.est_sec_page:.0f}с", cache_s, r.reason_ru)
    for c in plan.custom_combos:
        tbl.add_row(c.id, "-", "-", "-", f"[{AMBER}]своя[/]", f"{c.label} ({c.model_id})")
    if n:
        print_table(tbl)

    if plan.excluded:
        heading("Исключены для вашего ПК")
        for ex in plan.excluded:
            item("-", f"[bold {CREAM}]{escape(ex.combo_id)}[/] [{STONE}]{escape(ex.reason_ru)}[/]", CORAL)
    if plan.notes_ru:
        heading("Заметки")
        for note in plan.notes_ru:
            item("!", f"[{CREAM}]{escape(note)}[/]", AMBER)
    clarify = getattr(plan, "clarify_ru", []) or []
    if clarify and plan.user_query:
        heading("Стоит уточнить", "спросите человека")
        for qtext in clarify:
            item("?", f"[{CREAM}]{qtext}[/]", AMBER)


def render_models_table(items: list[Any]) -> None:
    wide = console.width >= 110
    heading("Встроенные комбинации моделей", f"{len(items)} шт.")
    tbl = make_table()
    id_w = max((len(c.id) for c in items), default=4)
    tbl.add_column("ID", style=f"bold {AMBER}", no_wrap=True, min_width=id_w)
    tbl.add_column("Пайплайн", style=STONE, no_wrap=True, min_width=9)
    tbl.add_column("Название", style=CREAM, no_wrap=True, overflow="ellipsis", min_width=16, max_width=24 if wide else 30)
    if wide:
        tbl.add_column("Адаптер", style=STONE, no_wrap=True, min_width=13)
        tbl.add_column("Модель", style=STONE, no_wrap=True, overflow="ellipsis", min_width=20)
    for c in items:
        pipe = "-" if (c.dla == "none" and c.rectify == "none") else f"{c.dla}/{c.rectify}"
        if wide:
            # vision-токены уже видны в названии (напр. «1120 vis tok»), здесь только HF-ID для копирования
            tbl.add_row(c.id, pipe, c.label, c.adapter, Text(c.model_id))
        else:
            tbl.add_row(c.id, pipe, c.label)
    print_table(tbl)
    if not wide:
        gap()
        command_hint("Модель и параметры пресета:", "parsebench model get <id>")


def render_workflows_table(items: list[Any]) -> None:
    wide = console.width >= 110
    heading("Готовые сценарии оценки", f"{len(items)} шт.")
    tbl = make_table()
    tbl.add_column("ID", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("Описание", style=CREAM, overflow="fold", min_width=24)
    if wide:
        tbl.add_column("Модели", style=STONE, overflow="fold", min_width=20)
    else:
        tbl.add_column("Моделей", style=STONE, justify="right", no_wrap=True)
    tbl.add_column("Языки", style=MINT, no_wrap=True)
    for w in items:
        if wide:
            tbl.add_row(w.id, w.name, ", ".join(w.combos), ",".join(w.languages))
        else:
            tbl.add_row(w.id, w.name, str(len(w.combos)), ",".join(w.languages))
    print_table(tbl)


def render_manifest_table(manifest: list[Any], out_dir: Path) -> None:
    wide = console.width >= 100
    heading(f"Отобрано {len(manifest)} сложных страниц", f"-> {short_path(Path(out_dir) / 'manifest.json')}")
    tbl = make_table()
    tbl.add_column("Страница", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("Файл", style=CREAM, no_wrap=True, overflow="ellipsis")
    tbl.add_column("Тип", no_wrap=True)
    tbl.add_column("Сложн.", justify="right", no_wrap=True)
    if wide:
        tbl.add_column("Черн.", justify="right", no_wrap=True)
        tbl.add_column("Заметки", style=STONE, overflow="fold", min_width=16)
    for m in manifest:
        clr = MINT if m.page_type == "digital-clean" else (AMBER if m.page_type == "scanned" else CORAL)
        if wide:
            tbl.add_row(m.page_id, f"{m.source_file} стр.{m.page_number}", f"[{clr}]{m.page_type}[/]", f"{m.complexity_score:.0f}", f"{m.dark_pixel_ratio * 100:.0f}%", m.notes)
        else:
            tbl.add_row(m.page_id, f"{m.source_file} стр.{m.page_number}", f"[{clr}]{m.page_type}[/]", f"{m.complexity_score:.0f}")
    print_table(tbl)


def _flags_short(flags: list[str]) -> str:
    if not flags:
        return f"[{MINT}]ok[/]"
    extra = f" +{len(flags) - 1}" if len(flags) > 1 else ""
    return f"[{CORAL}]{flags[0]}{extra}[/]"


def reference_summary(work_dir: Path) -> dict[str, Any]:
    """Сколько отобранных страниц имеют эталон (текстовый слой PDF или файл .txt рядом)."""
    import json

    try:
        pages = json.loads((Path(work_dir) / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"pages": 0, "with_reference": 0, "missing": []}
    missing = [f"{p['source_file']} стр. {p['page_number']}" for p in pages if not p.get("gt_text")]
    return {"pages": len(pages), "with_reference": len(pages) - len(missing), "missing": missing}


def render_leaderboard(rows: list[dict[str, Any]], work_dir: Path) -> None:
    # «Широкий» режим добавляет колонки Пайп, RAM и полосу балла: ему нужно ~130 колонок
    wide = console.width >= 130
    n_pages = rows[0]["total_pages"] if rows else 0
    heading("Лидерборд", f"моделей: {len(rows)} · страниц: {n_pages}")
    tbl = make_table()
    tbl.add_column("#", justify="right", style=STONE, no_wrap=True, min_width=1)
    tbl.add_column("Комбинация", style=f"bold {CREAM}", no_wrap=True, overflow="ellipsis", min_width=14, max_width=32 if console.width >= 100 else 24)
    if wide:
        tbl.add_column("Пайп", style=STONE, no_wrap=True)
    tbl.add_column("Балл", justify="right", no_wrap=True, min_width=4 if not wide else 14)
    tbl.add_column("Цифры", justify="right", no_wrap=True, min_width=6)
    tbl.add_column("Буквы", justify="right", no_wrap=True, min_width=6)
    tbl.add_column("H", justify="right", no_wrap=True, min_width=3)
    tbl.add_column("Время", justify="right", no_wrap=True, min_width=5)
    if wide:
        tbl.add_column("RAM", justify="right", no_wrap=True)
    tbl.add_column("Статус", no_wrap=True, overflow="ellipsis", min_width=10)

    for i, r in enumerate(rows, 1):
        rank = f"[bold {ORANGE}]1[/]" if i == 1 else str(i)
        pipe = "-" if r["pipeline"] == "none/none" else r["pipeline"]
        num_s = f"{r['num_f1']:.1f}%" if r["num_f1"] is not None else f"[{STONE}]-[/]"
        diac_s = f"{r['diacritic_f1']:.1f}%" if r["diacritic_f1"] is not None else f"[{STONE}]-[/]"
        hlth_clr = MINT if r["health"] >= 85 else (AMBER if r["health"] >= 60 else CORAL)
        ram_s = f"{r['peak_ram_gb']:.1f}G" if r["peak_ram_gb"] is not None else f"[{STONE}]n/a[/]"
        if wide:
            score_cell: Any = render_bar(r["composite"], width=8)
            tbl.add_row(rank, r["label"], pipe, score_cell, num_s, diac_s, f"[{hlth_clr}]{r['health']:.0f}[/]", f"{r['avg_time_s']:.1f}с", ram_s, _flags_short(r["flags"]))
        else:
            if r["composite"] is None:
                score_s = f"[{STONE}]скан[/]"
            else:
                clr = MINT if r["composite"] >= 85 else (ORANGE if r["composite"] >= 65 else CORAL)
                score_s = f"[bold {clr}]{r['composite']:.1f}[/]"
            tbl.add_row(rank, r["label"], score_s, num_s, diac_s, f"[{hlth_clr}]{r['health']:.0f}[/]", f"{r['avg_time_s']:.1f}с", _flags_short(r["flags"]))
    print_table(tbl)

    winner = next((r for r in rows if r.get("passes_constraints", True) and r["ok_pages"] > 0), None)
    if rows and winner is None:
        lines = [(r["label"], f"[{CORAL}]{'; '.join(r.get('violations') or ['не прошла'])}[/]") for r in rows[:4]]
        print_panel(kv_grid(lines), title="Ни одна модель не прошла ограничения", border=CORAL)
        gap()
        command_hint("Ослабьте ограничения или экспортируйте модель явно:",
                     f"parsebench pipeline export {short_path(work_dir)} --combo {rows[0]['combo_id']}")
        return
    if winner is not None:
        w = winner
        metrics = [f"Балл {w['composite']:.1f}" if w["composite"] is not None else f"Health {w['health']:.0f}"]
        if w["num_f1"] is not None:
            metrics.append(f"цифры {w['num_f1']:.1f}%")
        if w["diacritic_f1"] is not None:
            metrics.append(f"буквы {w['diacritic_f1']:.1f}%")
        metrics.append(f"{w['avg_time_s']:.1f} с/стр")
        if w["peak_ram_gb"] is not None:
            metrics.append(f"{w['peak_ram_gb']:.1f} GB RAM")
        ref = reference_summary(work_dir)
        kv = [
            ("Модель", f"[bold {CREAM}]{w['label']}[/] [{STONE}]({w['combo_id']})[/]"),
            ("Итог", f"[{AMBER}]{' · '.join(metrics)}[/]"),
        ]
        if ref["pages"] and ref["with_reference"] == 0:
            kv.append(("Внимание", f"[{CORAL}]эталона нет ни на одной странице: точность не измерена, "
                                   f"выбор только по здоровью вывода (петли, мусор, чужие алфавиты)[/]"))
        elif ref["with_reference"] < ref["pages"]:
            kv.append(("Эталон", f"[{STONE}]балл посчитан по {ref['with_reference']} из {ref['pages']} стр.; "
                                 f"остальные — только здоровье вывода[/]"))
        no_ref = ref["pages"] and ref["with_reference"] == 0
        print_panel(kv_grid(kv), title="Лучший по здоровью вывода" if no_ref else "Победитель", border=AMBER if no_ref else MINT)
        if ref["missing"]:
            gap()
            command_hint("Чтобы измерить точность, положите рядом правильный текст страницы:",
                         _reference_example(ref["missing"][0]))
        gap()
        command_hint("Экспорт кода победителя:", f"parsebench pipeline export {short_path(work_dir)} --winner --out ./ocr_service")


def _reference_example(page: str) -> str:
    name, _, num = page.rpartition(" стр. ")
    stem, dot, ext = name.rpartition(".")
    stem = stem if dot else name
    return f"{stem}.txt  (для «{name}»)" if ext.lower() != "pdf" else f"{stem}.p{num}.txt  (для «{name}», стр. {num})"


def render_export_panel(spec_label: str, spec_id: str, files: list[Path], out_dir: Path) -> None:
    names = []
    for f in files:
        try:
            names.append(str(Path(f).resolve().relative_to(Path(out_dir).resolve())))
        except ValueError:
            names.append(Path(f).name)
    body = kv_grid([
        ("Модель", f"[bold {CREAM}]{spec_label}[/] [{STONE}]({spec_id})[/]"),
        ("Папка", f"[{AMBER}]{short_path(out_dir)}[/]"),
        ("Файлы", f"[{CREAM}]{', '.join(names)}[/]"),
    ])
    print_panel(body, title="Экспортировано", border=MINT)
    gap()
    command_hint("Запуск:", f"python {short_path(Path(out_dir) / 'pipeline.py')} ваш_документ.pdf --out parsed.md")


def render_arena_footer(html_path: Path) -> None:
    gap()
    out(Text("HTML A/B-арена (сравнение бок о бок в браузере):", style=STONE))
    out(Text(short_path(html_path), style=f"bold {AMBER}", overflow="fold"), 2 * GUTTER)


def render_init_done(out_path: Path, langs: list[str], pids: list[str]) -> None:
    body = kv_grid([
        ("Файл", f"[bold {CREAM}]{short_path(out_path)}[/]"),
        ("Языки", ", ".join(langs)),
        ("Модели", ", ".join(pids)),
    ])
    print_panel(body, title="Создан конфиг", border=MINT)
    gap()
    command_hint("Дальше:", f"parsebench eval run --config {short_path(out_path)}")


# ── decide ──────────────────────────────────────────────────────────────────

def render_decide_labels(rows: list[dict[str, Any]], out_path: Path) -> None:
    from collections import Counter

    by_label = Counter(r["gold"][0] for r in rows)
    by_lang = Counter(r["lang"] for r in rows)
    heading("Черновая разметка T3", f"примеров: {len(rows)} · не проверено человеком")
    tbl = make_table()
    tbl.add_column("Метка", style=f"bold {CREAM}", no_wrap=True)
    tbl.add_column("Примеров", justify="right", no_wrap=True)
    for label, n in by_label.most_common():
        tbl.add_row(label, str(n))
    print_table(tbl)
    gap()
    out(kv_grid([
        ("Языки", f"[{CREAM}]{', '.join(f'{k} {v}' for k, v in by_lang.most_common())}[/]"),
        ("Файл", f"[{AMBER}]{short_path(out_path)}[/]"),
    ]))
    gap()
    item("!", "Метки поставлены правилами (с учётом эталонного текста, если он есть). Проверьте их вручную и отметьте \"verified\": true.", AMBER)
    gap()
    command_hint("Бенч:", f"parsebench decide bench {short_path(out_path)} -m rules -m mlx:mlx-community/Qwen3.5-4B-MLX-4bit")


def _pct(v: float | None) -> str:
    return f"{v:.1f}" if v is not None else f"[{STONE}]-[/]"


def render_decide_bench(results: list[dict[str, Any]], n_examples: int, n_verified: int) -> None:
    heading("Decision-бенч T3", f"примеров: {n_examples} · проверено: {n_verified}")
    tbl = make_table()
    tbl.add_column("Модель", style=f"bold {CREAM}", no_wrap=True, overflow="ellipsis", min_width=12, max_width=44)
    for col in ("Acc", "F1", "ECE", "Brier", "DScore", "Отказ%", "SelAcc", "p50 с"):
        tbl.add_column(col, justify="right", no_wrap=True)
    for r in results:
        o = r["overall"]
        tbl.add_row(
            r["model"], _pct(o["accuracy"]), _pct(o["macro_f1"]), f"{o['ece']:.3f}", f"{o['brier']:.3f}",
            f"[bold {AMBER}]{o['decision_score']:.1f}[/]", _pct(o["abstention_rate"]), _pct(o["selective_accuracy"]),
            f"{o['latency_p50_s']:.2f}" if o["latency_p50_s"] is not None else "-",
        )
    print_table(tbl)

    langs = sorted({lang for r in results for lang in r["by_lang"]})
    if len(langs) > 1:
        heading("По языкам", "macro-F1 / ECE")
        lt = make_table()
        lt.add_column("Модель", style=f"bold {CREAM}", no_wrap=True, overflow="ellipsis", max_width=44)
        for lang in langs:
            lt.add_column(lang, justify="right", no_wrap=True)
        for r in results:
            cells = []
            for lang in langs:
                m = r["by_lang"].get(lang)
                cells.append(f"{_pct(m['macro_f1'])} / {m['ece']:.2f} [{STONE}]n={m['n']}[/]" if m else "-")
            lt.add_row(r["model"], *cells)
        print_table(lt)
    if n_verified < n_examples:
        gap()
        item("!", f"{n_examples - n_verified} из {n_examples} меток черновые: цифры предварительные, пока разметку не проверил человек.", AMBER)
