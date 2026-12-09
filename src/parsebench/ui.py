"""Русскоязычный Mac-safe Rich UI для parsebench (ноль кривых half-block символов)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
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

console = Console(theme=THEME)

# Строго одноширинный ASCII-баннер — одинаково ровно рендерится в Terminal.app, iTerm2, Warp, VS Code
ASCII_LOGO = [
    (" ____   _    ____  ____  _____ ", " ____  _____ _   _  ____ _   _ "),
    ("|  _ \\ / \\  |  _ \\/ ___|| ____|", "| __ )| ____| \\ | |/ ___| | | |"),
    ("| |_) / _ \\ | |_) \\___ \\|  _|  ", "|  _ \\|  _| |  \\| | |   | |_| |"),
    ("|  __/ ___ \\|  _ < ___) | |___ ", "| |_) | |___| |\\  | |___|  _  |"),
    ("|_| /_/   \\_\\_| \\_\\____/|_____|", "|____/|_____|_| \\_|\\____|_| |_|"),
]


def render_banner(compact: bool = False) -> None:
    """Вывести аккуратный Mac-safe ASCII баннер на русском."""
    if compact or console.width < 74:
        t = Text()
        t.append("  > ", style=f"bold {ORANGE}")
        t.append("PARSE", style=f"bold {ORANGE}")
        t.append("BENCH", style=f"bold {CREAM}")
        t.append(f"  v{__version__}", style=STONE)
        console.print()
        console.print(t)
        console.print(f"  [{STONE}]Оценка и подбор моделей для парсинга документов[/]")
        console.print()
        return

    console.print()
    for i, (left, right) in enumerate(ASCII_LOGO):
        line = Text("  ")
        line.append(left, style=f"bold {ORANGE if i < 3 else AMBER}")
        line.append(right, style=f"bold {CREAM if i < 3 else STONE}")
        if i == 0:
            line.append(f"  v{__version__}", style=STONE)
        console.print(line)
    console.print()
    console.print(f"  [{STONE}]Подбор и A/B-тест парсинга документов  |  DLA x Выпрямление x OCR/VLM[/]")


def render_hardware_line(hw: dict[str, Any]) -> None:
    """Компактная строка паспорта ПК в одну линию."""
    b = hw["backends"]
    t = Text("  ")
    chip = hw.get("chip", f"{hw.get('os')} {hw.get('arch')}")
    ram = hw.get("ram_gb", 0.0)
    t.append(f"{chip} ({ram:.0f} GB RAM)", style=f"bold {CREAM}")
    for name, key in [("MLX", "mlx"), ("DLA", "torch_dla"), ("Quad", "opencv_quad"), ("API", "openai_compat_api")]:
        t.append(" | ", style=BORDER)
        if b.get(key):
            t.append(f"+{name}", style=f"bold {MINT}")
        else:
            t.append(f"-{name}", style=STONE)
    console.print(t)
    if hw.get("tier_label_ru"):
        console.print(f"  [{STONE}]Класс ПК:[/] [{AMBER}]{hw['tier_label_ru']}[/]")
    console.print()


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
    console.print(f"\n[bold {ORANGE}][{step}/{total}][/] [bold {CREAM}]{title}[/]")


def render_combo_header(idx: int, total: int, label: str, pipeline: str, model_id: str) -> None:
    pipe_s = f"{pipeline} | " if pipeline != "none/none" else ""
    console.print(f"\n  [bold {AMBER}]> [{idx}/{total}][/] [bold {CREAM}]{label}[/] [{STONE}]({pipe_s}{model_id})[/]")


def render_page_event(ev: dict[str, Any]) -> None:
    page = str(ev.get("page", ""))[:26]
    if ev.get("event") == "cached":
        sc = f"Балл={ev['score']}" if ev.get("score") is not None else "скан"
        console.print(f"    [{STONE}]~ {page:26s} из кэша ({sc}, Health={ev.get('health')})[/]")
        return
    if ev.get("status") != "ok":
        console.print(f"    [bold {CORAL}]x[/] {page:26s} [{CORAL}]{ev.get('error')}[/]")
        return
    elapsed = f"{float(ev.get('elapsed_s', 0.0)):5.2f}с"
    sc = f"Балл={ev['score']:5.1f}" if ev.get("score") is not None else "   скан   "
    hlth = float(ev.get("health", 0.0))
    hlth_clr = MINT if hlth >= 85 else (AMBER if hlth >= 60 else CORAL)
    flags = ev.get("flags") or []
    fl_str = f" [{CORAL}]{', '.join(flags)}[/]" if flags else f" [{MINT}]ok[/]"
    console.print(f"    [bold {MINT}]+[/] {page:26s} {elapsed}  {sc}  [{hlth_clr}]H={hlth:5.1f}[/]{fl_str}")


def render_doctor_table(hw: dict[str, Any]) -> None:
    render_banner(compact=True)
    tbl = Table(
        title=f"[bold {CREAM}]Паспорт компьютера и бэкендов[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("Компонент", style=f"bold {CREAM}", no_wrap=True)
    tbl.add_column("Состояние", no_wrap=True)
    tbl.add_column("Детали", style=STONE, overflow="ellipsis")

    cores_txt = f"{hw['cpu_cores']} ядер" + (f" ({hw['perf_cores']}P)" if hw.get("perf_cores") else "")
    tbl.add_row("Процессор / Чип", f"[{MINT}]{hw['chip']}[/]", f"{cores_txt} | Python {hw['python']}")
    tbl.add_row("Память (RAM)", f"[{MINT}]{hw['ram_gb']:.1f} GB[/]", hw.get("tier_label_ru", ""))
    tbl.add_row("GPU / Ускоритель", f"[{MINT}]{hw['gpu_vram_gb']:.1f} GB[/]" if hw["gpu_vram_gb"] > 0 else f"[{AMBER}]CPU[/]", hw["gpu_kind"])
    tbl.add_row("Свободно на диске", f"[{MINT}]{hw['disk_free_gb']:.1f} GB[/]" if hw["disk_free_gb"] >= 15 else f"[{AMBER}]{hw['disk_free_gb']:.1f} GB[/]", "Место под локальные веса моделей")

    b = hw["backends"]
    tbl.add_row("Apple MLX (mlx-vlm)", f"[{MINT}]готов[/]" if b.get("mlx") else f"[{AMBER}]нет[/]", "Локальные VLM на Apple Silicon" if b.get("mlx") else "uv pip install 'parsebench[mlx]'")
    tbl.add_row("DLA (torch+transformers)", f"[{MINT}]готов[/]" if b.get("torch_dla") else f"[{AMBER}]нет[/]", "Разметка страниц PP-DocLayoutV4" if b.get("torch_dla") else "uv pip install 'parsebench[torch]'")
    tbl.add_row("Выпрямление (OpenCV)", f"[{MINT}]готов[/]" if b.get("opencv_quad") else f"[{AMBER}]нет[/]", "Quad Homography для кривых фото" if b.get("opencv_quad") else "uv pip install 'parsebench[cv]'")
    tbl.add_row("Vision API (httpx)", f"[{MINT}]готов[/]" if b.get("openai_compat_api") else f"[{AMBER}]нет[/]", "OpenAI / OpenRouter / vLLM" if b.get("openai_compat_api") else "uv pip install 'parsebench[api]'")

    cached = hw.get("cached_presets") or []
    tbl.add_row(
        "Локальный кэш HF",
        f"[{MINT}]{len(cached)} шт.[/]" if cached else f"[{STONE}]пусто[/]",
        ", ".join(cached) if cached else "Веса скачаются при первом запуске",
    )
    keys_set = [k for k, v in hw["env_keys"].items() if v]
    tbl.add_row("API-ключи", f"[{MINT}]{len(keys_set)} задано[/]" if keys_set else f"[{STONE}]не заданы[/]", ", ".join(keys_set) if keys_set else "Опционально для облачных VLM")

    console.print(tbl)
    console.print(f"\n  [{STONE}]Подбор моделей под этот ПК:[/] [bold {ORANGE}]parsebench recommend[/]  [{STONE}]или просто[/] [bold {ORANGE}]parsebench[/]")


def render_recommendation_panel(hw: dict[str, Any], plan: Any) -> None:
    """Показать карточку решения Decision Engine (выбранные модели, оценки RAM/скорости и отказы)."""
    wide = console.width >= 100
    header_lines = [
        f"[bold {CREAM}]Компьютер:[/] {hw['chip']}  |  RAM: [bold {MINT}]{plan.effective_ram_gb:.0f} GB[/]  |  [{STONE}]{hw['gpu_kind']}[/]",
        f"[bold {CREAM}]Профиль:[/]   {plan.doc_profile_ru}",
        f"[bold {CREAM}]Приоритет:[/] [{AMBER}]{plan.priority_ru}[/]  |  Языки: [bold {MINT}]{', '.join(plan.languages)}[/]  |  DPI: {plan.dpi}  |  Стр.: {plan.sample_pages}",
        f"[{STONE}]Движок подбора: {plan.engine}[/]",
    ]
    if plan.user_query:
        header_lines.insert(0, f"[bold {ORANGE}]Запрос:[/]    \"{plan.user_query}\"")
    console.print()
    console.print(Panel("\n".join(header_lines), title=f"[bold {ORANGE}]Подбор конфигурации под ваш ПК[/]", border_style=ORANGE, box=box.ROUNDED, padding=(0, 2)))

    tbl = Table(
        title=f"[bold {CREAM}]Рекомендованные комбинации ({len(plan.selected)})[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("ID", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("RAM", justify="right", no_wrap=True)
    tbl.add_column("Скор.", justify="right", no_wrap=True)
    tbl.add_column("Кэш", no_wrap=True)
    tbl.add_column("Почему выбрана", style=CREAM, max_width=52 if wide else 36)

    for r in plan.selected:
        cache_s = f"[{MINT}]готов[/]" if r.cached else f"[{STONE}]скач.[/]"
        tbl.add_row(r.combo_id, f"~{r.est_ram_gb:.1f}G", f"~{r.est_sec_page:.0f}с", cache_s, r.reason_ru)
    for c in plan.custom_combos:
        tbl.add_row(c.id, "кастом", "-", f"[{AMBER}]своя[/]", f"{c.label} ({c.model_id})")
    console.print(tbl)

    if plan.excluded:
        console.print(f"  [{STONE}]Исключены для вашей конфигурации:[/]")
        for ex in plan.excluded:
            console.print(f"    [{CORAL}]-[/] [bold {STONE}]{ex.combo_id}[/]: [{STONE}]{ex.reason_ru}[/]")
    if plan.notes_ru:
        console.print()
        for note in plan.notes_ru:
            console.print(f"  [{AMBER}]![/] [{CREAM}]{note}[/]")


def render_models_table(items: list[Any]) -> None:
    wide = console.width >= 105
    tbl = Table(
        title=f"[bold {CREAM}]Встроенные комбинации моделей[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("ID", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("Пайплайн", style=STONE, no_wrap=True)
    tbl.add_column("Название", style=CREAM, overflow="ellipsis", max_width=34 if wide else 28)
    if wide:
        tbl.add_column("Адаптер", style=STONE, no_wrap=True)
        tbl.add_column("Модель / параметры", style=STONE, overflow="ellipsis", max_width=36)
    for c in items:
        pipe = "-" if (c.dla == "none" and c.rectify == "none") else f"{c.dla}/{c.rectify}"
        if wide:
            kh = f" [vis={c.knobs['max_soft_tokens']}]" if "max_soft_tokens" in c.knobs else ""
            tbl.add_row(c.id, pipe, c.label, c.adapter, f"{c.model_id}{kh}")
        else:
            tbl.add_row(c.id, pipe, c.label)
    console.print(tbl)


def render_workflows_table(items: list[Any]) -> None:
    wide = console.width >= 105
    tbl = Table(
        title=f"[bold {CREAM}]Готовые сценарии оценки (Workflows)[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("ID сценария", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("Описание", style=CREAM, overflow="ellipsis", max_width=38 if wide else 36)
    if wide:
        tbl.add_column("Модели", style=STONE, overflow="ellipsis", max_width=38)
    else:
        tbl.add_column("Шт.", style=STONE, justify="right", no_wrap=True)
    tbl.add_column("Языки", style=MINT, no_wrap=True)
    for w in items:
        if wide:
            tbl.add_row(w.id, w.name, ", ".join(w.combos), ",".join(w.languages))
        else:
            tbl.add_row(w.id, w.name, f"{len(w.combos)}x", ",".join(w.languages))
    console.print(tbl)


def render_manifest_table(manifest: list[Any], out: Path) -> None:
    wide = console.width >= 100
    tbl = Table(
        title=f"[bold {CREAM}]Отобрано {len(manifest)} сложных страниц -> {out}/manifest.json[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("Страница", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("Файл", style=CREAM, overflow="ellipsis", max_width=26)
    tbl.add_column("Тип", no_wrap=True)
    tbl.add_column("Сложн.", justify="right", no_wrap=True)
    if wide:
        tbl.add_column("Черн.", justify="right", no_wrap=True)
        tbl.add_column("Заметки", style=STONE, overflow="ellipsis", max_width=30)
    for m in manifest:
        clr = MINT if m.page_type == "digital-clean" else (AMBER if m.page_type == "scanned" else CORAL)
        if wide:
            tbl.add_row(m.page_id, f"{m.source_file} стр.{m.page_number}", f"[{clr}]{m.page_type}[/]", f"{m.complexity_score:.0f}", f"{m.dark_pixel_ratio * 100:.0f}%", m.notes)
        else:
            tbl.add_row(m.page_id, f"{m.source_file} стр.{m.page_number}", f"[{clr}]{m.page_type}[/]", f"{m.complexity_score:.0f}")
    console.print(tbl)


def render_leaderboard(rows: list[dict[str, Any]], work_dir: Path) -> None:
    wide = console.width >= 108
    n_pages = rows[0]["total_pages"] if rows else 0
    tbl = Table(
        title=f"[bold {ORANGE}]> parsebench лидерборд[/]  [{STONE}]{len(rows)} моделей | {n_pages} стр. | v{__version__}[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("#", justify="right", style=STONE, no_wrap=True)
    tbl.add_column("Комбинация", style=f"bold {CREAM}", overflow="ellipsis", max_width=28 if wide else 24)
    if wide:
        tbl.add_column("Пайп", style=STONE, no_wrap=True)
    tbl.add_column("Балл", justify="right", no_wrap=True)
    tbl.add_column("Цифры", justify="right", no_wrap=True)
    tbl.add_column("Буквы", justify="right", no_wrap=True)
    if wide:
        tbl.add_column("Hlth", justify="right", no_wrap=True)
    tbl.add_column("Время", justify="right", no_wrap=True)
    if wide:
        tbl.add_column("RAM", justify="right", no_wrap=True)
    tbl.add_column("Статус", no_wrap=True)

    for i, r in enumerate(rows, 1):
        rank = f"[bold {ORANGE}]*[/]" if i == 1 else str(i)
        pipe = "-" if r["pipeline"] == "none/none" else r["pipeline"]
        num_s = f"{r['num_f1']:.1f}%" if r["num_f1"] is not None else "-"
        diac_s = f"{r['diacritic_f1']:.1f}%" if r["diacritic_f1"] is not None else "-"
        hlth_clr = MINT if r["health"] >= 85 else (AMBER if r["health"] >= 60 else CORAL)
        ram_s = f"{r['peak_ram_gb']:.1f}G" if r["peak_ram_gb"] is not None else "n/a"
        flag_s = f"[{CORAL}]{','.join(r['flags'])}[/]" if r["flags"] else f"[{MINT}]ok[/]"
        if wide:
            score_cell: Any = render_bar(r["composite"], width=8)
            tbl.add_row(rank, r["label"], pipe, score_cell, num_s, diac_s, f"[{hlth_clr}]{r['health']:.0f}[/]", f"{r['avg_time_s']:.1f}с", ram_s, flag_s)
        else:
            if r["composite"] is None:
                score_s = f"[{STONE}]скан[/]"
            else:
                clr = MINT if r["composite"] >= 85 else (ORANGE if r["composite"] >= 65 else CORAL)
                score_s = f"[bold {clr}]{r['composite']:.1f}[/]"
            tbl.add_row(rank, r["label"], score_s, num_s, diac_s, f"{r['avg_time_s']:.1f}с", flag_s)

    console.print()
    console.print(tbl)

    if rows and rows[0]["ok_pages"] > 0:
        w = rows[0]
        score_txt = f"Балл {w['composite']:.1f}" if w["composite"] is not None else f"Health {w['health']:.0f}"
        num_txt = f"  |  Цифры {w['num_f1']:.1f}%" if w["num_f1"] is not None else ""
        diac_txt = f"  |  Буквы {w['diacritic_f1']:.1f}%" if w["diacritic_f1"] is not None else ""
        ram_txt = f"  |  {w['peak_ram_gb']:.1f}G RAM" if w["peak_ram_gb"] is not None else ""
        body = (
            f"[bold {MINT}]ПОБЕДИТЕЛЬ[/]  [bold {CREAM}]{w['label']}[/]  [{STONE}]({w['combo_id']})[/]\n"
            f"[{AMBER}]{score_txt}{num_txt}{diac_txt}  |  {w['avg_time_s']:.1f}с/стр{ram_txt}[/]\n"
            f"[{STONE}]Экспорт кода:[/] [bold {ORANGE}]parsebench pipeline export {work_dir} --winner --out ./ocr_service[/]"
        )
        console.print(Panel(body, border_style=ORANGE, box=box.ROUNDED, padding=(0, 2)))


def render_export_panel(spec_label: str, spec_id: str, files: list[Path], out_dir: Path) -> None:
    lines = "\n".join(f"  [{MINT}]+[/] {f}" for f in files)
    body = (
        f"[bold {MINT}]Экспортировано:[/] [bold {CREAM}]{spec_label}[/] [{STONE}]({spec_id})[/]\n"
        f"{lines}\n\n"
        f"[{STONE}]Запуск:[/] [bold {ORANGE}]python {out_dir / 'pipeline.py'} ваш_документ.pdf --out parsed.md[/]"
    )
    console.print(Panel(body, title=f"[bold {ORANGE}]parsebench pipeline export[/]", border_style=MINT, box=box.ROUNDED, padding=(0, 2)))


def render_arena_footer(html_path: Path) -> None:
    console.print(
        f"  [{STONE}]HTML A/B-арена:[/] [bold {AMBER}]{html_path.resolve()}[/]  "
        f"[{STONE}](откройте в браузере для сравнения бок о бок)[/]"
    )


def render_init_done(out: Path, langs: list[str], pids: list[str]) -> None:
    body = (
        f"[bold {MINT}]Создан файл[/] [bold {CREAM}]{out}[/]\n"
        f"[{STONE}]Языки:[/]  {', '.join(langs)}\n"
        f"[{STONE}]Модели:[/] {', '.join(pids)}\n\n"
        f"[{STONE}]Дальше:[/] [bold {ORANGE}]parsebench eval run --config {out}[/]"
    )
    console.print(Panel(body, title=f"[bold {ORANGE}]parsebench init[/]", border_style=ORANGE, box=box.ROUNDED, padding=(0, 2)))
