"""Mac-safe, crisp Rich terminal UI for parsebench (zero half-block seam glitches!)."""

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

# Pure ASCII / strict single-width block wordmark — ZERO half-block (▀▄) seam bugs
# across macOS Terminal.app, iTerm2, Warp, Ghostty, and VS Code!
ASCII_LOGO = [
    (" ____   _    ____  ____  _____ ", " ____  _____ _   _  ____ _   _ "),
    ("|  _ \\ / \\  |  _ \\/ ___|| ____|", "| __ )| ____| \\ | |/ ___| | | |"),
    ("| |_) / _ \\ | |_) \\___ \\|  _|  ", "|  _ \\|  _| |  \\| | |   | |_| |"),
    ("|  __/ ___ \\|  _ < ___) | |___ ", "| |_) | |___| |\\  | |___|  _  |"),
    ("|_| /_/   \\_\\_| \\_\\____/|_____|", "|____/|_____|_| \\_|\\____|_| |_|"),
]


def render_banner(compact: bool = False) -> None:
    """Print crisp Mac-safe ASCII banner (never breaks line-height or alignment)."""
    if compact or console.width < 74:
        t = Text()
        t.append("  > ", style=f"bold {ORANGE}")
        t.append("PARSE", style=f"bold {ORANGE}")
        t.append("BENCH", style=f"bold {CREAM}")
        t.append(f"  v{__version__}", style=STONE)
        console.print()
        console.print(t)
        console.print(f"  [{STONE}]Document Parsing Eval & Pipeline Optimizer[/]")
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
    console.print(f"  [{STONE}]Document Parsing Eval & Pipeline Optimizer  |  DLA x Rectify x OCR/VLM[/]")


def render_hardware_line(info: dict[str, Any]) -> None:
    """Compact single-line status strip using strictly 1-cell ASCII/safe dots."""
    b = info["backends"]
    t = Text("  ")
    host = "Apple Silicon" if (info["os"] == "Darwin" and info["arch"] == "arm64") else f"{info['os']} {info['arch']}"
    t.append(host, style=f"bold {CREAM}")
    for name, key in [("MLX", "mlx"), ("DLA", "torch_dla"), ("Quad", "opencv_quad"), ("API", "openai_compat_api")]:
        t.append("  |  ", style=BORDER)
        if b.get(key):
            t.append(f"+ {name}", style=f"bold {MINT}")
        else:
            t.append(f"- {name}", style=STONE)
    console.print(t)
    console.print()


def render_bar(score: float | None, width: int = 10) -> Text:
    """Mac-safe single-width ASCII/hash progress bar (zero ambiguous-width emoji/geometric blocks)."""
    if score is None:
        return Text("  scan", style=STONE)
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
        sc = f"All={ev['score']}" if ev.get("score") is not None else "scan"
        console.print(f"    [{STONE}]~ {page:26s} cached  ({sc}, Health={ev.get('health')})[/]")
        return
    if ev.get("status") != "ok":
        console.print(f"    [bold {CORAL}]x[/] {page:26s} [{CORAL}]{ev.get('error')}[/]")
        return
    elapsed = f"{float(ev.get('elapsed_s', 0.0)):5.2f}s"
    sc = f"All={ev['score']:5.1f}" if ev.get("score") is not None else "   scan  "
    hlth = float(ev.get("health", 0.0))
    hlth_clr = MINT if hlth >= 85 else (AMBER if hlth >= 60 else CORAL)
    flags = ev.get("flags") or []
    fl_str = f" [{CORAL}]{', '.join(flags)}[/]" if flags else f" [{MINT}]ok[/]"
    console.print(f"    [bold {MINT}]+[/] {page:26s} {elapsed}  {sc}  [{hlth_clr}]H={hlth:5.1f}[/]{fl_str}")


def render_doctor_table(info: dict[str, Any]) -> None:
    render_banner(compact=True)
    tbl = Table(box=box.SIMPLE_HEAVY, border_style=BORDER, header_style=f"bold {ORANGE}", show_edge=False, pad_edge=False)
    tbl.add_column("Component", style=f"bold {CREAM}", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Notes / Install", style=STONE, overflow="ellipsis", no_wrap=True)

    tbl.add_row("Host", f"[{MINT}]{info['os']} {info['arch']}[/]", f"Python {info['python']}")
    b = info["backends"]
    tbl.add_row("Apple MLX (mlx-vlm)", f"[{MINT}]ready[/]" if b["mlx"] else f"[{AMBER}]missing[/]", "Local Apple Silicon VLMs" if b["mlx"] else "uv pip install 'parsebench[mlx]'")
    tbl.add_row("DLA (torch + transformers)", f"[{MINT}]ready[/]" if b["torch_dla"] else f"[{AMBER}]missing[/]", "PP-DocLayoutV4 & Heron" if b["torch_dla"] else "uv pip install 'parsebench[torch]'")
    tbl.add_row("Quad Homography (OpenCV)", f"[{MINT}]ready[/]" if b["opencv_quad"] else f"[{AMBER}]missing[/]", "cv2.warpPerspective" if b["opencv_quad"] else "uv pip install 'parsebench[cv]'")
    tbl.add_row("Vision API (httpx)", f"[{MINT}]ready[/]" if b["openai_compat_api"] else f"[{AMBER}]missing[/]", "OpenAI / OpenRouter / vLLM" if b["openai_compat_api"] else "uv pip install 'parsebench[api]'")
    for k, present in info["env_keys"].items():
        tbl.add_row(f"Env {k}", f"[{MINT}]set[/]" if present else f"[{STONE}]not set[/]", "Optional cloud/vLLM key")
    console.print(tbl)
    console.print(f"\n  [{STONE}]Interactive mode: just run[/] [bold {ORANGE}]parsebench[/]")


def render_models_table(items: list[Any]) -> None:
    wide = console.width >= 105
    tbl = Table(
        title=f"[bold {CREAM}]Built-in Model Combinations[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("ID", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("Pipe", style=STONE, no_wrap=True)
    tbl.add_column("Label", style=CREAM, overflow="ellipsis", max_width=34 if wide else 28)
    if wide:
        tbl.add_column("Adapter", style=STONE, no_wrap=True)
        tbl.add_column("Model / Knobs", style=STONE, overflow="ellipsis", max_width=36)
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
        title=f"[bold {CREAM}]Curated Eval Workflows[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("Workflow ID", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("Name", style=CREAM, overflow="ellipsis", max_width=38 if wide else 36)
    if wide:
        tbl.add_column("Combos", style=STONE, overflow="ellipsis", max_width=38)
    else:
        tbl.add_column("Size", style=STONE, justify="right", no_wrap=True)
    tbl.add_column("Langs", style=MINT, no_wrap=True)
    for w in items:
        if wide:
            tbl.add_row(w.id, w.name, ", ".join(w.combos), ",".join(w.languages))
        else:
            tbl.add_row(w.id, w.name, f"{len(w.combos)}x", ",".join(w.languages))
    console.print(tbl)


def render_manifest_table(manifest: list[Any], out: Path) -> None:
    wide = console.width >= 100
    tbl = Table(
        title=f"[bold {CREAM}]Sampled {len(manifest)} Hardest Pages -> {out}/manifest.json[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("Page ID", style=f"bold {AMBER}", no_wrap=True)
    tbl.add_column("Source", style=CREAM, overflow="ellipsis", max_width=26)
    tbl.add_column("Type", no_wrap=True)
    tbl.add_column("Diff", justify="right", no_wrap=True)
    if wide:
        tbl.add_column("Ink", justify="right", no_wrap=True)
        tbl.add_column("Notes", style=STONE, overflow="ellipsis", max_width=30)
    for m in manifest:
        clr = MINT if m.page_type == "digital-clean" else (AMBER if m.page_type == "scanned" else CORAL)
        if wide:
            tbl.add_row(m.page_id, f"{m.source_file} p.{m.page_number}", f"[{clr}]{m.page_type}[/]", f"{m.complexity_score:.0f}", f"{m.dark_pixel_ratio * 100:.0f}%", m.notes)
        else:
            tbl.add_row(m.page_id, f"{m.source_file} p.{m.page_number}", f"[{clr}]{m.page_type}[/]", f"{m.complexity_score:.0f}")
    console.print(tbl)


def render_leaderboard(rows: list[dict[str, Any]], work_dir: Path) -> None:
    wide = console.width >= 108
    n_pages = rows[0]["total_pages"] if rows else 0
    tbl = Table(
        title=f"[bold {ORANGE}]> parsebench leaderboard[/]  [{STONE}]{len(rows)} combos | {n_pages}p | v{__version__}[/]",
        box=box.SIMPLE_HEAVY,
        border_style=BORDER,
        header_style=f"bold {ORANGE}",
        title_justify="left",
        pad_edge=False,
    )
    tbl.add_column("#", justify="right", style=STONE, no_wrap=True)
    tbl.add_column("Combo", style=f"bold {CREAM}", overflow="ellipsis", max_width=28 if wide else 24)
    if wide:
        tbl.add_column("Pipe", style=STONE, no_wrap=True)
    tbl.add_column("Score", justify="right", no_wrap=True)
    tbl.add_column("Num", justify="right", no_wrap=True)
    tbl.add_column("Diac", justify="right", no_wrap=True)
    if wide:
        tbl.add_column("Hlth", justify="right", no_wrap=True)
    tbl.add_column("Time", justify="right", no_wrap=True)
    if wide:
        tbl.add_column("RAM", justify="right", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)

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
            tbl.add_row(rank, r["label"], pipe, score_cell, num_s, diac_s, f"[{hlth_clr}]{r['health']:.0f}[/]", f"{r['avg_time_s']:.1f}s", ram_s, flag_s)
        else:
            if r["composite"] is None:
                score_s = f"[{STONE}]scan[/]"
            else:
                clr = MINT if r["composite"] >= 85 else (ORANGE if r["composite"] >= 65 else CORAL)
                score_s = f"[bold {clr}]{r['composite']:.1f}[/]"
            tbl.add_row(rank, r["label"], score_s, num_s, diac_s, f"{r['avg_time_s']:.1f}s", flag_s)

    console.print()
    console.print(tbl)

    if rows and rows[0]["ok_pages"] > 0:
        w = rows[0]
        score_txt = f"All {w['composite']:.1f}" if w["composite"] is not None else f"Health {w['health']:.0f}"
        num_txt = f"  |  Num {w['num_f1']:.1f}%" if w["num_f1"] is not None else ""
        diac_txt = f"  |  Diac {w['diacritic_f1']:.1f}%" if w["diacritic_f1"] is not None else ""
        ram_txt = f"  |  {w['peak_ram_gb']:.1f}G RAM" if w["peak_ram_gb"] is not None else ""
        body = (
            f"[bold {MINT}]WINNER[/]  [bold {CREAM}]{w['label']}[/]  [{STONE}]({w['combo_id']})[/]\n"
            f"[{AMBER}]{score_txt}{num_txt}{diac_txt}  |  {w['avg_time_s']:.1f}s/p{ram_txt}[/]\n"
            f"[{STONE}]Export:[/] [bold {ORANGE}]parsebench pipeline export {work_dir} --winner --out ./ocr_service[/]"
        )
        console.print(Panel(body, border_style=ORANGE, box=box.ROUNDED, padding=(0, 2)))


def render_export_panel(spec_label: str, spec_id: str, files: list[Path], out_dir: Path) -> None:
    lines = "\n".join(f"  [{MINT}]+[/] {f}" for f in files)
    body = (
        f"[bold {MINT}]Exported:[/] [bold {CREAM}]{spec_label}[/] [{STONE}]({spec_id})[/]\n"
        f"{lines}\n\n"
        f"[{STONE}]Run it:[/] [bold {ORANGE}]python {out_dir / 'pipeline.py'} your_doc.pdf --out parsed.md[/]"
    )
    console.print(Panel(body, title=f"[bold {ORANGE}]parsebench pipeline export[/]", border_style=MINT, box=box.ROUNDED, padding=(0, 2)))


def render_arena_footer(html_path: Path) -> None:
    console.print(
        f"  [{STONE}]HTML A/B Arena:[/] [bold {AMBER}]{html_path.resolve()}[/]  "
        f"[{STONE}](open in browser to inspect side-by-side & vote)[/]"
    )


def render_init_done(out: Path, langs: list[str], pids: list[str]) -> None:
    body = (
        f"[bold {MINT}]Created[/] [bold {CREAM}]{out}[/]\n"
        f"[{STONE}]Languages:[/] {', '.join(langs)}\n"
        f"[{STONE}]Combos:[/]    {', '.join(pids)}\n\n"
        f"[{STONE}]Next:[/] [bold {ORANGE}]parsebench eval run --config {out}[/]"
    )
    console.print(Panel(body, title=f"[bold {ORANGE}]parsebench init[/]", border_style=ORANGE, box=box.ROUNDED, padding=(0, 2)))
