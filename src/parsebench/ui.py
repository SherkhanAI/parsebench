"""Terminal design system & pixel-art Rich renderers for parsebench.

Warm obsidian + ember palette inspired by mycv-nine-opal.vercel.app,
with Claude Code / Higgsfield CLI craft: compact half-block pixel art,
scannable zero-wrap tables (80-120 cols), segmented score bars, and
calm typographic hierarchy.
"""

from __future__ import annotations

import importlib.util
import os
import platform
from pathlib import Path
from typing import Any, Sequence

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.style import Style
from rich.table import Table
from rich.text import Text

from parsebench import __version__

# ── Warm Ember Palette (mycv-nine-opal.vercel.app) ───────────────────────────

ORANGE = "#f08329"    # primary brand ember
AMBER = "#ffb066"     # warm highlight / top-lit glow
RUST = "#c95b17"      # deep ember shade for pixel-art depth
CREAM = "#f3ece2"     # crisp foreground
LINEN = "#d8cfc4"     # mid-tone cream for pixel-art shading
MINT = "#7de09e"      # ready / clean / high score
CORAL = "#ff8a73"     # alert / anomaly / low score
STONE = "#a79d92"     # muted labels / hints
CHARCOAL = "#4a4540"  # subtle rules / unfilled bar tracks

PALETTE = {
    "orange": ORANGE,
    "amber": AMBER,
    "rust": RUST,
    "cream": CREAM,
    "linen": LINEN,
    "mint": MINT,
    "coral": CORAL,
    "stone": STONE,
    "charcoal": CHARCOAL,
}


# ── Hardware & Backend Detection ─────────────────────────────────────────────

def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def detect_environment() -> dict[str, Any]:
    """Detect host OS/arch, Python version, installed backends, and API keys."""
    return {
        "version": __version__,
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "backends": {
            "mlx": _has_pkg("mlx") and _has_pkg("mlx_vlm"),
            "torch_dla": _has_pkg("torch") and _has_pkg("transformers"),
            "opencv_quad": _has_pkg("cv2"),
            "openai_compat_api": _has_pkg("httpx"),
        },
        "env_keys": {
            k: bool(os.getenv(k))
            for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY")
        },
    }


# ── Half-Block Unicode Pixel-Art Engine (▀ ▄ █) ──────────────────────────────

def _render_pixel_grid(grid: Sequence[Sequence[str | None]]) -> list[Text]:
    """Render an even-height 2D color grid into crisp half-block terminal lines.

    Background remains transparent wherever a pixel is None, so pixel art
    integrates cleanly on dark, light, or translucent terminals.
    """
    if len(grid) % 2 != 0:
        raise ValueError("Pixel grid height must be even for half-block rendering.")
    lines: list[Text] = []
    for y in range(0, len(grid), 2):
        top_row = grid[y]
        bot_row = grid[y + 1]
        line = Text()
        for top, bot in zip(top_row, bot_row):
            if top is None and bot is None:
                line.append(" ")
            elif top is not None and bot is None:
                line.append("▀", style=Style(color=top))
            elif top is None and bot is not None:
                line.append("▄", style=Style(color=bot))
            elif top == bot:
                line.append("█", style=Style(color=top))
            else:
                line.append("▀", style=Style(color=top, bgcolor=bot))
        lines.append(line)
    return lines


# 8×6 Document + OCR Scan-Prism Icon (3 terminal rows)
_DOC_ICON_MAP = {
    ".": None,
    "C": CREAM,
    "A": AMBER,
    "O": ORANGE,
    "M": MINT,
    "S": STONE,
}

_DOC_ICON_RAW = [
    ".CCCCA..",
    ".CSSCAA.",
    "OOOOOOOO",
    ".CMMMMC.",
    ".CM.MMC.",
    ".CCCCCC.",
]

# 6×6 Pixel-Art Winner Trophy (3 terminal rows)
_TROPHY_MAP = {
    ".": None,
    "A": AMBER,
    "O": ORANGE,
    "C": CREAM,
    "R": RUST,
}

_TROPHY_RAW = [
    "OAAAAO",
    "OACAAO",
    ".OOOO.",
    "..OO..",
    "..AA..",
    ".AAAA.",
]

# Crisp 4×6 (N is 5×6) pixel font for "PARSEBENCH" (50 cols wide × 6px tall)
_FONT_6PX: dict[str, list[str]] = {
    "P": [
        "###.",
        "#..#",
        "###.",
        "#...",
        "#...",
        "#...",
    ],
    "A": [
        ".##.",
        "#..#",
        "####",
        "#..#",
        "#..#",
        "#..#",
    ],
    "R": [
        "###.",
        "#..#",
        "###.",
        "#.#.",
        "#..#",
        "#..#",
    ],
    "S": [
        ".###",
        "#...",
        ".##.",
        "...#",
        "...#",
        "###.",
    ],
    "E": [
        "####",
        "#...",
        "###.",
        "#...",
        "#...",
        "####",
    ],
    "B": [
        "###.",
        "#..#",
        "###.",
        "#..#",
        "#..#",
        "###.",
    ],
    "N": [
        "#...#",
        "##..#",
        "#.#.#",
        "#..##",
        "#...#",
        "#...#",
    ],
    "C": [
        ".###",
        "#...",
        "#...",
        "#...",
        "#...",
        ".###",
    ],
    "H": [
        "#..#",
        "#..#",
        "####",
        "#..#",
        "#..#",
        "#..#",
    ],
}

_PARSE_GRADIENT = (AMBER, AMBER, ORANGE, ORANGE, RUST, RUST)
_BENCH_GRADIENT = (CREAM, CREAM, LINEN, LINEN, STONE, STONE)


def _build_banner_lines() -> list[Text]:
    """Build the 3-line pixel-art logo: Document/Prism icon + PARSEBENCH wordmark."""
    grid: list[list[str | None]] = [[] for _ in range(6)]

    # 1. Document/Prism emblem (8 cols)
    for y, row in enumerate(_DOC_ICON_RAW):
        grid[y].extend(_DOC_ICON_MAP[ch] for ch in row)
        grid[y].extend([None, None])  # 2-col breathing space

    # 2. Two-tone wordmark: PARSE (ember) + BENCH (warm cream)
    word = "PARSEBENCH"
    for idx, ch in enumerate(word):
        glyph = _FONT_6PX[ch]
        palette = _PARSE_GRADIENT if idx < 5 else _BENCH_GRADIENT
        for y in range(6):
            color = palette[y]
            grid[y].extend(color if px == "#" else None for px in glyph[y])
            if idx < len(word) - 1:
                grid[y].append(None)  # 1-col kerning

    return _render_pixel_grid(grid)


def _build_trophy_lines() -> list[Text]:
    """Build the 3-line pixel-art trophy emblem for the winner card."""
    grid = [[_TROPHY_MAP[ch] for ch in row] for row in _TROPHY_RAW]
    return _render_pixel_grid(grid)


# ── Formatting Helpers ───────────────────────────────────────────────────────

def _short_path(path: Path) -> str:
    """Display a clean relative path if inside CWD, else compact string."""
    try:
        rel = path.resolve().relative_to(Path.cwd().resolve())
        return f"./{rel}" if str(rel) != "." else "."
    except ValueError:
        return str(path)


def _compact_pipe(pipeline: str) -> Text:
    """Format 'dla/rectify' cleanly without 'none/none' clutter."""
    if pipeline == "none/none":
        return Text("—", style=STONE)
    if pipeline.startswith("none/"):
        return Text(pipeline.split("/", 1)[1], style=AMBER)
    return Text(pipeline, style=CREAM)


def _compact_time(seconds: float) -> str:
    if seconds <= 0:
        return "—"
    if seconds < 10:
        return f"{seconds:.2f}s"
    return f"{seconds:.1f}s"


def _compact_model(model_id: str, knobs: dict[str, Any] | None = None) -> str:
    """Keep model ID + key knob scannable without awkward multi-line breaks."""
    short = model_id
    for prefix in ("mlx-community/", "lmstudio-community/", "ibm-granite/"):
        if short.startswith(prefix):
            short = short[len(prefix):]
            break
    if knobs and "max_soft_tokens" in knobs:
        short = f"{short} · {knobs['max_soft_tokens']}tok"
    return short


def render_bar(score: float | None, width: int = 10, show_value: bool = True) -> Text:
    """Render a segmented Unicode score bar: ▰▰▰▰▰▰▰▰▰▱ 91.7."""
    if score is None:
        txt = Text("┄" * width, style=CHARCOAL)
        if show_value:
            txt.append(" scan", style=STONE)
        return txt

    clamped = max(0.0, min(100.0, float(score)))
    filled = round((clamped / 100.0) * width)
    empty = width - filled

    if clamped >= 88.0:
        color = MINT
    elif clamped >= 70.0:
        color = ORANGE
    else:
        color = CORAL

    bar = Text()
    if filled:
        bar.append("▰" * filled, style=Style(color=color))
    if empty:
        bar.append("▱" * empty, style=Style(color=CHARCOAL))
    if show_value:
        bar.append(f" {clamped:4.1f}", style=Style(color=color, bold=True))
    return bar


def render_flags(flags: Sequence[str]) -> Text:
    """Render clean semantic pills for anomaly flags or clean status."""
    if not flags:
        return Text("✓ clean", style=MINT)
    out = Text()
    for i, fl in enumerate(flags[:2]):
        if i:
            out.append(" ")
        tag = fl.strip("[]")
        out.append(f"[{tag}]", style=Style(color=CORAL, bold=True))
    if len(flags) > 2:
        out.append(f" +{len(flags) - 2}", style=STONE)
    return out


def render_section_header(console: Console, title: str, right: str | None = None) -> None:
    """Subtle Claude Code-style top bar for subcommands."""
    grid = Table.grid(expand=True)
    grid.add_column(ratio=1)
    grid.add_column(justify="right", no_wrap=True)

    left_txt = Text()
    left_txt.append("◆ ", style=Style(color=ORANGE, bold=True))
    left_txt.append("parsebench", style=Style(color=CREAM, bold=True))
    left_txt.append(" · ", style=STONE)
    left_txt.append(title, style=Style(color=AMBER, bold=True))

    right_txt = Text(right or f"v{__version__}", style=STONE)
    grid.add_row(left_txt, right_txt)

    console.print()
    console.print(grid)
    console.print(Rule(style=CHARCOAL))


# ── Branded Banner & Welcome Screen ──────────────────────────────────────────

def _hardware_badges(info: dict[str, Any]) -> Text:
    """Live hardware & backend readiness strip (fits cleanly in 80+ cols)."""
    b = info["backends"]
    is_apple = info["os"] == "Darwin" and info["arch"] == "arm64"
    host_label = "Apple Silicon" if is_apple else f"{info['os']} {info['arch']}"

    line = Text("  ")
    line.append("◆ ", style=ORANGE)
    line.append(host_label, style=Style(color=CREAM, bold=True))

    chips = [
        ("MLX", b["mlx"]),
        ("DLA", b["torch_dla"]),
        ("Quad", b["opencv_quad"]),
        ("API", b["openai_compat_api"]),
    ]
    for label, ok in chips:
        line.append(" · ", style=CHARCOAL)
        if ok:
            line.append("● ", style=MINT)
            line.append(f"{label} ready", style=MINT)
        else:
            line.append("○ ", style=STONE)
            line.append(label, style=STONE)
    return line


def render_banner(console: Console, version: str = __version__, info: dict[str, Any] | None = None) -> None:
    """Print the signature pixel-art PARSEBENCH banner + live hardware badges."""
    banner_lines = _build_banner_lines()
    console.print()
    for idx, line in enumerate(banner_lines):
        row = Text("  ")
        row.append_text(line)
        if idx == 0:
            row.append(f"  v{version}", style=Style(color=AMBER, bold=True))
        console.print(row)

    sub = Text("  ")
    sub.append("Document Parsing Eval & Pipeline Optimizer", style=CREAM)
    sub.append("  ·  ", style=CHARCOAL)
    sub.append("DLA × Rectify × OCR/VLM", style=STONE)
    console.print()
    console.print(sub)

    env_info = info or detect_environment()
    console.print(_hardware_badges(env_info))


def render_welcome(console: Console, version: str = __version__) -> None:
    """Signature zero-arg welcome screen with pixel-art banner & 2-col cheatsheet."""
    info = detect_environment()
    render_banner(console, version=version, info=info)
    console.print(Rule(style=CHARCOAL))

    # Two-column command cheatsheet (fits cleanly at 80-120 cols without wrapping)
    cmds_left = [
        ("doctor", "Hardware, MLX/DLA/Quad & API keys"),
        ("workflow list", "Curated RU/KK & scan eval suites"),
        ("model list", "Built-in OCR/VLM presets & knobs"),
        ("init", "Generate starter parsebench.yaml"),
    ]
    cmds_right = [
        ("dataset inspect", "Sample & classify hardest pages"),
        ("eval run", "Run evals + build HTML A/B Arena"),
        ("eval report", "Rebuild leaderboard & HTML Arena"),
        ("pipeline export", "Export winner to standalone Python"),
    ]

    compact = console.width < 96
    if compact:
        grid = Table.grid(padding=(0, 2), expand=False)
        grid.add_column(no_wrap=True, style=Style(color=ORANGE, bold=True), min_width=17)
        grid.add_column(no_wrap=True, overflow="ellipsis", style=STONE)
        for cmd, desc in cmds_left + cmds_right:
            grid.add_row(f"  {cmd}", desc)
        console.print(grid)
    else:
        grid = Table.grid(padding=(0, 1), expand=True)
        grid.add_column(no_wrap=True, style=Style(color=ORANGE, bold=True), width=16)
        grid.add_column(no_wrap=True, overflow="ellipsis", style=STONE, ratio=1)
        grid.add_column(no_wrap=True, style=Style(color=ORANGE, bold=True), width=16)
        grid.add_column(no_wrap=True, overflow="ellipsis", style=STONE, ratio=1)
        for (c1, d1), (c2, d2) in zip(cmds_left, cmds_right):
            grid.add_row(f"  {c1}", d1, c2, d2)
        console.print(grid)

    console.print(Rule(style=CHARCOAL))

    # Quick start strip
    qs = Text()
    qs.append("  Quick start  ", style=STONE)
    qs.append("parsebench eval run ./pdfs --workflow dry-run --open", style=Style(color=AMBER, bold=True))
    console.print(qs)

    tip = Text()
    tip.append("  Agent mode   ", style=STONE)
    tip.append("--json", style=Style(color=CREAM, bold=True))
    tip.append(" on any command for pure stdout JSON · ", style=STONE)
    tip.append("--help", style=Style(color=CREAM))
    tip.append(" for flags", style=STONE)
    console.print(tip)
    console.print()


# ── Step & Worker Progress (Claude Code Style) ───────────────────────────────

def step_header(console: Console, step: int, total: int, title: str, detail: str | None = None) -> None:
    """Clean Claude Code-style step indicator: ◆ 1/3  Title  ·  detail."""
    t = Text()
    t.append("  ◆ ", style=Style(color=ORANGE, bold=True))
    t.append(f"{step}/{total}  ", style=Style(color=AMBER, bold=True))
    t.append(title, style=Style(color=CREAM, bold=True))
    if detail:
        t.append("  ·  ", style=CHARCOAL)
        t.append(detail, style=STONE)
    console.print(t)


def render_combo_header(console: Console, idx: int, total: int, spec: Any) -> None:
    """Sub-step header when launching an isolated combo worker."""
    pipe = f"{spec.dla}/{spec.rectify}"
    pipe_str = "whole" if pipe == "none/none" else pipe
    t = Text()
    t.append("\n  ▸ ", style=ORANGE)
    t.append(f"[{idx}/{total}] ", style=Style(color=AMBER, bold=True))
    t.append(spec.label, style=Style(color=CREAM, bold=True))
    t.append(f"  ({pipe_str} · {_compact_model(spec.model_id, spec.knobs)})", style=STONE)
    console.print(t)


def render_page_event(console: Console, ev: dict[str, Any]) -> None:
    """Render a single page completion/cache event from the worker subprocess."""
    page = str(ev.get("page", ""))[:22]
    t = Text("      ")
    event = ev.get("event")

    if event == "cached":
        score = ev.get("score")
        sc = f"All {score:4.1f}" if score is not None else "scan    "
        hlth = ev.get("health", 0.0)
        t.append("↺ ", style=STONE)
        t.append(f"{page:<22s} ", style=STONE)
        t.append("cached  ", style=Style(color=AMBER))
        t.append(f"{sc}  ·  Hlth {hlth:5.1f}", style=STONE)
        console.print(t)
        return

    if event == "done":
        if ev.get("status") == "ok":
            elapsed = float(ev.get("elapsed_s", 0.0))
            score = ev.get("score")
            hlth = float(ev.get("health", 0.0))
            flags = ev.get("flags") or []

            t.append("✓ ", style=MINT)
            t.append(f"{page:<22s} ", style=CREAM)
            t.append(f"{_compact_time(elapsed):>6s}  ", style=STONE)
            if score is not None:
                sc_clr = MINT if score >= 88 else (ORANGE if score >= 70 else CORAL)
                t.append("All ", style=STONE)
                t.append(f"{score:4.1f}", style=Style(color=sc_clr, bold=True))
            else:
                t.append("scan    ", style=STONE)
            t.append("  ·  Hlth ", style=STONE)
            h_clr = MINT if hlth >= 85 else (AMBER if hlth >= 60 else CORAL)
            t.append(f"{hlth:5.1f}  ", style=h_clr)
            t.append_text(render_flags(flags))
        else:
            t.append("✗ ", style=Style(color=CORAL, bold=True))
            t.append(f"{page:<22s} ", style=CREAM)
            t.append(str(ev.get("error", "unknown error")), style=CORAL)
        console.print(t)


# ── Command Renderers (Zero-Wrap 80-120 Cols) ────────────────────────────────

def _make_table(show_edge: bool = False) -> Table:
    """Create a restrained Linear/Claude-style table with zero vertical wall noise."""
    return Table(
        box=box.SIMPLE_HEAVY,
        border_style=CHARCOAL,
        header_style=Style(color=AMBER, bold=True),
        pad_edge=show_edge,
        collapse_padding=True,
        padding=(0, 1),
        expand=True,
    )


def render_doctor(console: Console, info: dict[str, Any]) -> None:
    """Render hardware, backend readiness, and API key diagnostics."""
    render_section_header(console, "doctor", right=f"v{info['version']} · Python {info['python']}")

    tbl = _make_table()
    tbl.add_column("Component", style=Style(color=CREAM, bold=True), no_wrap=True, width=26)
    tbl.add_column("Status", no_wrap=True, width=16)
    tbl.add_column("Details", style=STONE, no_wrap=True, overflow="ellipsis", ratio=1)

    is_apple = info["os"] == "Darwin" and info["arch"] == "arm64"
    host_status = Text("● ", style=MINT)
    host_status.append("Apple Silicon" if is_apple else f"{info['os']} {info['arch']}", style=MINT)
    tbl.add_row("Host Platform", host_status, f"{info['os']} {info['arch']} · Python {info['python']}")

    b = info["backends"]
    backend_rows = [
        ("Apple MLX (mlx-vlm)", b["mlx"], "Local Apple Silicon VLMs", "uv pip install 'parsebench[mlx]'"),
        ("DLA (torch + transformers)", b["torch_dla"], "PP-DocLayoutV4 & Heron", "uv pip install 'parsebench[torch]'"),
        ("Quad Homography (OpenCV)", b["opencv_quad"], "cv2.warpPerspective skew fix", "uv pip install 'parsebench[cv]'"),
        ("Vision API (httpx)", b["openai_compat_api"], "OpenAI / OpenRouter / vLLM", "uv pip install 'parsebench[api]'"),
    ]
    for label, ready, ok_note, install_hint in backend_rows:
        st = Text("● ready", style=MINT) if ready else Text("○ missing", style=AMBER)
        tbl.add_row(label, st, ok_note if ready else install_hint)

    for key, present in info["env_keys"].items():
        st = Text("● set", style=MINT) if present else Text("○ unset", style=STONE)
        tbl.add_row(f"Env {key}", st, "Optional cloud / vLLM Vision API")

    console.print(tbl)
    hint = Text()
    hint.append("  Quick start  ", style=STONE)
    hint.append("parsebench eval run ./pdfs --workflow dry-run --open", style=Style(color=ORANGE, bold=True))
    console.print(hint)
    console.print()


def render_model_list(console: Console, items: Sequence[Any]) -> None:
    """Render built-in OCR/VLM combination presets without row wrapping."""
    render_section_header(console, "model list", right=f"{len(items)} presets")

    tbl = _make_table()
    tbl.add_column("ID", style=Style(color=ORANGE, bold=True), no_wrap=True, min_width=14, max_width=18, overflow="ellipsis")
    tbl.add_column("Label", style=CREAM, no_wrap=True, overflow="ellipsis", ratio=2)
    tbl.add_column("Pipe", no_wrap=True, width=9)
    tbl.add_column("Adapter", style=STONE, no_wrap=True, width=10)
    tbl.add_column("Model / Knobs", style=STONE, no_wrap=True, overflow="ellipsis", ratio=2)

    adapter_short = {
        "mlx_vlm": ("mlx_vlm", MINT),
        "openai_compat": ("openai_api", AMBER),
        "mock": ("mock", STONE),
    }

    for c in items:
        ad_label, ad_clr = adapter_short.get(c.adapter, (c.adapter, STONE))
        tbl.add_row(
            c.id,
            c.label,
            _compact_pipe(f"{c.dla}/{c.rectify}"),
            Text(ad_label, style=ad_clr),
            _compact_model(c.model_id, c.knobs),
        )

    console.print(tbl)
    tip = Text("  Inspect knobs  ", style=STONE)
    tip.append("parsebench model get <id>", style=Style(color=AMBER, bold=True))
    console.print(tip)
    console.print()


def render_workflow_list(console: Console, items: Sequence[Any]) -> None:
    """Render curated evaluation workflows on crisp single-line rows."""
    render_section_header(console, "workflow list", right=f"{len(items)} workflows")

    tbl = _make_table()
    tbl.add_column("Workflow", style=Style(color=ORANGE, bold=True), no_wrap=True, width=16)
    tbl.add_column("Suite", style=CREAM, no_wrap=True, overflow="ellipsis", ratio=2)
    tbl.add_column("Combos", style=STONE, no_wrap=True, overflow="ellipsis", ratio=2)
    tbl.add_column("Lang", style=MINT, no_wrap=True, width=6, justify="right")

    for w in items:
        tbl.add_row(
            w.id,
            w.name,
            ", ".join(w.combos),
            ",".join(w.languages),
        )

    console.print(tbl)
    tip = Text("  Run suite  ", style=STONE)
    tip.append("parsebench eval run ./pdfs --workflow <id> --open", style=Style(color=AMBER, bold=True))
    console.print(tip)
    console.print()


def render_dataset_inspect(console: Console, manifest: Sequence[Any], out_dir: Path) -> None:
    """Render sampled & classified pages table."""
    render_section_header(
        console,
        "dataset inspect",
        right=f"{len(manifest)} pages → {_short_path(out_dir / 'manifest.json')}",
    )

    tbl = _make_table()
    tbl.add_column("Page ID", style=Style(color=AMBER, bold=True), no_wrap=True, overflow="ellipsis", ratio=1)
    tbl.add_column("Source", style=CREAM, no_wrap=True, overflow="ellipsis", ratio=1)
    tbl.add_column("Type", no_wrap=True, width=13)
    tbl.add_column("Cmplx", justify="right", style=CREAM, no_wrap=True, width=6)
    tbl.add_column("Ink", justify="right", style=STONE, no_wrap=True, width=6)
    tbl.add_column("Notes", style=STONE, no_wrap=True, overflow="ellipsis", ratio=2)

    for m in manifest:
        if m.page_type == "digital-clean":
            t_txt = Text("● digital", style=MINT)
        elif m.page_type == "scanned":
            t_txt = Text("● scanned", style=AMBER)
        else:
            t_txt = Text("● dirty-cmap", style=CORAL)

        tbl.add_row(
            m.page_id,
            f"{m.source_file} p.{m.page_number}",
            t_txt,
            f"{m.complexity_score:5.1f}",
            f"{m.dark_pixel_ratio * 100:4.1f}%",
            m.notes or "—",
        )

    console.print(tbl)
    console.print()


def render_winner_panel(console: Console, winner: dict[str, Any], work_dir: Path) -> None:
    """Render the signature winner card with pixel-art trophy, KPI chips & export command."""
    trophy_lines = _build_trophy_lines()
    trophy = Group(*trophy_lines)

    # Line 1: WINNER pill + model name + id
    l1 = Text()
    l1.append(" WINNER ", style=Style(color="#181512", bgcolor=ORANGE, bold=True))
    l1.append("  ")
    l1.append(winner["label"], style=Style(color=CREAM, bold=True))
    l1.append(f"  ({winner['combo_id']})", style=STONE)

    # Line 2: Crisp KPI chips
    l2 = Text()
    if winner["composite"] is not None:
        sc_clr = MINT if winner["composite"] >= 88 else (ORANGE if winner["composite"] >= 70 else CORAL)
        l2.append("All ", style=STONE)
        l2.append(f"{winner['composite']:.1f}", style=Style(color=sc_clr, bold=True))
    else:
        l2.append("Health ", style=STONE)
        l2.append(f"{winner['health']:.1f}", style=Style(color=MINT, bold=True))

    if winner.get("num_f1") is not None:
        l2.append("  ·  Num ", style=STONE)
        l2.append(f"{winner['num_f1']:.1f}%", style=Style(color=CREAM, bold=True))
    if winner.get("diacritic_f1") is not None:
        l2.append("  ·  Diac ", style=STONE)
        l2.append(f"{winner['diacritic_f1']:.1f}%", style=Style(color=CREAM, bold=True))
    l2.append("  ·  ", style=CHARCOAL)
    l2.append(f"{_compact_time(winner['avg_time_s'])}/p", style=AMBER)
    if winner.get("peak_ram_gb") is not None:
        l2.append("  ·  ", style=CHARCOAL)
        l2.append(f"{winner['peak_ram_gb']:.1f}G RAM", style=STONE)

    # Line 3: Copyable export command
    export_cmd = f"parsebench pipeline export {_short_path(work_dir)} --winner --out ./ocr_service"
    l3 = Text()
    l3.append("Export  ", style=STONE)
    l3.append(export_cmd, style=Style(color=AMBER, bold=True))

    body = Table.grid(padding=(0, 2), expand=True)
    body.add_column(no_wrap=True, width=6)
    body.add_column(ratio=1)
    body.add_row(trophy, Group(l1, l2, l3))

    console.print(
        Panel(
            body,
            box=box.ROUNDED,
            border_style=ORANGE,
            padding=(0, 2),
        )
    )


def render_leaderboard(console: Console, rows: list[dict[str, Any]], work_dir: Path) -> None:
    """Render evaluation leaderboard with segmented score bars and winner card."""
    pages_n = rows[0]["total_pages"] if rows else 0
    render_section_header(
        console,
        "evaluation leaderboard",
        right=f"{len(rows)} combos · {pages_n}p · v{__version__}",
    )

    # Adapt column density cleanly for narrow (80-col) vs wide (96-120+ col) terminals
    wide = console.width >= 96
    bar_width = 10 if console.width >= 100 else (8 if wide else 6)
    score_col_w = bar_width + 6  # bar + space + "100.0"

    tbl = _make_table()
    tbl.add_column("#", justify="right", no_wrap=True, width=2)
    tbl.add_column("Combo", style=Style(color=CREAM, bold=True), no_wrap=True, overflow="ellipsis", min_width=13, ratio=3)
    tbl.add_column("Pipe", no_wrap=True, width=9)
    tbl.add_column("Score ↑", no_wrap=True, width=score_col_w)
    tbl.add_column("Num", justify="right", no_wrap=True, width=5 if wide else 4)
    tbl.add_column("Diac", justify="right", no_wrap=True, width=5 if wide else 4)
    tbl.add_column("Hlth", justify="right", no_wrap=True, width=5 if wide else 4)
    tbl.add_column("Time", justify="right", no_wrap=True, width=5)
    if wide:
        tbl.add_column("RAM", justify="right", no_wrap=True, width=4)
    tbl.add_column("Flags", no_wrap=True, overflow="ellipsis", min_width=7, max_width=14)

    for i, r in enumerate(rows, 1):
        rank = Text("★", style=Style(color=ORANGE, bold=True)) if i == 1 and r["ok_pages"] > 0 else Text(str(i), style=STONE)

        score_val = r["composite"] if r["composite"] is not None else (r["health"] if r["ok_pages"] > 0 else None)
        bar = render_bar(score_val, width=bar_width)

        if r["num_f1"] is not None:
            num_fmt = f"{r['num_f1']:.1f}%" if wide else f"{r['num_f1']:.0f}%"
            num_s = Text(num_fmt, style=CREAM)
        else:
            num_s = Text("—", style=STONE)

        if r["diacritic_f1"] is not None:
            diac_fmt = f"{r['diacritic_f1']:.1f}%" if wide else f"{r['diacritic_f1']:.0f}%"
            diac_s = Text(diac_fmt, style=CREAM)
        else:
            diac_s = Text("—", style=STONE)

        hlth_clr = MINT if r["health"] >= 85 else (AMBER if r["health"] >= 60 else CORAL)
        hlth_fmt = f"{r['health']:.1f}" if wide else f"{r['health']:.0f}"
        hlth_s = Text(hlth_fmt, style=hlth_clr)

        time_s = Text(_compact_time(r["avg_time_s"]), style=STONE)
        ram_s = Text(f"{r['peak_ram_gb']:.1f}G", style=STONE) if r["peak_ram_gb"] is not None else Text("—", style=STONE)

        combo_style = Style(color=CREAM, bold=(i == 1))
        row_cells: list[Any] = [
            rank,
            Text(r["label"], style=combo_style),
            _compact_pipe(r["pipeline"]),
            bar,
            num_s,
            diac_s,
            hlth_s,
            time_s,
        ]
        if wide:
            row_cells.append(ram_s)
        row_cells.append(render_flags(r["flags"]))
        tbl.add_row(*row_cells)

    console.print(tbl)

    if rows and rows[0]["ok_pages"] > 0:
        render_winner_panel(console, rows[0], work_dir)


def render_arena_footer(console: Console, html_path: Path) -> None:
    """Clean one-line HTML Arena output pointer."""
    t = Text()
    t.append("  ◆ ", style=MINT)
    t.append("HTML A/B Arena  ", style=Style(color=STONE))
    t.append(_short_path(html_path), style=Style(color=CREAM, bold=True))
    console.print(t)
    console.print()


def render_export_panel(
    console: Console,
    spec: Any,
    files: Sequence[Path],
    out_dir: Path,
) -> None:
    """Render clean pipeline export summary card."""
    render_section_header(console, "pipeline export", right=spec.id)

    lines: list[Text] = []
    hdr = Text()
    hdr.append("✓ ", style=Style(color=MINT, bold=True))
    hdr.append("Exported standalone pipeline  ", style=Style(color=MINT, bold=True))
    hdr.append(spec.label, style=Style(color=CREAM, bold=True))
    lines.append(hdr)
    lines.append(Text(""))

    for f in files:
        fl = Text("  • ", style=ORANGE)
        fl.append(_short_path(f), style=CREAM)
        lines.append(fl)

    lines.append(Text(""))
    run_line = Text("Run  ", style=STONE)
    run_line.append(
        f"python {_short_path(out_dir / 'pipeline.py')} your_document.pdf --out parsed.md",
        style=Style(color=AMBER, bold=True),
    )
    lines.append(run_line)

    console.print(
        Panel(
            Group(*lines),
            box=box.ROUNDED,
            border_style=MINT,
            padding=(0, 2),
        )
    )
    console.print()


def render_init_done(console: Console, out: Path, langs: Sequence[str], pids: Sequence[str]) -> None:
    """Confirm starter YAML creation with restrained craft."""
    t = Text()
    t.append("  ✓ ", style=Style(color=MINT, bold=True))
    t.append("Created ", style=STONE)
    t.append(_short_path(out), style=Style(color=CREAM, bold=True))
    t.append(f"  ·  langs={','.join(langs)}  ·  {len(pids)} combos", style=STONE)
    console.print(t)
