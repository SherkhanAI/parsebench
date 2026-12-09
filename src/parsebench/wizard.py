"""Interactive arrow-key CLI wizard (zero manual path typing, Finder picker + model checkboxes)."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Any

import questionary
from questionary import Choice, Style

from parsebench.presets import BUILTIN_PRESETS
from parsebench.ui import AMBER, CREAM, MINT, ORANGE, STONE, console, render_banner, render_hardware_line
from parsebench.workflows import BUILTIN_WORKFLOWS

DOC_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}

WIZARD_STYLE = Style([
    ("qmark", f"fg:{ORANGE} bold"),
    ("question", f"fg:{CREAM} bold"),
    ("answer", f"fg:{MINT} bold"),
    ("pointer", f"fg:{ORANGE} bold"),
    ("highlighted", f"fg:{AMBER} bold"),
    ("selected", f"fg:{MINT} bold"),
    ("separator", f"fg:{STONE}"),
    ("instruction", f"fg:{STONE}"),
])


def discover_documents(cwd: Path, max_depth: int = 3, limit: int = 18) -> list[Path]:
    """Quickly scan CWD (and shallow subfolders, skipping hidden/venv/node_modules) for PDFs & images."""
    found: list[Path] = []
    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".parsebench", "dist", "build"}

    def walk(folder: Path, depth: int) -> None:
        if depth > max_depth or len(found) >= limit:
            return
        try:
            entries = sorted(folder.iterdir(), key=lambda p: (not p.is_file(), p.name.lower()))
        except PermissionError:
            return
        for p in entries:
            if p.name.startswith(".") or p.name in skip_dirs:
                continue
            if p.is_file() and p.suffix.lower() in DOC_EXTS:
                found.append(p)
                if len(found) >= limit:
                    return
            elif p.is_dir() and depth < max_depth:
                walk(p, depth + 1)

    walk(cwd, 0)
    return found


def pick_via_macos_finder() -> Path | None:
    """Open native macOS Finder dialog (brought to front) so users can click any PDF/image."""
    script = (
        'activate\n'
        'set f to choose file with prompt "Select a PDF or image for parsebench" '
        'of type {"pdf", "png", "jpg", "jpeg", "webp", "tiff"}\n'
        'POSIX path of f'
    )
    res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        return Path(res.stdout.strip())
    return None


def browse_directory_interactive(start_dir: Path) -> Path | None:
    """Arrow-key file/folder browser right inside the terminal."""
    cur = start_dir.resolve()
    while True:
        choices: list[Choice] = [
            Choice(title=f"[Use this entire folder: {cur.name}/]", value=("USE_DIR", cur)),
        ]
        if cur.parent != cur:
            choices.append(Choice(title="../  (go up)", value=("UP", cur.parent)))

        try:
            entries = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            entries = []

        for p in entries:
            if p.name.startswith(".") or p.name in {"node_modules", "__pycache__", "venv"}:
                continue
            if p.is_dir():
                choices.append(Choice(title=f"[dir]  {p.name}/", value=("DIR", p)))
            elif p.suffix.lower() in DOC_EXTS:
                size_mb = p.stat().st_size / (1024 * 1024)
                sz = f"{size_mb:.1f} MB" if size_mb >= 0.1 else f"{p.stat().st_size // 1024} KB"
                choices.append(Choice(title=f"[doc]  {p.name}  ({sz})", value=("FILE", p)))

        choices.append(Choice(title="Cancel", value=("CANCEL", None)))
        picked = questionary.select(
            f"Browse ({cur}):",
            choices=choices,
            style=WIZARD_STYLE,
            use_shortcuts=False,
        ).ask()
        if not picked or picked[0] == "CANCEL":
            return None
        kind, val = picked
        if kind in ("FILE", "USE_DIR"):
            return val
        cur = val


def pick_document_interactive(cwd: Path | None = None) -> Path | None:
    """Let the user choose a PDF/image/folder with arrow keys or macOS Finder — ZERO typing needed."""
    base = (cwd or Path.cwd()).resolve()
    nearby = discover_documents(base)
    choices: list[Choice] = []

    if platform.system() == "Darwin":
        choices.append(Choice(title="[Finder]  Pick PDF or image via macOS Finder...", value=("FINDER", None)))
    choices.append(Choice(title="[Browse]  Browse folders with arrow keys...", value=("BROWSE", base)))

    if nearby:
        choices.append(questionary.Separator(f"--- Found {len(nearby)} document(s) nearby ---"))
        for p in nearby:
            try:
                rel = p.relative_to(base)
            except ValueError:
                rel = p
            size_mb = p.stat().st_size / (1024 * 1024)
            sz = f"{size_mb:.1f} MB" if size_mb >= 0.1 else f"{p.stat().st_size // 1024} KB"
            choices.append(Choice(title=f"{rel}  ({sz})", value=("PATH", p)))

    choices.append(questionary.Separator("--- Other ---"))
    choices.append(Choice(title="[Type]    Paste or autocomplete a path manually", value=("MANUAL", None)))
    choices.append(Choice(title="Exit", value=("EXIT", None)))

    ans = questionary.select(
        "Which PDF, image, or folder do you want to evaluate?",
        choices=choices,
        style=WIZARD_STYLE,
    ).ask()
    if not ans or ans[0] == "EXIT":
        return None
    kind, val = ans
    if kind == "PATH":
        return val
    if kind == "FINDER":
        picked = pick_via_macos_finder()
        if picked is None:
            console.print(f"[{STONE}]Finder cancelled.[/]")
        return picked
    if kind == "BROWSE":
        return browse_directory_interactive(base)
    if kind == "MANUAL":
        raw = questionary.path("Path to PDF / image / folder:", style=WIZARD_STYLE).ask()
        return Path(raw).expanduser().resolve() if raw else None
    return None


def run_interactive_wizard(
    doctor_info: dict[str, Any],
    run_eval_fn: Any,
    export_fn: Any,
    doctor_fn: Any,
) -> None:
    """Main interactive experience when user types `parsebench` with no arguments."""
    render_banner(compact=False)
    render_hardware_line(doctor_info)

    action = questionary.select(
        "What would you like to do?",
        choices=[
            Choice("Evaluate OCR/VLM combinations on my documents", value="eval"),
            Choice("Check hardware & installed backends (doctor)", value="doctor"),
            Choice("Browse built-in models & workflows", value="catalog"),
            Choice("Exit", value="exit"),
        ],
        style=WIZARD_STYLE,
    ).ask()

    if not action or action == "exit":
        return
    if action == "doctor":
        doctor_fn(as_json=False)
        return
    if action == "catalog":
        from parsebench.ui import render_models_table, render_workflows_table
        render_workflows_table(list(BUILTIN_WORKFLOWS.values()))
        render_models_table(list(BUILTIN_PRESETS.values()))
        return

    # 1. Pick document(s) without typing paths!
    doc_path = pick_document_interactive()
    if doc_path is None:
        return

    # 2. Pick workflow OR custom model checkboxes
    wf_choices = [
        Choice(
            title=f"{w.name}  ({', '.join(w.combos)})",
            value=("WF", w.id),
        )
        for w in BUILTIN_WORKFLOWS.values()
    ]
    wf_choices.append(Choice(title="Custom -> pick exact models with [Space]...", value=("CUSTOM", None)))
    wf_pick = questionary.select("Choose an evaluation suite:", choices=wf_choices, style=WIZARD_STYLE).ask()
    if not wf_pick:
        return

    workflow_id: str | None = None
    combo_csv: str | None = None
    if wf_pick[0] == "WF":
        workflow_id = wf_pick[1]
    else:
        has_mlx = doctor_info["backends"].get("mlx", False)
        cb_choices = [
            Choice(
                title=f"{c.label}  [{c.dla}/{c.rectify}]",
                value=c.id,
                checked=(c.id in ("paddle_quad", "qwen35_4b") if has_mlx else c.id.startswith("mock_")),
            )
            for c in BUILTIN_PRESETS.values()
        ]
        picked_ids = questionary.checkbox(
            "Select combinations to compare (Space to toggle, Enter to confirm):",
            choices=cb_choices,
            style=WIZARD_STYLE,
        ).ask()
        if not picked_ids:
            console.print(f"[{STONE}]No combinations selected.[/]")
            return
        combo_csv = ",".join(picked_ids)

    # 3. Pick language & page count
    lang_choice = questionary.select(
        "Target document languages:",
        choices=[
            Choice("Russian + Kazakh (ru, kk)", value="ru,kk"),
            Choice("Russian + English (ru, en)", value="ru,en"),
            Choice("English only (en)", value="en"),
            Choice("Turkish (tr)", value="tr"),
            Choice("Uzbek Cyrillic (uz)", value="uz"),
        ],
        style=WIZARD_STYLE,
    ).ask() or "ru,kk"

    sample_choice = questionary.select(
        "How many pages to evaluate?",
        choices=[
            Choice("Fastest: 2 hardest pages (recommended first run)", value=2),
            Choice("Balanced: 4 hardest pages", value=4),
            Choice("Thorough: 8 hardest pages", value=8),
        ],
        style=WIZARD_STYLE,
    ).ask() or 2

    open_html = questionary.confirm(
        "Open interactive HTML A/B Arena in browser when finished?",
        default=True,
        style=WIZARD_STYLE,
    ).ask()

    safe_slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in doc_path.stem)[:36].strip("_") or "run"
    out_dir = Path(".parsebench") / safe_slug
    run_eval_fn(
        path=doc_path,
        workflow=workflow_id,
        combos=combo_csv,
        config=None,
        out=out_dir,
        lang=lang_choice,
        sample=sample_choice,
        pages=None,
        dpi=150,
        max_latency=None,
        min_num_f1=None,
        force=False,
        open_report=bool(open_html),
        as_json=False,
    )

    if questionary.confirm(
        "Export the winning combination as a standalone Python pipeline (./ocr_service)?",
        default=True,
        style=WIZARD_STYLE,
    ).ask():
        export_fn(work_dir=out_dir, combo_id=None, winner=True, out=Path("./ocr_service"), as_json=False)
