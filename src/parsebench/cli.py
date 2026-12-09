"""parsebench — Interactive & agent-native CLI optimizer for Document Parsing."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any

import typer

from parsebench import __version__
from parsebench.exporter import export_pipeline
from parsebench.metrics import apply_consensus_anomalies
from parsebench.presets import BUILTIN_PRESETS, resolve_combos, write_starter_config
from parsebench.sampler import inspect_documents
from parsebench.schema import ComboSpec, PageMeta, RunRecord
from parsebench.ui import (
    CORAL,
    CREAM,
    ORANGE,
    STONE,
    console,
    render_arena_footer,
    render_banner,
    render_combo_header,
    render_doctor_table,
    render_export_panel,
    render_hardware_line,
    render_init_done,
    render_leaderboard,
    render_manifest_table,
    render_models_table,
    render_page_event,
    render_workflows_table,
    step_header,
)
from parsebench.workflows import BUILTIN_WORKFLOWS

app = typer.Typer(
    name="parsebench",
    help="Interactive & agent-native CLI optimizer for Document Parsing (DLA x Rectify x OCR/VLM x Knobs).",
    rich_markup_mode="rich",
)
model_app = typer.Typer(help="Inspect built-in OCR/VLM combination presets and parameters.", no_args_is_help=True)
workflow_app = typer.Typer(help="Browse higher-level evaluation workflows.", no_args_is_help=True)
dataset_app = typer.Typer(help="Inspect and sample hardest pages from PDFs/images.", no_args_is_help=True)
eval_app = typer.Typer(help="Run combination evals and build interactive HTML A/B Arena reports.", no_args_is_help=True)
pipeline_app = typer.Typer(help="Export winning combinations as standalone production Python code.", no_args_is_help=True)

app.add_typer(model_app, name="model")
app.add_typer(workflow_app, name="workflow")
app.add_typer(dataset_app, name="dataset")
app.add_typer(eval_app, name="eval")
app.add_typer(pipeline_app, name="pipeline")


def _has_mod(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _collect_doctor_info() -> dict[str, Any]:
    return {
        "version": __version__,
        "python": sys.version.split()[0],
        "os": platform.system(),
        "arch": platform.machine(),
        "backends": {
            "mlx": _has_mod("mlx_vlm"),
            "torch_dla": _has_mod("torch") and _has_mod("transformers"),
            "opencv_quad": _has_mod("cv2"),
            "openai_compat_api": _has_mod("httpx"),
        },
        "env_keys": {
            "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
            "OPENROUTER_API_KEY": bool(os.environ.get("OPENROUTER_API_KEY")),
            "PARSEBENCH_API_KEY": bool(os.environ.get("PARSEBENCH_API_KEY")),
        },
    }


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", "-V", help="Show version and exit.", is_eager=True),
) -> None:
    """Launch the zero-typing interactive wizard when invoked with no subcommand."""
    if version:
        console.print(f"[bold {ORANGE}]parsebench[/] [bold {CREAM}]v{__version__}[/]")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        info = _collect_doctor_info()
        if sys.stdin.isatty() and sys.stdout.isatty():
            from parsebench.wizard import run_interactive_wizard

            try:
                run_interactive_wizard(
                    doctor_info=info,
                    run_eval_fn=eval_run,
                    export_fn=pipeline_export,
                    doctor_fn=doctor,
                )
            except KeyboardInterrupt:
                console.print(f"\n[{STONE}]Cancelled.[/]")
        else:
            render_banner(compact=True)
            render_hardware_line(info)
            console.print(f"  [{STONE}]Non-interactive shell detected. Run[/] [bold {ORANGE}]parsebench --help[/] [{STONE}]or pass[/] [bold {CREAM}]--json[/]")


def _emit_json(data: Any) -> None:
    """Emit pure, parseable JSON to stdout with zero ANSI escapes (agent-native mode)."""
    sys.stdout.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


def _avg(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return round(sum(clean) / len(clean), 1) if clean else None


def _resolve_doc_path(path: Path | None, as_json: bool) -> Path:
    """Use explicit path or launch arrow-key / Finder picker when omitted in TTY."""
    if path is not None:
        return path
    if as_json or not sys.stdin.isatty():
        raise typer.BadParameter("Provide a path to a PDF file, image, or directory.")
    from parsebench.wizard import pick_document_interactive

    picked = pick_document_interactive()
    if picked is None:
        raise typer.Exit(0)
    return picked


def _summarize_runs(
    work_dir: Path,
    max_latency: float | None = None,
    min_num_f1: float | None = None,
) -> tuple[list[dict], dict[str, ComboSpec], list[PageMeta], list[RunRecord]]:
    manifest = [PageMeta.model_validate(m) for m in json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))]
    combos_list = [ComboSpec.model_validate(c) for c in json.loads((work_dir / "combos.json").read_text(encoding="utf-8"))]
    combos = {c.id: c for c in combos_list}

    records: list[RunRecord] = []
    for c in combos_list:
        cdir = work_dir / "runs" / c.id
        if not cdir.exists():
            continue
        for m in manifest:
            rp = cdir / f"{m.page_id}.json"
            if rp.exists():
                records.append(RunRecord.model_validate_json(rp.read_text(encoding="utf-8")))

    apply_consensus_anomalies(records)

    rows: list[dict] = []
    for c in combos_list:
        crecs = [r for r in records if r.combo_id == c.id]
        ok_recs = [r for r in crecs if r.status == "ok"]
        if not ok_recs:
            rows.append({
                "combo_id": c.id,
                "label": c.label,
                "pipeline": f"{c.dla}/{c.rectify}",
                "model_id": c.model_id,
                "composite": None,
                "num_f1": None,
                "diacritic_f1": None,
                "health": 0.0,
                "avg_time_s": 0.0,
                "peak_ram_gb": None,
                "flags": [r.error or "error" for r in crecs][:2],
                "ok_pages": 0,
                "total_pages": len(manifest),
                "passes_constraints": False,
            })
            continue

        comp = _avg([r.scores.composite for r in ok_recs])
        num_f1 = _avg([r.scores.num_f1 for r in ok_recs])
        diac = _avg([r.scores.diacritic_f1 for r in ok_recs])
        health = _avg([r.health.health_score for r in ok_recs]) or 0.0
        avg_t = _avg([r.elapsed_s for r in ok_recs]) or 0.0
        rams = [r.peak_ram_gb for r in ok_recs if r.peak_ram_gb is not None]
        peak_ram = round(max(rams), 2) if rams else None
        all_flags: list[str] = []
        for r in ok_recs:
            for fl in r.health.flags:
                tag = fl.split(" ")[0]
                if tag not in all_flags:
                    all_flags.append(tag)

        passes = True
        if max_latency is not None and avg_t > max_latency:
            passes = False
        if min_num_f1 is not None and num_f1 is not None and num_f1 < min_num_f1:
            passes = False

        rows.append({
            "combo_id": c.id,
            "label": c.label,
            "pipeline": f"{c.dla}/{c.rectify}",
            "model_id": c.model_id,
            "composite": comp,
            "num_f1": num_f1,
            "diacritic_f1": diac,
            "health": health,
            "avg_time_s": avg_t,
            "peak_ram_gb": peak_ram,
            "flags": all_flags,
            "ok_pages": len(ok_recs),
            "total_pages": len(manifest),
            "passes_constraints": passes,
        })

    def rank_key(row: dict) -> tuple:
        primary = row["composite"] if row["composite"] is not None else row["health"]
        return (1 if row["passes_constraints"] else 0, primary, -row["avg_time_s"])

    rows.sort(key=rank_key, reverse=True)
    return rows, combos, manifest, records


# ── Top-level utility commands ───────────────────────────────────────────────

@app.command()
def doctor(
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output for AI agents"),
) -> None:
    """Detect hardware (Apple MLX / MPS / CUDA), installed backends, and API keys."""
    info = _collect_doctor_info()
    if as_json:
        _emit_json(info)
        return
    render_doctor_table(info)


@app.command()
def init(
    out: Path = typer.Option(Path("parsebench.yaml"), "--out", "-o", help="Path to config file"),
    lang: str = typer.Option("ru,kk", "--lang", help="Comma-separated target languages, e.g. ru,kk"),
    combos: str = typer.Option("paddle_quad,qwen35_4b,gemma4_1120,granite_500m", "--combos", help="Starter combo IDs"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output"),
) -> None:
    """Generate a starter parsebench.yaml config file."""
    langs = [x.strip() for x in lang.split(",") if x.strip()]
    pids = [x.strip() for x in combos.split(",") if x.strip()]
    write_starter_config(out, langs, pids)
    if as_json:
        _emit_json({"created": str(out.resolve()), "languages": langs, "combos": pids})
    else:
        render_init_done(out, langs, pids)


# ── model list / get ─────────────────────────────────────────────────────────

@model_app.command("list")
def model_list(
    adapter: str | None = typer.Option(None, "--adapter", help="Filter by adapter: mlx_vlm, openai_compat, mock"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output"),
) -> None:
    """List built-in OCR/VLM combination presets."""
    items = [c for c in BUILTIN_PRESETS.values() if not adapter or c.adapter == adapter]
    if as_json:
        _emit_json([c.model_dump(exclude_none=True) for c in items])
        return
    render_models_table(items)


@model_app.command("get")
def model_get(
    model_id: str = typer.Argument(..., help="Preset ID, e.g. paddle_quad or gemma4_1120"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output"),
) -> None:
    """Inspect full parameter schema and knobs for one combination preset."""
    if model_id not in BUILTIN_PRESETS:
        raise typer.BadParameter(f"Unknown model preset '{model_id}'. Run `parsebench model list`.")
    spec = BUILTIN_PRESETS[model_id]
    data = {**spec.model_dump(exclude_none=True), "cache_hash": spec.cache_hash()}
    if as_json:
        _emit_json(data)
    else:
        console.print_json(data=data)


# ── workflow list / get ──────────────────────────────────────────────────────

@workflow_app.command("list")
def workflow_list(
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output"),
) -> None:
    """List curated higher-level evaluation workflows."""
    items = list(BUILTIN_WORKFLOWS.values())
    if as_json:
        _emit_json([w.model_dump() for w in items])
        return
    render_workflows_table(items)


@workflow_app.command("get")
def workflow_get(
    workflow_id: str = typer.Argument(..., help="Workflow ID, e.g. financial-ru-kk"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output"),
) -> None:
    """Inspect full workflow parameters and combo matrix."""
    if workflow_id not in BUILTIN_WORKFLOWS:
        raise typer.BadParameter(f"Unknown workflow '{workflow_id}'. Run `parsebench workflow list`.")
    w = BUILTIN_WORKFLOWS[workflow_id]
    if as_json:
        _emit_json(w.model_dump())
    else:
        console.print_json(data=w.model_dump())


# ── dataset inspect ──────────────────────────────────────────────────────────

@dataset_app.command("inspect")
def dataset_inspect(
    path: Path | None = typer.Argument(None, help="PDF file, image, or folder (omit to pick interactively)"),
    out: Path = typer.Option(Path(".parsebench"), "--out", "-o", help="Output workspace directory"),
    sample: int = typer.Option(6, "--sample", "-n", help="Number of hardest pages to sample"),
    dpi: int = typer.Option(150, "--dpi", help="PDF render DPI (150-200 recommended)"),
    pages: str | None = typer.Option(None, "--pages", help="Explicit 1-based PDF pages, e.g. 13,52,148"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output"),
) -> None:
    """Scan documents, classify digital-clean/dirty-cmap/scanned pages, and sample hardest pages."""
    doc_path = _resolve_doc_path(path, as_json=as_json)
    explicit = [int(x.strip()) for x in pages.split(",") if x.strip()] if pages else None
    manifest = inspect_documents(doc_path, out, sample_pages=sample, dpi=dpi, explicit_pages=explicit)
    if as_json:
        _emit_json({
            "work_dir": str(out.resolve()),
            "pages": [m.model_dump(exclude={"gt_text"}) for m in manifest],
        })
        return
    render_manifest_table(manifest, out)


# ── eval run / report ────────────────────────────────────────────────────────

@eval_app.command("run")
def eval_run(
    path: Path | None = typer.Argument(None, help="PDF file, image, or folder (omit to pick interactively)"),
    workflow: str | None = typer.Option(None, "--workflow", "-w", help="Named workflow (see `parsebench workflow list`)"),
    combos: str | None = typer.Option(None, "--combos", "-c", help="Comma-separated preset IDs (overrides workflow)"),
    config: Path | None = typer.Option(None, "--config", help="Optional parsebench.yaml config"),
    out: Path = typer.Option(Path(".parsebench"), "--out", "-o", help="Output run directory"),
    lang: str | None = typer.Option(None, "--lang", help="Target languages, e.g. ru,kk"),
    sample: int | None = typer.Option(None, "--sample", "-n", help="Number of hardest pages to sample"),
    pages: str | None = typer.Option(None, "--pages", help="Explicit 1-based PDF pages, e.g. 13,148"),
    dpi: int = typer.Option(150, "--dpi", help="PDF render DPI"),
    max_latency: float | None = typer.Option(None, "--max-latency", help="Latency budget (s/page)"),
    min_num_f1: float | None = typer.Option(None, "--min-num-f1", help="Min Num-F1 constraint (%)"),
    force: bool = typer.Option(False, "--force", help="Ignore cache and re-run all pairs"),
    open_report: bool = typer.Option(False, "--open", help="Open standalone HTML A/B Arena in browser"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output for agents"),
) -> None:
    """Run combination evals in isolated subprocesses, score GT + zero-label health, and generate HTML Arena."""
    doc_path = _resolve_doc_path(path, as_json=as_json)
    out.mkdir(parents=True, exist_ok=True)
    wf = BUILTIN_WORKFLOWS.get(workflow) if workflow else None
    if workflow and wf is None:
        raise typer.BadParameter(f"Unknown workflow '{workflow}'")

    langs = [x.strip() for x in lang.split(",") if x.strip()] if lang else (wf.languages if wf else ["ru", "kk"])
    n_sample = sample if sample is not None else (wf.sample_pages if wf else 4)
    combo_names = [x.strip() for x in combos.split(",") if x.strip()] if combos else (wf.combos if wf else ["auto"])
    specs = resolve_combos(combo_names, config_path=config)

    explicit = [int(x.strip()) for x in pages.split(",") if x.strip()] if pages else None
    manifest_file = out / "manifest.json"
    source_meta_file = out / ".source_meta.json"
    desired_meta = {
        "source": str(doc_path.resolve()),
        "sample": n_sample,
        "pages": explicit,
        "dpi": dpi,
    }
    same_source = False
    if manifest_file.exists() and source_meta_file.exists():
        try:
            same_source = json.loads(source_meta_file.read_text(encoding="utf-8")) == desired_meta
        except json.JSONDecodeError:
            same_source = False

    if force or not manifest_file.exists() or not same_source:
        if not as_json:
            step_header(1, 3, f"Sampling up to {n_sample} hardest pages from {doc_path.name}")
        manifest = inspect_documents(doc_path, out, sample_pages=n_sample, dpi=dpi, explicit_pages=explicit)
        source_meta_file.write_text(json.dumps(desired_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        manifest = [PageMeta.model_validate(m) for m in json.loads(manifest_file.read_text(encoding="utf-8"))]
        if not as_json:
            step_header(1, 3, f"Reusing cached manifest ({len(manifest)} pages from {doc_path.name})")

    (out / "combos.json").write_text(
        "[\n" + ",\n".join(c.model_dump_json(indent=2) for c in specs) + "\n]\n",
        encoding="utf-8",
    )

    if not as_json:
        step_header(2, 3, f"Running {len(specs)} combos x {len(manifest)} pages (isolated subprocesses)")

    for idx, spec in enumerate(specs, 1):
        if not as_json:
            render_combo_header(idx, len(specs), spec.label, f"{spec.dla}/{spec.rectify}", spec.model_id)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump({
                "work_dir": str(out.resolve()),
                "combo": spec.model_dump(),
                "languages": langs,
                "force": force,
            }, tf, ensure_ascii=False)
            job_file = Path(tf.name)

        try:
            pkg_parent = str(Path(__file__).resolve().parents[1])
            env = dict(os.environ)
            env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            proc = subprocess.Popen(
                [sys.executable, "-m", "parsebench.backends.worker", str(job_file)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if not line or as_json:
                    continue
                if line.startswith("{"):
                    try:
                        ev = json.loads(line)
                        if ev.get("event") in ("cached", "done"):
                            render_page_event(ev)
                        continue
                    except json.JSONDecodeError:
                        pass
                if "Error" in line or "Traceback" in line:
                    console.print(f"      [{CORAL}]{line}[/]")
            proc.wait()
        finally:
            job_file.unlink(missing_ok=True)

    rows, _, _, _ = _summarize_runs(out, max_latency=max_latency, min_num_f1=min_num_f1)
    from parsebench.reporter import build_html_report

    html_path = build_html_report(out, out / "report.html")

    if as_json:
        _emit_json({
            "work_dir": str(out.resolve()),
            "report_html": str(html_path.resolve()),
            "winner": rows[0] if rows else None,
            "leaderboard": rows,
        })
        return

    step_header(3, 3, "Scoring, consensus anomalies & HTML A/B Arena ready")
    render_leaderboard(rows, out)
    render_arena_footer(html_path)
    if open_report:
        webbrowser.open(html_path.resolve().as_uri())


@eval_app.command("report")
def eval_report(
    work_dir: Path = typer.Argument(Path(".parsebench"), help="Run directory with manifest.json and runs/"),
    out_html: Path | None = typer.Option(None, "--html", help="Target path for standalone HTML report"),
    open_browser: bool = typer.Option(False, "--open", help="Open report.html in default browser"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output"),
) -> None:
    """Rebuild leaderboard summary and standalone HTML A/B Arena from cached runs."""
    rows, _, _, _ = _summarize_runs(work_dir)
    from parsebench.reporter import build_html_report

    target = out_html or (work_dir / "report.html")
    html_path = build_html_report(work_dir, target)
    if as_json:
        _emit_json({"work_dir": str(work_dir.resolve()), "report_html": str(html_path.resolve()), "winner": rows[0] if rows else None, "leaderboard": rows})
        return
    render_leaderboard(rows, work_dir)
    render_arena_footer(html_path)
    if open_browser:
        webbrowser.open(html_path.resolve().as_uri())


# ── pipeline export ──────────────────────────────────────────────────────────

@pipeline_app.command("export")
def pipeline_export(
    work_dir: Path = typer.Argument(Path(".parsebench"), help="Run directory with evaluation results"),
    combo_id: str | None = typer.Option(None, "--combo", help="Specific combo ID to export"),
    winner: bool = typer.Option(True, "--winner/--no-winner", help="Auto-select top ranked combo"),
    out: Path = typer.Option(Path("./ocr_service"), "--out", "-o", help="Target directory for exported pipeline"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable JSON output"),
) -> None:
    """Export the winning combination as clean, git-ready standalone Python code."""
    rows, combos_map, _, _ = _summarize_runs(work_dir)
    if not rows:
        raise typer.BadParameter(f"No runs found in {work_dir}")

    if combo_id:
        if combo_id not in combos_map:
            raise typer.BadParameter(f"Combo '{combo_id}' not found. Available: {', '.join(combos_map)}")
        chosen_row = next(r for r in rows if r["combo_id"] == combo_id)
    elif winner:
        chosen_row = rows[0]
    else:
        raise typer.BadParameter("Specify --winner or --combo <id>")

    spec = combos_map[chosen_row["combo_id"]]
    files = export_pipeline(spec, out, metrics_summary=chosen_row)
    if as_json:
        _emit_json({
            "combo": spec.model_dump(exclude_none=True),
            "metrics": chosen_row,
            "files": [str(f.resolve()) for f in files],
        })
        return
    render_export_panel(spec.label, spec.id, files, out)


if __name__ == "__main__":
    app()
