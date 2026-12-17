"""parsebench — русскоязычный интерактивный и agent-native CLI для подбора и оценки OCR/VLM."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any

import typer

for _stream in (sys.stdout, sys.stderr):
    # Windows отдаёт в трубу cp1252, LANG=C — ascii: кириллица в выводе и --json падала бы с UnicodeEncodeError
    if _stream is not None and hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower().replace("-", "") != "utf8":
        _stream.reconfigure(encoding="utf-8", errors="replace")

from parsebench import __version__
from parsebench.exporter import export_pipeline
from parsebench.hardware import profile_hardware
from parsebench.metrics import apply_consensus_anomalies
from parsebench.presets import BUILTIN_PRESETS, resolve_combos, write_starter_config
from parsebench.recommender import recommend_configuration, save_plan_to_yaml
from parsebench.sampler import inspect_documents
from parsebench.schema import ComboSpec, PageMeta, RunRecord
from parsebench.docinput import reference_fingerprint
from parsebench.marks import marks_fingerprint, marks_report
from parsebench.ui import out as ui_out
from parsebench.ui import (
    reference_summary,
    AMBER,
    BORDER,
    CORAL,
    CREAM,
    ORANGE,
    STONE,
    command_hint,
    console,
    fail,
    gap,
    heading,
    item,
    render_arena_footer,
    render_banner,
    render_decide_bench,
    render_decide_labels,
    render_combo_header,
    render_doctor_table,
    render_export_panel,
    render_hardware_line,
    render_init_done,
    render_leaderboard,
    render_manifest_table,
    render_models_table,
    render_page_event,
    render_recommendation_panel,
    render_workflows_table,
    render_worker_line,
    short_path,
    step_header,
)
from parsebench.workflows import BUILTIN_WORKFLOWS

# Справка в палитре parsebench и на русском
import typer.rich_utils as _ru  # noqa: E402

_ru.STYLE_OPTION = f"bold {ORANGE}"
_ru.STYLE_SWITCH = f"bold {AMBER}"
_ru.STYLE_NEGATIVE_OPTION = f"bold {CORAL}"
_ru.STYLE_NEGATIVE_SWITCH = f"bold {CORAL}"
_ru.STYLE_USAGE = f"bold {ORANGE}"
_ru.STYLE_USAGE_COMMAND = f"bold {CREAM}"
_ru.STYLE_COMMANDS_TABLE_FIRST_COLUMN = f"bold {AMBER}"
_ru.STYLE_TYPES = STONE
_ru.STYLE_OPTIONS_PANEL_BORDER = BORDER
_ru.STYLE_COMMANDS_PANEL_BORDER = BORDER
_ru.STYLE_ERRORS_PANEL_BORDER = CORAL
_ru.ALIGN_ERRORS_PANEL = "left"
_ru.OPTIONS_PANEL_TITLE = "Параметры"
_ru.ARGUMENTS_PANEL_TITLE = "Аргументы"
_ru.COMMANDS_PANEL_TITLE = "Команды"
_ru.ERRORS_PANEL_TITLE = "Ошибка"
_ru.DEFAULT_STRING = "[по умолчанию: {}]"
_ru.REQUIRED_LONG_STRING = "[обязательно]"
_ru.ABORTED_TEXT = "Прервано."

# Строки, зашитые в Typer/Click по-английски, переводим в момент отрисовки справки
_HELP_RU = {
    "Show this message and exit.": "Показать эту справку и выйти.",
    "Install completion for the current shell.": "Включить автодополнение по Tab в текущей оболочке.",
    "Show completion for the current shell, to copy it or customize the installation.":
        "Показать скрипт автодополнения (чтобы настроить вручную).",
}
_orig_param_help = getattr(_ru, "_get_parameter_help", None)


def _param_help_ru(*, param: Any, ctx: Any, markup_mode: Any) -> Any:
    h = getattr(param, "help", None)
    if h in _HELP_RU:
        param.help = _HELP_RU[h]
    return _orig_param_help(param=param, ctx=ctx, markup_mode=markup_mode)


if _orig_param_help is not None:  # приватная функция Typer: если её уберут, остаётся английская справка
    _ru._get_parameter_help = _param_help_ru

_CTX = {"help_option_names": ["-h", "--help"]}

# Группы в --help (идея rich-click / Higgsfield: команды по смыслу, а не одной простынёй)
P_START, P_EVAL, P_DATA, P_EXPORT, P_LAB = "Начало", "Оценка", "Каталог и данные", "Экспорт", "Исследования"
O_DOCS, O_MODELS, O_LIMITS, O_OUT = "Документы", "Модели", "Ограничения", "Вывод"
LANGS = ("ru", "kk", "en", "tr", "uz")


def _split_last(incomplete: str) -> tuple[str, str]:
    """Для списков через запятую: 'ru,k' -> ('ru,', 'k')."""
    head, _, last = incomplete.rpartition(",")
    return (head + "," if head else ""), last


def _complete_combos(incomplete: str) -> list[tuple[str, str]]:
    head, last = _split_last(incomplete)
    return [(head + k, v.label) for k, v in BUILTIN_PRESETS.items() if k.startswith(last)]


def _complete_workflows(incomplete: str) -> list[tuple[str, str]]:
    return [(k, getattr(v, "title", "") or k) for k, v in BUILTIN_WORKFLOWS.items() if k.startswith(incomplete)]


def _complete_langs(incomplete: str) -> list[str]:
    head, last = _split_last(incomplete)
    return [head + x for x in LANGS if x.startswith(last)]

app = typer.Typer(
    name="parsebench",
    help="Интерактивный и agent-native CLI для подбора и A/B-оценки моделей парсинга документов.",
    rich_markup_mode="rich",
    add_completion=True,
    context_settings=_CTX,
    epilog="Примеры:  [bold]parsebench[/] (Textual)  ·  [bold]parsebench recommend \"сканы на казахском\"[/]  ·  "
           "[bold]parsebench eval run docs/ -c ppocr5_cpu,paddle_bbox[/]  ·  автодополнение: [bold]parsebench --install-completion[/]",
)
model_app = typer.Typer(context_settings=_CTX, help="Каталог встроенных OCR/VLM комбинаций и параметров.", no_args_is_help=True)
workflow_app = typer.Typer(context_settings=_CTX, help="Готовые сценарии оценки (workflows).", no_args_is_help=True)
dataset_app = typer.Typer(context_settings=_CTX, help="Анализ PDF/фото и отбор самых сложных страниц.", no_args_is_help=True)
eval_app = typer.Typer(context_settings=_CTX, help="Запуск оценки комбинаций и генерация HTML A/B-арены.", no_args_is_help=True)
decide_app = typer.Typer(context_settings=_CTX, help="Decision-модели: разметка решений и бенч классификаторов (T3: роутинг OCR).", no_args_is_help=True)
pipeline_app = typer.Typer(context_settings=_CTX, help="Экспорт победителя в готовый Python-код для продакшена.", no_args_is_help=True)

app.add_typer(model_app, name="model", rich_help_panel=P_DATA)
app.add_typer(workflow_app, name="workflow", rich_help_panel=P_DATA)
app.add_typer(dataset_app, name="dataset", rich_help_panel=P_DATA)
app.add_typer(eval_app, name="eval", rich_help_panel=P_EVAL)
app.add_typer(pipeline_app, name="pipeline", rich_help_panel=P_EXPORT)
app.add_typer(decide_app, name="decide", rich_help_panel=P_LAB)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    classic: bool = typer.Option(False, "--classic", help="Открыть классический пошаговый мастер."),
    no_motion: bool = typer.Option(False, "--no-motion", help="Отключить анимацию стартового экрана."),
    version: bool = typer.Option(False, "--version", "-V", help="Показать версию и выйти.", is_eager=True),
    no_color: bool = typer.Option(False, "--no-color", help="Без цвета (также уважается переменная NO_COLOR)."),
) -> None:
    """Открывает Textual только при интерактивном вызове без подкоманд."""
    if no_color:
        import os

        os.environ["NO_COLOR"] = "1"  # подпроцессы моделей и второй консоли (stderr) тоже без цвета
        console.no_color = True
    if version:
        console.print(f"[bold {ORANGE}]parsebench[/] [bold {CREAM}]v{__version__}[/]")
        raise typer.Exit()
    if ctx.invoked_subcommand is not None:
        return
    if not _interactive():
        render_banner(compact=True)
        render_hardware_line(profile_hardware().model_dump())
        gap()
        command_hint("Неинтерактивный режим. Справка по командам:", "parsebench --help")
        return
    if classic:
        from parsebench.wizard import run_interactive_wizard

        try:
            run_interactive_wizard(
                hw=profile_hardware(), run_eval_fn=eval_run,
                export_fn=pipeline_export, doctor_fn=doctor,
            )
        except KeyboardInterrupt:
            gap()
            console.print(f"[{STONE}]Отменено пользователем.[/]")
        return
    _open_arena(None, no_motion)


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _open_arena(path: Path | None, no_motion: bool) -> None:
    # Keep imports lazy so JSON commands and shell completion avoid TUI startup.
    from parsebench.tui import Arena

    Arena(path, motion=not no_motion).run()


def _emit_json(data: Any) -> None:
    """Вывести чистый JSON в stdout без ANSI-кодов (режим для AI-агентов)."""
    sys.stdout.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


def _avg(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return round(sum(clean) / len(clean), 1) if clean else None


def _resolve_doc_path(path: Path | None, as_json: bool) -> Path:
    """Использовать переданный путь или открыть выбор через Finder/стрелки."""
    from parsebench.docinput import DocInputError, check_input, normalize_path

    if path is not None:
        try:
            return check_input(normalize_path(path))
        except DocInputError as e:
            fail(str(e), e.hint, as_json=as_json)
    if as_json or not sys.stdin.isatty():
        fail("Не указан документ.", "Передайте путь к PDF, картинке или папке: parsebench eval run ./docs", as_json=as_json)
    from parsebench.wizard import pick_document_interactive

    picked = pick_document_interactive()
    if picked is None:
        raise typer.Exit(0)
    return picked


def _inspect_or_fail(doc_path: Path, out: Path, sample: int, dpi: int, explicit: list[int] | None, as_json: bool,
                     max_side: int = 3200) -> list[PageMeta]:
    """Отбор страниц с понятной ошибкой вместо traceback (битый PDF, не картинка и т.п.)."""
    from parsebench.docinput import DocInputError

    try:
        return inspect_documents(doc_path, out, sample_pages=sample, dpi=dpi, explicit_pages=explicit, max_side=max_side)
    except DocInputError as e:
        fail(str(e), e.hint, as_json=as_json)
    except Exception as e:  # pypdfium2 / PIL: повреждённый или зашифрованный файл
        fail(f"Не удалось открыть документ: {type(e).__name__}: {e}",
             "Файл повреждён, защищён паролем или это не PDF/картинка. Попробуйте пересохранить его.", as_json=as_json)
    raise AssertionError("unreachable")


def _read_run_meta(work_dir: Path) -> dict:
    try:
        return json.loads((work_dir / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _rescore(rec: RunRecord, page: PageMeta, combo: ComboSpec, languages: list[str]) -> RunRecord:
    """Кэшируется распознанный текст, а не оценка: эталон и языки могли измениться после прогона."""
    from parsebench.metrics import evaluate_zero_label, score_against_gt

    scores = score_against_gt(rec.text, page.gt_text, languages) if page.gt_text else None
    if scores is None:
        scores = score_against_gt("", "", languages).model_copy(update={
            "composite": None, "one_minus_ned": None, "token_f1": None, "num_f1": None, "diacritic_f1": None})
    health = evaluate_zero_label(rec.text, page, languages,
                                 gen_tokens=rec.max_call_tokens if rec.max_call_tokens is not None else rec.gen_tokens,
                                 max_tokens=int(combo.knobs.get("max_tokens", 2600)))
    return rec.model_copy(update={"scores": scores, "health": health})


def pick_winner(rows: list[dict]) -> dict | None:
    """Победитель — лучший из прошедших все ограничения. Никто не прошёл — победителя нет."""
    return next((r for r in rows if r["passes_constraints"] and r["ok_pages"] > 0), None)


def _decision(rows: list[dict]) -> dict:
    w = pick_winner(rows)
    return {
        "winner": w["combo_id"] if w else None,
        "status": "ok" if w else "no_feasible_candidate",
        "rejected": {r["combo_id"]: r["violations"] for r in rows if r["violations"]},
    }


def _summarize_runs(
    work_dir: Path,
    max_latency: float | None = None,
    min_num_f1: float | None = None,
    languages: list[str] | None = None,
) -> tuple[list[dict], dict[str, ComboSpec], list[PageMeta], list[RunRecord]]:
    if languages is None and max_latency is None and min_num_f1 is None:  # report/export: те же ограничения, что при запуске
        saved = _read_run_meta(work_dir).get("settings", {})
        max_latency, min_num_f1 = saved.get("max_latency_s"), saved.get("min_num_f1")
    languages = languages or _read_run_meta(work_dir).get("settings", {}).get("languages") or ["ru", "kk"]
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
                rec = RunRecord.model_validate_json(rp.read_text(encoding="utf-8"))
                # A previous run in this directory may have used different inputs or knobs.
                if (rec.page_id != m.page_id or rec.page_sha256 != m.image_sha256
                        or rec.combo_id != c.id or rec.combo_hash.partition("-x")[0] != c.cache_hash()):
                    continue
                if rec.status == "ok":
                    rec = _rescore(rec, m, c, languages)
                records.append(rec)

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
                "violations": ["нет ни одной успешно обработанной страницы"],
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

        violations: list[str] = []
        if max_latency is not None and avg_t > max_latency:
            violations.append(f"время {avg_t:.1f} с/стр > лимита {max_latency:g} с")
        if min_num_f1 is not None:
            if num_f1 is None:
                violations.append(f"точность цифр не измерена (нет эталона), требуется ≥ {min_num_f1:g}%")
            elif num_f1 < min_num_f1:
                violations.append(f"цифры {num_f1:.1f}% < требуемых {min_num_f1:g}%")
        if len(ok_recs) < len(manifest):
            violations.append(f"сбой на {len(manifest) - len(ok_recs)} из {len(manifest)} стр.")
        passes = not violations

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
            "violations": violations,
        })

    def rank_key(row: dict) -> tuple:
        primary = row["composite"] if row["composite"] is not None else row["health"]
        return (1 if row["passes_constraints"] else 0, primary, -row["avg_time_s"])

    rows.sort(key=rank_key, reverse=True)
    return rows, combos, manifest, records


# ── Базовые команды: doctor, recommend, init ─────────────────────────────────

@app.command(rich_help_panel=P_START)
def tui(
    path: Path | None = typer.Argument(None, help="Документ, папка документов или папка прогона"),
    no_motion: bool = typer.Option(False, "--no-motion", help="Отключить анимацию, сохранить счётчики."),
) -> None:
    """Открыть интерактивную арену OCR в терминале."""
    if not _interactive():
        fail("Для арены нужен интерактивный терминал.", "Для скриптов используйте parsebench eval report --json.")
    _open_arena(path, no_motion)


@app.command(rich_help_panel=P_START)
def doctor(
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON для AI-агентов"),
) -> None:
    """Анализ компьютера (чип, RAM, GPU, диск), бэкендов и локального кэша моделей."""
    hw = profile_hardware()
    if as_json:
        _emit_json(hw.model_dump())
        return
    render_doctor_table(hw.model_dump())


@app.command(rich_help_panel=P_START)
def recommend(
    query: str = typer.Argument("", help="Задача своими словами, напр. 'сканы на казахском, до 10 сек'"),
    lang: str | None = typer.Option(None, "--lang", help="Языки документов через запятую: ru,kk,en,tr,uz", autocompletion=_complete_langs),
    docs: str | None = typer.Option(None, "--docs", help="forms (справки, договоры) | scanned | photo | financial | general"),
    priority: str | None = typer.Option(None, "--priority", help="fast | accuracy | balanced"),
    where: str | None = typer.Option(None, "--where", help="local (данные не уходят наружу) | cloud | any"),
    ram: float | None = typer.Option(None, "--ram", help="RAM целевой машины в GB (если не эта)"),
    max_latency: float | None = typer.Option(None, "--max-latency", help="Допустимо секунд на страницу"),
    pages: int | None = typer.Option(None, "--pages", help="Сколько страниц брать для оценки (1..16)"),
    intents_json: str | None = typer.Option(None, "--intents", help="Все параметры одним JSON (схема: parsebench recommend --schema)"),
    schema: bool = typer.Option(False, "--schema", help="Показать JSON-схему параметров и выйти"),
    no_model: bool = typer.Option(False, "--no-model", help="Разбирать текст только правилами, без локальной модели T1"),
    use_llm: bool = typer.Option(False, "--llm", help="Подключить мини-LLM советник (mlx_lm / API) поверх правил железа"),
    llm_model: str | None = typer.Option(None, "--llm-model", help="HF-модель для локального Decision LLM"),
    save: Path | None = typer.Option(None, "--save", "-o", help="Сохранить подобранную конфигурацию в YAML (напр. parsebench.yaml)"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON для AI-агентов"),
) -> None:
    """Подобрать модели и пайплайн под ПК и задачу: по тексту запроса и/или явным параметрам."""
    from parsebench.recommender import Intents

    if schema:
        _emit_json(Intents.model_json_schema())
        return
    try:
        base = json.loads(intents_json) if intents_json else {}
        if not isinstance(base, dict):
            raise ValueError("ожидался JSON-объект")
        explicit = Intents.model_validate(base)
    except (ValueError, json.JSONDecodeError) as e:
        fail(f"Некорректный --intents: {e}", "Схема: parsebench recommend --schema", as_json=as_json)
    flags = {
        "languages": [x.strip().lower() for x in lang.split(",") if x.strip()] if lang else None,
        "docs": docs, "priority": priority, "where": where, "ram_gb": ram,
        "max_latency_s": max_latency, "sample_pages": pages,
    }
    explicit = explicit.model_copy(update={k: v for k, v in flags.items() if v is not None})
    errs = explicit.validate_values()
    if errs:
        fail("Некорректные параметры: " + "; ".join(errs), "Схема: parsebench recommend --schema", as_json=as_json)

    hw = profile_hardware()
    plan = recommend_configuration(hw, query=query, use_llm=use_llm, llm_model=llm_model, explicit=explicit, use_model=not no_model)
    saved_path = save_plan_to_yaml(plan, save) if save else None

    if as_json:
        payload = {
            "hardware": hw.model_dump(),
            "recommendation": plan.model_dump(),
            "saved_yaml": str(saved_path.resolve()) if saved_path else None,
        }
        _emit_json(payload)
        return

    render_recommendation_panel(hw.model_dump(), plan)
    if saved_path:
        gap()
        item("+", f"Сохранено в [bold {CREAM}]{short_path(saved_path)}[/]")
        gap()
        command_hint("Запуск:", f"parsebench eval run --config {short_path(saved_path)}")
    elif plan.selected:
        combo_arg = ",".join(r.combo_id for r in plan.selected)
        gap()
        command_hint("Быстрый запуск:", f"parsebench eval run <документ> --combos {combo_arg} --lang {','.join(plan.languages)}")


@app.command(rich_help_panel=P_START)
def init(
    out: Path = typer.Option(Path("parsebench.yaml"), "--out", "-o", help="Путь к файлу конфигурации"),
    lang: str = typer.Option("ru,kk", "--lang", help="Целевые языки через запятую, напр. ru,kk"),
    combos: str = typer.Option("paddle_quad,qwen35_4b,gemma4_1120,granite_500m", "--combos", help="ID стартовых комбинаций"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Создать стартовый конфиг parsebench.yaml."""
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
    adapter: str | None = typer.Option(None, "--adapter", help="Фильтр: mlx_vlm, openai_compat, mock"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Показать встроенные комбинации OCR/VLM."""
    items = [c for c in BUILTIN_PRESETS.values() if not adapter or c.adapter == adapter]
    if as_json:
        from parsebench.recommender import MODEL_META

        _emit_json([{**c.model_dump(exclude_none=True), "passport": MODEL_META.get(c.id)} for c in items])
        return
    render_models_table(items)


@model_app.command("get")
def model_get(
    model_id: str = typer.Argument(..., help="ID пресета, напр. paddle_quad или gemma4_1120"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Показать полную схему и параметры одной комбинации."""
    if model_id not in BUILTIN_PRESETS:
        fail(f"Неизвестный пресет '{model_id}'.", "Список пресетов: parsebench model list", as_json=as_json)
    spec = BUILTIN_PRESETS[model_id]
    data = {**spec.model_dump(exclude_none=True), "cache_hash": spec.cache_hash()}
    if as_json:
        _emit_json(data)
    else:
        console.print_json(data=data)


# ── workflow list / get ──────────────────────────────────────────────────────

@workflow_app.command("list")
def workflow_list(
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Показать готовые сценарии оценки."""
    items = list(BUILTIN_WORKFLOWS.values())
    if as_json:
        _emit_json([w.model_dump() for w in items])
        return
    render_workflows_table(items)


@workflow_app.command("get")
def workflow_get(
    workflow_id: str = typer.Argument(..., help="ID сценария, напр. financial-ru-kk"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Показать параметры и матрицу моделей сценария."""
    if workflow_id not in BUILTIN_WORKFLOWS:
        fail(f"Неизвестный сценарий '{workflow_id}'.", "Список сценариев: parsebench workflow list", as_json=as_json)
    w = BUILTIN_WORKFLOWS[workflow_id]
    if as_json:
        _emit_json(w.model_dump())
    else:
        console.print_json(data=w.model_dump())


def _parse_pages(pages: str | None, doc_path: Path, as_json: bool) -> list[int] | None:
    """--pages: «13,52» или «all» (все страницы одного PDF). None — страницы отберёт сэмплер."""
    if not pages:
        return None
    if pages.strip().lower() == "all":
        if not doc_path.is_file() or doc_path.suffix.lower() != ".pdf":
            fail("Для --pages all нужен один PDF.", "Укажите файл PDF.", as_json=as_json)
        import pypdfium2 as pdfium

        try:
            with pdfium.PdfDocument(str(doc_path)) as pdf:
                return list(range(1, len(pdf) + 1))
        except Exception as exc:
            fail(f"Не удалось открыть PDF. {exc}", "Проверьте документ и защиту паролем.", as_json=as_json)
    try:
        return [int(x.strip()) for x in pages.split(",") if x.strip()]
    except ValueError:
        fail("Некорректный список страниц.", "Укажите --pages 1,3 или --pages all.", as_json=as_json)
    return None


# ── dataset inspect ──────────────────────────────────────────────────────────

@dataset_app.command("inspect")
def dataset_inspect(
    path: Path | None = typer.Argument(None, help="PDF, картинка или папка (если не указать — откроется выбор)", rich_help_panel=O_DOCS),
    out: Path = typer.Option(Path(".parsebench"), "--out", "-o", help="Рабочая папка результатов"),
    sample: int = typer.Option(6, "--sample", "-n", help="Сколько самых сложных страниц отобрать"),
    dpi: int = typer.Option(150, "--dpi", help="DPI рендеринга PDF (рекомендуется 150-200)"),
    pages: str | None = typer.Option(None, "--pages", help="Конкретные страницы (с 1), напр. 13,52,148, или all для всего PDF"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Проанализировать документы и отобрать самые сложные страницы."""
    doc_path = _resolve_doc_path(path, as_json=as_json)
    explicit = _parse_pages(pages, doc_path, as_json)
    if explicit is not None:
        sample = max(sample, len(explicit))
    manifest = _inspect_or_fail(doc_path, out, sample, dpi, explicit, as_json)
    if as_json:
        _emit_json({
            "work_dir": str(out.resolve()),
            "pages": [m.model_dump(exclude={"gt_text"}) for m in manifest],
        })
        return
    render_manifest_table(manifest, out)


# ── mark ─────────────────────────────────────────────────────────────────────

def _ndjson(data: Any) -> None:
    """Одна JSON-строка: `mark --json` сначала отдаёт адрес, потом итог (агент передаёт адрес человеку)."""
    sys.stdout.write(json.dumps(data, ensure_ascii=False) + "\n")
    sys.stdout.flush()


@app.command(rich_help_panel=P_DATA)
def mark(
    path: Path | None = typer.Argument(None, help="PDF или фото (если не указать — откроется выбор)"),
    no_open: bool = typer.Option(False, "--no-open", help="Не открывать браузер, только напечатать адрес"),
    timeout: float = typer.Option(30, "--timeout", help="Сколько минут ждать сохранения"),
    as_json: bool = typer.Option(False, "--json", help="JSON-строки для агентов: адрес, затем итог"),
) -> None:
    """Отметить страницы и области документа в браузере.

    Можно пропустить страницы, выделить нужную часть или скрыть шапку, печать, подпись.
    Разметка сохраняется рядом с документом (отчёт.pdf → отчёт.marks.json),
    eval run, dataset inspect и арена применяют её сами.

    Пример:  parsebench mark report.pdf
    """
    from parsebench.markserver import MarkSession
    from parsebench.marks import marks_path

    doc = _resolve_doc_path(path, as_json=as_json)
    if doc.is_dir():
        fail("Разметка делается для одного файла.", "Укажите PDF или фото: parsebench mark report.pdf", as_json=as_json)
    session = MarkSession(doc)
    try:
        url = session.start()
    except Exception as e:  # pypdfium2 / PIL / занятый порт
        session.stop()
        fail(f"Не удалось открыть документ для разметки: {e}",
             "Файл повреждён или защищён паролем. Попробуйте пересохранить его.", as_json=as_json)
    pages = "фото" if session.n_pages == 1 and doc.suffix.lower() != ".pdf" else f"{session.n_pages} стр."
    if as_json:
        _ndjson({"event": "ready", "url": url, "document": str(doc.resolve()), "pages": session.n_pages,
                 "marks_file": str(marks_path(doc).resolve())})
    else:
        heading(f"Разметка {doc.name}", pages)
        if session.warning:
            item("!", session.warning, AMBER)
        command_hint("Страница разметки (только на этом компьютере):", url)
        ui_out(f"[{STONE}]Отметьте страницы и области, затем нажмите «Сохранить». Ctrl+C — выйти без сохранения.[/]")
    if not no_open:
        try:
            from parsebench.outputs import open_url

            open_url(url)
        except OSError as e:
            if not as_json:
                item("!", str(e), AMBER)
    try:
        result = session.wait(timeout * 60)
    except KeyboardInterrupt:
        session.stop()
        if as_json:
            _ndjson({"event": "cancelled", "saved": False})
        else:
            gap()
            console.print(f"[{STONE}]Отменено. Разметка не изменена.[/]")
        raise typer.Exit(130)
    finally:
        session.stop()
    if result is None:
        fail(f"Время ожидания вышло ({timeout:g} мин). Разметка не изменена.",
             f'Запустите снова: parsebench mark "{doc.name}"', as_json=as_json, code=1)
    if not result.get("saved"):
        if as_json:
            _ndjson({"event": "cancelled", "saved": False})
        else:
            gap()
            item("·", "Разметка не изменена.", STONE)
        return
    if as_json:
        _ndjson({"event": "saved", **result})
        return
    gap()
    if result["cleared"]:
        item("+", "Разметка снята: документ снова распознаётся целиком.")
    else:
        item("+", f"Разметка сохранена: [bold {CREAM}]{short_path(result['marks_file'])}[/]  ·  {result['describe']}")
    gap()
    command_hint("Проверка с разметкой:", f'parsebench eval run "{short_path(doc)}"')


# ── eval run / report ────────────────────────────────────────────────────────

@eval_app.command("run")
def eval_run(
    path: Path | None = typer.Argument(None, help="PDF, картинка или папка (если не указать — откроется выбор)"),
    lang: str | None = typer.Option(None, "--lang", help="Целевые языки, напр. ru,kk", rich_help_panel=O_DOCS, autocompletion=_complete_langs),
    sample: int | None = typer.Option(None, "--sample", "-n", help="Число отбираемых страниц", rich_help_panel=O_DOCS),
    pages: str | None = typer.Option(None, "--pages", help="Страницы PDF, напр. 13,148 или all для всего PDF", rich_help_panel=O_DOCS),
    dpi: int | None = typer.Option(None, "--dpi", help="DPI рендеринга PDF [по умолчанию 150]", rich_help_panel=O_DOCS),
    workflow: str | None = typer.Option(None, "--workflow", "-w", help="Готовый сценарий (`parsebench workflow list`)", rich_help_panel=O_MODELS, autocompletion=_complete_workflows),
    combos: str | None = typer.Option(None, "--combos", "-c", help="ID комбинаций через запятую (Tab — подсказка)", rich_help_panel=O_MODELS, autocompletion=_complete_combos),
    config: Path | None = typer.Option(None, "--config", help="Путь к parsebench.yaml", rich_help_panel=O_MODELS),
    max_latency: float | None = typer.Option(None, "--max-latency", help="Лимит времени (с/стр)", rich_help_panel=O_LIMITS),
    min_num_f1: float | None = typer.Option(None, "--min-num-f1", help="Мин. точность цифр Num-F1 (%)", rich_help_panel=O_LIMITS),
    out: Path = typer.Option(Path(".parsebench"), "--out", "-o", help="Папка результатов", rich_help_panel=O_OUT),
    force: bool = typer.Option(False, "--force", help="Игнорировать кэш и пересчитать заново", rich_help_panel=O_OUT),
    open_report: bool = typer.Option(False, "--open", help="Открыть HTML A/B-арену в браузере", rich_help_panel=O_OUT),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON для агентов", rich_help_panel=O_OUT),
) -> None:
    """Прогнать комбинации в изолированных подпроцессах, посчитать метрики и собрать HTML-арену.

    Примеры:

      parsebench eval run docs/ -c ppocr5_cpu,paddle_bbox -n 8

      parsebench eval run report.pdf --pages 13,148 --lang ru,kk --max-latency 10
    """
    doc_path = _resolve_doc_path(path, as_json=as_json)
    out.mkdir(parents=True, exist_ok=True)
    wf = BUILTIN_WORKFLOWS.get(workflow) if workflow else None
    if workflow and wf is None:
        fail(f"Неизвестный сценарий '{workflow}'.", "Список сценариев: parsebench workflow list", as_json=as_json)

    cfg = None
    if config is not None:
        if not config.exists():
            fail(f"Конфиг не найден: {config}", "Создайте его: parsebench recommend \"...\" --save parsebench.yaml", as_json=as_json)
        import yaml

        from parsebench.schema import BenchConfig

        cfg = BenchConfig.model_validate(yaml.safe_load(config.read_text(encoding="utf-8")) or {})
    # Единый порядок: флаг → YAML → workflow → значение по умолчанию. Источник каждого поля пишем в run.json.
    settings: dict[str, Any] = {}
    sources: dict[str, str] = {}

    def pick(name: str, flag: Any, cfg_val: Any, wf_val: Any, default: Any) -> Any:
        for src, val in (("flag", flag), ("config", cfg_val), ("workflow", wf_val), ("default", default)):
            if val is not None:
                settings[name], sources[name] = val, src
                return val
        settings[name], sources[name] = None, "none"
        return None

    cfg_set = cfg.model_fields_set if cfg else set()
    langs = pick("languages", [x.strip() for x in lang.split(",") if x.strip()] if lang else None,
                 cfg.languages if cfg and "languages" in cfg_set else None, wf.languages if wf else None, ["ru", "kk"])
    n_sample = pick("sample_pages", sample, cfg.sample_pages if cfg and "sample_pages" in cfg_set else None,
                    wf.sample_pages if wf else None, 4)
    dpi = pick("dpi", dpi, cfg.dpi if cfg and "dpi" in cfg_set else None, None, 150)
    max_side = pick("max_side", None, cfg.max_side if cfg and "max_side" in cfg_set else None, None, 3200)
    max_latency = pick("max_latency_s", max_latency, cfg.max_latency_s if cfg else None, None, None)
    wf_f1 = (wf.recommended_constraints or {}).get("min_num_f1") if wf else None
    min_num_f1 = pick("min_num_f1", min_num_f1, cfg.min_num_f1 if cfg else None, wf_f1, None)
    combo_names = [x.strip() for x in combos.split(",") if x.strip()] if combos else (wf.combos if wf else (None if config else ["auto"]))
    if combo_names == ["auto"]:
        # Без -c берём то, что подбор считает рабочим на этом компьютере, а не фиксированный MLX-набор.
        from parsebench.recommender import Intents

        auto_plan = recommend_configuration(profile_hardware(), use_model=False,
                                            explicit=Intents(where="local", languages=langs, max_latency_s=max_latency))
        combo_names = [c.combo_id for c in auto_plan.selected] or ["ppocr5_cpu"]
    try:
        specs = resolve_combos(combo_names, config_path=config)
    except (ValueError, KeyError) as e:
        fail(f"Неизвестная комбинация: {e}", "Список: parsebench model list", as_json=as_json)
    explicit = _parse_pages(pages, doc_path, as_json)
    if pages and pages.strip().lower() == "all":
        n_sample = len(explicit or [])
        settings["sample_pages"], sources["sample_pages"] = n_sample, "flag"
    # Разметка рядом с документом (отчёт.marks.json): входит в ключ кэша страниц
    marks_fp = marks_fingerprint(doc_path)
    marks_used = marks_report(doc_path) if marks_fp else []
    if not as_json:
        parts = [f"языки {','.join(langs)}", f"страниц {n_sample}", f"DPI {dpi}"]
        if max_latency is not None:
            parts.append(f"лимит {max_latency:g} с/стр")
        if min_num_f1 is not None:
            parts.append(f"цифры ≥ {min_num_f1:g}%")
        out_line = " · ".join(parts)
        src_note = ", ".join(sorted({v for v in sources.values() if v not in ("default", "none")}))
        external = [c for c in specs if c.adapter == "openai_compat"]
        gap()
        for c in external:
            ui_out(f"[{AMBER}]! Страницы будут отправлены во внешний API: {c.base_url or 'api.openai.com'} ({c.id})[/]")
        ui_out(f"[{STONE}]План: {out_line}" + (f"  (из: {src_note})" if src_note else "") + "[/]")
        for m in marks_used:
            ui_out(f"[{STONE}]Разметка: {m['marks_file']} · {m['describe']}[/]")

    manifest_file = out / "manifest.json"
    source_meta_file = out / ".source_meta.json"
    desired_meta = {
        "source": str(doc_path.resolve()),
        "sample": n_sample,
        "pages": explicit,
        "dpi": dpi,
        "max_side": max_side,
        "references": reference_fingerprint(doc_path),
    }
    if marks_fp:  # без разметки ключ кэша прежний: старые прогоны не пересобираются
        desired_meta["marks"] = marks_fp
    same_source = False
    if manifest_file.exists() and source_meta_file.exists():
        try:
            same_source = json.loads(source_meta_file.read_text(encoding="utf-8")) == desired_meta
        except json.JSONDecodeError:
            same_source = False

    if force or not manifest_file.exists() or not same_source:
        if not as_json:
            step_header(1, 3, f"Отбор до {n_sample} самых сложных страниц из {doc_path.name}")
        manifest = _inspect_or_fail(doc_path, out, n_sample, dpi, explicit, as_json, max_side=max_side)
        source_meta_file.write_text(json.dumps(desired_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        manifest = [PageMeta.model_validate(m) for m in json.loads(manifest_file.read_text(encoding="utf-8"))]
        if not as_json:
            step_header(1, 3, f"Используем кэш страниц ({len(manifest)} стр. из {doc_path.name})")

    (out / "combos.json").write_text(
        "[\n" + ",\n".join(c.model_dump_json(indent=2) for c in specs) + "\n]\n",
        encoding="utf-8",
    )
    from parsebench.sampler import REF_NOTE_MARKED

    marked_refs = [m.page_id for m in manifest if REF_NOTE_MARKED in (m.notes or "")]
    if marked_refs and not as_json:
        ui_out(f"[{AMBER}]! На стр. {', '.join(marked_refs)} есть области и свой файл-эталон: эталон берётся целиком, "
               "оставьте в нём только размеченную часть, иначе балл занизится.[/]")

    if not as_json:
        step_header(2, 3, f"Прогон {len(specs)} моделей x {len(manifest)} стр. (изолированные процессы)")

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
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.Popen(
                [sys.executable, "-m", "parsebench.backends.worker", str(job_file)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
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
                    render_worker_line(line)
            proc.wait()
        finally:
            job_file.unlink(missing_ok=True)

    summary = _summarize_runs(out, max_latency=max_latency, min_num_f1=min_num_f1, languages=langs)
    rows = summary[0]
    decision = _decision(rows)
    (out / "run.json").write_text(json.dumps({
        "source": str(doc_path.resolve()),
        "settings": settings,
        "sources": sources,
        "combos": [c.id for c in specs],
        "decision": decision,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    from parsebench.reporter import build_html_report

    html_path = build_html_report(out, out / "report.html", summary=summary)

    if as_json:
        _emit_json({
            "work_dir": str(out.resolve()),
            "report_html": str(html_path.resolve()),
            "winner": pick_winner(rows),
            "decision": decision,
            "settings": settings,
            "reference": reference_summary(out),
            "marks": marks_used,
            "leaderboard": rows,
        })
        return

    step_header(3, 3, "Подсчёт метрик, детектор аномалий и HTML A/B-арена готовы")
    render_leaderboard(rows, out)
    render_arena_footer(html_path)
    if open_report:
        webbrowser.open(html_path.resolve().as_uri())


@eval_app.command("report")
def eval_report(
    work_dir: Path = typer.Argument(Path(".parsebench"), help="Папка прогона с manifest.json и runs/"),
    out_html: Path | None = typer.Option(None, "--html", help="Путь сохранения HTML-отчёта"),
    open_browser: bool = typer.Option(False, "--open", help="Открыть report.html в браузере"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Пересобрать таблицу лидерборда и HTML A/B-арену из кэша."""
    if not (work_dir / "manifest.json").exists():
        fail(f"В папке {work_dir} нет результатов прогонов.", "Сначала запустите: parsebench eval run <документ>", as_json=as_json)
    summary = _summarize_runs(work_dir)
    rows = summary[0]
    from parsebench.reporter import build_html_report

    target = out_html or (work_dir / "report.html")
    html_path = build_html_report(work_dir, target, summary=summary)
    if as_json:
        _emit_json({"work_dir": str(work_dir.resolve()), "report_html": str(html_path.resolve()), "winner": pick_winner(rows),
                    "decision": _decision(rows), "leaderboard": rows})
        return
    render_leaderboard(rows, work_dir)
    render_arena_footer(html_path)
    if open_browser:
        webbrowser.open(html_path.resolve().as_uri())


# ── pipeline export ──────────────────────────────────────────────────────────

@pipeline_app.command("export")
def pipeline_export(
    work_dir: Path = typer.Argument(Path(".parsebench"), help="Папка с результатами оценки"),
    combo_id: str | None = typer.Option(None, "--combo", help="Конкретный ID комбинации для экспорта"),
    winner: bool = typer.Option(True, "--winner/--no-winner", help="Экспортировать победителя"),
    out: Path = typer.Option(Path("./ocr_service"), "--out", "-o", help="Целевая папка для кода"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Экспортировать победившую комбинацию в чистый standalone Python-код."""
    if not (work_dir / "manifest.json").exists():
        fail(f"В папке {work_dir} нет результатов прогонов.", "Сначала запустите: parsebench eval run <документ>", as_json=as_json)
    rows, combos_map, _, _ = _summarize_runs(work_dir)
    if not rows:
        fail(f"В папке {work_dir} нет результатов прогонов.", "Сначала запустите: parsebench eval run <документ>", as_json=as_json)

    if combo_id:
        if combo_id not in combos_map:
            fail(f"Комбинация '{combo_id}' не найдена.", f"Доступны: {', '.join(combos_map)}", as_json=as_json)
        chosen_row = next(r for r in rows if r["combo_id"] == combo_id)
    elif winner:
        chosen_row = pick_winner(rows)
        if chosen_row is None:
            rejected = "; ".join(f"{r['combo_id']}: {', '.join(r['violations'])}" for r in rows[:3])
            fail("Ни одна комбинация не прошла ограничения прогона — экспортировать нечего.",
                 f"{rejected}. Если всё равно нужен код, выберите явно: --combo <id>", as_json=as_json)
    else:
        fail("Не выбрана комбинация для экспорта.", "Укажите --winner или --combo <id>", as_json=as_json)

    spec = combos_map[chosen_row["combo_id"]]
    run_settings = _read_run_meta(work_dir).get("settings", {})
    files = export_pipeline(spec, out, metrics_summary=chosen_row, dpi=int(run_settings.get("dpi") or 150),
                            max_side=int(run_settings.get("max_side") or 3200))
    if as_json:
        _emit_json({
            "combo": spec.model_dump(exclude_none=True),
            "metrics": chosen_row,
            "files": [str(f.resolve()) for f in files],
        })
        return
    render_export_panel(spec.label, spec.id, files, out)


# ── decide ───────────────────────────────────────────────────────────────────

@decide_app.command("label")
def decide_label(
    work_dirs: list[Path] = typer.Argument(..., help="Одна или несколько папок прогонов (manifest.json + runs/)"),
    out: Path = typer.Option(Path("labels_t3.jsonl"), "--out", "-o", help="Куда сохранить labels.jsonl"),
    max_chars: int = typer.Option(3000, "--max-chars", help="Сколько символов OCR-текста класть в пример"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Черновая разметка T3 (accept / retry / raise_tokens / human_review / unsure) по правилам протокола."""
    from parsebench.decide import build_t3_labels, write_jsonl

    missing = [str(d) for d in work_dirs if not (d / "runs").is_dir()]
    if missing:
        fail(f"Нет папки runs/ в: {', '.join(missing)}", "Сначала запустите: parsebench eval run <документ>", as_json=as_json)
    rows = build_t3_labels(work_dirs, max_text_chars=max_chars)
    if not rows:
        fail("Не найдено ни одного RunRecord.", "Проверьте, что eval run завершился.", as_json=as_json)
    write_jsonl(out, rows)
    if as_json:
        from collections import Counter
        _emit_json({"out": str(out.resolve()), "n": len(rows), "labels": dict(Counter(r["gold"][0] for r in rows)), "langs": dict(Counter(r["lang"] for r in rows))})
        return
    render_decide_labels(rows, out)


@decide_app.command("bench")
def decide_bench(
    labels: Path = typer.Argument(..., help="labels.jsonl (из decide label или своя разметка)"),
    models: list[str] = typer.Option(["rules"], "--model", "-m", help="rules | mlx:<hf_repo> | decider:<hf_repo> | openai:<model>@<base_url>; можно несколько"),
    abstain_below: float | None = typer.Option(None, "--abstain-below", help="Если max p ниже порога — ответ unsure"),
    verified_only: bool = typer.Option(False, "--verified-only", help="Только примеры с verified=true"),
    limit: int | None = typer.Option(None, "--limit", help="Взять первые N примеров"),
    api_key_env: str = typer.Option("OPENAI_API_KEY", "--api-key-env", help="Переменная с ключом для openai:"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Сохранить результаты с предсказаниями в JSON"),
    as_json: bool = typer.Option(False, "--json", help="Чистый JSON"),
) -> None:
    """Сравнить decision-модели: accuracy, macro-F1, ECE, Brier, Decision Score, отказы, латентность, срезы ru/kk/en."""
    from parsebench.decide import read_jsonl, run_bench

    if not labels.exists():
        fail(f"Файл {labels} не найден.", "Создайте его: parsebench decide label <папка прогона>", as_json=as_json)
    examples = read_jsonl(labels)
    if verified_only:
        examples = [e for e in examples if e.get("verified")]
    if limit:
        examples = examples[:limit]
    if not examples:
        fail("Нет примеров для бенча.", "Уберите --verified-only или разметьте примеры.", as_json=as_json)
    n_verified = sum(1 for e in examples if e.get("verified"))
    results = []
    for spec in models:
        if not as_json:
            gap()
            item(">", f"{spec} · примеров: {len(examples)}", AMBER, indent=0)
        try:
            if as_json:
                res = run_bench(examples, spec, abstain_below, os.environ.get(api_key_env))
            else:
                with console.status(f"  {spec}", spinner="dots") as st:
                    res = run_bench(examples, spec, abstain_below, os.environ.get(api_key_env),
                                    on_progress=lambda i, n: st.update(f"  {spec}  {i}/{n}"))
        except ValueError as e:
            fail(str(e), as_json=as_json)
        except ImportError as e:
            fail(f"Не хватает зависимости для {spec}: {e.name}", "Установите: uv pip install mlx-lm  (или httpx для openai:)", as_json=as_json)
        results.append(res)
    payload = {"labels": str(labels.resolve()), "n": len(examples), "n_verified": n_verified, "results": results}
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if as_json:
        # предсказания по примерам — только в файле --out, в stdout сводка
        _emit_json({**payload, "results": [{k: v for k, v in r.items() if k != "predictions"} for r in results]})
        return
    render_decide_bench(results, len(examples), n_verified)
    if out:
        gap()
        item("+", f"Предсказания: {short_path(out)}")


if __name__ == "__main__":
    app()
