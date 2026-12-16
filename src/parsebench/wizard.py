"""Интерактивный русскоязычный мастер CLI: выбор PDF через Finder/стрелки, подбор под ПК и конструктор конфига."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Any

import questionary
from questionary import Choice, Style

from parsebench.docinput import CONVERTIBLE_EXTS, DOC_EXTS, DocInputError, check_input, describe, is_work_dir, normalize_path
from parsebench.hardware import HardwareProfile
from parsebench.presets import BUILTIN_PRESETS, GENERAL_PROMPT
from parsebench.recommender import RecommendationPlan, recommend_configuration, save_plan_to_yaml
from parsebench.schema import ComboSpec
from parsebench.ui import (
    AMBER,
    CREAM,
    MINT,
    ORANGE,
    STONE,
    command_hint,
    gap,
    item,
    out,
    render_banner,
    render_hardware_line,
    render_models_table,
    render_recommendation_panel,
    render_workflows_table,
)
from parsebench.workflows import BUILTIN_WORKFLOWS

DOC_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".heic", ".heif"}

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


class _Prompts:
    """Обёртка над questionary: перед каждым вопросом ровно одна пустая строка (общее правило отступов)."""

    _ASKING = {"select", "text", "confirm", "checkbox", "path"}

    def __getattr__(self, name: str) -> Any:
        fn = getattr(questionary, name)
        if name not in self._ASKING:
            return fn

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            gap()
            return fn(*args, **kwargs)

        return wrapped


q = _Prompts()


def discover_documents(cwd: Path, max_depth: int = 3, limit: int = 18) -> list[Path]:
    """Быстро найти PDF и картинки в текущей папке и ближайших подпапках."""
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
            elif p.is_dir() and depth < max_depth and not is_work_dir(p):
                walk(p, depth + 1)

    walk(cwd, 0)
    # Сначала свежие: обычно человек только что положил документ рядом
    return sorted(found, key=lambda p: -p.stat().st_mtime)


def discover_folders(cwd: Path, limit: int = 4) -> list[Path]:
    """Подпапки первого уровня, в которых есть документы: их можно оценить целиком."""
    out: list[Path] = []
    try:
        dirs = sorted((p for p in cwd.iterdir() if p.is_dir()), key=lambda p: -p.stat().st_mtime)
    except PermissionError:
        return out
    for d in dirs:
        if d.name.startswith(".") or d.name in {"node_modules", "__pycache__", "venv"} or is_work_dir(d):
            continue
        if any(f.suffix.lower() in DOC_EXTS for f in d.iterdir() if f.is_file()):
            out.append(d)
            if len(out) >= limit:
                break
    return out


def pick_via_macos_finder() -> Path | None:
    """Открыть нативное окно macOS Finder поверх терминала для выбора PDF или картинки."""
    script = (
        'activate\n'
        'set f to choose file with prompt "Выберите PDF или картинку для parsebench" '
        'of type {"pdf", "png", "jpg", "jpeg", "webp", "tiff"}\n'
        'POSIX path of f'
    )
    res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        return Path(res.stdout.strip())
    return None


def browse_directory_interactive(start_dir: Path) -> Path | None:
    """Навигация по папкам и документам стрелками прямо в терминале."""
    cur = start_dir.resolve()
    while True:
        choices: list[Choice] = [
            Choice(title=f"[Взять всю эту папку: {cur.name}/]", value=("USE_DIR", cur)),
        ]
        if cur.parent != cur:
            choices.append(Choice(title="../  (на уровень выше)", value=("UP", cur.parent)))

        try:
            entries = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            entries = []

        for p in entries:
            if p.name.startswith(".") or p.name in {"node_modules", "__pycache__", "venv"}:
                continue
            if p.is_dir():
                choices.append(Choice(title=f"[папка]  {p.name}/", value=("DIR", p)))
            elif p.suffix.lower() in DOC_EXTS:
                choices.append(Choice(title=f"[файл]   {p.name}  ({describe(p)})", value=("FILE", p)))

        choices.append(Choice(title="Отмена", value=("CANCEL", None)))
        picked = q.select(
            f"Обзор ({cur}):",
            choices=choices,
            style=WIZARD_STYLE,
            use_shortcuts=False,
            instruction="(стрелки вверх/вниз, Enter)",
        ).ask()
        if not picked or picked[0] == "CANCEL":
            return None
        kind, val = picked
        if kind in ("FILE", "USE_DIR"):
            return val
        cur = val


def _short(name: str, width: int = 34) -> str:
    """Длинные имена сокращаем посередине, чтобы строка выбора помещалась в 80 колонок."""
    return name if len(name) <= width else name[: width // 2 - 1] + "…" + name[-(width // 2):]


def _doc_path_filter(path: str) -> bool:
    """Tab-подсказка пути: только папки и поддерживаемые документы, без скрытых файлов."""
    p = Path(path)
    if p.name.startswith("."):
        return False
    return p.is_dir() or p.suffix.lower() in DOC_EXTS | CONVERTIBLE_EXTS


def pick_document_interactive(cwd: Path | None = None) -> Path | None:
    """Выбрать PDF, картинку или папку без ручного ввода пути."""
    base = (cwd or Path.cwd()).resolve()
    nearby = discover_documents(base)
    choices: list[Choice] = []

    if platform.system() == "Darwin":
        choices.append(Choice(title="[Finder]  Выбрать PDF или картинку через macOS Finder...", value=("FINDER", None)))
    choices.append(Choice(title="[Папки]   Открыть браузер папок стрелками...", value=("BROWSE", base)))

    folders = discover_folders(base)
    if nearby:
        choices.append(q.Separator(f"--- Документы рядом (сначала свежие): {len(nearby)} ---"))
        for p in nearby:
            try:
                rel = p.relative_to(base)
            except ValueError:
                rel = p
            choices.append(Choice(title=f"{_short(str(rel))}  {describe(p)}", value=("PATH", p)))
    if folders:
        choices.append(q.Separator("--- Целая папка ---"))
        for d in folders:
            choices.append(Choice(title=f"{_short(d.name)}/  {describe(d)}", value=("PATH", d)))

    choices.append(q.Separator("--- Другое ---"))
    choices.append(Choice(title="[Ввести]  Вставить путь вручную (с автодополнением)", value=("MANUAL", None)))
    choices.append(Choice(title="Назад", value=("EXIT", None)))

    ans = q.select(
        "Какой PDF, картинку или папку оцениваем?",
        choices=choices,
        style=WIZARD_STYLE,
        instruction="(стрелки, Enter)",
    ).ask()
    if not ans or ans[0] == "EXIT":
        return None
    kind, val = ans
    if kind == "PATH":
        return val
    if kind == "FINDER":
        picked = pick_via_macos_finder()
        if picked is None:
            gap()
            out(f"[{STONE}]Выбор в Finder отменён.[/]")
        return picked
    if kind == "BROWSE":
        return browse_directory_interactive(base)
    if kind == "MANUAL":
        while True:
            raw = q.path(
                "Путь к PDF / картинке / папке (Tab — подсказка, можно перетащить файл в окно):",
                style=WIZARD_STYLE,
                file_filter=_doc_path_filter,
            ).ask()
            if not raw:
                return None
            try:
                return check_input(normalize_path(raw)).resolve()
            except DocInputError as e:
                gap()
                out(f"[{STONE}]{e}. {e.hint or ''}[/]")
    return None


def _prompt_custom_combo() -> ComboSpec | None:
    """Конструктор собственной модели (HF MLX или OpenAI-compatible Vision API)."""
    adapter = q.select(
        "Какой тип своей модели добавить?",
        choices=[
            Choice("Локальная MLX-модель с Hugging Face (Apple Silicon)", value="mlx_vlm"),
            Choice("OpenAI-совместимый Vision API (vLLM / OpenRouter / OpenAI)", value="openai_compat"),
            Choice("Отмена", value="cancel"),
        ],
        style=WIZARD_STYLE,
        instruction="(стрелки, Enter)",
    ).ask()
    if not adapter or adapter == "cancel":
        return None

    default_model = "mlx-community/Qwen3.5-4B-MLX-4bit" if adapter == "mlx_vlm" else "gpt-4o-mini"
    model_id = q.text(
        "ID модели (HF repo или имя модели API):",
        default=default_model,
        style=WIZARD_STYLE,
    ).ask()
    if not model_id:
        return None

    base_url: str | None = None
    api_key_env: str | None = None
    if adapter == "openai_compat":
        base_url = q.text(
            "Base URL API (например http://localhost:8000/v1 или https://openrouter.ai/api/v1):",
            default="https://openrouter.ai/api/v1",
            style=WIZARD_STYLE,
        ).ask() or None
        api_key_env = q.text(
            "Имя переменной окружения с API-ключом:",
            default="OPENROUTER_API_KEY" if (base_url and "openrouter" in base_url) else "OPENAI_API_KEY",
            style=WIZARD_STYLE,
        ).ask() or None

    dla = q.select(
        "Использовать разметку страницы (DLA)?",
        choices=[
            Choice("Без DLA (целая страница -> VLM)", value="none"),
            Choice("PP-DocLayoutV4 (разбить страницу на блоки)", value="ppv4"),
        ],
        style=WIZARD_STYLE,
        instruction="(стрелки, Enter)",
    ).ask() or "none"

    rectify = "none"
    if dla != "none":
        rectify = q.select(
            "Способ вырезания блоков:",
            choices=[
                Choice("Quad Homography (выпрямляет кривые фото и сканы)", value="quad"),
                Choice("Обычный BBox (прямоугольник)", value="bbox"),
            ],
            style=WIZARD_STYLE,
            instruction="(стрелки, Enter)",
        ).ask() or "quad"

    knobs: dict[str, Any] = {"max_side": 1500, "max_tokens": 2600, "prompt": GENERAL_PROMPT}
    vis_tok = q.text(
        "Опционально: max_soft_tokens (например 1120 для Gemma 4, или Enter пропустить):",
        default="",
        style=WIZARD_STYLE,
    ).ask()
    if vis_tok and vis_tok.strip().isdigit():
        knobs["max_soft_tokens"] = int(vis_tok.strip())

    slug_base = "".join(ch if ch.isalnum() else "_" for ch in model_id.split("/")[-1].lower()).strip("_")[:18] or "custom"
    combo_id = f"custom_{slug_base}"
    label = q.text(
        "Короткое название для таблицы:",
        default=model_id.split("/")[-1][:28],
        style=WIZARD_STYLE,
    ).ask() or combo_id

    return ComboSpec(
        id=combo_id,
        label=label,
        dla=dla,  # type: ignore[arg-type]
        rectify=rectify,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        model_id=model_id.strip(),
        base_url=base_url,
        api_key_env=api_key_env,
        knobs=knobs,
    )


def _run_after_document_pick(
    run_eval_fn: Any,
    export_fn: Any,
    workflow_id: str | None,
    combo_csv: str | None,
    config_path: Path | None,
    lang_choice: str,
    sample_choice: int,
    dpi: int = 150,
    max_latency: float | None = None,
    min_num_f1: float | None = None,
) -> None:
    doc_path = pick_document_interactive()
    if doc_path is None:
        return

    open_html = q.confirm(
        "Открыть интерактивную HTML A/B-арену в браузере после завершения?",
        default=True,
        style=WIZARD_STYLE,
    ).ask()

    safe_slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in doc_path.stem)[:36].strip("_") or "run"
    out_dir = Path(".parsebench") / safe_slug
    run_eval_fn(
        path=doc_path,
        workflow=workflow_id,
        combos=combo_csv,
        config=config_path,
        out=out_dir,
        lang=lang_choice,
        sample=sample_choice,
        pages=None,
        dpi=dpi,
        max_latency=max_latency,
        min_num_f1=min_num_f1,
        force=False,
        open_report=bool(open_html),
        as_json=False,
    )

    if q.confirm(
        "Экспортировать победившую комбинацию в готовый Python-код (./ocr_service)?",
        default=True,
        style=WIZARD_STYLE,
    ).ask():
        export_fn(work_dir=out_dir, combo_id=None, winner=True, out=Path("./ocr_service"), as_json=False)


def _wizard_recommend_flow(hw: HardwareProfile, run_eval_fn: Any, export_fn: Any) -> None:
    """Умный подбор моделей под ПК + текстовое описание задачи + опциональная кастом-модель."""
    gap()
    out(f"[{STONE}]Пример: «сканы накладных на казахском с телефона, быстрее 10 сек»[/]")
    out(f"[{STONE}]Пустой Enter — подберу набор автоматически под {hw.chip}.[/]")

    user_query = q.text(
        "Опишите задачу своими словами (опционально):",
        default="",
        style=WIZARD_STYLE,
    ).ask()
    if user_query is None:
        return

    # Запрос разбирает локальная модель T1 + правила: оффлайн, < 1 мс. Мини-LLM — только флагом `recommend --llm`.
    plan: RecommendationPlan = recommend_configuration(hw, query=user_query)

    while True:
        render_recommendation_panel(hw.model_dump(), plan)
        next_step = q.select(
            "Что делаем с этой конфигурацией?",
            choices=[
                Choice("Запустить набор на моих PDF / фото", value="run"),
                Choice("Добавить свою модель (HF или API) в набор", value="add_custom"),
                Choice("Сохранить конфигурацию в parsebench.yaml", value="save"),
                Choice("Ввести другой запрос", value="retry"),
                Choice("Назад в главное меню", value="back"),
            ],
            style=WIZARD_STYLE,
            instruction="(стрелки, Enter)",
        ).ask()

        if not next_step or next_step == "back":
            return
        if next_step == "retry":
            _wizard_recommend_flow(hw, run_eval_fn, export_fn)
            return
        if next_step == "add_custom":
            custom = _prompt_custom_combo()
            if custom:
                plan.custom_combos.append(custom)
            continue
        if next_step == "save":
            cfg_name = q.text("Куда сохранить YAML?", default="parsebench.yaml", style=WIZARD_STYLE).ask()
            if cfg_name:
                saved = save_plan_to_yaml(plan, Path(cfg_name))
                gap()
                item("+", f"Конфигурация сохранена в [bold {CREAM}]{saved}[/]")
                gap()
                command_hint("Запуск:", f"parsebench eval run <документ> --config {saved}")
            return
        if next_step == "run" and not plan.selected and not plan.custom_combos:
            gap()
            out(f"[{STONE}]Запускать нечего: на этом ПК нет подходящих моделей (см. заметки выше).[/]")
            return
        if next_step == "run":
            cfg_path: Path | None = None
            combo_csv: str | None = None
            if plan.custom_combos:
                cfg_path = save_plan_to_yaml(plan, Path(".parsebench_auto.yaml"))
            else:
                combo_csv = ",".join(r.combo_id for r in plan.selected)
            _run_after_document_pick(
                run_eval_fn=run_eval_fn,
                export_fn=export_fn,
                workflow_id=None,
                combo_csv=combo_csv,
                config_path=cfg_path,
                lang_choice=",".join(plan.languages),
                sample_choice=plan.sample_pages,
                dpi=plan.dpi,
                max_latency=plan.max_latency_s,
                min_num_f1=plan.min_num_f1,
            )
            return


def _wizard_manual_config_flow(hw: HardwareProfile, run_eval_fn: Any, export_fn: Any) -> None:
    """Опциональный режим: пользователь сам собирает свою конфигурацию с нуля."""
    has_mlx = hw.backends.get("mlx", False)
    cb_choices = [
        Choice(
            title=f"{c.label}  [{c.dla}/{c.rectify}]",
            value=c.id,
            checked=(c.id in ("paddle_quad", "qwen35_4b") if has_mlx else c.id.startswith("mock_")),
        )
        for c in BUILTIN_PRESETS.values()
        if not c.id.startswith("mock_") or not has_mlx
    ]
    picked_ids = q.checkbox(
        "Отметьте встроенные модели (Пробел — выбрать, Enter — дальше):",
        choices=cb_choices,
        style=WIZARD_STYLE,
    ).ask()
    if picked_ids is None:
        return

    custom_list: list[ComboSpec] = []
    while q.confirm("Добавить свою кастомную модель (с Hugging Face или API)?", default=(len(picked_ids) == 0), style=WIZARD_STYLE).ask():
        c = _prompt_custom_combo()
        if c:
            custom_list.append(c)

    if not picked_ids and not custom_list:
        gap()
        out(f"[{STONE}]Не выбрано ни одной модели.[/]")
        return

    lang_choice = q.select(
        "Языки документов:",
        choices=[
            Choice("Русский + Казахский (ru, kk)", value="ru,kk"),
            Choice("Русский + Английский (ru, en)", value="ru,en"),
            Choice("Только английский (en)", value="en"),
            Choice("Турецкий (tr)", value="tr"),
            Choice("Узбекский кириллица (uz)", value="uz"),
        ],
        style=WIZARD_STYLE,
        instruction="(стрелки, Enter)",
    ).ask() or "ru,kk"

    sample_choice = q.select(
        "Сколько самых сложных страниц тестировать?",
        choices=[
            Choice("Быстро: 2 страницы (рекомендуется для старта)", value=2),
            Choice("Баланс: 4 страницы", value=4),
            Choice("Подробно: 8 страниц", value=8),
        ],
        style=WIZARD_STYLE,
        instruction="(стрелки, Enter)",
    ).ask() or 2

    plan = recommend_configuration(hw, query="")
    plan.engine = "manual-configurator"
    plan.languages = [x.strip() for x in lang_choice.split(",") if x.strip()]
    plan.sample_pages = sample_choice
    plan.selected = [r for r in plan.selected if r.combo_id in picked_ids]
    # добавим те встроенные, которых не было в дефолтном selected
    existing = {r.combo_id for r in plan.selected}
    for pid in picked_ids:
        if pid not in existing and pid in BUILTIN_PRESETS:
            spec = BUILTIN_PRESETS[pid]
            from parsebench.recommender import MODEL_META, ComboRecommendation

            meta = MODEL_META.get(pid, {"est_ram_gb": 1.0, "est_sec_page": 10.0, "role_ru": spec.label})
            plan.selected.append(
                ComboRecommendation(
                    combo_id=pid,
                    label=spec.label,
                    est_ram_gb=meta["est_ram_gb"],
                    est_sec_page=meta["est_sec_page"],
                    cached=pid in hw.cached_presets,
                    reason_ru=meta["role_ru"],
                )
            )
    plan.custom_combos = custom_list

    cfg_path = save_plan_to_yaml(plan, Path("parsebench.yaml"))
    gap()
    item("+", f"Конфигурация сохранена в [bold {CREAM}]{cfg_path}[/]")

    if q.confirm("Запустить оценку по этой конфигурации прямо сейчас?", default=True, style=WIZARD_STYLE).ask():
        _run_after_document_pick(
            run_eval_fn=run_eval_fn,
            export_fn=export_fn,
            workflow_id=None,
            combo_csv=None,
            config_path=cfg_path,
            lang_choice=lang_choice,
            sample_choice=sample_choice,
        )


def run_interactive_wizard(
    hw: HardwareProfile,
    run_eval_fn: Any,
    export_fn: Any,
    doctor_fn: Any,
) -> None:
    """Главное русскоязычное интерактивное меню при запуске `parsebench` без аргументов."""
    render_banner(compact=False)
    render_hardware_line(hw.model_dump())

    # Главное меню повторяется, пока пользователь не выберет «Выход»
    while True:
        action = q.select(
            "Что делаем?",
            choices=[
                Choice("Подобрать модели под мой ПК и задачу", value="recommend"),
                Choice("Запустить оценку OCR/VLM на моих PDF или фото", value="eval"),
                Choice("Собрать конфигурацию вручную (своя модель -> YAML)", value="manual"),
                Choice("Проверить компьютер, RAM, GPU и кэш (doctor)", value="doctor"),
                Choice("Каталог моделей и сценариев", value="catalog"),
                Choice("Выход", value="exit"),
            ],
            style=WIZARD_STYLE,
            instruction="(стрелки, Enter)",
        ).ask()

        if not action or action == "exit":
            return
        if action == "recommend":
            _wizard_recommend_flow(hw, run_eval_fn, export_fn)
        elif action == "manual":
            _wizard_manual_config_flow(hw, run_eval_fn, export_fn)
        elif action == "doctor":
            doctor_fn(as_json=False)
        elif action == "catalog":
            render_workflows_table(list(BUILTIN_WORKFLOWS.values()))
            render_models_table(list(BUILTIN_PRESETS.values()))
        else:
            _wizard_eval_flow(hw, run_eval_fn, export_fn)


def _wizard_eval_flow(hw: HardwareProfile, run_eval_fn: Any, export_fn: Any) -> None:
    """Быстрый запуск оценки: выбор сценария или галочек + выбор PDF."""
    wf_choices = [
        Choice(title=f"{w.name}  ({', '.join(w.combos)})", value=("WF", w.id))
        for w in BUILTIN_WORKFLOWS.values()
    ]
    wf_choices.append(Choice(title="Выбрать модели вручную галочками [Пробел]...", value=("CUSTOM", None)))
    wf_pick = q.select(
        "Выберите набор моделей для сравнения:",
        choices=wf_choices,
        style=WIZARD_STYLE,
        instruction="(стрелки, Enter)",
    ).ask()
    if not wf_pick:
        return

    workflow_id: str | None = None
    combo_csv: str | None = None
    if wf_pick[0] == "WF":
        workflow_id = wf_pick[1]
    else:
        has_mlx = hw.backends.get("mlx", False)
        cb_choices = [
            Choice(
                title=f"{c.label}  [{c.dla}/{c.rectify}]",
                value=c.id,
                checked=(c.id in ("paddle_quad", "qwen35_4b") if has_mlx else c.id.startswith("mock_")),
            )
            for c in BUILTIN_PRESETS.values()
        ]
        picked_ids = q.checkbox(
            "Выберите модели (Пробел — отметить, Enter — подтвердить):",
            choices=cb_choices,
            style=WIZARD_STYLE,
        ).ask()
        if not picked_ids:
            gap()
            out(f"[{STONE}]Модели не выбраны.[/]")
            return
        combo_csv = ",".join(picked_ids)

    lang_choice = q.select(
        "Языки документов:",
        choices=[
            Choice("Русский + Казахский (ru, kk)", value="ru,kk"),
            Choice("Русский + Английский (ru, en)", value="ru,en"),
            Choice("Только английский (en)", value="en"),
            Choice("Турецкий (tr)", value="tr"),
            Choice("Узбекский кириллица (uz)", value="uz"),
        ],
        style=WIZARD_STYLE,
        instruction="(стрелки, Enter)",
    ).ask() or "ru,kk"

    sample_choice = q.select(
        "Сколько самых сложных страниц оценить?",
        choices=[
            Choice("Быстро: 2 страницы (для первого запуска)", value=2),
            Choice("Баланс: 4 страницы", value=4),
            Choice("Подробно: 8 страниц", value=8),
        ],
        style=WIZARD_STYLE,
        instruction="(стрелки, Enter)",
    ).ask() or 2

    _run_after_document_pick(
        run_eval_fn=run_eval_fn,
        export_fn=export_fn,
        workflow_id=workflow_id,
        combo_csv=combo_csv,
        config_path=None,
        lang_choice=lang_choice,
        sample_choice=sample_choice,
    )
