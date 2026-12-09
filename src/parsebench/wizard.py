"""Интерактивный русскоязычный мастер CLI: выбор PDF через Finder/стрелки, подбор под ПК и конструктор конфига."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Any

import questionary
from questionary import Choice, Style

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
    console,
    render_banner,
    render_hardware_line,
    render_models_table,
    render_recommendation_panel,
    render_workflows_table,
)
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
            elif p.is_dir() and depth < max_depth:
                walk(p, depth + 1)

    walk(cwd, 0)
    return found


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
                size_mb = p.stat().st_size / (1024 * 1024)
                sz = f"{size_mb:.1f} MB" if size_mb >= 0.1 else f"{p.stat().st_size // 1024} KB"
                choices.append(Choice(title=f"[файл]   {p.name}  ({sz})", value=("FILE", p)))

        choices.append(Choice(title="Отмена", value=("CANCEL", None)))
        picked = questionary.select(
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


def pick_document_interactive(cwd: Path | None = None) -> Path | None:
    """Выбрать PDF, картинку или папку без ручного ввода пути."""
    base = (cwd or Path.cwd()).resolve()
    nearby = discover_documents(base)
    choices: list[Choice] = []

    if platform.system() == "Darwin":
        choices.append(Choice(title="[Finder]  Выбрать PDF или картинку через macOS Finder...", value=("FINDER", None)))
    choices.append(Choice(title="[Папки]   Открыть браузер папок стрелками...", value=("BROWSE", base)))

    if nearby:
        choices.append(questionary.Separator(f"--- Найдено документов рядом: {len(nearby)} ---"))
        for p in nearby:
            try:
                rel = p.relative_to(base)
            except ValueError:
                rel = p
            size_mb = p.stat().st_size / (1024 * 1024)
            sz = f"{size_mb:.1f} MB" if size_mb >= 0.1 else f"{p.stat().st_size // 1024} KB"
            choices.append(Choice(title=f"{rel}  ({sz})", value=("PATH", p)))

    choices.append(questionary.Separator("--- Другое ---"))
    choices.append(Choice(title="[Ввести]  Вставить путь вручную (с автодополнением)", value=("MANUAL", None)))
    choices.append(Choice(title="Назад", value=("EXIT", None)))

    ans = questionary.select(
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
            console.print(f"[{STONE}]Выбор в Finder отменён.[/]")
        return picked
    if kind == "BROWSE":
        return browse_directory_interactive(base)
    if kind == "MANUAL":
        raw = questionary.path("Путь к PDF / картинке / папке:", style=WIZARD_STYLE).ask()
        return Path(raw).expanduser().resolve() if raw else None
    return None


def _prompt_custom_combo() -> ComboSpec | None:
    """Конструктор собственной модели (HF MLX или OpenAI-compatible Vision API)."""
    adapter = questionary.select(
        "Какой тип своей модели добавить?",
        choices=[
            Choice("Локальная MLX-модель с Hugging Face (Apple Silicon)", value="mlx_vlm"),
            Choice("Облачный или локальный OpenAI-compatible Vision API (vLLM / OpenRouter / OpenAI)", value="openai_compat"),
            Choice("Отмена", value="cancel"),
        ],
        style=WIZARD_STYLE,
        instruction="(стрелки, Enter)",
    ).ask()
    if not adapter or adapter == "cancel":
        return None

    default_model = "mlx-community/Qwen3.5-4B-MLX-4bit" if adapter == "mlx_vlm" else "gpt-4o-mini"
    model_id = questionary.text(
        "ID модели (HF repo или имя модели API):",
        default=default_model,
        style=WIZARD_STYLE,
    ).ask()
    if not model_id:
        return None

    base_url: str | None = None
    api_key_env: str | None = None
    if adapter == "openai_compat":
        base_url = questionary.text(
            "Base URL API (например http://localhost:8000/v1 или https://openrouter.ai/api/v1):",
            default="https://openrouter.ai/api/v1",
            style=WIZARD_STYLE,
        ).ask() or None
        api_key_env = questionary.text(
            "Имя переменной окружения с API-ключом:",
            default="OPENROUTER_API_KEY" if (base_url and "openrouter" in base_url) else "OPENAI_API_KEY",
            style=WIZARD_STYLE,
        ).ask() or None

    dla = questionary.select(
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
        rectify = questionary.select(
            "Способ вырезания блоков:",
            choices=[
                Choice("Quad Homography (выпрямляет кривые фото и сканы)", value="quad"),
                Choice("Обычный BBox (прямоугольник)", value="bbox"),
            ],
            style=WIZARD_STYLE,
            instruction="(стрелки, Enter)",
        ).ask() or "quad"

    knobs: dict[str, Any] = {"max_side": 1500, "max_tokens": 2600, "prompt": GENERAL_PROMPT}
    vis_tok = questionary.text(
        "Опционально: max_soft_tokens (например 1120 для Gemma 4, или Enter пропустить):",
        default="",
        style=WIZARD_STYLE,
    ).ask()
    if vis_tok and vis_tok.strip().isdigit():
        knobs["max_soft_tokens"] = int(vis_tok.strip())

    slug_base = "".join(ch if ch.isalnum() else "_" for ch in model_id.split("/")[-1].lower()).strip("_")[:18] or "custom"
    combo_id = f"custom_{slug_base}"
    label = questionary.text(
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

    open_html = questionary.confirm(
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

    if questionary.confirm(
        "Экспортировать победившую комбинацию в готовый Python-код (./ocr_service)?",
        default=True,
        style=WIZARD_STYLE,
    ).ask():
        export_fn(work_dir=out_dir, combo_id=None, winner=True, out=Path("./ocr_service"), as_json=False)


def _wizard_recommend_flow(hw: HardwareProfile, run_eval_fn: Any, export_fn: Any) -> None:
    """Умный подбор моделей под ПК + текстовое описание задачи + опциональная кастом-модель."""
    console.print(f"  [{STONE}]Пример запроса: «сканы накладных на казахском с телефона, быстрее 10 сек»[/]")
    console.print(f"  [{STONE}]Или просто нажмите Enter — подберу оптимальный набор автоматически под ваш {hw.chip}.[/]\n")

    user_query = questionary.text(
        "Опишите задачу своими словами (опционально):",
        default="",
        style=WIZARD_STYLE,
    ).ask()
    if user_query is None:
        return

    use_llm = False
    if user_query.strip() and (hw.backends.get("mlx_lm") or any(hw.env_keys.values())):
        engine_pick = questionary.select(
            "Каким движком разобрать ваш запрос?",
            choices=[
                Choice("Встроенный быстрый Decision Engine (<5 мс, оффлайн, 0 RAM)", value="rules"),
                Choice("Мини-LLM советник + проверка под железо ПК", value="llm"),
            ],
            style=WIZARD_STYLE,
            instruction="(стрелки, Enter)",
        ).ask()
        use_llm = engine_pick == "llm"

    plan: RecommendationPlan = recommend_configuration(hw, query=user_query, use_llm=use_llm)

    while True:
        render_recommendation_panel(hw.model_dump(), plan)
        next_step = questionary.select(
            "Что делаем с этой конфигурацией?",
            choices=[
                Choice("Запустить этот набор на моих PDF / фото прямо сейчас", value="run"),
                Choice("Добавить свою кастомную модель (HF или API) в этот набор", value="add_custom"),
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
            cfg_name = questionary.text("Куда сохранить YAML?", default="parsebench.yaml", style=WIZARD_STYLE).ask()
            if cfg_name:
                saved = save_plan_to_yaml(plan, Path(cfg_name))
                console.print(f"\n  [{MINT}]+[/] Конфигурация сохранена в [bold {CREAM}]{saved.resolve()}[/]")
                console.print(f"  [{STONE}]Запуск:[/] [bold {ORANGE}]parsebench eval run --config {saved}[/]\n")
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
    picked_ids = questionary.checkbox(
        "Отметьте встроенные модели (Пробел — выбрать, Enter — дальше):",
        choices=cb_choices,
        style=WIZARD_STYLE,
    ).ask()
    if picked_ids is None:
        return

    custom_list: list[ComboSpec] = []
    while questionary.confirm("Добавить свою кастомную модель (с Hugging Face или API)?", default=(len(picked_ids) == 0), style=WIZARD_STYLE).ask():
        c = _prompt_custom_combo()
        if c:
            custom_list.append(c)

    if not picked_ids and not custom_list:
        console.print(f"[{STONE}]Не выбрано ни одной модели.[/]")
        return

    lang_choice = questionary.select(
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

    sample_choice = questionary.select(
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
    console.print(f"\n  [{MINT}]+[/] Ваша конфигурация сохранена в [bold {CREAM}]{cfg_path.resolve()}[/]\n")

    if questionary.confirm("Запустить оценку по этой конфигурации прямо сейчас?", default=True, style=WIZARD_STYLE).ask():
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

    action = questionary.select(
        "Что делаем?",
        choices=[
            Choice("Подобрать модели под мой ПК и задачу (авто / свой запрос)", value="recommend"),
            Choice("Запустить оценку OCR/VLM на моих PDF или фото", value="eval"),
            Choice("Собрать свою конфигурацию вручную (своя модель -> parsebench.yaml)", value="manual"),
            Choice("Проверить компьютер, RAM, GPU и кэш моделей (doctor)", value="doctor"),
            Choice("Посмотреть каталог моделей и сценариев", value="catalog"),
            Choice("Выход", value="exit"),
        ],
        style=WIZARD_STYLE,
        instruction="(стрелки вверх/вниз, Enter)",
    ).ask()

    if not action or action == "exit":
        return
    if action == "recommend":
        _wizard_recommend_flow(hw, run_eval_fn, export_fn)
        return
    if action == "manual":
        _wizard_manual_config_flow(hw, run_eval_fn, export_fn)
        return
    if action == "doctor":
        doctor_fn(as_json=False)
        return
    if action == "catalog":
        render_workflows_table(list(BUILTIN_WORKFLOWS.values()))
        render_models_table(list(BUILTIN_PRESETS.values()))
        return

    # Быстрый запуск оценки: выбор сценария или галочек + выбор PDF
    wf_choices = [
        Choice(title=f"{w.name}  ({', '.join(w.combos)})", value=("WF", w.id))
        for w in BUILTIN_WORKFLOWS.values()
    ]
    wf_choices.append(Choice(title="Выбрать модели вручную галочками [Пробел]...", value=("CUSTOM", None)))
    wf_pick = questionary.select(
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
        picked_ids = questionary.checkbox(
            "Выберите модели (Пробел — отметить, Enter — подтвердить):",
            choices=cb_choices,
            style=WIZARD_STYLE,
        ).ask()
        if not picked_ids:
            console.print(f"[{STONE}]Модели не выбраны.[/]")
            return
        combo_csv = ",".join(picked_ids)

    lang_choice = questionary.select(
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

    sample_choice = questionary.select(
        "Сколько самых сложных страниц оценить?",
        choices=[
            Choice("Быстро: 2 страницы (рекомендуется для первого запуска)", value=2),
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
