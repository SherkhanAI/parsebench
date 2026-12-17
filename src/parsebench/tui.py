"""Default interactive Textual UI. All OCR runs go through the regular CLI in a fresh directory."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from rich.cells import set_cell_size
from rich.text import Text
from rich.style import Style
from rich.table import Table
from rich.console import Group
from textual import events, work
from textual.app import App, ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Input, Static

from parsebench import __version__, outputs, studio
from parsebench.dialogs import ChoiceDialog
from parsebench.arena import Snapshot, fingerprint, number_delta
from parsebench.docinput import CONVERTIBLE_EXTS, DOC_EXTS, check_input, normalize_path
from parsebench.hardware import profile_hardware
from parsebench.presets import BUILTIN_PRESETS
from parsebench.recommender import Intents, recommend_configuration
from parsebench.ui import ASCII_LOGO, AMBER, BORDER, CORAL, CREAM, MINT, ORANGE, STONE

BG, PANEL, SELECT = "#171513", "#211e1b", "#39291e"


def line(*parts) -> Text:
    return Text.assemble(*parts, no_wrap=True, overflow="ellipsis")


def bar(value: float, width: int, color: str = ORANGE) -> Text:
    n = round(min(1, max(0, value)) * width)
    return line(("━" * n, color), ("─" * (width - n), BORDER))


def metric(n: float | None, unit: str = "") -> str:
    return "—" if n is None else f"{n:.1f}{unit}"


def selected(text: Text, active: bool, width: int) -> Text:
    row = line((" › " if active else "   ", f"bold {AMBER}"), text)
    row.truncate(width, overflow="ellipsis", pad=True)
    if active:
        row.stylize(f"on {SELECT}")
    return row


def shortcuts(*pairs: tuple[str, str]) -> Text:
    return Text("  ").join(line((key, f"bold {AMBER}"), (" " + hint, CREAM)) for key, hint in pairs)


def clickable(label: Text, action: str) -> Text:
    label.stylize(Style(meta={"@click": "app." + action}))
    return label


def actions(*items: tuple[str, str]) -> Text:
    return Text("  ").join(clickable(Text(f" {title} ", f"bold {AMBER} on {SELECT}"), action)
                           for title, action in items)


class TaskInput(Input):
    """Printable keys including Q and / always belong to the description."""

    def on_key(self, event: events.Key):
        if event.key in ("tab", "up", "down", "ctrl+o", "ctrl+p", "ctrl+l"):
            event.stop()
            event.prevent_default()
            self.app.task_key(event.key)


class PathInput(Input):
    def on_key(self, event: events.Key):
        if event.key in ("ctrl+o", "ctrl+f"):
            event.stop()
            event.prevent_default()
            self.app.action_browse("folder" if event.key == "ctrl+f" else "file")
            return
        if event.key != "tab":
            return
        event.stop()
        event.prevent_default()
        path = normalize_path(self.value)
        directory = path if self.value.endswith("/") or not self.value else path.parent
        prefix = "" if directory == path else path.name
        try:
            options = sorted(str(p) + ("/" if p.is_dir() else "") for p in directory.iterdir()
                             if not p.name.startswith(".") and p.name.startswith(prefix)
                             and (p.is_dir() or p.suffix.lower() in DOC_EXTS | CONVERTIBLE_EXTS))
        except OSError:
            return
        if options:
            self.value = os.path.commonprefix(options)
            self.cursor_position = len(self.value)
            self.app.message = "  ".join(Path(p).name for p in options[:4]) if len(options) > 1 else ""
            self.app.paint()


class Arena(App):
    TITLE = "parsebench"
    CSS = f"""
    Screen {{ background: {BG}; color: {CREAM}; align: center middle; }}
    #frame {{ width: 100%; max-width: 104; height: 100%; max-height: 38; padding: 0 2; }}
    #brand {{ height: 3; padding-top: 1; border-bottom: solid {BORDER}; }}
    #body {{ height: 1fr; scrollbar-size: 1 1; scrollbar-color: {STONE}; }}
    #intro, #data {{ height: auto; }}
    #file, #task {{ background: {PANEL}; color: {CREAM}; border: tall {ORANGE}; }}
    #file > .input--cursor, #task > .input--cursor {{ background: {AMBER}; color: {BG}; }}
    #file > .input--placeholder, #task > .input--placeholder {{ color: {STONE}; }}
    #keys {{ height: 2; border-top: solid {BORDER}; }}
    #message {{ height: auto; max-height: 2; color: {CORAL}; }}
    #tools {{ height: auto; }}
    """
    BINDINGS = [("ctrl+c", "leave", "Выход")]
    ENABLE_COMMAND_PALETTE = False
    AUTO_FOCUS = None

    def __init__(self, path: Path | None = None, *, motion: bool = True):
        super().__init__(ansi_color="NO_COLOR" in os.environ)
        self.report_path = None
        self.initial = path
        self.explicit = None
        self.full = False
        self.finder = sys.platform == "darwin"
        self.choosing = False
        self.notice = ""
        self.doc = None
        self.items = []
        self.labels = {}
        self.query_text = ""
        self.example = 0
        self.introduced = False
        self.explain = False
        self.motion = motion and os.environ.get("PARSEBENCH_REDUCE_MOTION", "0") in ("", "0")
        self.cue_start = 0.0
        self.planning = None
        self.stage = ""
        self.return_view = "home"
        self.local_page = False
        self.pins: dict[str, str] = {}
        self.view = "home"
        self.message = ""
        self.index = self.page = 0
        self.snapshot: Snapshot | None = None
        self.root: Path | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.busy = False
        self.stopping = False
        self.reading = False
        self.started = 0.0
        self.stamp = None
        self.hardware = None

    def compose(self) -> ComposeResult:
        with Vertical(id="frame"):
            yield Static(id="brand")
            with VerticalScroll(id="body", can_focus=False):
                yield Static(id="intro")
                yield TaskInput(placeholder=studio.EXAMPLES[0], id="task", max_length=1200)
                yield PathInput(placeholder="Путь к PDF, фото, папке документов или прогону", id="file")
                yield Static(id="data")
            yield Static(id="tools")
            yield Static(id="message", markup=False)
            yield Static(id="keys")

    def on_mount(self):
        for name in ("#intro", "#data", "#tools"):
            self.query_one(name, Static).auto_links = False
        self.set_interval(2, self.poll)
        self.set_interval(1, self.tick)
        self.frames = self.set_interval(.05, self.animate_stage, pause=True)
        if self.initial is not None:
            self.open_path(self.initial)
        else:
            self.home()
            self.start_cue()

    def start_cue(self):
        if self.motion:
            self.cue_start = time.monotonic()
            self.frames.resume()

    def animate_stage(self):
        elapsed = time.monotonic() - self.cue_start
        if self.busy:
            self.draw_header()
        elif self.view == "thinking":
            self.query_one("#intro", Static).update(self.thinking_title())
        elif self.view in ("home", "plan") and self.cue_start:
            self.paint()
            duration = studio.SWEEP + (studio.INTRO_TIME if self.explain else 0)
            if elapsed >= max(duration, studio.LOGO_TIME):
                self.frames.pause()
        else:
            self.frames.pause()

    def spinner(self):
        return "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.monotonic() * 10) % 10] if self.motion else "●"

    def on_resize(self):
        if self.is_mounted:
            self.call_after_refresh(self.paint)

    def home(self):
        from parsebench.wizard import discover_documents

        if self.planning is not None:
            self.planning.cancel()
            self.planning = None
        self.cue_start = 0.0
        self.explain = False
        self.doc = None
        self.report_path = None
        self.explicit = None
        self.full = False
        self.notice = ""
        self.view, self.root, self.snapshot, self.stamp = "home", None, None, None
        self.local_page = False
        self.index = self.page = 0
        self.message = ""
        cache = Path(".parsebench")
        folders = [cache, *cache.glob("*")]
        reports = [p for p in folders if (p / "combos.json").is_file() and (p / "manifest.json").is_file()]
        self.items = sorted(reports, key=lambda p: p.stat().st_mtime, reverse=True)[:3]
        self.labels = {}
        for report in self.items:
            try:
                meta = json.loads((report / "run.json").read_text(encoding="utf-8"))
                source = Path(meta.get("source", "")).name
                winner = meta["decision"].get("winner") or "нет победителя"
                when = time.strftime("%d.%m %H:%M", time.localtime((report / "run.json").stat().st_mtime))
                self.labels[report] = f"{when}   {source or report.name}   ·   {winner}"
            except (OSError, KeyError, TypeError, ValueError, AttributeError):
                self.labels[report] = report.name
        self.items += discover_documents(Path.cwd(), limit=4)
        self.paint()
        self.query_one("#task", Input).focus()

    def task_key(self, key):
        task = self.query_one("#task", Input)
        if key == "ctrl+p":
            self.action_answers()
        elif key == "ctrl+o":
            self.action_browse("file")
        elif key == "ctrl+l":
            self.action_manual()
        elif key == "tab":
            self.index = 0
            task.value = studio.EXAMPLES[self.example % len(studio.EXAMPLES)]
            self.example += 1
            task.cursor_position = len(task.value)
        elif self.items and not self.doc:
            self.index = (self.index + (1 if key == "down" else -1)) % (len(self.items) + 1)
        self.paint()

    def ask_path(self, origin):
        self.return_view = origin
        self.notice = ""
        self.view, self.message = "input", ""
        self.query_one("#file", Input).value = ""
        self.paint()
        self.query_one("#file", Input).focus()

    def open_path(self, path):
        try:
            doc = check_input(normalize_path(path))
            self.message = self.notice = ""
            if self.view == "input" and self.return_view == "plan":
                if (doc / "combos.json").is_file():
                    raise ValueError("Выберите исходный документ или папку документов.")
                self.full = False
                self.doc = doc.resolve()
                self.view = "confirm"
                self.paint()
                return
            self.index = self.page = 0
            if (doc / "combos.json").is_file():
                self.root, self.stamp = doc, fingerprint(doc)
                self.pins = {}
                self.snapshot = Snapshot.read(doc)
                self.view = "results"
            else:
                self.full = False
                self.doc = doc.resolve()
                self.begin_plan(self.query_one("#task", Input).value.strip())
                return
            self.paint()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if self.view != "input":
                self.home()
            self.message = f"x {str(exc).splitlines()[0]}  Проверьте путь и данные."
            self.paint()

    def begin_plan(self, query, explicit=None):
        self.explicit = explicit
        self.query_text = query
        self.index = 0
        self.stage = "Проверяю память и доступные движки"
        self.view, self.message = "thinking", ""
        self.start_cue()
        self.paint()
        self.planning = self.build_plan()

    @work(exclusive=True, group="recommend")
    async def build_plan(self):
        try:
            self.hardware = self.hardware or await asyncio.to_thread(profile_hardware)
            self.stage = "Разбираю задачу и подбираю модели"
            self.paint()
            explicit = self.explicit or (Intents(where="local") if self.query_text else Intents(
                where="local", languages=["ru", "kk"], sample_pages=3))
            plan = await asyncio.to_thread(recommend_configuration, self.hardware,
                                           query=self.query_text, explicit=explicit)
            self.plan = plan
            self.models = [m for m in plan.selected if BUILTIN_PRESETS[m.combo_id].adapter
                           in ("mlx_vlm", "onnx_cpu")][:3]
            self.chosen = {m.combo_id for m in self.models}
            self.sample = plan.sample_pages
            self.explain = bool(self.motion and self.query_text and not self.introduced and not self.explicit)
            self.introduced |= self.explain
            self.view = "plan"
            self.start_cue()
            self.paint()
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            self.planning = None
            self.home()
            self.message = f"x Подбор не удался. {str(exc).splitlines()[0]}"
            self.paint()

    def poll(self):
        if self.root and not self.reading and not self.choosing:
            self.refresh_run()

    @work(exclusive=True, group="read")
    async def refresh_run(self):
        root = self.root
        if not root or self.view not in ("results", "detail") or not (root / "combos.json").is_file():
            return
        try:
            self.reading = True
            stamp = await asyncio.to_thread(fingerprint, root)
            if stamp == self.stamp:
                return
            snapshot = await asyncio.to_thread(Snapshot.read, root)
        except (OSError, ValueError, KeyError, TypeError):
            if root == self.root:
                self.message = "x Не удалось прочитать прогон. Проверьте файлы результатов."
                self.paint()
            return
        finally:
            self.reading = False
        if root != self.root:
            return
        model = self.snapshot.rows[self.index]["combo_id"] if self.snapshot else None
        self.index = next((i for i, r in enumerate(snapshot.rows) if r["combo_id"] == model), 0)
        self.page = min(self.page, len(snapshot.pages) - 1)
        self.report_path = None
        self.stamp, self.snapshot = stamp, snapshot
        self.message = ""
        self.paint()

    def tick(self):
        if self.busy and not self.motion:
            self.draw_header()

    def draw_header(self):
        width = min(self.size.width - 4, 100)
        title = {"input": "Открыть", "home": "Подбор OCR", "thinking": "Подбор OCR", "plan": "План проверки", "confirm": "Подтверждение",
                 "results": "Арена OCR", "detail": "Разбор страницы"}[self.view]
        brand = line(("▰ ", ORANGE), ("PARSE", f"bold {ORANGE}"), ("BENCH", f"bold {CREAM}"),
                     ("  /  ", BORDER), (title, CREAM))
        minutes, seconds = divmod(int(time.monotonic() - self.started), 60)
        status = f"v{__version__}"
        if self.view in ("home", "thinking", "plan", "confirm"):
            status = "●  Локально"
        if self.busy:
            step = "Подготовка"
            if self.snapshot:
                step = next((name for name in self.selected_ids()
                             if None in self.snapshot.series(name)), "Отчёт")
            status = f"{self.spinner()}  {step}  {minutes:02d}:{seconds:02d}"
        brand.append(status.rjust(max(1, width - brand.cell_len)), MINT if self.busy or "Локально" in status else STONE)
        self.query_one("#brand", Static).update(brand)

    def paint(self):
        self.draw_header()
        width = max(12, min(self.size.width - 4, 100))
        for selector, screen in (("#task", "home"), ("#file", "input")):
            field = self.query_one(selector, Input)
            if self.view != screen and field.has_focus:
                self.set_focus(None)
            field.display = self.view == screen
        intro, data, keys = getattr(self, "draw_" + self.view)(width)
        self.query_one("#intro", Static).update(intro)
        self.query_one("#data", Static).update(data)
        self.query_one("#keys", Static).update(keys)
        tools = self.query_one("#tools", Static)
        tools.display = False
        if self.snapshot and self.view in ("detail", "results") and not self.busy:
            tools.update(self.output_actions())
            tools.display = True
        elif self.view == "plan" and (not self.explain or time.monotonic() - self.cue_start >= studio.INTRO_TIME):
            tools.update(actions(("P  Выбрать ответы", "answers"),
                                 ("O  Сменить файл" if self.doc else "O  Открыть файл", "browse('file')"),
                                 ("Enter  Далее", "next_step")))
            tools.display = True
        msg = self.query_one("#message", Static)
        message = "Остановить свой прогон и выйти? Нажмите Q ещё раз." if self.stopping else self.message
        msg.display = bool(message or self.notice)
        msg.update(Text(message, CORAL) if message else Text(self.notice, MINT))

    def draw_home(self, width):
        head = Text()
        if self.size.height >= 24 and width >= 66:
            head.append("\n")
            t = (time.monotonic() - self.cue_start) / studio.LOGO_TIME
            for i, (left, right) in enumerate(ASCII_LOGO):
                logo = line((left, f"bold {ORANGE}"), (right, f"bold {CREAM}"))
                if 0 <= t < 1:
                    x = int(t * (len(logo) + 12)) - i
                    logo.stylize(f"bold {AMBER}", max(0, x - 6), max(0, x))
                head.append("  ").append(logo).append("\n")
        head.append("\nЧто нужно распознать?  ", f"bold {CREAM}")
        head.append("Укажите язык, тип документов и приоритет.", STONE)
        info = actions(("Ctrl+P  Выбрать ответы", "answers"),
                       ("Ctrl+O  Finder" if self.finder else "Ctrl+O  Файл", "browse('file')"),
                       ("Ctrl+L  Ввести путь", "manual"))
        if self.doc:
            info.append("\n\nПрикреплено   ", MINT).append(self.doc.name, CREAM)
        elif self.items:
            info.append("\n\nНедавние", f"bold {AMBER}").append("   ↑↓  выбрать", STONE)
            count = max(1, self.size.height - 20)
            start = max(0, self.index - count)
            for i, path in enumerate(self.items[start:start + count], start + 1):
                kind = "Прогон" if path.is_dir() else path.suffix[1:].upper()
                info.append("\n").append(clickable(selected(line((f"{kind:9}", STONE), (self.labels.get(path, path.name), CREAM)),
                                                             self.index == i, width), f"recent({i})"))
        return head, info, shortcuts(("Enter", "открыть" if self.index else "продолжить"), ("Tab", "пример"),
                                      ("Esc", "назад" if self.doc else "выход"))

    def thinking_title(self):
        return line(("\n" + self.spinner() + "  ", AMBER), (self.stage, CREAM))

    def draw_thinking(self, width):
        return self.thinking_title(), Text(self.query_text, STONE), shortcuts(("Esc", "отменить"))

    def draw_input(self, width):
        head = Text("\nВставьте путь или перетащите документ в окно.\n")
        if self.return_view == "plan":
            head.append("  " + "  ·  ".join(self.selected_ids()), MINT)
        buttons = actions(("Ctrl+O  Файл в Finder", "browse('file')"),
                          ("Ctrl+F  Папка в Finder", "browse('folder')")) if self.finder else Text()
        return head, buttons, shortcuts(("Tab", "дополнить"), ("Enter", "открыть"), ("Esc", "назад"))

    def selected_ids(self):
        return [m.combo_id for m in self.models if m.combo_id in self.chosen]

    def draw_explanation(self, width, elapsed):
        plan = self.plan
        intent = plan.intents
        head = Text("\nКак подобран план\n", f"bold {AMBER}")
        head.append("  " + textwrap.shorten(self.query_text, width=width-3, placeholder="…"), CREAM)
        steps = [
            ("Задача", "  ·  ".join((" + ".join(plan.languages).upper(), studio.DOCS[intent["docs"]],
                                      studio.PRIORITY[intent["priority"]], "догадка модели T1"))),
            ("Компьютер", f"{self.hardware.chip}  ·  {self.hardware.ram_gb:g} GB  ·  бюджет {plan.effective_ram_gb:g} GB"),
            ("Модели", "   ".join(self.selected_ids()) or "Нет подходящих моделей"),
        ]
        info = Text()
        for i, ((label, detail), start) in enumerate(zip(steps, studio.REVEAL)):
            visible = elapsed >= start
            info.append("\n  " + ("◆" if visible else "◇"), MINT if visible else BORDER)
            info.append(f"   0{i+1}  {label}\n", f"bold {AMBER}" if visible else STONE)
            info.append("  │" if i < 2 else "   ", BORDER)
            if visible:
                info.append("       " + detail, CREAM)
            if i < 2:
                info.append("\n  │", ORANGE if visible else BORDER)
        return head, info, shortcuts(("Tab", "сразу к плану"), ("Esc", "назад"))

    def draw_plan(self, width):
        plan = self.plan
        elapsed = time.monotonic() - self.cue_start
        if self.explain:
            if elapsed < studio.INTRO_TIME:
                return self.draw_explanation(width, elapsed)
            elapsed -= studio.INTRO_TIME
        intent = plan.intents
        head = Text()
        if self.query_text:
            head.append("\n" + textwrap.shorten(self.query_text, width=width-1, placeholder="…"), CREAM)
        head.append("\n" + " + ".join(plan.languages).upper(), f"bold {AMBER}")
        head.append("   ·   " + studio.DOCS[intent["docs"]] + "   ·   " + studio.PRIORITY[intent["priority"]], CREAM)
        if "model" in plan.intent_sources.values():
            head.append("   (догадка модели T1)", STONE)
        head.append(f"\n{self.hardware.chip}   ·   бюджет {plan.effective_ram_gb:g} GB   ·   до {self.sample} стр.", STONE)
        if studio.limits(plan):
            head.append("\n" + studio.limits(plan), AMBER)
        head.append("\n\nЛокальные модели", f"bold {AMBER}").append("   /   время и память ориентировочные", STONE)
        rows = []
        for i, m in enumerate(self.models):
            mark = ("[+] ", MINT) if m.combo_id in self.chosen else ("[ ] ", STONE)
            spec = BUILTIN_PRESETS[m.combo_id]
            backend = "CPU" if spec.adapter == "onnx_cpu" else "MLX"
            rows.append(selected(line(mark, (f"{m.combo_id:19}", CREAM), (f"{backend:6}", AMBER),
                                      (f"балл {m.bench_score:g}    " if m.bench_score is not None else "балл —    ", MINT),
                                      (f"~{m.est_sec_page:g} с/стр    ~{m.est_ram_gb:g} GB", STONE)), self.index == i, width))
        if not rows:
            reason = plan.excluded[0].reason_ru if plan.excluded else "Проверьте parsebench doctor."
            rows.append(Text("Нет подходящих моделей. " + reason, CORAL))
        for i in range(len(self.models)):
            clickable(rows[i], f"choose_model({i})")
        info = Text("\n").join(rows)
        if self.models:
            model = self.models[self.index]
            info.append("\n\n" + model.combo_id, f"bold {AMBER}")
            info.append("   /   " + (self.doc.name if self.doc else "документ выберем дальше") + "\n", STONE)
            pdf = None if not self.doc or self.doc.is_dir() else self.doc.suffix.lower() == ".pdf"
            nodes = studio.pipeline_nodes(model.combo_id, plan.dpi, pdf)
            info.append(studio.pipeline(nodes, width, elapsed))
            info.append("\n" + model.reason_ru.split(";")[0], STONE)
            if plan.excluded and self.size.height >= 27:
                item = plan.excluded[0]
                info.append("\n\nИсключено    ", AMBER).append(f"{item.combo_id}  ·  {item.reason_ru}", STONE)
        return head, info, shortcuts(("↑↓", "схема"), ("Пробел", "выбор"), ("−/+", "стр."), ("E", "задача"),
                                     ("Enter", "далее"), ("Esc", "назад"))

    def draw_confirm(self, width):
        head = Text("\nЗапустить локальную оценку?\n", f"bold {AMBER}")
        info = Text(f"  {self.doc}\n\n  {', '.join(self.selected_ids())}\n")
        scope = "весь PDF" if self.full else f"до {self.sample} стр."
        info.append(f"  {' + '.join(self.plan.languages).upper()}   ·   {scope}   ·   {self.plan.dpi} DPI\n")
        if self.doc.suffix.lower() == ".pdf":
            info.append("\n").append(actions(("A  Вернуться к выборке" if self.full else "A  Распознать весь PDF", "full_pdf")))
            info.append("\nВесь PDF может занять больше времени и места.\n", STONE)
        if studio.limits(self.plan):
            info.append("  " + studio.limits(self.plan) + "\n", AMBER)
        if self.plan.min_num_f1 is not None:
            info.append("  Для Num-F1 нужен эталон или текстовый слой PDF.\n", STONE)
        info.append("\nВеса могут загрузиться из Hugging Face.\nДля результатов будет создана папка .parsebench/arena-*.", STONE)
        info.append("\n\n").append(actions(("Запустить", "confirm_run"), ("Сменить файл", "browse('file')")))
        return head, info, shortcuts(("Enter", "запустить"), ("Esc", "назад"))

    def draw_results(self, width):
        s = self.snapshot
        if not s:
            return Text("\nПодготовка страниц…", AMBER), Text(str(self.root or "")), shortcuts(("Esc", "остановить"))
        total, done = len(s.rows) * len(s.pages), len(s.results)
        head = line(("\n", STONE), (f"{done}/{total}  ", CREAM), bar(done / total, max(5, width - 41)),
                    (f"   ok {done - s.errors}", MINT), (f"   x {s.errors}", CORAL if s.errors else STONE),
                    (f"   ждут {total - done}\n", STONE))
        if s.complete:
            prefix = "Лидер по Health  " if not any(p.gt_text for p in s.pages) else "Победитель  "
            head.append(prefix + s.winner if s.winner else "Никто не прошёл ограничения",
                        f"bold {MINT if s.winner else CORAL}")
        else:
            head.append("Промежуточные данные" if done < total else "Итог не сохранён", AMBER)
        refs = sum(bool(p.gt_text) for p in s.pages)
        head.append(f"   ·   с эталоном {refs}/{len(s.pages)}\n", STONE)
        head.append("\n")
        for label, active in [("  Весь прогон  ", not self.local_page), ("  Эта страница  ", self.local_page)]:
            head.append(("›" + label[1:]) if active else label, f"bold {BG} on {AMBER}" if active else STONE)
        head.append("   S  переключить", STONE)
        chart = max(4, width - 61)
        heading = line(("   Модель".ljust(20) + "Балл".ljust(chart + 7) + " Num-F1  с/стр     GB    ok   x", STONE))
        rows = [heading]
        model = s.rows[self.index]["combo_id"]
        start = max(0, self.index - 5)
        for i, row in enumerate(s.rows[start:start + 6], start):
            name = row["combo_id"]
            score, ok = row["composite"], row["ok_pages"]
            errors = sum(bool(r and r.status == "error") for r in s.series(name))
            num, seconds, ram = row["num_f1"], row["avg_time_s"] if ok else None, row["peak_ram_gb"]
            if self.local_page:
                record = s.results.get((name, s.pages[self.page].page_id))
                ok = int(record is not None and record.status == "ok")
                errors = int(record is not None and record.status == "error")
                score = record.scores.composite if ok else None
                num = record.scores.num_f1 if ok else None
                seconds = record.elapsed_s if ok else None
                ram = record.peak_ram_gb if ok else None
            item = line((set_cell_size(name, 17), f"bold {AMBER}" if i == self.index else CREAM),
                        bar((score or 0) / 100, chart, ORANGE if i == self.index else STONE),
                        (f" {metric(score):>5}   {metric(num, '%'):>6}", CREAM),
                        (f" {metric(seconds):>6} {metric(ram):>6} {ok:5}", STONE),
                        (f" {errors:3}", CORAL if errors else STONE))
            rows.append(clickable(selected(item, i == self.index, width), f"choose_model({i})"))
        body = Text("\n").join(rows)
        p = s.pages[self.page]
        records = s.series(model)
        r = records[self.page]
        body.append("\n\n")
        body.append(f"Страница {self.page + 1}/{len(records)}  ", f"bold {AMBER}")
        body.append(p.page_id, CREAM)
        if len(s.rows) > 1 and not self.busy:
            pick = s.assembly(self.pins)[p.page_id]
            pinned = self.pins.get(p.page_id) == pick
            body.append("   В документ  ", STONE)
            body.append(set_cell_size(pick or "—", 16).rstrip(), f"bold {MINT}" if pick == model else CREAM)
            body.append("  выбрано" if pinned else "  авто", MINT if pinned else STONE)
            if pick != model and r and r.status == "ok":
                body.append("   Пробел  взять эту", AMBER)
        if r and r.health.truncated:
            body.append("   ! Лимит токенов", CORAL)
        body.append("\n")
        offset = max(0, min(self.page - width // 2, len(records) - width))
        for i, rec in enumerate(records[offset:offset + width], offset):
            glyph, color = "·", STONE
            if rec and rec.status == "error":
                glyph, color = "x", CORAL
            elif rec and rec.scores.composite is not None:
                score = rec.scores.composite
                glyph = "▁▂▃▄▅▆▇█"[min(7, int(score * .08))]
                color = MINT if score >= 90 else (AMBER if score >= 70 else CORAL)
            elif rec:
                glyph = "○"
            body.append(glyph, f"bold {BG} on {AMBER}" if i == self.page else color)
        if len(records) < width - 24:
            body.append("   Балл по страницам" if refs else "   Статус страниц", STONE)
        body.append("\n")
        if self.no_color:
            body.append(" " * (self.page - offset) + "^\n")
        if not r:
            body.append("  Ожидаем результат по этой странице.", STONE)
        elif r.status == "error":
            reason = r.error or "Ошибка модели"
            if "Missing optional dependencies: torchvision" in reason:
                reason = "Нужен torchvision. Установите parsebench[torch] и повторите прогон."
            body.append("  x " + textwrap.shorten(reason, width=max(10, width - 6), placeholder="…"), CORAL)
        else:
            if p.gt_text:
                body.append(f"  Балл {metric(r.scores.composite)}   ·   Num-F1 {metric(r.scores.num_f1, '%')}", CREAM)
            else:
                body.append(f"  Без эталона   ·   Health {metric(r.health.health_score)}", AMBER)
            body.append(f"   ·   {r.elapsed_s:.1f} с   ·   {len(r.text)} знаков", STONE)
            if p.gt_text:
                lost, extra = number_delta(p.gt_text, r.text)
                for label, numbers, color in [("− Пропущено", lost, CORAL), ("+ Лишних", extra, AMBER)]:
                    body.append(f"\n  {label} {len(numbers):>3}   ", color)
                    body.append(("   ".join(numbers[:6]) or "—")[:max(5, width - 22)], CREAM)
            if self.size.height >= 28 and not s.rows[self.index]["violations"]:
                body.append("\n\nРезультат OCR   ", f"bold {AMBER}")
                body.append("Enter  открыть целиком\n", STONE)
                from parsebench.metrics import strip_markup
                excerpt = " ".join(strip_markup(r.text).split())
                body.append(textwrap.shorten(excerpt, width=max(10, width * 2 - 12), placeholder="…"), CREAM)
        if s.complete and s.rows[self.index]["violations"] and not (r and r.status == "error"):
            body.append("\n  x " + s.rows[self.index]["violations"][0], CORAL)
        keys = shortcuts(("↑↓", "модель"), ("←→", "стр."), ("W", "худшая"), ("Enter", "текст"),
                         ("Esc", "стоп" if self.busy else "назад"), ("Q", "выход"))
        return head, body, keys

    def draw_detail(self, width):
        s = self.snapshot
        model = s.rows[self.index]["combo_id"]
        p = s.pages[self.page]
        r = s.results.get((model, p.page_id))
        head = line((f"\n{model}   /   ", f"bold {AMBER}"), (p.page_id + "\n", CREAM))
        body = Text()
        if not r or r.status != "ok":
            body.append("Ожидаем результат." if not r else f"x {r.error}", CORAL)
        else:
            if p.gt_text:
                missing, extra = number_delta(p.gt_text, r.text)
                body.append("− Пропущено   " + ("  ".join(missing) or "—") + "\n", CORAL)
                body.append("+ Лишних      " + ("  ".join(extra) or "—") + "\n\n", AMBER)
            table = Table.grid(expand=True, padding=(0, 1))
            table.add_column(ratio=1)
            if p.gt_text:
                table.add_column(ratio=1)
                ref = "Текст PDF" if p.gt_source == "pdf-text" else "Эталон из файла"
                table.add_row(Text(ref, f"bold {MINT}"), Text("Результат OCR", f"bold {AMBER}"))
                table.add_row(Text(p.gt_text, STONE), Text(r.text))
            else:
                table.add_row(Text("Результат OCR   ·   без эталона", AMBER))
                table.add_row(Text(r.text))
            body = Group(body, table)
        return head, body, shortcuts(("↑↓", "прокрутка"), ("←→", "стр."), ("Esc", "назад"))

    def on_input_changed(self, event: Input.Changed):
        if self.view == "home" and event.input.id == "task" and self.index:
            self.index = 0
            self.paint()

    def on_input_submitted(self, event: Input.Submitted):
        raw = event.value.strip()
        if self.choosing:
            return
        if self.view == "input" and event.input.id == "file":
            if raw:
                self.open_path(raw)
        elif self.view == "home" and event.input.id == "task":
            if self.index:
                self.open_path(self.items[self.index - 1])
            elif raw.strip("'\"").startswith(("/", "~/", "./", "../", "file://")):
                event.input.value = ""
                self.open_path(raw)
            elif raw or self.doc:
                self.begin_plan(raw)
            else:
                self.ask_path("home")

    def on_key(self, event: events.Key):
        key = event.key
        if isinstance(self.screen, ChoiceDialog) or self.choosing:
            return
        if self.view in ("home", "input") and key != "escape":
            return
        self.cue_start = 0.0
        self.explain = False
        scroll = self.query_one("#body", VerticalScroll)
        if key == "q":
            self.action_leave()
            return
        self.stopping = False
        self.message = self.notice = ""
        if key == "escape":
            if self.view == "detail":
                self.view = "results"
            elif self.view == "confirm" or (self.view == "input" and self.return_view == "plan"):
                self.view = "plan"
            elif self.busy:
                self.action_leave()
                return
            elif self.view == "home" and not self.doc:
                self.exit()
                return
            else:
                self.home()
        elif self.view == "plan" and key in ("p", "з"):
            self.action_answers()
            return
        elif self.view in ("plan", "confirm") and key in ("o", "ctrl+o", "щ"):
            self.action_browse("file")
            return
        elif self.view == "plan" and key in ("e", "у"):
            self.index = 0
            self.view = "home"
            self.paint()
            self.query_one("#task", Input).focus()
            return
        elif self.view == "plan" and self.models:
            if key in ("up", "down"):
                self.index = (self.index + (1 if key == "down" else -1)) % len(self.models)
            elif key == "space":
                self.chosen.symmetric_difference_update([self.models[self.index].combo_id])
            elif key in ("minus", "plus", "equals_sign"):
                self.sample = min(16, max(1, self.sample + (-1 if key == "minus" else 1)))
            elif key == "enter":
                self.action_next_step()
                return
        elif self.view == "confirm" and key in ("a", "ф"):
            self.action_full_pdf()
        elif self.view == "confirm" and key == "enter":
            self.action_confirm_run()
        elif self.snapshot:
            if not self.busy and key in ("ctrl+s", "h", "р", "f", "а"):
                if key == "ctrl+s":
                    self.action_save_result()
                else:
                    self.action_open_output("html" if key in ("h", "р") else "folder")
                return
            if key == "space":
                self.action_pin_page()
                return
            if key in ("left", "right"):
                self.page = (self.page + (1 if key == "right" else -1)) % len(self.snapshot.pages)
            elif self.view == "detail":
                if key in ("up", "down"):
                    scroll.scroll_relative(y=3 if key == "down" else -3, animate=False)
                return
            elif key in ("up", "down"):
                self.index = (self.index + (1 if key == "down" else -1)) % len(self.snapshot.rows)
            elif key == "s":
                self.local_page = not self.local_page
            elif key == "w":
                worst = self.snapshot.worst(self.snapshot.rows[self.index]["combo_id"])
                if worst is not None:
                    self.page = worst
                else:
                    self.message = "Для сравнения нужны успешные страницы с эталоном."
            elif key == "enter":
                self.view = "detail"
        scroll.scroll_home(animate=False)
        self.paint()

    @work(group="eval")
    async def launch(self):
        try:
            Path(".parsebench").mkdir(exist_ok=True)
            self.root = Path(tempfile.mkdtemp(prefix="arena-", dir=".parsebench"))
            self.pins = {}
            args = [sys.executable, "-m", "parsebench.cli", *studio.eval_args(
                self.plan, self.doc, self.selected_ids(), self.sample, self.root)]
            if self.full:
                args.extend(["--pages", "all"])
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (
                str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH"))))
            self.paint()
            self.process = await asyncio.create_subprocess_exec(
                *args, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                start_new_session=os.name == "posix")
            stdout, stderr = await self.process.communicate()
            if self.process.returncode:
                try:
                    error = json.loads(stdout)["error"]
                    raise ValueError(f"{error['message']} {error.get('hint', '')}")
                except (json.JSONDecodeError, KeyError, TypeError):
                    raise ValueError(stderr.decode(errors="replace")[-240:] or "Сбой процесса OCR.")
            self.refresh_run()
        except (OSError, ValueError) as exc:
            self.home()
            self.message = f"x {exc}"
        finally:
            self.busy = self.stopping = False
            if self.is_running:
                self.paint()

    def action_recent(self, index: int):
        if self.view == "home" and 1 <= index <= len(self.items):
            self.open_path(self.items[index - 1])

    def action_manual(self):
        if self.view == "home":
            self.ask_path("home")

    def action_choose_model(self, index: int):
        if self.view == "plan":
            self.message = ""
            self.index = index
            self.chosen.symmetric_difference_update([self.models[index].combo_id])
        elif self.view == "results":
            self.index = index
        self.paint()

    def action_next_step(self):
        if self.view != "plan":
            return
        if not self.chosen:
            self.message = "Выберите хотя бы одну модель пробелом."
        elif not self.doc:
            self.ask_path("plan")
            return
        else:
            self.view = "confirm"
            self.message = ""
        self.query_one("#body", VerticalScroll).scroll_home(animate=False)
        self.paint()

    def action_pin_page(self):
        """Put the selected model's answer for this page into the assembled document."""
        s = self.snapshot
        if not s or self.busy or self.view not in ("results", "detail") or len(s.rows) < 2:
            return
        page = s.pages[self.page].page_id
        model = s.rows[self.index]["combo_id"]
        rec = s.results.get((model, page))
        if self.pins.get(page) == model:
            del self.pins[page]
            self.notice = f"Страница {self.page + 1}: снова авто · {s.assembly(self.pins)[page]}"
        elif not rec or rec.status != "ok":
            self.message = "x У этой модели нет ответа на странице. Выберите другую."
        else:
            self.pins[page] = model
            self.notice = f"Страница {self.page + 1} в документе от {model}. Ctrl+S → Собранный документ"
        self.paint()

    def action_toggle_text(self):
        if self.view in ("results", "detail") and self.snapshot:
            self.view = "detail" if self.view == "results" else "results"
            self.query_one("#body", VerticalScroll).scroll_home(animate=False)
            self.paint()

    def action_full_pdf(self):
        if self.view == "confirm" and self.doc.suffix.lower() == ".pdf":
            self.full = not self.full
            self.paint()

    def action_confirm_run(self):
        if self.view != "confirm" or self.busy or self.choosing or not self.chosen:
            return
        self.started = time.monotonic()
        self.view, self.busy, self.index = "results", True, 0
        self.start_cue()
        self.paint()
        self.launch()

    @work(group="dialogs")
    async def action_answers(self):
        if self.choosing or self.view not in ("home", "plan"):
            return
        self.message = self.notice = ""
        self.choosing = True
        self.cue_start = 0.0
        self.explain = False
        self.paint()
        try:
            old = self.plan if self.view == "plan" else None
            languages = {"ru,kk": "Русский и казахский", "ru": "Русский", "kk": "Қазақша",
                         "en": "Английский", "ru,kk,en": "Русский, казахский и английский"}
            questions = [
                ("Язык документов", languages, next(
                    (k for k in languages if old and set(k.split(",")) == set(old.languages)), "ru,kk")),
                ("Что распознаём?", studio.DOCS, old.intents["docs"] if old else "general"),
                ("Что важнее?", studio.PRIORITY, old.intents["priority"] if old else "balanced"),
            ]
            values = [q[2] for q in questions]
            i = 0
            while i < len(questions):
                prompt, options, _ = questions[i]
                value = await self.push_screen_wait(ChoiceDialog(
                    f"{i+1} / 3    {prompt}", options, current=values[i],
                    note="Ответы задают параметры вручную. Обработка остаётся локальной."))
                if value is None:
                    if not i:
                        return
                    i -= 1
                else:
                    values[i] = value
                    i += 1
            lang, docs, priority = values
            self.begin_plan(self.query_text if old else self.query_one("#task", Input).value.strip(), Intents(
                where="local", languages=lang.split(","), docs=docs,
                priority=priority, sample_pages=self.sample if old else None))
        finally:
            self.choosing = False

    @work(group="dialogs")
    async def action_browse(self, kind: str):
        if self.choosing or self.view not in ("home", "input", "plan", "confirm"):
            return
        if self.view in ("plan", "confirm") and not self.chosen:
            self.message = "Сначала выберите модель."
            self.paint()
            return
        if self.view != "input":
            self.ask_path("home" if self.view == "home" else "plan")
        if not self.finder:
            return
        self.choosing = True
        self.message = ""
        self.notice = "Выберите документ в системном окне macOS."
        self.paint()
        try:
            path = await asyncio.to_thread(outputs.mac_dialog, kind)
            if path:
                self.open_path(path)
            else:
                self.notice = "Выбор отменён. Можно повторить или вставить путь."
        except OSError as exc:
            self.message = f"x {exc}"
            self.notice = ""
        finally:
            self.choosing = False
            self.paint()

    def output_actions(self):
        return actions(("← Назад" if self.view == "detail" else "Текст", "toggle_text"),
                       ("Ctrl+S  Сохранить", "save_result"),
                       ("H  Сравнить в HTML" if len(self.snapshot.rows) > 1 else "H  HTML-отчёт", "open_output('html')"),
                       ("F  Папка", "open_output('folder')"))

    @work(group="dialogs")
    async def action_save_result(self):
        if self.choosing or self.busy or not self.snapshot:
            return
        self.choosing = True
        self.message = self.notice = ""
        s = self.snapshot
        model = s.rows[self.index]["combo_id"]
        records = s.series(model)
        page = self.page
        picks = None
        try:
            assembled = s.assembly(self.pins) if len(s.rows) > 1 else {}
            if assembled and all(assembled.values()):
                used = len(set(assembled.values()))
                label = f"Собранный документ · {len(records)} стр. от {used} " + ("модели" if used == 1 else "моделей")
            if len(records) > 1 or assembled:
                scopes = {}
                if assembled and all(assembled.values()):
                    scopes["mix"] = label
                if len(records) > 1 and all(r and r.status == "ok" for r in records):
                    scopes["all"] = f"Все страницы от {model} ({len(records)})"
                if records[page] and records[page].status == "ok":
                    scopes["page"] = f"Только текущая страница · {s.pages[page].page_id}"
                if not scopes:
                    raise ValueError("Выберите страницу или модель с успешным результатом.")
                current = "mix" if self.pins and "mix" in scopes else ("page" if self.view == "detail" else "all")
                scope = await self.push_screen_wait(ChoiceDialog(
                    f"Сохранить ответ · {model}", scopes, current=current if current in scopes else next(iter(scopes)),
                    note=("Собранный документ: страницы, взятые пробелом, остальные по лучшему баллу на странице."
                          if "mix" in scopes else "В выгрузку попадут только распознанные страницы этой модели.")))
                if scope is None:
                    return
                if scope == "all":
                    page = None
                elif scope == "mix":
                    page, picks = None, assembled
            elif not records[0] or records[0].status != "ok":
                raise ValueError("У этой модели нет результата. Выберите другую.")
            extension = await self.push_screen_wait(ChoiceDialog(
                f"Формат файла · {'собранный документ' if picks else model}", outputs.FORMATS,
                note="Эталон в файл не попадёт." if picks else "Эталон и ответы других моделей в файл не попадут."))
            if not extension:
                return
            if picks:
                content = outputs.export_assembled(s, picks, extension)
                name = outputs.suggested_name(s, "сборка", None, extension)
            else:
                content = outputs.export_text(s, model, page, extension)
                name = outputs.suggested_name(s, model, page, extension)
            target = None
            if self.finder:
                try:
                    target = await asyncio.to_thread(outputs.mac_dialog, "save", name)
                    if not target:
                        return
                except OSError:
                    pass
            directory = Path.home() / "Downloads"
            proposed = (directory if directory.is_dir() else Path.cwd()) / name
            prompt = "Куда сохранить?"
            while True:
                if not target:
                    raw = await self.push_screen_wait(ChoiceDialog(
                        prompt, {}, current=str(proposed),
                        note="Введите новый путь. Существующие файлы сохранятся без изменений."))
                    if not raw:
                        return
                    target = normalize_path(raw)
                if target.suffix.lower() != "." + extension:
                    target = target.with_name(target.name + "." + extension)
                try:
                    await asyncio.to_thread(outputs.save_new, target, content)
                except FileExistsError:
                    prompt = "Такой файл уже есть. Выберите другое имя."
                    proposed = target.with_name(target.stem + "-2." + extension)
                    target = None
                    continue
                break
            self.notice = f"✓ Сохранено   {target}"
        except (OSError, ValueError) as exc:
            self.message = f"x {exc}"
        finally:
            self.choosing = False
            self.paint()

    @work(group="dialogs")
    async def action_open_output(self, kind: str):
        if self.choosing or self.busy or not self.root or not self.snapshot:
            return
        self.choosing = True
        self.message = self.notice = ""
        try:
            if kind == "folder":
                await asyncio.to_thread(outputs.open_local, self.root)
                return
            s = self.snapshot
            page = s.pages[self.page].page_id
            model = s.rows[self.index]["combo_id"]
            params = {"a": model, "page": page}
            if len(s.rows) > 1:
                options = {r["combo_id"]: r["combo_id"] for r in s.rows if r["combo_id"] != model}
                second = await self.push_screen_wait(ChoiceDialog(
                    f"С чем сравнить {model}?", options,
                    note=f"{page} · Локальный отчёт включает изображения страниц и текст."))
                if not second:
                    return
                params["b"] = second
            path = self.report_path
            if not path or not path.is_file():
                self.notice = "Проверяю HTML-отчёт…"
                self.paint()
                path = await asyncio.to_thread(outputs.comparison_report, self.root)
                self.report_path = path
            await asyncio.to_thread(outputs.open_local, path, params)
            self.notice = f"✓ Отчёт открыт   {path.name}"
        except (OSError, ValueError, KeyError) as exc:
            self.message = f"x {exc}"
        finally:
            self.choosing = False
            self.paint()

    def action_leave(self):
        if self.busy:
            if not self.stopping:
                self.stopping = True
                self.paint()
                return
            self.stop_process()
        self.exit()

    def stop_process(self):
        if self.process and self.process.returncode is None:
            try:
                if os.name == "posix":
                    os.killpg(self.process.pid, signal.SIGTERM)
                else:
                    import subprocess
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)],
                                   capture_output=True, timeout=5)
            except OSError:
                pass

    def on_unmount(self):
        self.stop_process()
