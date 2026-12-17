"""Terminal arena uses the CLI's decision and never starts OCR while browsing."""
import asyncio
import json
from pathlib import Path

import pytest
from PIL import Image

from parsebench.arena import Snapshot, number_delta
from parsebench.hardware import HardwareProfile
from parsebench.presets import BUILTIN_PRESETS
from parsebench.schema import PageMeta, RunRecord


@pytest.fixture
def run(tmp_path):
    spec = BUILTIN_PRESETS["ppocr5_cpu"]
    (tmp_path / "combos.json").write_text(json.dumps([spec.model_dump()]), encoding="utf-8")
    output = tmp_path / "runs" / spec.id
    output.mkdir(parents=True)
    pages = []
    for i, text in enumerate(["Итого 1250", "Итого 25"]):
        page = PageMeta(page_id=str(i), source_file="p.png", image_relpath="p.png",
                        image_sha256=str(i), width=200, height=100, page_type="scanned",
                        gt_text="Итого 1250", gt_source="reference-file")
        pages.append(page.model_dump())
        rec = RunRecord(combo_id=spec.id, combo_hash=spec.cache_hash() + "-x4", page_id=str(i),
                        page_sha256=str(i), text=text, elapsed_s=1)
        (output / f"{i}.json").write_text(rec.model_dump_json(), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps(pages), encoding="utf-8")
    (tmp_path / "run.json").write_text(json.dumps({
        "settings": {"max_latency_s": 0.5}, "decision": {"winner": None, "status": "no_feasible_candidate"}}), encoding="utf-8")
    return tmp_path


def test_number_differences_match_metric():
    assert number_delta("Итого 1 250,00. 25 25", "1250.00 25 88") == (["25"], ["88"])


def test_progress_and_stale_records(run):
    snapshot = Snapshot.read(run)
    assert snapshot.complete and snapshot.winner is None
    assert snapshot.worst("ppocr5_cpu") == 1
    f = run / "runs/ppocr5_cpu/0.json"
    original = json.loads(f.read_text(encoding="utf-8"))
    for changed in ({"page_sha256": "old"}, {"combo_hash": "old"}, {"page_id": "1"}):
        f.write_text(json.dumps(original | changed), encoding="utf-8")
        current = Snapshot.read(run)
        assert not current.complete and len(current.results) == 1 and current.winner is None
    f.write_text(json.dumps(original | {"status": "error", "error": "ошибка"}), encoding="utf-8")
    assert Snapshot.read(run).errors == 1
    f.write_text(json.dumps(original), encoding="utf-8")
    (run / "run.json").unlink()
    assert Snapshot.read(run).winner is None


def test_keys_at_80_columns(run, monkeypatch):
    from parsebench.tui import Arena

    monkeypatch.setenv("NO_COLOR", "1")
    initial = {p: p.stat().st_mtime_ns for p in run.rglob("*.json")}

    async def check():
        app = Arena(run)
        async with app.run_test(size=(80, 24)) as pilot:
            assert app.no_color and app.view == "results"
            await pilot.press("w", "s")
            assert app.local_page and app.page == 1
            assert app.query_one("#body").max_scroll_y == 0
            await pilot.press("enter")
            assert app.view == "detail"
            await pilot.press("left", "escape")
            assert app.view == "results" and app.page == 0
            await pilot.resize_terminal(120, 36)
            await pilot.press("right")
            assert app.page == 1
    asyncio.run(check())
    assert initial == {p: p.stat().st_mtime_ns for p in run.rglob("*.json")}


def test_local_plan_needs_confirmation(monkeypatch, tmp_path):
    from parsebench import tui

    monkeypatch.chdir(tmp_path)
    Path("invoice.png").touch()
    Path("invoice.txt").touch()
    monkeypatch.setattr(tui, "profile_hardware", lambda: HardwareProfile(
        ram_gb=8, backends={"onnx_cpu": True, "openai_compat_api": True}))
    async def check():
        app = tui.Arena()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("enter", "i", "n", "tab")
            assert app.query_one("#file").value == "invoice.png"
            await pilot.press("enter")
            assert app.view == "thinking"
            await app.planning.wait()
            assert app.view == "plan" and app.chosen == {"ppocr5_cpu"}
            await pilot.press("space", "enter")
            assert app.view == "plan" and not app.chosen
            await pilot.press("space", "minus", "enter")
            assert app.view == "confirm" and app.sample == 2
            await pilot.press("escape", "escape")
            assert app.view == "home" and not app.busy and app.process is None
    asyncio.run(check())
    assert not Path(".parsebench").exists()


def test_quit_during_local_run_requires_confirmation(tmp_path, monkeypatch):
    from parsebench import tui

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tui, "profile_hardware", lambda: HardwareProfile(
        ram_gb=8, backends={"onnx_cpu": True}))
    monkeypatch.setattr(tui.Arena, "launch", lambda self: None)
    stopped = []
    monkeypatch.setattr(tui.Arena, "stop_process", lambda self: stopped.append(self.root))

    async def check():
        app = tui.Arena(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await app.planning.wait()
            await pilot.press("enter", "enter", "q")
            assert app.busy and app.stopping and not stopped
            await pilot.press("q")
        assert stopped
    asyncio.run(check())


def test_description_to_local_run(monkeypatch, tmp_path):
    from parsebench import tui

    monkeypatch.chdir(tmp_path)
    doc = tmp_path / "report.png"
    doc.touch()
    hw = HardwareProfile(ram_gb=8, backends={"onnx_cpu": True, "openai_compat_api": True},
                         env_keys={"OPENAI_API_KEY": True})
    monkeypatch.setattr(tui, "profile_hardware", lambda: hw)
    query = "Сканы на казахском, до 5 секунд, 3 страницы, облако можно"

    async def check():
        app = tui.Arena()
        async with app.run_test(size=(80, 24)) as pilot:
            task = app.query_one("#task")
            assert task.has_focus
            await pilot.press("q", "slash")
            assert task.value == "q/"
            await pilot.press("tab")
            assert task.value == tui.studio.EXAMPLES[0]
            task.value = query
            await pilot.press("enter")
            await app.planning.wait()
            assert app.plan.languages == ["kk"] and app.chosen == {"ppocr5_cpu"}
            assert app.plan.max_latency_s == 5 and app.sample == 3 and not app.plan.cloud_allowed
            assert app.view == "plan" and app.root is None
            await pilot.press("tab")
            assert not app.explain and app.query_one("#body").max_scroll_y == 0
            await pilot.press("minus", "enter")
            assert app.view == "input" and app.sample == 2
            app.query_one("#file").value = "missing.png"
            await pilot.press("enter")
            assert app.view == "input" and app.message
            app.query_one("#file").value = str(doc)
            await pilot.press("enter")
            assert app.view == "confirm" and app.process is None and app.doc == doc
            args = tui.studio.eval_args(app.plan, app.doc, app.selected_ids(), app.sample, tmp_path)
            for flag, val in (("--lang", "kk"), ("--sample", "2"), ("--max-latency", "5.0"),
                              ("--combos", "ppocr5_cpu"), ("--dpi", "160")):
                assert args[args.index(flag) + 1] == val
            assert query not in args
            await pilot.press("escape", "e")
            assert task.has_focus and task.value == query
            task.value = "Счета на русском, важна точность цифр, 3 страницы"
            await pilot.press("enter")
            await app.planning.wait()
            assert not app.explain and app.doc == doc and app.plan.languages == ["ru"]
            args = tui.studio.eval_args(app.plan, doc, app.selected_ids(), app.sample, tmp_path)
            assert args[args.index("--min-num-f1")+1] == "90.0"
            assert "--max-latency" not in args
    asyncio.run(check())


def test_reduced_motion_and_no_candidate(monkeypatch, tmp_path):
    from parsebench import tui

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tui, "profile_hardware", lambda: HardwareProfile(ram_gb=8))
    async def check():
        app = tui.Arena(motion=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("tab", "enter")
            await app.planning.wait()
            assert not app.models and app.view == "plan" and not app.explain
            await pilot.press("enter")
            assert app.view == "plan" and app.process is None
            await pilot.press("e")
            assert app.query_one("#task").has_focus
    asyncio.run(check())


def test_pipeline_sweep_does_not_shift_or_truncate_labels():
    from parsebench.studio import pipeline, pipeline_nodes

    for model in ("ppocr5_cpu", "paddle_quad", "paddle_bbox", "qwen35_4b", "paddle_whole"):
        for pdf in (True, False, None):
            nodes = pipeline_nodes(model, 160, pdf)
            frames = [pipeline(nodes, 76, t) for t in (0, 0.18, 0.38, 1)]
            assert len({frame.plain for frame in frames}) == 1
            assert all(name in frames[0].plain for name in nodes)
            assert all(row.cell_len <= 76 for row in frames[0].split("\n"))
            assert frames[0].spans != frames[-1].spans


def test_guided_choices_and_finder(tmp_path, monkeypatch):
    from parsebench import tui
    from parsebench.dialogs import ChoiceDialog

    monkeypatch.chdir(tmp_path)
    doc = tmp_path / "Счёт 2026.pdf"
    doc.touch()
    picks = iter([None, doc])
    monkeypatch.setattr(tui.outputs, "mac_dialog", lambda kind: next(picks))
    monkeypatch.setattr(tui, "profile_hardware", lambda: HardwareProfile(
        ram_gb=8, backends={"onnx_cpu": True}))

    async def check():
        app = tui.Arena(motion=False)
        app.finder = True
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("ctrl+p", "down", "down", "enter", "escape")
            assert isinstance(app.screen, ChoiceDialog) and app.screen.current == "kk"
            await pilot.resize_terminal(100, 30)
            await pilot.press("enter", "home", "enter", "down", "enter")
            await app.planning.wait()
            assert app.plan.languages == ["kk"]
            assert app.plan.intents["priority"] == "fast"
            await pilot.press("o")
            await app.workers.wait_for_complete()
            assert app.view == "input" and app.doc is None
            await pilot.press("ctrl+o")
            await app.workers.wait_for_complete()
            assert app.view == "confirm" and app.doc == doc
            await pilot.press("a")
            assert app.full and app.process is None
            await pilot.press("a")
            assert not app.full
    asyncio.run(check())


def test_save_selected_page_and_keep_existing_file(run, monkeypatch):
    from parsebench import tui
    from parsebench.dialogs import ChoiceDialog

    existing = run / "итог.txt"
    existing.write_text("старое содержимое", encoding="utf-8")
    monkeypatch.setattr(tui.outputs, "mac_dialog", lambda kind, name: existing)

    async def check():
        app = tui.Arena(run, motion=False)
        app.finder = True
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("right", "enter", "ctrl+s", "enter", "enter")
            await pilot.pause()
            assert isinstance(app.screen, ChoiceDialog)
            assert app.screen.current == str(run / "итог-2.txt")
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            assert "Сохранено" in app.notice and not app.message
            assert (run / "итог-2.txt").read_text(encoding="utf-8") == "Итого 25"
            assert existing.read_text(encoding="utf-8") == "старое содержимое"
    asyncio.run(check())


def test_formats_and_incomplete_export(run):
    from parsebench.outputs import export_text

    snapshot = Snapshot.read(run)
    model = "ppocr5_cpu"
    assert export_text(snapshot, model, None, "txt") == "Итого 1250\n\nИтого 25"
    assert export_text(snapshot, model, None, "md").count("## p.png") == 2
    data = json.loads(export_text(snapshot, model, 1, "json"))
    assert data["model"] == model and len(data["pages"]) == 1
    assert data["pages"][0]["text"] == "Итого 25"
    assert "Итого 1250" not in str(data)
    del snapshot.results[(model, "0")]
    with pytest.raises(ValueError, match="без результата"):
        export_text(snapshot, model, None, "txt")


def test_report_respects_limits_and_preserves_import(run, monkeypatch):
    from parsebench.outputs import comparison_report

    monkeypatch.chdir(run.parent)
    original = run / "report.html"
    original.write_text("предыдущий отчёт", encoding="utf-8")
    path = comparison_report(run)
    html = path.read_text(encoding="utf-8")
    assert original.read_text(encoding="utf-8") == "предыдущий отчёт" and path != original
    data = json.loads(html.split('<script id="report-data" type="application/json">')[1].split("</script>")[0])
    assert data["meta"]["winner_id"] is None
    assert data["leaderboard"][0]["violations"]
    assert not data["leaderboard"][0]["is_winner"]


def test_all_pdf_pages_override_sample(tmp_path, monkeypatch):
    from PIL import Image
    from typer.testing import CliRunner
    from parsebench import cli

    source = tmp_path / "Три страницы.pdf"
    image = Image.new("RGB", (120, 120), "white")
    image.save(source, save_all=True, append_images=[image, image])
    inspected = []

    def inspect(path, out, sample, dpi, explicit, *args, **kwargs):
        inspected.append((sample, explicit))
        raise SystemExit(0)  # end the test before any OCR subprocess starts

    monkeypatch.setattr(cli, "_inspect_or_fail", inspect)
    result = CliRunner().invoke(cli.app, ["eval", "run", str(source), "-n", "1", "--pages", "all",
                                         "-c", "ppocr5_cpu", "-o", str(tmp_path / "out"), "--json"])
    assert result.exit_code == 0, result.output
    assert inspected == [(3, [1, 2, 3])]


@pytest.fixture
def two_models(run):
    """Second model is worse on page 0 and better on page 1."""
    spec = BUILTIN_PRESETS["qwen35_4b"]
    combos = json.loads((run / "combos.json").read_text(encoding="utf-8")) + [spec.model_dump()]
    (run / "combos.json").write_text(json.dumps(combos), encoding="utf-8")
    output = run / "runs" / spec.id
    output.mkdir(parents=True)
    for i, text in enumerate(["Итого 9", "Итого 1250"]):
        rec = RunRecord(combo_id=spec.id, combo_hash=spec.cache_hash() + "-x4", page_id=str(i),
                        page_sha256=str(i), text=text, elapsed_s=1)
        (output / f"{i}.json").write_text(rec.model_dump_json(), encoding="utf-8")
    return run


def test_assembly_takes_best_page_and_respects_pins(two_models):
    from parsebench.outputs import export_assembled

    s = Snapshot.read(two_models)
    picks = s.assembly({})
    assert picks == {"0": "ppocr5_cpu", "1": "qwen35_4b"}
    data = json.loads(export_assembled(s, picks, "json"))
    assert [p["model"] for p in data["pages"]] == ["ppocr5_cpu", "qwen35_4b"]
    assert export_assembled(s, picks, "txt") == "Итого 1250\n\nИтого 1250"
    assert "· qwen35_4b" in export_assembled(s, picks, "md")
    # A pin wins over the score; a pin on a failed page falls back to auto.
    assert s.assembly({"1": "ppocr5_cpu"})["1"] == "ppocr5_cpu"
    del s.results[("ppocr5_cpu", "1")]
    assert s.assembly({"1": "ppocr5_cpu"})["1"] == "qwen35_4b"


def test_space_pins_page_and_saves_assembled_document(two_models, monkeypatch):
    from parsebench import tui

    target = two_models / "сборка.txt"
    monkeypatch.setattr(tui.outputs, "mac_dialog", lambda kind, name: target)

    async def check():
        app = tui.Arena(two_models, motion=False)
        app.finder = True
        async with app.run_test(size=(80, 24)) as pilot:
            model = app.snapshot.rows[app.index]["combo_id"]
            other = next(r["combo_id"] for r in app.snapshot.rows if r["combo_id"] != model)
            await pilot.press("space")
            assert app.pins == {"0": model}
            await pilot.press("space")
            assert app.pins == {}
            # Take page 0 from the other model, keep page 1 on auto.
            app.index = next(i for i, r in enumerate(app.snapshot.rows) if r["combo_id"] == other)
            await pilot.press("space")
            assert app.pins == {"0": other}
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert app.screen.current == "mix"
            await pilot.press("enter", "enter")
            await app.workers.wait_for_complete()
            assert "Сохранено" in app.notice, app.message
    asyncio.run(check())
    # Page 0 pinned to the weaker model, page 1 auto-picked by score.
    assert target.read_text(encoding="utf-8") == "Итого 9\n\nИтого 1250"


def test_document_facts_drive_languages_and_plain_reasons(tmp_path):
    from parsebench.docscan import DocFacts, inspect
    from parsebench.recommender import ComboRecommendation
    from parsebench.studio import model_name, why

    assert DocFacts(pages=1, text_pages=1, scripts={"lat": 400, "cyr": 0}).languages == ["en"]
    facts = DocFacts(pages=2, text_pages=2, scripts={"cyr": 500, "kk": 12, "lat": 20})
    assert facts.languages == ["ru", "kk"] and facts.docs == "general"
    photo = tmp_path / "чек.png"
    photo.touch()
    seen = inspect(photo)
    assert seen.scanned and seen.docs == "scanned" and seen.languages == []
    assert "эталона нет" in seen.summary()

    def rec(cid, score, sec):
        return ComboRecommendation(combo_id=cid, label=cid, est_ram_gb=1, est_sec_page=sec,
                                   reason_ru="", bench_score=score)
    fast, smart, new = rec("ppocr5_cpu", 82.9, 2), rec("qwen35_4b", 86.5, 25), rec("gemma4_1120", None, 30)
    models = [fast, smart, new]
    assert "самая быстрая" in why(fast, models, "сканы") and model_name("qwen35_4b") in why(fast, models, "сканы")
    assert "самая точная" in why(smart, models, "сканы")
    assert "не измерена" in why(new, models, "сканы")


def test_choosing_a_document_shows_real_steps_then_plain_plan(tmp_path, monkeypatch):
    from parsebench import tui

    monkeypatch.chdir(tmp_path)
    doc = tmp_path / "справка.png"
    doc.touch()
    monkeypatch.setattr(tui, "profile_hardware", lambda: HardwareProfile(
        chip="Test CPU", ram_gb=8, backends={"onnx_cpu": True}))

    async def check():
        app = tui.Arena(doc)
        async with app.run_test(size=(80, 24)) as pilot:
            assert app.view == "thinking" and app.steps[0][0] == "Смотрю ваш документ"
            await app.planning.wait()
            await pilot.pause()
            assert all(detail for _, detail in app.steps)
            assert "Test CPU" in app.steps[1][1] and "только процессор" in app.steps[1][1]
            assert app.view == "plan" and app.plan.intents["docs"] == "scanned"
            plain = app.query_one("#data").render().plain
            assert "Быстрый OCR на процессоре" in plain and "Почему:" in plain
            assert app.query_one("#body").max_scroll_y == 0
    asyncio.run(check())


def _pdf(path, pages=4):
    image = Image.new("RGB", (120, 160), "white")
    image.save(path, save_all=True, append_images=[image] * (pages - 1))
    return path


def test_marks_line_and_marking_key_keep_80x24(tmp_path, monkeypatch):
    from parsebench import tui
    from parsebench.marks import marks_path, parse_marks, save_marks

    monkeypatch.chdir(tmp_path)
    doc = _pdf(tmp_path / "отчёт.pdf")
    save_marks(doc, parse_marks({"pages": {"skip": [2]}, "regions": {"1": [{"box": [0, 0, 1, 0.1], "mode": "skip"}]}}))
    monkeypatch.setattr(tui, "profile_hardware", lambda: HardwareProfile(ram_gb=8, backends={"onnx_cpu": True}))
    opened = []
    monkeypatch.setattr(tui.outputs, "open_url", opened.append)

    class Saves:  # браузер «сохранил» новую разметку
        def __init__(self, path):
            self.path = path

        def start(self):
            return "http://127.0.0.1:1/t/"

        def wait(self, timeout):
            marks = parse_marks({"pages": {"include": [1, 3]}})
            save_marks(self.path, marks)
            return {"saved": True, "cleared": False, "describe": marks.describe(4)}

        def stop(self):
            pass

    monkeypatch.setattr(tui.markserver, "MarkSession", Saves)

    async def check():
        app = tui.Arena(doc, motion=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await app.planning.wait()
            await pilot.pause()
            body = app.query_one("#body")
            assert "Разметка   3 из 4 стр., 1 область" in app.query_one("#intro").render().plain
            assert "M  Разметка" in app.query_one("#tools").render().plain
            assert body.max_scroll_y == 0
            await pilot.press("m")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert opened == ["http://127.0.0.1:1/t/"] and app.marking is None
            assert "Разметка сохранена: 2 из 4 стр." in app.notice
            assert "Разметка   2 из 4 стр." in app.query_one("#intro").render().plain
            await pilot.press("enter")
            assert app.view == "confirm" and body.max_scroll_y == 0
            plain = app.query_one("#data").render().plain
            assert "Разметка   2 из 4 стр." in plain and "M  Разметить страницы" in plain
            marks_path(doc).write_text("{", encoding="utf-8")  # битый файл: подсказка, а не падение
            await pilot.press("a")
            assert "файл с ошибкой" in app.query_one("#data").render().plain
    asyncio.run(check())


def test_escape_closes_marking_and_blocks_run(tmp_path, monkeypatch):
    import threading
    from parsebench import tui

    monkeypatch.chdir(tmp_path)
    doc = _pdf(tmp_path / "scan.pdf", pages=2)
    monkeypatch.setattr(tui, "profile_hardware", lambda: HardwareProfile(ram_gb=8, backends={"onnx_cpu": True}))
    monkeypatch.setattr(tui.outputs, "open_url", lambda url: None)
    monkeypatch.setattr(tui.Arena, "launch", lambda self: pytest.fail("run started while marking"))

    class Waits:  # человек ещё размечает в браузере
        def __init__(self, path):
            self.done = threading.Event()

        def start(self):
            return "http://127.0.0.1:1/t/"

        def wait(self, timeout):
            self.done.wait(timeout)
            return None

        def stop(self):
            self.done.set()

    monkeypatch.setattr(tui.markserver, "MarkSession", Waits)

    async def check():
        app = tui.Arena(doc, motion=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await app.planning.wait()
            await pilot.press("enter", "m")
            for _ in range(50):
                if app.marking:
                    break
                await pilot.pause(0.02)
            assert app.marking and app.view == "confirm"
            await pilot.press("enter")
            assert app.view == "confirm" and not app.busy and "Esc" in app.notice
            await pilot.press("escape")
            await app.workers.wait_for_complete()
            assert app.marking is None and app.view == "confirm" and app.notice == "Разметка не изменена."
            assert not (tmp_path / "scan.marks.json").exists()
    asyncio.run(check())
