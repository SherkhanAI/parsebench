"""Terminal arena uses the CLI's decision and never starts OCR while browsing."""
import asyncio
import json
from pathlib import Path

import pytest

from parsebench.arena import Snapshot, number_delta
from parsebench.hardware import HardwareProfile
from parsebench.presets import BUILTIN_PRESETS
from parsebench.schema import PageMeta, RunRecord


@pytest.fixture
def run(tmp_path):
    spec = BUILTIN_PRESETS["ppocr5_cpu"]
    (tmp_path / "combos.json").write_text(json.dumps([spec.model_dump()]))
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
        (output / f"{i}.json").write_text(rec.model_dump_json())
    (tmp_path / "manifest.json").write_text(json.dumps(pages))
    (tmp_path / "run.json").write_text(json.dumps({
        "settings": {"max_latency_s": 0.5}, "decision": {"winner": None, "status": "no_feasible_candidate"}}))
    return tmp_path


def test_number_differences_match_metric():
    assert number_delta("Итого 1 250,00. 25 25", "1250.00 25 88") == (["25"], ["88"])


def test_progress_and_stale_records(run):
    snapshot = Snapshot.read(run)
    assert snapshot.complete and snapshot.winner is None
    assert snapshot.worst("ppocr5_cpu") == 1
    f = run / "runs/ppocr5_cpu/0.json"
    original = json.loads(f.read_text())
    for changed in ({"page_sha256": "old"}, {"combo_hash": "old"}, {"page_id": "1"}):
        f.write_text(json.dumps(original | changed))
        current = Snapshot.read(run)
        assert not current.complete and len(current.results) == 1 and current.winner is None
    f.write_text(json.dumps(original | {"status": "error", "error": "ошибка"}))
    assert Snapshot.read(run).errors == 1
    f.write_text(json.dumps(original))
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
