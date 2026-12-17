"""Регрессии P0 из проверки 2026-12-14: ограничения, единый победитель, YAML, облако, экспорт."""
import json
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from parsebench.cli import app
from parsebench.hardware import profile_hardware
from parsebench.recommender import Intents, recommend_configuration

runner = CliRunner()


@pytest.fixture
def doc(tmp_path):
    im = Image.new("RGB", (600, 400), "white")
    for x in range(40, 560):
        for y in range(100, 112):
            im.putpixel((x, y), (0, 0, 0))
    p = tmp_path / "счёт.png"
    im.save(p)
    (tmp_path / "счёт.txt").write_text("Итого 1 250,00 тенге. Қосылған құн салығы 12% — 150,00.", encoding="utf-8")
    return p


def _run(*args):
    r = runner.invoke(app, [*args, "--json"])
    assert r.exit_code in (0, 2), r.output
    return r.exit_code, json.loads(r.stdout)


def test_report_and_export_follow_run_decision(doc, tmp_path):
    out = tmp_path / "o"
    code, d = _run("eval", "run", str(doc), "--workflow", "dry-run", "--out", str(out), "--min-num-f1", "90")
    assert code == 0
    w = d["decision"]["winner"]
    assert w and all(not r["violations"] for r in d["leaderboard"] if r["combo_id"] == w)
    _, rep = _run("eval", "report", str(out))
    assert rep["decision"]["winner"] == w
    _, ex = _run("pipeline", "export", str(out), "--out", str(tmp_path / "svc"))
    assert ex["combo"]["id"] == w


def test_no_feasible_candidate_means_no_winner(doc, tmp_path):
    out = tmp_path / "o"
    _, d = _run("eval", "run", str(doc), "--workflow", "dry-run", "--out", str(out), "--max-latency", "0.0001")
    assert d["winner"] is None and d["decision"]["status"] == "no_feasible_candidate"
    code, err = _run("pipeline", "export", str(out), "--out", str(tmp_path / "svc"))
    assert code == 2 and "error" in err
    code, _ = _run("pipeline", "export", str(out), "--combo", "mock_fast", "--out", str(tmp_path / "svc"))
    assert code == 0


def test_yaml_settings_are_applied(doc, tmp_path):
    cfg = tmp_path / "p.yaml"
    cfg.write_text("languages: [kk]\ndpi: 160\nsample_pages: 1\nmax_latency_s: 10\n"
                   "combos:\n- {id: mock_fast, label: m, dla: none, rectify: none, adapter: mock, model_id: mock}\n", encoding="utf-8")
    out = tmp_path / "o"
    _, d = _run("eval", "run", str(doc), "--config", str(cfg), "--out", str(out))
    assert d["settings"] == {"languages": ["kk"], "sample_pages": 1, "dpi": 160, "max_side": 3200, "max_latency_s": 10.0, "min_num_f1": None}
    _, d2 = _run("eval", "run", str(doc), "--config", str(cfg), "--out", str(out), "--dpi", "200")
    assert d2["settings"]["dpi"] == 200  # флаг важнее YAML


def test_cloud_needs_explicit_permission():
    pc = profile_hardware().model_copy(update=dict(os="Windows", arch="x86_64", backends={
        "mlx": False, "torch_dla": False, "opencv_quad": False, "openai_compat_api": True}, cached_presets=[]))
    for q in ("можно через API, сканы чеков", "Сначала хотел через облако, но безопасники запретили", ""):
        p = recommend_configuration(pc, q)
        ids = [s.combo_id for s in p.selected]
        assert "openai_gpt4o_mini" not in ids and not any(i.startswith("mock") for i in ids), (q, ids)
        assert p.status == "no_compatible_backend" and not p.cloud_allowed
    p = recommend_configuration(pc, "сканы", explicit=Intents(where="cloud"))
    assert p.cloud_allowed and [s.combo_id for s in p.selected] == ["openai_gpt4o_mini"]


def test_export_runs_the_same_executor(doc, tmp_path):
    """Экспорт кладёт копию исполнителя: стадии и текст совпадают с прогоном."""
    import subprocess
    import sys

    from parsebench.backends.dla import DLARunner
    from parsebench.backends.pagerun import run_page
    from parsebench.backends.readers import make_reader
    from parsebench.exporter import export_pipeline
    from parsebench.presets import BUILTIN_PRESETS

    combo = BUILTIN_PRESETS["mock_fast"]
    svc = tmp_path / "svc"
    export_pipeline(combo, svc)
    code = (svc / "parsebench_runtime" / "pagerun.py").read_text(encoding="utf-8")
    assert "from .dla import" in code and "parsebench." not in code.replace("parsebench_runtime", "").split('"""', 2)[2]
    img = Image.open(doc).convert("RGB")
    ref = run_page(img, combo, DLARunner(combo.dla), make_reader(combo))
    res = subprocess.run([sys.executable, "-I", str(svc / "pipeline.py"), str(doc), "--trace"],
                         capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stderr.splitlines()[0])["stages"] == ref["stages"]
    assert res.stdout.split("\n", 1)[1].strip() == ref["text"].strip()


def test_adding_reference_later_rescores_cached_runs(doc, tmp_path):
    ref = doc.with_suffix(".txt")
    text = ref.read_text(encoding="utf-8")
    ref.unlink()
    out = tmp_path / "o"
    _, d1 = _run("eval", "run", str(doc), "--workflow", "dry-run", "--out", str(out))
    assert d1["reference"]["with_reference"] == 0 and d1["leaderboard"][0]["num_f1"] is None
    ref.write_text(text, encoding="utf-8")
    _, d2 = _run("eval", "run", str(doc), "--workflow", "dry-run", "--out", str(out))  # без --force: кэш распознавания
    assert d2["reference"]["with_reference"] == 1 and d2["leaderboard"][0]["num_f1"] is not None


def test_weak_windows_pc_gets_cpu_engine():
    pc = profile_hardware().model_copy(update=dict(os="Windows", arch="x86_64", ram_gb=8, backends={
        "mlx": False, "torch_dla": False, "opencv_quad": True, "onnx_cpu": True, "openai_compat_api": True}, cached_presets=[]))
    for q in ("сканы накладных на казахском, только локально", "финансовые отчёты", "быстро, старый ноутбук"):
        p = recommend_configuration(pc, q)
        assert p.status == "ok" and [s.combo_id for s in p.selected] == ["ppocr5_cpu"], (q, p.selected)
