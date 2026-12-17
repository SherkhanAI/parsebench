"""UX-контракт CLI: автодополнение, --no-color, справка в узком терминале (80 колонок) и на русском."""
import os
import re
from pathlib import Path

import pytest

from typer.testing import CliRunner

from parsebench import cli

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def test_combo_completion_handles_comma_lists():
    got = [v for v, _ in cli._complete_combos("ppocr5_cpu,paddle_")]
    assert "ppocr5_cpu,paddle_bbox" in got and "ppocr5_cpu,paddle_quad" in got
    assert all(v.startswith("ppocr5_cpu,paddle_") for v in got)


def test_lang_completion():
    assert cli._complete_langs("ru,k") == ["ru,kk"]
    assert "ru" in cli._complete_langs("")


def test_help_fits_80_columns_and_is_russian():
    r = CliRunner()
    for args in (["--help"], ["eval", "run", "--help"], ["recommend", "--help"], ["mark", "--help"]):
        res = r.invoke(cli.app, args, env={"COLUMNS": "80", "NO_COLOR": "1"}, terminal_width=80)
        assert res.exit_code == 0, res.output
        text = ANSI.sub("", res.output)
        assert max(len(line) for line in text.splitlines()) <= 80, args
        assert "Show this message" not in text and "Install completion" not in text, args
    text = ANSI.sub("", r.invoke(cli.app, ["eval", "run", "--help"], env={"COLUMNS": "80"}).output)
    order = [text.index(f"─ {p} ") for p in ("Документы", "Модели", "Ограничения", "Вывод")]
    assert order == sorted(order), "группы параметров идут в порядке работы: документы → модели → ограничения → вывод"


def test_no_color_flag_propagates(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    res = CliRunner().invoke(cli.app, ["--no-color", "model", "list"])
    assert res.exit_code == 0, res.output
    assert os.environ.get("NO_COLOR") == "1"
    assert not ANSI.search(res.output)
    cli.console.no_color = False
    os.environ.pop("NO_COLOR", None)


def test_bare_terminal_launches_textual(monkeypatch):
    from parsebench.tui import Arena

    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "profile_hardware", lambda: pytest.fail("hardware lookup before UI"))
    calls = []
    monkeypatch.delenv("PARSEBENCH_REDUCE_MOTION", raising=False)
    monkeypatch.setattr(Arena, "run", lambda self: calls.append((self.initial, self.motion)))
    for args in ([], ["--no-motion"], ["tui", "docs", "--no-motion"]):
        result = CliRunner().invoke(cli.app, args)
        assert result.exit_code == 0, result.output
    assert calls == [(None, True), (None, False), (Path("docs"), False)]


def test_classic_and_scripts_skip_textual(monkeypatch):
    from parsebench import wizard
    from parsebench.hardware import HardwareProfile

    monkeypatch.setattr(cli, "_open_arena", lambda *a: pytest.fail("unexpected TUI"))
    monkeypatch.setattr(cli, "profile_hardware", HardwareProfile)
    calls = []
    monkeypatch.setattr(wizard, "run_interactive_wizard", lambda **kw: calls.append(kw))
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    runner = CliRunner()
    assert runner.invoke(cli.app, ["--classic"]).exit_code == 0
    assert len(calls) == 1
    assert runner.invoke(cli.app, ["doctor", "--json"]).exit_code == 0
    monkeypatch.setattr(cli, "_interactive", lambda: False)
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0 and "parsebench --help" in result.output
    assert len(calls) == 1
