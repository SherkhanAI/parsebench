## Summary

<!-- Briefly describe what changed and why. -->

## Testing

<!-- Describe how you tested this change (OS, Python version, commands run). -->

## Checklist

- [ ] Ran the CI test suite: `PYTHONPATH=src uv run --extra tui --with pytest python -m pytest -q tests/`
- [ ] CLI/TUI changes follow [`DESIGN.md`](https://github.com/SherkhanAI/parsebench/blob/main/DESIGN.md) (80×24 terminal width, `--no-color` / `NO_COLOR`, Russian UI copy, clean `--json` stdout)
- [ ] Cloud APIs are never enabled without explicit user opt-in
- [ ] If adding or changing a model preset, updated `src/parsebench/presets.py`, `MODEL_META` in `src/parsebench/recommender.py`, and docs (`MODELS.md`, `README.md`, `README.ru.md`)
- [ ] If changing page execution stages in `src/parsebench/backends/pagerun.py`, bumped `EXECUTOR_VERSION` and kept runtime imports self-contained
- [ ] No private documents, `.parsebench/` artifacts, or API keys are included in this PR
