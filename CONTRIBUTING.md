# Contributing to `parsebench`

Thanks for helping improve `parsebench`. Keep changes small, tested, and aligned with [`DESIGN.md`](DESIGN.md).

## Local setup (`uv`)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SherkhanAI/parsebench.git
cd parsebench

# Run the CLI from the repo using the lockfile
uv run --locked --no-editable parsebench --version
```

Optional dependency groups in `pyproject.toml`:

- `mlx` — Apple Silicon MLX (`mlx`, `mlx-vlm`, `mlx-lm`)
- `torch` — layout detection (`torch`, `torchvision`, `transformers`)
- `cv` — OpenCV + NumPy (also in base dependencies for CPU OCR)
- `api` — OpenAI-compatible Vision API (`httpx`)
- `all` — all extras above

## Running tests

Run the exact test command used in `.github/workflows/ci.yml`:

```bash
# macOS / Linux
PYTHONPATH=src uv run --extra tui --with pytest python -m pytest -q tests/
```

```powershell
# Windows (PowerShell)
$env:PYTHONPATH="src"; uv run --extra tui --with pytest python -m pytest -q tests/
```

To verify wheel packaging (also checked in CI):

```bash
uv build
```

CI runs the test suite, wheel build/install, UTF-8 CLI smoke checks (`--version`, `--help`, `doctor`, `recommend`, `--json`), and end-to-end `ppocr5_cpu` OCR on `windows-latest`, `ubuntu-latest`, and `macos-latest` with Python 3.11 and 3.13.

## Style and UX rules (from `DESIGN.md`)

- **Palette and color:** use tokens from `src/parsebench/ui.py` (`ORANGE`, `AMBER`, `CREAM`, `MINT`, `CORAL`, `STONE`, `BORDER`). Color must never be the sole carrier of meaning — pair it with text or markers (`ok`, `x`, `›`, `^`). Always respect `--no-color` and `NO_COLOR`.
- **Layout and width:** put section headings at column 0, body at column 2 (`GUTTER`), and nested content at column 4. Insert one blank line before each block (`gap()`), none inside. Keep panels ≤88 columns, text ≤100 columns, tables ≤140 columns, and ensure all CLI/TUI screens remain legible at 80×24 (`tests/test_cli_ux.py` enforces 80-column `--help`).
- **Copy and errors:** user-facing CLI/TUI strings are in Russian; model IDs and metric names (`ppocr5_cpu`, `Num-F1`) stay as-is. Report errors with `fail(message, hint)` (what happened + next command), without raw tracebacks. Always attach units to numbers (`1.3 с/стр`, `0.9 GB`, `97.7%`).
- **Commands and `--json`:** keep `<noun> <verb>` command names. Commands used by scripts/agents must emit clean JSON on stdout with `--json` and return `{"error": {"message", "hint", "code"}}` with a non-zero exit code on failure. Never enable external cloud APIs without explicit user opt-in.
- **Page executor (`src/parsebench/backends/pagerun.py`):** `pipeline export` copies this module verbatim into exported services. Keep its imports restricted to `dla`, `readers`, and `schema`, and bump `EXECUTOR_VERSION` whenever execution stages change so cached runs recompute.

## Adding a model preset

1. **Add the preset to `BUILTIN_PRESETS` in `src/parsebench/presets.py`.**
   Define a `ComboSpec` (`src/parsebench/schema.py`) with:
   - `id`: short unique slug (e.g. `my_model`)
   - `label`: display label
   - `dla`: `"none"`, `"ppv4"`, or `"heron"`
   - `rectify`: `"none"`, `"bbox"`, or `"quad"`
   - `adapter`: `"mlx_vlm"`, `"openai_compat"`, `"onnx_cpu"`, or `"mock"`
   - `model_id`: Hugging Face repo ID or OpenAI-compatible model name (plus optional `base_url` / `api_key_env`)
   - `knobs`: runtime settings (`max_side`, `max_tokens`, `prompt`, `max_soft_tokens`, etc.). `ComboSpec.cache_hash()` hashes every field except `label`, so knob tweaks automatically invalidate only that preset's cache.

2. **Add its hardware passport to `MODEL_META` in `src/parsebench/recommender.py`.**
   Set `min_ram_gb`, `est_ram_gb`, `download_gb`, `est_sec_page`, `supports_ru`, `supports_kk`, `supports_skew`, `supports_tables`, `requires_local_mlx`, `requires_dla`, `requires_quad`, and `role_ru` so `parsebench recommend` and `parsebench model list --json` know when it fits a machine.

3. **Add plain-language TUI copy and docs.**
   - Optionally add a short Russian title and description to `MODEL_INFO` in `src/parsebench/studio.py`.
   - Update `MODELS.md`, `README.md`, and `README.ru.md`.

4. **(Optional) Measure on `bench_v2` and update `doc_quality.json`.**
   Follow `research/bench/README.md` to run `bench_v2`, then refresh `src/parsebench/data/doc_quality.json`:
   ```bash
   python research/bench/make_quality_table.py <eval_out_dir> research/bench/v2_data
   ```

5. **Run the test suite** before opening a pull request. Do not commit private documents or `.parsebench/` run artifacts.
