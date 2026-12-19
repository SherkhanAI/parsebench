<h1 align="center">parsebench</h1>

<p align="center">
  Pick, compare, and export local OCR pipelines on your own PDFs and scans.
</p>

<p align="center">
  <a href="https://github.com/SherkhanAI/parsebench/actions/workflows/ci.yml"><img src="https://github.com/SherkhanAI/parsebench/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="https://github.com/SherkhanAI/parsebench/blob/main/LICENSE"><img src="https://img.shields.io/github/license/SherkhanAI/parsebench" alt="Apache-2.0 license"></a>
</p>

<p align="center">
  <strong>English</strong> | <a href="https://github.com/SherkhanAI/parsebench/blob/main/README.ru.md">Русский</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/SherkhanAI/parsebench/main/docs/demo.gif" alt="parsebench looks at a scanned PDF and the computer, picks three local models, then shows which one read the pages best" width="800"><br>
  <sub>A real run on a two-page synthetic scan (Russian invoice + Kazakh certificate) on an Apple M5: document and computer check, model plan, results.</sub>
</p>

---

## What it does

- **Inspects your document and your computer.** Reads page count, PDF text layer, and detected alphabets from the file, and checks your CPU, RAM, GPU, free disk space, and installed engines.
- **Suggests models that fit your computer and explains why.** Matches your description (or three short choices: language, document type, priority) to measured benchmarks and your hardware, showing estimated speed, memory, and why other models were skipped.
- **Runs them on your pages.** Tests sampled pages (or a whole PDF) in isolated subprocesses with per-page caching. Supports PDF, PNG, JPG, WEBP, TIFF, and HEIC (iPhone photos via `sips` on macOS).
- **Shows which model read best.** Measures accuracy whenever a reference text exists (clean PDF text layer or a sidecar `.txt`/`.md` file) and runs four deterministic zero-label health checks when it does not. Generates a standalone local `report.html` with side-by-side comparison and Blind Human A/B voting.
- **Lets you mark what matters.** `parsebench mark report.pdf` opens a local page in your browser: click pages to skip them, or drag a box to parse only one area or hide a header, stamp, or signature. Every later run uses the marks automatically.
- **Assembles the final document from the best page answers.** Pin any model's output on any page (`Space`), let parsebench pick the best answer for the rest, and save one TXT, Markdown, or JSON file (`Ctrl+S`) — or export the winning pipeline as standalone Python code (`pipeline.py`).
- **Stays local by default.** Your documents stay on your machine unless you explicitly opt into an OpenAI-compatible Vision API.

<table>
  <tr>
    <td width="50%"><img src="https://raw.githubusercontent.com/SherkhanAI/parsebench/main/docs/plan.png" alt="Plan screen: three models with accuracy, speed, memory and a plain reason for each"></td>
    <td width="50%"><img src="https://raw.githubusercontent.com/SherkhanAI/parsebench/main/docs/results.png" alt="Results screen: leaderboard, per-page score and the OCR text"></td>
  </tr>
  <tr>
    <td align="center"><sub>Plan: why each model was picked</sub></td>
    <td align="center"><sub>Results: who read your pages best</sub></td>
  </tr>
</table>

---

## Install

Requires Python 3.11 or newer. The base install includes the Textual terminal UI and the `ppocr5_cpu` CPU OCR engine (ONNX Runtime, 13 MB of weights), so it works without a GPU.

Install from GitHub with [uv](https://docs.astral.sh/uv/). Run `parsebench` and choose a PDF or image. The first OCR run downloads the model weights.

```bash
uv tool install --python 3.12 "parsebench @ git+https://github.com/SherkhanAI/parsebench.git@main"
parsebench
```

The base install has one CPU model. To compare it with local vision models on an Apple Silicon Mac, use the full install.

```bash
uv tool install --force --python 3.12 "parsebench[all] @ git+https://github.com/SherkhanAI/parsebench.git@main"
```

<details>
<summary>Optional extras and source installs</summary>

```bash
pipx install "parsebench @ git+https://github.com/SherkhanAI/parsebench.git@main"
# or
curl -fsSL https://raw.githubusercontent.com/SherkhanAI/parsebench/main/install.sh | sh
```

From [`pyproject.toml`](https://github.com/SherkhanAI/parsebench/blob/main/pyproject.toml):

- `parsebench[mlx]` — Apple Silicon MLX (`mlx`, `mlx-vlm`, `mlx-lm`; `darwin/arm64` only)
- `parsebench[torch]` — layout detection (`torch`, `torchvision`, `transformers`)
- `parsebench[cv]` — OpenCV + NumPy (also installed in base for CPU OCR)
- `parsebench[api]` — OpenAI-compatible Vision API client (`httpx`)
- `parsebench[all]` — all of the above

From a local clone:

```bash
uv run --locked --no-editable parsebench
python -m pip install .              # base + CPU OCR
python -m pip install ".[mlx,torch]" # Apple Silicon MLX + PP-DocLayoutV4
```

</details>

---

## Quickstart

### 1. Interactive TUI (default)

Run `parsebench` in a terminal. The interactive interface is currently in Russian and walks through four screens (piped output and subcommands stay non-interactive):

```bash
parsebench                   # start the interactive TUI
parsebench tui ./docs        # start with a file, folder, or existing run folder
parsebench --no-motion       # disable startup/plan animations (or PARSEBENCH_REDUCE_MOTION=1)
parsebench --classic         # previous step-by-step terminal wizard
```

**Screens:**

1. **Home (`Подбор OCR`)** — describe your documents in plain words (or press `Ctrl+P` to choose language, document type, and priority from three menus). Attach a document with `Ctrl+O` (Finder on macOS) or `Ctrl+L` (type, paste, or drag a path), or pick a recent run/file with `↑` `↓`.
2. **Plan (`План проверки`)** — review the detected task, your hardware, and up to three local models with benchmark score, estimated speed, RAM, and pipeline diagram. Toggle models with `Space`, change sample size (`1`–`16` pages) with `-` / `+`, edit the task with `E`, reopen questions with `P`, or switch the file with `O`.
3. **Confirm (`Подтверждение`)** — verify languages, page count, DPI, and limits. For a single PDF, press `A` to switch between sampled pages and all pages (`--pages all`). Press `M` to [mark pages and regions](#3-mark-pages-and-regions-parsebench-mark) in the browser; the `Разметка` line then shows what is marked (`5 из 12 стр., 2 области`). Press `Enter` to start a run in `.parsebench/arena-*`.
4. **Results (`Арена OCR`) & Page detail (`Разбор страницы`)** — watch progress per model (score, `Num-F1`, s/page, RAM, ok/errors) and inspect each page's quality bar. Press `Enter` to compare OCR text against the reference and inspect missing/extra numbers. Press `Space` to pick a model for the current page in the assembled document, `Ctrl+S` to save, `H` to open `report.html`, or `F` to open the run folder.

**Main keys:**

| Screen | Keys | Action |
|---|---|---|
| Home | `Ctrl+P` · `Ctrl+O` · `Ctrl+L` · `Tab` | Pick answers · open file (Finder on macOS) · type path · cycle prompt examples |
| Plan | `↑` `↓` · `Space` · `-` `+` · `M` · `Enter` | Select model · enable/disable model · change sample pages (1–16) · mark pages and regions · continue |
| Confirm | `A` · `M` · `Enter` · `Esc` | Toggle full PDF vs sample · mark pages and regions · start local OCR run · back to plan |
| Results | `↑` `↓` · `←` `→` · `W` · `S` | Select model · switch page · jump to worst page · toggle full-run vs current-page table |
| Results / Detail | `Enter` · `Space` · `Ctrl+S` · `H` · `F` | Open full page text · pin model for this page · save TXT/MD/JSON · open HTML compare · open folder |
| Any | `Esc` · `Q` | Back (or stop active run) · quit (press `Q` twice to stop an active run) |

<details>
<summary>More TUI details: assembled documents, read-only run viewer, and path shortcuts</summary>

- **Assembled document (`Ctrl+S`):** when multiple models ran, `Ctrl+S` offers to combine their outputs into one file. Pages pinned with `Space` use your chosen model; other pages with a reference use the highest page score; pages without a reference use the run leader (health checks do not measure accuracy). Markdown exports include the model name in each page heading; JSON records the model per page.
- **Inspecting an existing run:** pass a folder containing `manifest.json` and `combos.json` (`parsebench tui .parsebench`). The TUI polls every 2 seconds and never writes into the opened folder. Until `run.json` and all pages finish, the status stays preliminary.
- **Paths & folders on macOS:** press `Ctrl+L` then `Ctrl+F` to open a folder in Finder. Drag-and-drop paths with quotes, escaped spaces (`\ `), or `file://` URLs are normalized automatically.
- **HTML report:** inside `report.html`, the "Скачать TXT" button downloads a single page from the selected model.

</details>

### 2. Most useful CLI commands

```bash
# 1. Check CPU, RAM, GPU, disk space, installed backends, and cached models
parsebench doctor

# 2. Recommend models for your hardware and task (and save parsebench.yaml)
parsebench recommend "сканы счетов на казахском с телефона, быстрее 10 сек" --save parsebench.yaml

# 3. Run combination evals in isolated subprocesses and open report.html
parsebench eval run ./my_pdfs --lang ru,kk --sample 4 --out .parsebench --open

# 4. Export the winning combination as standalone Python code (pipeline.py + runtime)
parsebench pipeline export .parsebench --winner --out ./ocr_service
```

<details>
<summary>Full CLI reference, built-in workflows, shell completion, and decision-model benchmarks</summary>

#### Catalog, data, reports, and starter config

```bash
parsebench model list                           # list built-in presets (--adapter mlx_vlm|openai_compat|onnx_cpu|mock)
parsebench model get paddle_quad                # show preset schema, knobs, and cache hash
parsebench workflow list                        # list built-in workflows
parsebench workflow get financial-ru-kk         # show workflow combos and constraints
parsebench init --lang ru,kk --out parsebench.yaml
parsebench dataset inspect ./my_pdfs --sample 6 --out .parsebench
parsebench mark report.pdf                      # mark pages and regions in the browser → report.marks.json
parsebench mark report.pdf --no-open --timeout 60   # only print the local address, wait up to 60 min
parsebench eval run ./my_pdfs --workflow financial-ru-kk --out .parsebench --open
parsebench eval run ./my_pdfs --config parsebench.yaml --max-latency 10 --min-num-f1 90
parsebench eval run report.pdf --pages all --out .parsebench
parsebench eval report .parsebench --open       # rebuild leaderboard and report.html from cache
parsebench pipeline export .parsebench --combo paddle_quad --out ./ocr_service
```

Without `--combos`, `--workflow`, or `--config`, `eval run` automatically picks local models that fit the current machine (falling back to `ppocr5_cpu`). Pass `--force` to ignore cached `(combo, page)` results.

#### Built-in workflows (`parsebench workflow list`)

| Workflow ID | Purpose | Combos |
|---|---|---|
| `financial-ru-kk` | Russian & Kazakh financial reports, dense tables, accounting negatives (`min_num_f1 >= 90`) | `paddle_quad, qwen35_4b, granite_500m, gemma4_1120` |
| `scanned-mobile` | Skewed scans and phone photos (no-DLA vs BBox vs Quad ablation) | `paddle_whole, paddle_bbox, paddle_quad, qwen35_4b` |
| `fast-edge` | Low-latency local Apple Silicon (`<= 15 s/page`) | `paddle_quad, granite_500m` |
| `gemma-tokens-ab` | Single-knob Gemma-4 vision-token ablation (`max_soft_tokens`: `280` vs `1120`) | `gemma4_280, gemma4_1120` |
| `dry-run` | Zero-GPU smoke test of CLI, health detectors, HTML report, and export | `mock_fast, mock_loop, mock_cjk_leak` |

#### Shell completion and plain output

```bash
parsebench --install-completion                     # Tab completes commands, --combos, --workflow, --lang
parsebench eval run docs/ -c ppocr5_cpu,pa<Tab>     # completes paddle_bbox / paddle_quad / paddle_whole
parsebench --no-color eval run docs/                # or NO_COLOR=1 for logs and CI
```

CLI formatting rules are documented in [`DESIGN.md`](https://github.com/SherkhanAI/parsebench/blob/main/DESIGN.md).

#### Decision models (`decide`: T3 OCR routing)

Turn completed eval runs into a labelled routing dataset (`accept`, `retry_other_combo`, `raise_tokens`, `human_review`, `unsure`) and benchmark decision models (accuracy, macro-F1, ECE, Brier, Decision Score, abstention, latency, and `ru`/`kk`/`en` slices):

```bash
parsebench decide label .parsebench -o labels_t3.jsonl
parsebench decide bench labels_t3.jsonl \
  -m rules \
  -m mlx:mlx-community/Qwen3.5-4B-MLX-4bit \
  -m decider:perplexity-ai/pplx-decider-flash-v1.3 \
  --abstain-below 0.7 -o bench_t3.json
```

Model specs: `rules`, `mlx:<hf_repo>`, `decider:<hf_repo>`, `openai:<model>@<base_url>`. Background notes: [`research/decision_models.md`](https://github.com/SherkhanAI/parsebench/blob/main/research/decision_models.md).

</details>

### 3. Mark pages and regions (`parsebench mark`)

Reports often have covers, appendices, headers, stamps, and signatures you do not want to parse, or you only care about one table. Mark them once:

```bash
parsebench mark report.pdf              # opens a local page in your browser
parsebench mark report.pdf --no-open    # only print the address (remote shell, AI agents)
```

- **Pages:** click a page to skip it, click again to bring it back (`Shift`-click marks a range).
- **Regions:** press «Области» under a page and drag a box: «Распознать только это» (parse only this area, key `1`) or «Скрыть это» (hide a header, stamp, or signature, key `2`). «На все страницы» copies the boxes to every selected page, and `V` shows exactly what the model will see.
- **Save:** the marks are written next to the document as `report.marks.json`, and the command prints a summary. `eval run`, `dataset inspect`, and the TUI apply them automatically, with no extra flags. In the TUI, press `M` on the plan or confirm screen.

Skipped pages are never parsed, even with `--pages` or "whole PDF". A page with "parse" boxes is cropped to them, "skip" boxes are painted white, and the PDF text-layer reference is cut to the same area (a character counts if its center is inside). Reference files you wrote yourself (`report.p3.txt`) are used as they are, so they should describe the marked area. Changing marks re-renders only the affected pages; cached OCR results for unchanged pages are reused.

<details>
<summary>Marks file format (for scripts and AI agents)</summary>

```json
{"version": 1,
 "pages": {"include": "all", "skip": [1, 12]},
 "regions": {"3": [{"box": [0.05, 0.12, 0.95, 0.55], "mode": "parse"},
                   {"box": [0.6, 0.85, 0.95, 0.98], "mode": "skip"}]}}
```

`include` is `"all"` or a list of 1-based pages, and `skip` always wins. `box` is `[x0, y0, x1, y1]` in fractions (0..1) of the page as displayed, from the top-left corner. Photos use page `1`. The page is served from `127.0.0.1` on a random port with a random token in the URL; it loads no external scripts or fonts and stops after saving, `Ctrl+C`, or `--timeout` (30 minutes by default).

</details>

---

## How models are chosen

Measured on **bench_v2** (45 Russian/Kazakh pages, Apple M5, `parsebench eval run`, single evaluator; `ppocr5_cpu` uses `min_side=2000` upscaling). Five of the seven document groups are shown below; see the full table in [`research/bench/RESULTS_v2.md`](https://github.com/SherkhanAI/parsebench/blob/main/research/bench/RESULTS_v2.md).

| Document group (pages) | `ppocr5_cpu` | `paddle_bbox` | `paddle_quad` | `qwen35_4b` | `granite_500m` |
|---|---:|---:|---:|---:|---:|
| KZ real documents (12) | 77.8 | 78.9 | 77.5 | **84.6** | 74.6 |
| RU scans (3) | 98.3 | 92.7 | 92.6 | **99.3** | 92.3 |
| RU low quality (3) | 88.0 | 80.6 | 81.6 | **92.5** | 83.8 |
| RU angled photos (3) | 93.7 | 69.8 | 91.0 | **95.4** | 90.5 |
| Annual reports (18) | 79.6 | 80.6 | 80.1 | **80.8** | 77.7 |
| **Overall (45)** | 82.9 | 79.9 | 80.8 | **86.5** | 80.6 |
| Numbers (`Num-F1`) | **91.4** | 85.5 | 86.4 | 91.2 | 86.2 |
| Kazakh letters | 86.1\* | 83.8 | 82.6 | **91.8** | 82.2 |
| Speed (s/page, M5) | **1.4** | 11.0 | 9.2 | 26.1 | 18.8 |

<sub>* From the A/B run with <code>min_side=2000</code> upscaling; the other <code>ppocr5_cpu</code> RU and annual-report rows did not change. The two omitted 3-page groups (RU clean originals and RU print defects) are in <a href="https://github.com/SherkhanAI/parsebench/blob/main/research/bench/RESULTS_v2.md">RESULTS_v2.md</a>. The 3-page RU groups are small, so test on your own documents with <code>eval run</code>.</sub>

Each page is scored from 0 to 100 with `composite = 0.40 * Token-F1 + 0.35 * Num-F1 + 0.25 * (1 - NED)`, where `Num-F1` normalizes thousand spaces and accounting negatives like `(328 647)` to `-328647`. When recommending models, `parsebench recommend` filters out presets that do not fit your RAM, installed backends, Kazakh language requirement, or latency budget, then ranks the remaining models by their measured `bench_v2` score for your document type (`forms`, `scanned`, `photo`, `financial`, or `general`, stored in [`doc_quality.json`](https://github.com/SherkhanAI/parsebench/blob/main/src/parsebench/data/doc_quality.json)) minus a speed penalty: `score - λ * log10(sec/page)`, with `λ = 8` for `fast`, `3` for `balanced`, and `0` for `accuracy`. On angled photos, quad rectification lifts Paddle from `69.8` (`paddle_bbox`) to `91.0` (`paddle_quad`); on clean scans, `ppocr5_cpu` trails `qwen35_4b` by about 1 point while running ~19× faster.

---

## Models

Built-in presets from [`src/parsebench/presets.py`](https://github.com/SherkhanAI/parsebench/blob/main/src/parsebench/presets.py) and [`MODELS.md`](https://github.com/SherkhanAI/parsebench/blob/main/MODELS.md). Measured speeds are from `bench_v2` on Apple M5; unmeasured presets show catalog estimates (`est.`).

| Preset ID | What it is | Runs on | Speed |
|---|---|---|---|
| `ppocr5_cpu` | PP-OCRv5 line detector + Cyrillic recognizer (ONNX, 13 MB, Apache-2.0) | CPU on macOS, Linux, Windows (base install, ≥2 GB RAM) | 1.4 s/page |
| `paddle_quad` | PP-DocLayoutV4 + 4-point quad rectification + PaddleOCR-VL-1.8 (0.9B, 8-bit) | Apple Silicon (`[all]`: MLX + PyTorch + OpenCV, ≥8 GB RAM) | 9.2 s/page |
| `paddle_bbox` | PP-DocLayoutV4 + rectangular crops + PaddleOCR-VL-1.8 (0.9B, 8-bit) | Apple Silicon (`[mlx,torch]`, ≥8 GB RAM) | 11.0 s/page |
| `paddle_whole` | PaddleOCR-VL-1.8 (0.9B, 8-bit) on full page without layout detection | Apple Silicon (`[mlx]`, ≥8 GB RAM) | ~6.5 s/page (est.) |
| `qwen35_4b` | Qwen3.5-4B (MLX 4-bit VLM, whole page, `no_think=True`) | Apple Silicon (`[mlx]`, ≥12 GB RAM) | 26.1 s/page |
| `granite_500m` | IBM Granite-Docling v2 500M (MLX VLM, whole page) | Apple Silicon (`[mlx]`, ≥6 GB RAM) | 18.8 s/page |
| `gemma4_1120` | Gemma-4-12B (MLX 4-bit VLM, `max_soft_tokens=1120`, `repetition_penalty=1.05`) | Apple Silicon (`[mlx]`, ≥20 GB RAM) | ~60 s/page (est.) |
| `gemma4_280` | Gemma-4-12B (MLX 4-bit VLM, `max_soft_tokens=280`, ablation baseline) | Apple Silicon (`[mlx]`, ≥20 GB RAM) | ~120 s/page (est.) |
| `qwen35_9b` | Qwen3.5-9B | Apple Silicon (`[mlx]`, ≥16 GB RAM) | ~60 s/page (est.) |
| `chandra2` | Chandra OCR 2 | Apple Silicon (`[mlx]`, ≥12 GB RAM) | ~50 s/page (est.) |
| `ovisocr3` | OvisOCR3 | Apple Silicon (`[mlx]`, ≥8 GB RAM) | ~12 s/page (est.) |
| `deepseek_v41_flash`, `qwen4_max`, `gemini4_hydrogen` | OpenRouter | `[api]` + `OPENROUTER_API_KEY` | [bench_kk](https://github.com/SherkhanAI/parsebench/blob/main/research/bench_kk/RESULTS.md) |
| `openai_gpt4o_mini` | OpenAI-compatible Vision API (`gpt-4o-mini` or custom `base_url`: vLLM, OpenRouter, Ollama) | External or self-hosted API (`[api]` + API key or `base_url`) | ~4.5 s/page (est.) |
| `mock_fast` / `mock_loop` / `mock_cjk_leak` | Deterministic dry-run stubs (clean, repetition loop, CJK leak) | Any CPU (base install, no downloads) | ~0.1–0.3 s/page |

See [`MODELS.md`](https://github.com/SherkhanAI/parsebench/blob/main/MODELS.md) or run `parsebench model list --json` for full knobs and hardware passports.

---

## For AI agents

Use `--json` on agent commands for machine-readable stdout (no banner, no ANSI color escapes; failures return `{"error": {"message", "hint", "code"}}` with a non-zero exit code).

Pair the CLI with [`skills/parsebench/SKILL.md`](https://github.com/SherkhanAI/parsebench/blob/main/skills/parsebench/SKILL.md) and [`MODELS.md`](https://github.com/SherkhanAI/parsebench/blob/main/MODELS.md) so **Claude Code, Antigravity, Cursor, and Codex** can inspect hardware, map a user's request to structured parameters (`parsebench recommend --schema` / `--intents`), run evaluations, and export a pipeline:

```bash
parsebench doctor --json
parsebench recommend --lang kk,ru --docs financial --where local --ram 16 --json
parsebench eval run ./my_pdfs --workflow financial-ru-kk --out .parsebench --json
parsebench pipeline export .parsebench --winner --out ./ocr_service --json
parsebench mark report.pdf --no-open --json     # line 1: {"event": "ready", "url"}; line 2: the saved result
```

`mark --json` is the one streaming command: it prints the `url` for the person immediately and a second JSON line (`saved`, `summary`, `marks`) once they save. An agent can also write `report.marks.json` itself using the [format above](#3-mark-pages-and-regions-parsebench-mark); `eval run --json` lists the applied marks in `marks`.

In `recommend --json`, `recommendation.intent_sources` reports whether each field came from `flag`, `text`, `model`, `default`, or `hardware`, and `clarify_ru` lists ambiguities to confirm before running a long evaluation. Cloud APIs are never enabled from free text alone — an agent must pass `--where cloud` only after explicit user confirmation.

---

## Privacy

- **Documents stay local by default.** The interactive TUI disables cloud presets. `parsebench recommend` never enables cloud models from free-text input — only when you explicitly pass `--where cloud`. The built-in text intent parser (`t1_student.json`, 0.37 MB pure Python) runs offline.
- **Model weight downloads.** The first time you run a local model (`ppocr5_cpu`, MLX VLMs, or PyTorch layout models), weights are downloaded from Hugging Face into the local cache (`~/.cache/huggingface/hub` or `HF_HUB_CACHE`). For `ppocr5_cpu`, revisions are pinned and you can point `PARSEBENCH_CPU_OCR_DIR` to pre-downloaded ONNX files for offline machines. No document data is sent during weight downloads.
- **External APIs.** Selecting `openai_gpt4o_mini`, an OpenRouter preset or a custom `openai_compat` configuration sends page images to the configured endpoint. Check the address before starting. The warning is suppressed in `--json` mode. With an API configured, `recommend --llm` can send the task description and hardware profile. Use `--where local` for local recommendations.
- **Marking page.** `parsebench mark` serves its page only on `127.0.0.1` with a random token in the URL. Page images are rendered on your machine and are never uploaded.
- **Sharing `report.html`.** The HTML report works offline over `file://` with zero external CDN dependencies, and embeds page images, OCR text, and any reference text inside the file. Treat `report.html` with the same confidentiality as the source documents.

---

## FAQ

**I do not have a GPU. Will parsebench work?**
Yes. The base install includes `ppocr5_cpu` (PP-OCRv5 on ONNX Runtime, 13 MB of weights, ~0.8–0.9 GB RAM). It runs on CPU on macOS, Linux, and Windows. Local VLM presets (`paddle_*`, `qwen35_4b`, `granite_500m`, `gemma4_*`) require Apple Silicon (MLX).

**Does it read Kazakh letters accurately?**
Yes. `ppocr5_cpu` (official PaddlePaddle Cyrillic dictionary) and the main local/API presets (`paddle_*`, `qwen35_4b`, `granite_500m`, `gemma4_1120`, `openai_gpt4o_mini`) support all 9 Kazakh Cyrillic letters (`ә, ғ, қ, ң, ө, ұ, ү, һ, і`). When `kk` is in `--lang`, parsebench reports `diacritic_f1` on Kazakh letters and skips presets without Kazakh support. On `bench_v2`, Kazakh letter F1 is `91.8` for `qwen35_4b` and `86.1` for `ppocr5_cpu`.

**Where does ground truth come from, and what if I only have scans or phone photos?**
For born-digital PDFs with a clean text layer, parsebench extracts reference text directly from the PDF (pages with broken CMap encoding are detected and excluded from reference scoring). For scans or photos, place a `.txt` or `.md` file beside the document (`receipt.jpg` -> `receipt.txt`, or `report.pdf` page 3 -> `report.p3.txt`). Without any reference text, parsebench does not invent an accuracy score: it runs four zero-label health checks (repetition loops, CJK/foreign-script leakage and low Cyrillic, empty/refusal/truncation, and cross-model number-count drops) and lets you judge pages in the TUI or in the Blind Human A/B Arena inside `report.html`.

**Does it work on Windows?**
On Windows, CI tests unit and TUI tests, building and installing the wheel (Python 3.11 and 3.13), CLI smoke checks (`--version`, `--help`, `doctor`, `recommend`, UTF-8 `--json`), and end-to-end CPU OCR (`ppocr5_cpu`) on a PNG page. Apple Silicon MLX presets are macOS arm64 only, native Finder dialogs are macOS only (use path input on Windows/Linux), and HEIC conversion requires macOS `sips` (save iPhone photos as JPG or PNG on Windows/Linux).

**What document formats are supported?**
PDF, PNG, JPG/JPEG, WEBP, TIFF, and HEIC/HEIF (on macOS via built-in `sips`). Pass a single file or a folder (up to 500 documents). Save Word or Excel files as PDF first.

---

## Contributing and license

Contributions, bug reports, and new model presets are welcome — see [`CONTRIBUTING.md`](https://github.com/SherkhanAI/parsebench/blob/main/CONTRIBUTING.md) and [`DESIGN.md`](https://github.com/SherkhanAI/parsebench/blob/main/DESIGN.md).

Licensed under the Apache License 2.0 — see [`LICENSE`](https://github.com/SherkhanAI/parsebench/blob/main/LICENSE).
