# `parsebench` CLI

> Terminal & agent-native CLI optimizer for **Document Parsing** (`DLA × Rectification × OCR/VLM × Vision-Token Knobs`) — built with `<noun> <verb> --json` ergonomics inspired by `higgsfield-ai/cli`.

```text
   ____   _    ____  ____  _____  ____  _____ _   _  ____ _   _   v0.3.0
  |  _ \ / \  |  _ \/ ___|| ____|| __ )| ____| \ | |/ ___| | | |
  | |_) / _ \ | |_) \___ \|  _|  |  _ \|  _| |  \| | |   | |_| |
  |  __/ ___ \|  _ < ___) | |___ | |_) | |___| |\  | |___|  _  |
  |_| /_/   \_\_| \_\____/|_____||____/|_____|_| \_|\____|_| |_|

  Подбор и A/B-тест парсинга документов  |  DLA x Выпрямление x OCR/VLM
```

Benchmark combinations on **your own private PDFs or scans** locally (Apple Silicon MLX, PyTorch DLA, OpenCV Quad Homography) or via any OpenAI-compatible Vision API (vLLM, OpenRouter, OpenAI), inspect results in a standalone single-file HTML A/B Arena (with **Blind Human Voting** for scans without Ground Truth), and export the winning production `pipeline.py` in one command.

---

## Install Globally

### macOS / Linux — one-line curl

```bash
curl -fsSL https://raw.githubusercontent.com/SherkhanAI/parsebench/main/install.sh | sh
```

### `uv` (recommended)

```bash
# Light core (installs in ~2 seconds)
uv tool install git+https://github.com/SherkhanAI/parsebench

# With Apple Silicon MLX + DLA + OpenCV Quad + Vision API backends:
uv tool install "parsebench[mlx,torch,cv,api] @ git+https://github.com/SherkhanAI/parsebench"
```

### `pip`

```bash
pip install "git+https://github.com/SherkhanAI/parsebench"
```

---

## Quickstart

### Zero-Typing Interactive Mode (Russian UI + Hardware Auto-Recommender)

Just run `parsebench`:
- Automatically profiles your machine (**Chip, CPU cores, RAM, GPU/VRAM, free disk, cached HF weights**);
- Recommends the optimal OCR/VLM combinations for your hardware & optional natural-language request (or lets you build a custom `parsebench.yaml` with your own HF/API model);
- Pick PDFs/images via **macOS Finder**, arrow-key folder browser, or nearby auto-discovery — zero path typing!

```bash
parsebench
```

Or run the hardware-aware recommender directly from the CLI:

```bash
parsebench recommend "сканы счетов на казахском с телефона, быстрее 10 сек" --save parsebench.yaml
parsebench recommend "годовые финотчёты с таблицами" --ram 8 --json
```

### Command Mode (Scripts & Power Users)

```bash
# 1. Check hardware & installed backends
parsebench doctor

# 2. Browse curated workflows & model presets
parsebench workflow list
parsebench model list

# 3. Inspect & auto-sample the hardest pages from your PDFs/scans
parsebench dataset inspect ./my_pdfs --sample 6 --out .parsebench

# 4. Run combination evals (isolated subprocess per combo + atomic per-page cache)
parsebench eval run ./my_pdfs --workflow financial-ru-kk --out .parsebench --open

# 5. Export the winning combination as clean, standalone Python code
parsebench pipeline export .parsebench --winner --out ./ocr_service
```

---

### Decision models (T3: what to do with an OCR result)

`decide` turns finished eval runs into a labelled routing set (`accept / retry_other_combo / raise_tokens / human_review / unsure`) and benchmarks decision models that return a probability per option.

```bash
# Draft labels from rules (uses the reference text when there is one). Review them and set "verified": true.
parsebench decide label .parsebench -o labels_t3.jsonl

# Compare models: accuracy, macro-F1, ECE, Brier, AA Decision Score, abstention, latency, ru/kk/en slices
parsebench decide bench labels_t3.jsonl \
  -m rules \
  -m mlx:mlx-community/Qwen3.5-4B-MLX-4bit \
  -m decider:perplexity-ai/pplx-decider-flash-v1.3 \
  --abstain-below 0.7 -o bench_t3.json
```

Model specs: `rules` (reference-free baseline), `mlx:<repo>` (any causal LM via `mlx-lm`, letter-probability readout), `decider:<repo>` (native Perplexity Decider / Cloudflare Clef checkpoints via torch), `openai:<model>@<base_url>` (logprobs). Model research: `research/decision_models.md`.

## Agent-Native Mode (`--json` + `SKILL.md`)

Every command supports `--json` for deterministic machine-readable stdout (zero banner / zero ANSI escapes), paired with [`skills/parsebench/SKILL.md`](./skills/parsebench/SKILL.md) and [`MODELS.md`](./MODELS.md) so **Claude Code, Antigravity, Cursor, and Codex** can orchestrate `parsebench` directly:

```bash
parsebench doctor --json
parsebench workflow get financial-ru-kk --json
parsebench eval run ./my_pdfs --workflow dry-run --json
parsebench pipeline export .parsebench --winner --out ./ocr_service --json
```

---

## Why `parsebench`?
- **Global leaderboards lie on real enterprise docs:** e.g. `TeleOCR` (`96.87` on OmniDocBench v1.6) drops to `26.0` (`0.2%` Kazakh glyphs) on Cyrillic financial reports.
- **Hidden config knobs swing quality by +60 pts:** `Gemma-4-12B` jumps from `20.4 → 80.1` (`2.4×` faster) from one flag (`max_soft_tokens=1120`).
- **Combinations beat raw model size:** `PP-DocLayoutV4 (Quad)` + `PaddleOCR-VL-1.8 (0.9B)` ties 4B VLMs and beats 12B VLMs at **8× the speed** with native bounding boxes.
- **Works even on scans with NO Ground Truth:** 4 deterministic zero-label health checks (`zlib` + 4-gram loop detector, script/CJK leakage detector, ink-to-chars + truncation, cross-combo consensus anomalies) + **Blind Human A/B Arena** inside `report.html`.

## License

Apache-2.0 — see [LICENSE](./LICENSE).


## Эталон для сканов и фото

Точность считается только там, где известен правильный текст страницы:
- **PDF с текстовым слоем**: эталон берётся из самого PDF.
- **Скан или фото**: положите рядом текстовый файл с тем же именем, и он станет эталоном:
  - `чек.jpg` → `чек.txt` (или `чек.md`);
  - `отчёт.pdf`, страница 3 → `отчёт.p3.txt`.

Без эталона модели сравниваются только по здоровью вывода (петли, мусор, чужие алфавиты), и parsebench прямо пишет об этом в итоге.
Поддерживаются PDF, PNG, JPG, WEBP, TIFF и HEIC (фото iPhone, конвертируется встроенной в macOS утилитой `sips`).
Путь можно перетащить в окно терминала: кавычки и `\ ` разбираются.


## CPU-движок для любого компьютера (`ppocr5_cpu`)

PP-OCRv5 (детектор строк + кириллический распознаватель) на ONNX Runtime: Windows, Linux, macOS, без GPU и без PyTorch.
Веса — официальные ONNX от PaddlePaddle (Apache-2.0, ревизии закреплены), 13 MB, скачиваются при первом запуске.
Словарь включает все 9 казахских букв.

Замер на 8 страницах RU/KK с эталонами (`doc-parsing/demo/bench_ab`: инфографика, финтаблицы, 4 колонки, фото с перекосом),
Apple M5, все модели через `parsebench eval run` с одним оценщиком:

| Пресет | Итог | Цифры | Каз. буквы | с/стр | RAM |
|---|---|---|---|---|---|
| `qwen35_4b` (MLX) | 87.8 | 96.5 | 96.6 | 26.7 | 4.4 GB |
| `paddle_bbox` (MLX + DLA) | 85.2 | 96.2 | 92.2 | 7.5 | 2.0 GB |
| `ppocr5_cpu` (CPU, любая ОС) | 84.4 | 97.7 | 98.8 | 1.3 | 0.9 GB |
| `paddle_quad` (MLX + DLA + Quad) | 84.4 | 95.5 | 87.8 | 7.4 | 2.0 GB |
| `granite_500m` (MLX) | 79.8 | 85.4 | 93.4 | 13.1 | — |

Слабое место — порядок чтения таблиц и многоколоночных страниц (1−NED). Пиковая память ~0.9 GB.
