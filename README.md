# `parsebench` CLI

> Terminal & agent-native CLI optimizer for **Document Parsing** (`DLA × Rectification × OCR/VLM × Vision-Token Knobs`) — built with `<noun> <verb> --json` ergonomics inspired by `higgsfield-ai/cli`.

```text
   ____   _    ____  ____  _____  ____  _____ _   _  ____ _   _   v0.2.0
  |  _ \ / \  |  _ \/ ___|| ____|| __ )| ____| \ | |/ ___| | | |
  | |_) / _ \ | |_) \___ \|  _|  |  _ \|  _| |  \| | |   | |_| |
  |  __/ ___ \|  _ < ___) | |___ | |_) | |___| |\  | |___|  _  |
  |_| /_/   \_\_| \_\____/|_____||____/|_____|_| \_|\____|_| |_|

  Document Parsing Eval & Pipeline Optimizer  |  DLA x Rectify x OCR/VLM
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

### Zero-Typing Interactive Mode (Recommended for Humans)

Just run `parsebench` — pick your PDF/image via **macOS Finder**, the built-in **arrow-key file browser**, or auto-discovered nearby files, toggle models with `Space`, view the HTML A/B Arena, and export the winner with one keypress:

```bash
parsebench
```

Or run `parsebench eval run` with no path argument to jump straight into the document picker.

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
