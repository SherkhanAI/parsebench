---
name: parsebench
description: Terminal & agent-native CLI for evaluating Document Parsing combinations (DLA x Rectification x OCR/VLM x Vision-Token Knobs) on user PDFs/scans and exporting the winning production pipeline. Use when the user wants to benchmark OCR/VLM models on their own documents, compare DLA/Quad/vision-token settings, run zero-label OCR health checks on scans, or generate a ready-to-deploy document parsing pipeline.
---

# `parsebench` — Agent Skill

Always pass `--json` when invoking `parsebench` from an AI coding agent (Claude Code, Antigravity, Cursor, Codex) so stdout is clean, deterministic JSON without ANSI formatting.

## Recommending a model or pipeline from a person's description

When the person describes their computer and task in words ("16 GB MacBook, Kazakh invoices, data must stay on-premise"), **you** turn the words into parameters; parsebench then picks models from its catalog deterministically, against the real hardware.

1. Read the catalog once: `parsebench model list --json`. Each model has a `passport`: `min_ram_gb`, `est_sec_page`, `supports_ru`, `supports_kk`, `supports_skew`, `supports_tables`, `requires_local_mlx`, `role_ru`.
2. Map the description to parameters (schema: `parsebench recommend --schema`):

   | Parameter | Values | Typical phrases |
   |---|---|---|
   | `--lang` | `ru,kk,en,tr,uz` | language of the **documents**, not of the chat |
   | `--docs` | `forms` · `financial` · `scanned` · `photo` · `general` | certificates, forms, letters, contracts · reports, invoices, tables · scans, bad copies, print defects · phone photos, skewed pages · mixed |
   | `--priority` | `fast` · `accuracy` · `balanced` | "quality matters more than speed" → `accuracy`; weak/old/office PC → `fast` |
   | `--where` | `local` · `cloud` · `any` | bank, NDA, "no internet", "not cloud" → `local` |
   | `--ram` | GB | RAM of the machine that will run OCR, if it is not this one |
   | `--max-latency` | seconds/page | "under 5 s per page" |

3. Run: `parsebench recommend --lang kk,ru --docs financial --where local --ram 16 --json`
   (or everything at once: `--intents '{"languages":["kk","ru"],"docs":"financial","where":"local","ram_gb":16}'`).
4. Read `recommendation.intent_sources` (`flag` · `text` · `model` · `default` · `hardware`). Without flags, a local model (0.37 MB, pure Python) reads the text; `model` and `default` values are guesses.
   **Cloud is never enabled from text.** If the person seems to allow an external API, `clarify_ru` asks to confirm it; pass `--where cloud` only after the person explicitly agrees. Use `--no-model` for rules only.
   Any field marked `default` was guessed. If `recommendation.clarify_ru` is not empty and the answer could change the choice, **ask the person** those questions before running a long eval.
5. Explain `selected` (with `reason_ru`) and `excluded` (why a model does not fit this PC), then offer `parsebench eval run <documents> --combos <ids> --lang <langs> --json`.

## Command Grammar (`parsebench <noun> <verb> --json`)

1. **Check hardware & installed backends first:**
   ```bash
   parsebench doctor --json
   ```
2. **Discover built-in workflows & model presets:**
   ```bash
   parsebench workflow list --json
   parsebench workflow get financial-ru-kk --json
   parsebench model list --json
   parsebench model get gemma4_1120 --json
   ```
3. **Sample & classify hardest pages (detects `digital-clean` vs `dirty-cmap` vs `scanned`):**
   ```bash
   parsebench dataset inspect ./docs --sample 6 --out .parsebench --json
   ```
   If the person wants to skip pages or parse only part of a page (a table, no header/stamp/signature), let them mark it:
   ```bash
   parsebench mark report.pdf --no-open --json   # line 1: {"event":"ready","url":...} → give the url to the person
   ```
   Line 2 arrives after they press «Сохранить» (`saved`, `summary`, `marks`). Marks live in `report.marks.json` next to the document and are applied automatically by `dataset inspect`, `eval run` and the TUI. You may also write that file yourself: `{"version": 1, "pages": {"include": "all" | [pages], "skip": [pages]}, "regions": {"<page>": [{"box": [x0, y0, x1, y1], "mode": "parse" | "skip"}]}}` with boxes in 0..1 fractions of the displayed page from the top-left corner.
4. **Run combination evals (isolated subprocess per combo + atomic per-page cache):**
   ```bash
   parsebench eval run ./docs --workflow financial-ru-kk --out .parsebench --json
   # Or custom combination list:
   parsebench eval run ./docs --combos paddle_quad,qwen35_4b,gemma4_1120 --lang ru,kk --sample 4 --json
   # Zero-GPU CI/smoke test:
   parsebench eval run ./docs --workflow dry-run --json
   ```
5. **Rebuild report or export the winning production pipeline:**
   ```bash
   parsebench eval report .parsebench --json
   parsebench pipeline export .parsebench --winner --out ./ocr_service --json
   ```

## Decision Rules
- **Always inspect `flags` in `leaderboard`:** `loop` means a vision-token bottleneck (e.g. Gemma 4 default `280` → fix with `max_soft_tokens=1120`); `cjk_leak` or `low_cyrillic` means a `zh/en`-only model failing on Cyrillic/Kazakh.
- **For scanned pages (`page_type == "scanned"`):** reference `composite` is `null`; rank by `health` (4 deterministic zero-label detectors) and direct the user to the **Blind Human A/B Arena** tab inside `report.html`.
- **Never re-run already cached `(combo, page)` pairs** unless the user asks for `--force`.
