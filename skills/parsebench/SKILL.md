---
name: parsebench
description: Terminal & agent-native CLI for evaluating Document Parsing combinations (DLA x Rectification x OCR/VLM x Vision-Token Knobs) on user PDFs/scans and exporting the winning production pipeline. Use when the user wants to benchmark OCR/VLM models on their own documents, compare DLA/Quad/vision-token settings, run zero-label OCR health checks on scans, or generate a ready-to-deploy document parsing pipeline.
---

# `parsebench` — Agent Skill

Always pass `--json` when invoking `parsebench` from an AI coding agent (Claude Code, Antigravity, Cursor, Codex) so stdout is clean, deterministic JSON without ANSI formatting.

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
