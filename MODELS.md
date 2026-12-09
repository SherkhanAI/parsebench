# `parsebench` Models & Knobs Reference

Live catalog: `parsebench model list --json` · Single preset details: `parsebench model get <id> --json`

## Built-in Combinations (`DLA × Rectify × Reader × Knobs`)

| Preset ID | Pipeline (`dla/rectify`) | Adapter | Model ID | Key Knobs |
|---|---|---|---|---|
| `paddle_quad` | `ppv4/quad` | `mlx_vlm` | `mlx-community/PaddleOCR-VL-1.8-8bit` | `pad=8, max_side=1500` |
| `paddle_bbox` | `ppv4/bbox` | `mlx_vlm` | `mlx-community/PaddleOCR-VL-1.8-8bit` | `pad=8, max_side=1500` |
| `paddle_whole` | `none/none` | `mlx_vlm` | `mlx-community/PaddleOCR-VL-1.8-8bit` | `prompt="OCR:"` |
| `qwen35_4b` | `none/none` | `mlx_vlm` | `mlx-community/Qwen3.5-4B-MLX-4bit` | `no_think=True, max_side=1450` |
| `gemma4_1120` | `none/none` | `mlx_vlm` | `lmstudio-community/gemma-4-12B-it-MLX-4bit` | `max_soft_tokens=1120, repetition_penalty=1.05` |
| `gemma4_280` | `none/none` | `mlx_vlm` | `lmstudio-community/gemma-4-12B-it-MLX-4bit` | `max_soft_tokens=280` (ablation baseline) |
| `granite_500m` | `none/none` | `mlx_vlm` | `ibm-granite/granite-docling-v2-500m-mlx` | `prompt="<doclang>"` |
| `openai_gpt4o_mini` | `none/none` | `openai_compat` | `gpt-4o-mini` | `OPENAI_API_KEY` or custom `base_url` (vLLM/OpenRouter) |
| `mock_fast` / `mock_loop` / `mock_cjk_leak` | `none/*` | `mock` | `mock/*` | Instant zero-GPU CI & health-detector demo |

## Built-in Workflows (`parsebench workflow list`)

| Workflow ID | Purpose | Combos |
|---|---|---|
| `financial-ru-kk` | Russian & Kazakh financial reports, tables, accounting negatives | `paddle_quad, qwen35_4b, granite_500m, gemma4_1120` |
| `scanned-mobile` | Skewed smartphone scans (DLA + Quad Homography ablation) | `paddle_whole, paddle_bbox, paddle_quad, qwen35_4b` |
| `fast-edge` | Low-latency Apple Silicon / edge server (`<=15s/page`) | `paddle_quad, granite_500m` |
| `gemma-tokens-ab` | Single-knob Gemma-4 vision-token ablation (`280` vs `1120`) | `gemma4_280, gemma4_1120` |
| `dry-run` | Instant zero-GPU test of CLI, detectors, HTML Arena & export | `mock_fast, mock_loop, mock_cjk_leak` |
