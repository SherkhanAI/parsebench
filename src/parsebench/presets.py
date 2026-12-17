"""Built-in 2026 document parsing combination presets and YAML loader."""

from __future__ import annotations

from pathlib import Path

import yaml

from parsebench.schema import BenchConfig, ComboSpec

GENERAL_PROMPT = (
    "Transcribe all text, tables (as clean Markdown), and financial numbers from this document "
    "in reading order. Preserve exact spelling, diacritics, and negative signs in parentheses."
)

# Дословно из ATH-MaaS/OvisOCR3/prompts/document_markdown.txt
OVIS_MD_PROMPT = (
    "Extract all readable content from the image in natural human reading order and output the result as a "
    "single Markdown document. For charts or images, represent them using an HTML image tag: "
    '<img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding '
    "box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. "
    "Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing."
)

# OCR_PROMPT из github.com/datalab-to/chandra (chandra/prompts.py), собранный так же, как там
_CHANDRA_TAGS = ["math", "br", "i", "b", "u", "del", "sup", "sub", "table", "tr", "td", "p", "th", "div", "pre",
                 "h1", "h2", "h3", "h4", "h5", "ul", "ol", "li", "input", "a", "span", "img", "hr", "tbody", "small",
                 "caption", "strong", "thead", "big", "code", "chem"]
_CHANDRA_ATTRS = ["class", "colspan", "rowspan", "display", "checked", "type", "border", "value", "style", "href",
                  "alt", "align", "data-bbox", "data-label"]
CHANDRA_OCR_PROMPT = f"""OCR this image to HTML.

Only use these tags {_CHANDRA_TAGS}, and these attributes {_CHANDRA_ATTRS}.

Guidelines:
* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Images: Include a description of any images in the alt attribute of an <img> tag. Do not fill out the src property. Describe in detail inside the div tag. Also convert charts to high fidelity data, and convert diagrams to mermaid.
* Forms: Mark checkboxes and radio buttons properly.
* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Chemistry: Use <chem>...</chem> tags for chemical formulas with reactive SMILES.
* Lists: Preserve indents and proper list markers.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural."""

BUILTIN_PRESETS: dict[str, ComboSpec] = {
    "paddle_quad": ComboSpec(
        id="paddle_quad",
        label="PaddleOCR-VL-1.8 + PP-V4 Quad (0.9B)",
        dla="ppv4",
        rectify="quad",
        adapter="mlx_vlm",
        model_id="mlx-community/PaddleOCR-VL-1.8-8bit",
        knobs={"max_side": 1500, "max_tokens": 1536, "pad": 8, "chart_task": "OCR:", "chart_pad_top": 34},
    ),
    "paddle_bbox": ComboSpec(
        id="paddle_bbox",
        label="PaddleOCR-VL-1.8 + PP-V4 BBox (0.9B)",
        dla="ppv4",
        rectify="bbox",
        adapter="mlx_vlm",
        model_id="mlx-community/PaddleOCR-VL-1.8-8bit",
        knobs={"max_side": 1500, "max_tokens": 1536, "pad": 8, "chart_task": "OCR:", "chart_pad_top": 34},
    ),
    "ppocr5_cpu": ComboSpec(
        id="ppocr5_cpu",
        label="PP-OCRv5 CPU (ONNX, 13 MB)",
        dla="none",
        rectify="none",
        adapter="onnx_cpu",
        model_id="PaddlePaddle/cyrillic_PP-OCRv5_mobile_rec_onnx",
        knobs={"det_limit": 1280, "min_side": 2000},
    ),
    "paddle_whole": ComboSpec(
        id="paddle_whole",
        label="PaddleOCR-VL-1.8 без DLA (0.9B)",
        dla="none",
        rectify="none",
        adapter="mlx_vlm",
        model_id="mlx-community/PaddleOCR-VL-1.8-8bit",
        knobs={"max_side": 1500, "max_tokens": 2600, "prompt": "OCR:"},
    ),
    "qwen35_4b": ComboSpec(
        id="qwen35_4b",
        label="Qwen3.5-4B (MLX 4-bit)",
        dla="none",
        rectify="none",
        adapter="mlx_vlm",
        model_id="mlx-community/Qwen3.5-4B-MLX-4bit",
        knobs={"max_side": 1450, "max_tokens": 2600, "prompt": GENERAL_PROMPT, "no_think": True},
    ),
    "qwen35_9b": ComboSpec(
        id="qwen35_9b",
        label="Qwen3.5-9B (MLX 4-bit)",
        dla="none",
        rectify="none",
        adapter="mlx_vlm",
        model_id="mlx-community/Qwen3.5-9B-MLX-4bit",
        knobs={"max_side": 1450, "max_tokens": 2600, "prompt": GENERAL_PROMPT, "no_think": True},
    ),
    "chandra2": ComboSpec(
        id="chandra2",
        label="Chandra OCR 2 (5.3B, MLX 8-bit)",
        dla="none",
        rectify="none",
        adapter="mlx_vlm",
        model_id="mlx-community/chandra-ocr-2-oQ8",
        knobs={"max_side": 1600, "max_tokens": 4096, "prompt": CHANDRA_OCR_PROMPT, "no_think": True},
    ),
    "ovisocr3": ComboSpec(
        id="ovisocr3",
        label="OvisOCR3 (0.85B, MLX 8-bit)",
        dla="none",
        rectify="none",
        adapter="mlx_vlm",
        model_id="fwgpiyawudk/OvisOCR3-mlx-8bit",  # сторонняя MLX-сборка ATH-MaaS/OvisOCR3; только safetensors
        knobs={"max_side": 1800, "max_tokens": 4096, "prompt": OVIS_MD_PROMPT, "no_think": True},
    ),
    # Облачные модели через OpenRouter: страницы уходят наружу, поэтому recommender их сам не предлагает.
    "gemini4_hydrogen": ComboSpec(
        id="gemini4_hydrogen",
        label="Gemini 4 Hydrogen (OpenRouter)",
        dla="none",
        rectify="none",
        adapter="openai_compat",
        model_id="google/gemini-4-hydrogen",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        knobs={"max_side": 2000, "max_tokens": 6000, "prompt": GENERAL_PROMPT,
               "extra_body": {"reasoning": {"effort": "low"}, "usage": {"include": True}}},
    ),
    "deepseek_v41_flash": ComboSpec(
        id="deepseek_v41_flash",
        label="DeepSeek V4.1 Flash (OpenRouter)",
        dla="none",
        rectify="none",
        adapter="openai_compat",
        model_id="deepseek/deepseek-v4.1-flash",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        knobs={"max_side": 2000, "max_tokens": 6000, "prompt": GENERAL_PROMPT,
               "extra_body": {"reasoning": {"enabled": False}, "usage": {"include": True}}},
    ),
    "qwen4_max": ComboSpec(
        id="qwen4_max",
        label="Qwen4-Max (OpenRouter)",
        dla="none",
        rectify="none",
        adapter="openai_compat",
        model_id="qwen/qwen4-max",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        knobs={"max_side": 2000, "max_tokens": 6000, "prompt": GENERAL_PROMPT,
               "extra_body": {"reasoning": {"enabled": False}, "usage": {"include": True}}},
    ),
    "gemma4_1120": ComboSpec(
        id="gemma4_1120",
        label="Gemma-4-12B (1120 vis tok)",
        dla="none",
        rectify="none",
        adapter="mlx_vlm",
        model_id="lmstudio-community/gemma-4-12B-it-MLX-4bit",
        knobs={
            "max_side": 1400,
            "max_tokens": 2600,
            "max_soft_tokens": 1120,
            "repetition_penalty": 1.05,
            "prompt": GENERAL_PROMPT,
            "no_think": True,
        },
    ),
    "gemma4_280": ComboSpec(
        id="gemma4_280",
        label="Gemma-4-12B (default 280 tok)",
        dla="none",
        rectify="none",
        adapter="mlx_vlm",
        model_id="lmstudio-community/gemma-4-12B-it-MLX-4bit",
        knobs={
            "max_side": 1400,
            "max_tokens": 2600,
            "max_soft_tokens": 280,
            "prompt": GENERAL_PROMPT,
            "no_think": True,
        },
    ),
    "granite_500m": ComboSpec(
        id="granite_500m",
        label="Granite-Docling v2 500M (MLX)",
        dla="none",
        rectify="none",
        adapter="mlx_vlm",
        model_id="ibm-granite/granite-docling-v2-500m-mlx",
        knobs={"max_side": 1500, "max_tokens": 2600, "prompt": "<doclang>"},
    ),
    "openai_gpt4o_mini": ComboSpec(
        id="openai_gpt4o_mini",
        label="OpenAI-Compatible Vision API",
        dla="none",
        rectify="none",
        adapter="openai_compat",
        model_id="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        knobs={"max_side": 1500, "max_tokens": 2600, "prompt": GENERAL_PROMPT},
    ),
    "mock_fast": ComboSpec(
        id="mock_fast",
        label="Mock Fast + Quad (dry-run)",
        dla="none",
        rectify="quad",
        adapter="mock",
        model_id="mock/fast-quad",
        knobs={"quality": 0.96, "speed_s": 0.12},
    ),
    "mock_loop": ComboSpec(
        id="mock_loop",
        label="Mock 280-tok Loop (dry-run)",
        dla="none",
        rectify="none",
        adapter="mock",
        model_id="mock/loop-280",
        knobs={"quality": 0.22, "speed_s": 0.25, "simulate_loop": True},
    ),
    "mock_cjk_leak": ComboSpec(
        id="mock_cjk_leak",
        label="Mock zh/en-only Leak (dry-run)",
        dla="none",
        rectify="none",
        adapter="mock",
        model_id="mock/zh-en-only",
        knobs={"quality": 0.30, "speed_s": 0.16, "simulate_cjk_leak": True},
    ),
}


def resolve_combos(names: list[str] | None, config_path: Path | None = None) -> list[ComboSpec]:
    """Resolve combos from parsebench.yaml or comma/list preset names."""
    if config_path and config_path.exists():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        cfg = BenchConfig.model_validate(raw)
        if cfg.combos:
            if not names or names == ["auto"]:
                return cfg.combos
            by_id = {c.id: c for c in cfg.combos}
            return [by_id[n] if n in by_id else BUILTIN_PRESETS[n] for n in names]

    if not names or names == ["auto"]:
        return [BUILTIN_PRESETS["paddle_quad"], BUILTIN_PRESETS["qwen35_4b"], BUILTIN_PRESETS["granite_500m"]]

    resolved = []
    for n in names:
        if n not in BUILTIN_PRESETS:
            known = ", ".join(sorted(BUILTIN_PRESETS))
            raise ValueError(f"Unknown combo '{n}'. Built-in presets: {known}")
        resolved.append(BUILTIN_PRESETS[n])
    return resolved


def write_starter_config(path: Path, languages: list[str], preset_ids: list[str]) -> None:
    """Write a clean, well-commented parsebench.yaml starter config."""
    combos = [BUILTIN_PRESETS[pid].model_dump(exclude_none=True) for pid in preset_ids if pid in BUILTIN_PRESETS]
    payload = {
        "languages": languages,
        "dpi": 150,
        "max_side": 3200,
        "sample_pages": 6,
        "combos": combos,
    }
    header = (
        "# parsebench.yaml — Document Parsing Eval & Pipeline Optimizer\n"
        "# Add any local MLX model or OpenAI-compatible Vision API below.\n"
        "# Cache keys hash (dla, rectify, adapter, model_id, knobs), so changing\n"
        "# a single knob like max_soft_tokens: 280 -> 1120 only re-runs that combo.\n\n"
    )
    path.write_text(header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
