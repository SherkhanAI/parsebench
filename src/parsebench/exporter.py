"""Standalone production pipeline code generator for `parsebench export`."""

from __future__ import annotations

import json
from pathlib import Path

from parsebench.schema import ComboSpec


def export_pipeline(combo: ComboSpec, out_dir: Path, metrics_summary: dict | None = None) -> list[Path]:
    """Generate a clean, git-commit-ready standalone Python service for the winning ComboSpec."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    reqs = ["pillow>=10.3.0", "pypdfium2>=4.30.0"]
    if combo.dla != "none":
        reqs += ["torch>=2.2.0", "transformers>=4.48.0"]
    if combo.rectify == "quad":
        reqs += ["opencv-python-headless>=4.9.0", "numpy>=1.26.0"]
    if combo.adapter == "mlx_vlm":
        reqs += ["mlx>=0.20.0", "mlx-vlm>=0.1.0"]
    elif combo.adapter == "openai_compat":
        reqs += ["httpx>=0.27.0"]

    req_path = out_dir / "requirements.txt"
    req_path.write_text("\n".join(reqs) + "\n", encoding="utf-8")
    written.append(req_path)

    knobs_json = json.dumps(combo.knobs, ensure_ascii=False, indent=2)
    pipeline_code = _render_pipeline_py(combo, knobs_json)
    pipe_path = out_dir / "pipeline.py"
    pipe_path.write_text(pipeline_code, encoding="utf-8")
    written.append(pipe_path)

    summary_md = ""
    if metrics_summary:
        summary_md = (
            f"\n## Verified Benchmark Metrics (from `parsebench`)\n"
            f"- **Composite:** `{metrics_summary.get('composite', 'n/a')}`\n"
            f"- **Num-F1:** `{metrics_summary.get('num_f1', 'n/a')}%`\n"
            f"- **Zero-Label Health:** `{metrics_summary.get('health', 'n/a')}`\n"
            f"- **Avg Latency:** `{metrics_summary.get('avg_time_s', 'n/a')} s/page`\n"
        )

    readme = f"""# Document Parsing Pipeline — `{combo.label}`

Generated automatically by **`parsebench export`** from your real document evals.

## Configuration
- **Combo ID:** `{combo.id}`
- **DLA:** `{combo.dla}` · **Rectify:** `{combo.rectify}`
- **Adapter:** `{combo.adapter}` · **Model:** `{combo.model_id}`
- **Knobs:** `{json.dumps(combo.knobs, ensure_ascii=False)}`
{summary_md}
## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python pipeline.py path/to/document.pdf --out parsed.md
```
"""
    rm_path = out_dir / "README.md"
    rm_path.write_text(readme, encoding="utf-8")
    written.append(rm_path)
    return written


def _render_pipeline_py(combo: ComboSpec, knobs_json: str) -> str:
    max_soft = combo.knobs.get("max_soft_tokens")
    max_side = int(combo.knobs.get("max_side", 1500))
    max_tokens = int(combo.knobs.get("max_tokens", 2048))
    rep_pen = combo.knobs.get("repetition_penalty")
    prompt = str(combo.knobs.get("prompt", "OCR:"))

    if combo.adapter == "openai_compat":
        base_url = combo.base_url or "https://api.openai.com/v1"
        key_env = combo.api_key_env or "OPENAI_API_KEY"
        reader_block = f'''
def parse_image(img: Image.Image, prompt: str = {prompt!r}) -> str:
    import base64, io, os, httpx
    im = img.convert("RGB")
    im.thumbnail(({max_side}, {max_side}), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    api_key = os.getenv({key_env!r}, "")
    headers = {{"Content-Type": "application/json"}}
    if api_key:
        headers["Authorization"] = f"Bearer {{api_key}}"
    payload = {{
        "model": {combo.model_id!r},
        "temperature": 0.0,
        "max_tokens": {max_tokens},
        "messages": [{{
            "role": "user",
            "content": [
                {{"type": "text", "text": prompt}},
                {{"type": "image_url", "image_url": {{"url": f"data:image/png;base64,{{b64}}"}}}},
            ],
        }}],
    }}
    with httpx.Client(timeout=120.0) as client:
        r = client.post({base_url.rstrip("/")!r} + "/chat/completions", headers=headers, json=payload)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
'''
    else:
        soft_line = (
            f'    if hasattr(proc, "image_processor") and hasattr(proc.image_processor, "max_soft_tokens"):\n'
            f'        proc.image_processor.max_soft_tokens = {int(max_soft)}  # Verified winning vision-token budget!\n'
            if max_soft is not None
            else ""
        )
        rep_arg = f", repetition_penalty={float(rep_pen)}" if rep_pen is not None else ""
        reader_block = f'''
_MODEL, _PROC = None, None

def _load_vlm():
    global _MODEL, _PROC
    if _MODEL is None:
        from mlx_vlm import load
        _MODEL, _PROC = load({combo.model_id!r})
        proc = _PROC
{soft_line}    return _MODEL, _PROC


def parse_image(img: Image.Image, prompt: str = {prompt!r}) -> str:
    import tempfile
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, proc = _load_vlm()
    im = img.convert("RGB")
    im.thumbnail(({max_side}, {max_side}), Image.Resampling.LANCZOS)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        im.save(tf.name)
        tmp = tf.name
    try:
        formatted = apply_chat_template(proc, model.config, prompt, num_images=1)
        res = generate(model, proc, formatted, [tmp], max_tokens={max_tokens}, temperature=0.0{rep_arg}, verbose=False)
        return (res.text if hasattr(res, "text") else str(res)).strip()
    finally:
        Path(tmp).unlink(missing_ok=True)
'''

    dla_block = ""
    if combo.dla != "none":
        dla_block = f'''
def rectify_quad(img: Image.Image, polygon_4pts: list, pad: int = {int(combo.knobs.get("pad", 8))}) -> Image.Image:
    import cv2, numpy as np
    pts = np.array(polygon_4pts[:4], dtype=np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    src = np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)
    tl, tr, br, bl = src
    w = max(32, int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    h = max(32, int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[pad, pad], [w + pad - 1, pad], [w + pad - 1, h + pad - 1], [pad, h + pad - 1]], dtype=np.float32)
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(bgr, M, (w + 2 * pad, h + 2 * pad), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
'''

    return f'''#!/usr/bin/env python3
"""
Production Document Parsing Pipeline — {combo.label}
Auto-generated by `parsebench export`.
Winning config:
{knobs_json}
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image
{dla_block}{reader_block}

def parse_document(input_path: Path, dpi: int = 150) -> str:
    pages_out: list[str] = []
    if input_path.suffix.lower() == ".pdf":
        doc = pdfium.PdfDocument(str(input_path))
        for idx in range(len(doc)):
            img = doc[idx].render(scale=dpi / 72.0).to_pil().convert("RGB")
            pages_out.append(f"<!-- Page {{idx + 1}} -->\\n" + parse_image(img))
        doc.close()
    else:
        img = Image.open(input_path).convert("RGB")
        pages_out.append(parse_image(img))
    return "\\n\\n---\\n\\n".join(pages_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exported parsebench document pipeline")
    parser.add_argument("input", type=Path, help="Path to PDF or image file")
    parser.add_argument("--out", type=Path, default=None, help="Optional output Markdown file")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    md = parse_document(args.input, dpi=args.dpi)
    if args.out:
        args.out.write_text(md, encoding="utf-8")
        print(f"Saved parsed Markdown to {{args.out}} ({{len(md)}} chars)")
    else:
        print(md)


if __name__ == "__main__":
    main()
'''
