"""Standalone production pipeline code generator for `parsebench export`."""

from __future__ import annotations

import json
import re
from pathlib import Path

from parsebench.schema import ComboSpec


def export_pipeline(combo: ComboSpec, out_dir: Path, metrics_summary: dict | None = None, dpi: int = 150, max_side: int = 3200) -> list[Path]:
    """Generate a clean, git-commit-ready standalone Python service for the winning ComboSpec."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    reqs = ["pillow>=10.3.0", "pypdfium2>=4.30.0", "pydantic>=2.6"]
    if combo.dla != "none":
        reqs += ["torch>=2.2.0", "torchvision", "transformers>=4.48.0"]
    if combo.rectify == "quad":
        reqs += ["opencv-python-headless>=4.9.0", "numpy>=1.26.0"]
    if combo.adapter == "mlx_vlm":
        reqs += ["mlx>=0.20.0", "mlx-vlm>=0.1.0"]
    elif combo.adapter == "openai_compat":
        reqs += ["httpx>=0.27.0"]
    elif combo.adapter == "onnx_cpu":
        reqs += ["onnxruntime>=1.18", "opencv-python-headless>=4.9.0", "numpy>=1.26.0", "huggingface-hub>=0.26.0", "pyyaml>=6.0"]

    req_path = out_dir / "requirements.txt"
    req_path.write_text("\n".join(reqs) + "\n", encoding="utf-8")
    written.append(req_path)

    # Тот же исполнитель, что в eval run: копируем код, а не переписываем его шаблоном
    written += _vendor_runtime(out_dir / "parsebench_runtime")
    combo_path = out_dir / "combo.json"
    combo_path.write_text(combo.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8")
    written.append(combo_path)
    pipe_path = out_dir / "pipeline.py"
    pipe_path.write_text(PIPELINE_PY.replace("__DPI__", str(dpi)).replace("__MAX_SIDE__", str(max_side)), encoding="utf-8")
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
python pipeline.py path/to/document.pdf --out parsed.md --trace
```
"""
    rm_path = out_dir / "README.md"
    rm_path.write_text(readme, encoding="utf-8")
    written.append(rm_path)
    return written


RUNTIME_FILES = {
    "schema.py": "schema.py",
    "dla.py": "backends/dla.py",
    "readers.py": "backends/readers.py",
    "pagerun.py": "backends/pagerun.py",
    "cpu_ocr.py": "backends/cpu_ocr.py",
}


def _vendor_runtime(dst: Path) -> list[Path]:
    """Скопировать исполнитель страницы из установленного parsebench с относительными импортами."""
    src_root = Path(__file__).resolve().parent
    dst.mkdir(parents=True, exist_ok=True)
    written = []
    init = dst / "__init__.py"
    init.write_text('"""Копия исполнителя parsebench: тот же код, что при оценке."""\n', encoding="utf-8")
    written.append(init)
    for name, rel in RUNTIME_FILES.items():
        code = (src_root / rel).read_text(encoding="utf-8")
        code = re.sub(r"from parsebench(?:\.backends)?\.(\w+) import", r"from .\1 import", code)
        if "parsebench" in re.sub(r"[\"']{3}.*?[\"']{3}", "", code, flags=re.S).replace("parsebench_runtime", ""):
            raise RuntimeError(f"{rel}: исполнитель зависит от других модулей parsebench")
        (dst / name).write_text(code, encoding="utf-8")
        written.append(dst / name)
    return written


PIPELINE_PY = '''#!/usr/bin/env python3
"""Пайплайн парсинга документов, экспортированный parsebench.

Конфигурация лежит в combo.json, исполнитель страницы — в parsebench_runtime/
(копия того же кода, которым parsebench мерил качество).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # работает и при запуске из другой папки

from parsebench_runtime.dla import DLARunner  # noqa: E402
from parsebench_runtime.pagerun import run_page  # noqa: E402
from parsebench_runtime.readers import make_reader  # noqa: E402
from parsebench_runtime.schema import ComboSpec  # noqa: E402


class Pipeline:
    def __init__(self, combo_path: Path = HERE / "combo.json") -> None:
        self.combo = ComboSpec.model_validate_json(Path(combo_path).read_text(encoding="utf-8"))
        self.dla = DLARunner(self.combo.dla)
        self.reader = make_reader(self.combo)

    def parse_image(self, img: Image.Image) -> dict:
        return run_page(img.convert("RGB"), self.combo, self.dla, self.reader)

    def pages(self, path: Path, dpi: int):
        if path.suffix.lower() == ".pdf":
            doc = pdfium.PdfDocument(str(path))
            try:
                for i in range(len(doc)):
                    yield i + 1, doc[i].render(scale=dpi / 72.0).to_pil().convert("RGB")
            finally:
                doc.close()
        else:
            from PIL import ImageOps

            yield 1, ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def main() -> None:
    p = argparse.ArgumentParser(description="Parse a PDF or image with the exported parsebench pipeline")
    p.add_argument("input", type=Path, help="PDF or image")
    p.add_argument("--out", type=Path, help="Write Markdown here instead of stdout")
    p.add_argument("--dpi", type=int, default=__DPI__, help="PDF render DPI (same as during evaluation)")
    p.add_argument("--max-side", type=int, default=__MAX_SIDE__, help="Page image max side (same as during evaluation)")
    p.add_argument("--trace", action="store_true", help="Print executed stages per page to stderr")
    a = p.parse_args()

    pipe = Pipeline()
    chunks = []
    for n, img in pipe.pages(a.input, a.dpi):
        if a.max_side and max(img.size) > a.max_side:
            img.thumbnail((a.max_side, a.max_side), Image.Resampling.LANCZOS)
        res = pipe.parse_image(img)
        if a.trace:
            print(json.dumps({"page": n, "stages": res["stages"], "blocks": res["blocks"], "elapsed_s": res["elapsed_s"]}), file=sys.stderr)
        chunks.append(f"<!-- Page {n} -->\\n" + res["text"])
    md = "\\n\\n---\\n\\n".join(chunks)
    if a.out:
        a.out.write_text(md, encoding="utf-8")
        print(f"Saved {len(md)} chars to {a.out}", file=sys.stderr)
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
'''
