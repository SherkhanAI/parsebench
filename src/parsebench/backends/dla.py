"""Lazy-imported Document Layout Analysis (PP-DocLayoutV4, Docling Heron) + Quad Homography."""

from __future__ import annotations

import time
from typing import Any

from PIL import Image

# Картинки и рисунки (image/figure/picture) не отбрасываем здесь: в инфографике в них цифры.
# Читать ли их, решает исполнитель (knob ocr_images).
SKIP_LABELS = {
    "header", "footer", "number", "aside_text", "header_image", "footer_image",
    "page-header", "page-footer",
    "inline_formula", "formula_number",
}


def rectify_crop(img: Image.Image, el: dict[str, Any], rectify: str, pad: int = 8, pad_top: int | None = None) -> Image.Image:
    """Crop a detected DLA block either via axis-aligned BBox or 4-point Quad Homography."""
    W, H = img.size
    poly = el.get("polygon")
    if rectify == "quad" and poly and len(poly) >= 4:
        import cv2
        import numpy as np

        pts = np.array(poly[:4], dtype=np.float32)
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1).ravel()
        src = np.array([
            pts[np.argmin(s)],
            pts[np.argmin(d)],
            pts[np.argmax(s)],
            pts[np.argmax(d)],
        ], dtype=np.float32)
        tl, tr, br, bl = src
        w = max(32, int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
        h = max(32, int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
        dst = np.array([
            [pad, pad],
            [w + pad - 1, pad],
            [w + pad - 1, h + pad - 1],
            [pad, h + pad - 1],
        ], dtype=np.float32)
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(
            bgr, M, (w + 2 * pad, h + 2 * pad),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))

    x0, y0, x1, y1 = el["box"]
    cx0 = max(0, int(x0 - pad))
    cy0 = max(0, int(y0 - (pad if pad_top is None else pad_top)))
    cx1 = min(W, int(x1 + pad))
    cy1 = min(H, int(y1 + pad))
    return img.crop((cx0, cy0, max(cx0 + 16, cx1), max(cy0 + 16, cy1)))


class DLARunner:
    """Lazy wrapper around PP-DocLayoutV4 and Docling Heron."""

    def __init__(self, kind: str):
        self.kind = kind
        self.model = None
        self.processor = None
        self.device = "cpu"

    def load(self) -> None:
        if self.kind == "none" or self.model is not None:
            return
        import torch
        from transformers import (
            AutoImageProcessor,
            AutoModelForObjectDetection,
            RTDetrImageProcessor,
            RTDetrV2ForObjectDetection,
        )

        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        if self.kind == "ppv4":
            hf_id = "PaddlePaddle/PP-DocLayoutV4_safetensors"
            self.processor = AutoImageProcessor.from_pretrained(hf_id, trust_remote_code=True)
            self.model = AutoModelForObjectDetection.from_pretrained(hf_id, trust_remote_code=True).to(self.device).eval()
        elif self.kind == "heron":
            hf_id = "ds4sd/docling-layout-heron"
            self.processor = RTDetrImageProcessor.from_pretrained(hf_id)
            self.model = RTDetrV2ForObjectDetection.from_pretrained(hf_id).to(self.device).eval()
        else:
            raise ValueError(f"Unknown DLA backend: {self.kind}")

    def detect(self, img: Image.Image, threshold: float = 0.45) -> tuple[list[dict[str, Any]], float]:
        if self.kind == "none":
            return [], 0.0
        self.load()
        import torch

        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(**inputs)
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        target_sizes = torch.tensor([img.size[::-1]], device=self.device)
        res = self.processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=threshold)[0]
        id2label = getattr(self.model.config, "id2label", {}) or {}

        elements: list[dict[str, Any]] = []
        # PP-DocLayoutV4 (transformers) отдаёт четырёхугольники как `polygon_points` [N, 4, 2];
        # ключ `polygons` оставлен для совместимости. Без них Quad молча превращается в BBox.
        polygons = None
        if isinstance(res, dict):
            polygons = res.get("polygon_points")
            if polygons is None:
                polygons = res.get("polygons")
        orders = res.get("order_seq") if isinstance(res, dict) else None

        for idx, (score, label_id, box) in enumerate(zip(res["scores"], res["labels"], res["boxes"])):
            lbl = str(id2label.get(int(label_id), int(label_id)))
            if lbl.lower() in SKIP_LABELS:
                continue
            b = [round(float(v), 1) for v in box.tolist()]
            if b[2] - b[0] < 12 or b[3] - b[1] < 12:
                continue
            poly = None
            if polygons is not None and idx < len(polygons):
                p = polygons[idx]
                poly = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in p]
            order = int(orders[idx]) if (orders is not None and idx < len(orders)) else idx
            elements.append({
                "order": order,
                "label": lbl,
                "score": round(float(score), 3),
                "box": b,
                "polygon": poly,
            })

        if orders is not None:
            elements.sort(key=lambda e: e["order"])
        else:
            elements.sort(key=lambda e: (round(e["box"][1] / 60), e["box"][0]))
        return elements, elapsed_ms
