"""CPU OCR без GPU и без PaddlePaddle: PP-OCRv5 (детектор строк + кириллический распознаватель) на ONNX Runtime.

Работает на Windows, Linux и macOS. Зависимости: onnxruntime, numpy, opencv-python-headless.
Веса (Apache-2.0, официальные ONNX от PaddlePaddle) скачиваются с Hugging Face один раз:
  детектор   PaddlePaddle/PP-OCRv5_mobile_det_onnx           ~4.8 MB
  распознав. PaddlePaddle/cyrillic_PP-OCRv5_mobile_rec_onnx  ~8.0 MB
Словарь распознавателя включает все 9 казахских букв (ә ғ қ ң ө ұ ү һ і).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Ревизии закреплены: обновление весов на Hub не меняет результаты молча
MODELS = {
    "det_mobile": ("PaddlePaddle/PP-OCRv5_mobile_det_onnx", "e6f4fa85f00e168c862bc462aebca69eef9b3d3d"),
    "rec_cyrillic": ("PaddlePaddle/cyrillic_PP-OCRv5_mobile_rec_onnx", "2cef88145434beb8afa9dd82d77d799eb1ad7b29"),
}


def _model_dir(key: str) -> Path:
    """Локальная папка модели: PARSEBENCH_CPU_OCR_DIR/<repo> или кэш Hugging Face (скачивание при первом запуске)."""
    repo, rev = MODELS[key]
    root = os.environ.get("PARSEBENCH_CPU_OCR_DIR")
    if root and (Path(root) / repo.split("/")[1] / "inference.onnx").exists():
        return Path(root) / repo.split("/")[1]
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=rev, allow_patterns=["inference.onnx", "inference.yml"]))


def _session(path: Path, threads: int | None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3  # официальные ONNX содержат неиспользуемые инициализаторы: не шумим предупреждениями
    so.enable_cpu_mem_arena = False  # входы разного размера: арена раздувает пиковую память
    if threads:
        so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class CpuOCR:
    def __init__(self, det: str = "det_mobile", rec: str = "rec_cyrillic", threads: int | None = None,
                 det_limit: int = 1280, box_thresh: float = 0.5, unclip: float = 1.6, min_side: int = 2000) -> None:
        import yaml

        det_dir, rec_dir = _model_dir(det), _model_dir(rec)
        self.det = _session(det_dir / "inference.onnx", threads)
        self.rec = _session(rec_dir / "inference.onnx", threads)
        cfg = yaml.safe_load((rec_dir / "inference.yml").read_text(encoding="utf-8"))
        chars = [str(c) for c in cfg["PostProcess"]["character_dict"]]
        self.chars = ["<blank>"] + chars + [" "]
        self.det_limit, self.box_thresh, self.unclip, self.min_side = det_limit, box_thresh, unclip, min_side

    # ── детектор строк (DB) ────────────────────────────────────────────────
    def detect(self, rgb: np.ndarray, det_limit: int | None = None) -> list[np.ndarray]:
        import cv2

        h, w = rgb.shape[:2]
        scale = min(1.0, (det_limit or self.det_limit) / max(h, w))
        nh, nw = max(32, int(round(h * scale / 32)) * 32), max(32, int(round(w * scale / 32)) * 32)
        x = cv2.resize(rgb, (nw, nh)).astype(np.float32)[:, :, ::-1] / 255.0  # модель обучена на BGR
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        prob = self.det.run(None, {self.det.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
        mask = (prob > 0.3).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours[:2000]:
            if cv2.contourArea(c) < 6:
                continue
            x, y, bw0, bh0 = cv2.boundingRect(c)  # средняя вероятность внутри контура, считаем только в его рамке
            m = np.zeros((bh0, bw0), np.uint8)
            cv2.drawContours(m, [c - [x, y]], -1, 1, -1)
            if cv2.mean(prob[y:y + bh0, x:x + bw0], m)[0] < self.box_thresh:
                continue
            (cx, cy), (bw, bh), ang = cv2.minAreaRect(c)
            d = cv2.contourArea(c) * self.unclip / max(cv2.arcLength(c, True), 1e-6)
            bw, bh = bw + 2 * d, bh + 2 * d
            if min(bw, bh) < 5:
                continue
            pts = cv2.boxPoints(((cx, cy), (bw, bh), ang))
            pts[:, 0] *= w / nw
            pts[:, 1] *= h / nh
            boxes.append(_order(pts))
        return boxes

    # ── распознавание строки (CTC) ─────────────────────────────────────────
    def recognize(self, crops: list[np.ndarray], batch: int = 6) -> list[tuple[str, float]]:
        import cv2

        out: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / max(crops[i].shape[0], 1))
        name = self.rec.get_inputs()[0].name
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            ws = [max(16, int(48 * crops[i].shape[1] / max(crops[i].shape[0], 1))) for i in idx]
            W = min(max(ws), 3200)
            x = np.zeros((len(idx), 3, 48, W), np.float32)
            for k, i in enumerate(idx):
                im = cv2.resize(crops[i], (min(ws[k], W), 48)).astype(np.float32)[:, :, ::-1]
                x[k, :, :, : im.shape[1]] = ((im / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)
            probs = self.rec.run(None, {name: x})[0]
            for k, i in enumerate(idx):
                out[i] = self._ctc(probs[k])
        return out

    def _ctc(self, p: np.ndarray) -> tuple[str, float]:
        ids, conf = p.argmax(1), p.max(1)
        text, scores, prev = [], [], -1
        for t, c in enumerate(ids):
            if c != prev and c != 0 and c < len(self.chars):
                text.append(self.chars[c])
                scores.append(conf[t])
            prev = c
        return "".join(text), float(np.mean(scores)) if scores else 0.0

    # ── страница целиком ───────────────────────────────────────────────────
    def read_page(self, img: Image.Image) -> dict[str, Any]:
        t0 = time.perf_counter()
        img = img.convert("RGB")
        det_limit = self.det_limit
        if self.min_side and max(img.size) < self.min_side:
            # Маленькие кадры (фото/скрины 450–1000 px) увеличиваем: иначе строки на входе детектора
            # слишком мелкие. bench_v2, 12 реальных KZ-документов: итог 71.3 -> 77.8, каз. буквы 62.6 -> 76.5.
            k = self.min_side / max(img.size)
            img = img.resize((round(img.width * k), round(img.height * k)), Image.Resampling.LANCZOS)
            det_limit = max(det_limit, max(img.size))
        rgb = np.array(img)
        boxes = self.detect(rgb, det_limit)
        crops = [_crop(rgb, b) for b in boxes]
        res = self.recognize(crops) if crops else []
        items = [(b, t, c) for b, (t, c) in zip(boxes, res) if t.strip() and c >= 0.5]
        text = _layout(items)
        return {"text": text, "lines": len(items), "elapsed_s": round(time.perf_counter() - t0, 3)}


def _order(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _crop(rgb: np.ndarray, box: np.ndarray) -> np.ndarray:
    import cv2

    tl, tr, br, bl = box
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    w, h = max(w, 8), max(h, 8)
    M = cv2.getPerspectiveTransform(box, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    crop = cv2.warpPerspective(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if h > 1.5 * w:  # вертикальная строка
        crop = np.rot90(crop)
    return crop


def _layout(items: list[tuple[np.ndarray, str, float]]) -> str:
    """Строки в порядке чтения: колонки по разрывам по X, внутри — сверху вниз, слева направо."""
    if not items:
        return ""
    boxes = [(b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max(), t) for b, t, _ in items]
    hs = sorted(y1 - y0 for _, y0, _, y1, _ in boxes)
    line_h = hs[len(hs) // 2]
    boxes.sort(key=lambda b: (b[1] + b[3]) / 2)
    lines: list[list] = []
    for b in boxes:
        cy = (b[1] + b[3]) / 2
        if lines and abs(cy - lines[-1][0]) < line_h * 0.5:
            lines[-1][1].append(b)
        else:
            lines.append([cy, [b]])
    out = []
    for _, bs in lines:
        bs.sort(key=lambda b: b[0])
        parts, prev_x1 = [], None
        for b in bs:
            if prev_x1 is not None and b[0] - prev_x1 > line_h * 2.5:
                parts.append(" | ")  # большой разрыв: соседняя колонка / ячейка таблицы
            elif parts:
                parts.append(" ")
            parts.append(b[4])
            prev_x1 = b[2]
        out.append("".join(parts))
    return "\n".join(out)
