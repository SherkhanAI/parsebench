"""Lazy-imported OCR/VLM reader adapters: MLX-VLM, OpenAI-compatible Vision API, and Mock."""

from __future__ import annotations

import base64
import io
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

from parsebench.schema import ComboSpec, PageMeta


def _resize_image(img: Image.Image, max_side: int) -> Image.Image:
    im = img.convert("RGB")
    if max_side > 0 and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


class BaseReader:
    def __init__(self, spec: ComboSpec):
        self.spec = spec

    def load(self) -> None:
        pass

    def read_image(self, img: Image.Image, prompt: str, page: PageMeta | None = None) -> dict[str, Any]:
        raise NotImplementedError


class MLXVLMReader(BaseReader):
    """Apple Silicon local MLX-VLM reader with vision-token knob support (e.g. Gemma 4 1120)."""

    def __init__(self, spec: ComboSpec):
        super().__init__(spec)
        self.model = None
        self.processor = None

    def load(self) -> None:
        if self.model is not None:
            return
        from mlx_vlm import load

        self.model, self.processor = load(self.spec.model_id)
        max_soft = self.spec.knobs.get("max_soft_tokens")
        if max_soft is not None and hasattr(self.processor, "image_processor"):
            if hasattr(self.processor.image_processor, "max_soft_tokens"):
                self.processor.image_processor.max_soft_tokens = int(max_soft)

    def read_image(self, img: Image.Image, prompt: str, page: PageMeta | None = None) -> dict[str, Any]:
        self.load()
        import mlx.core as mx
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        max_side = int(self.spec.knobs.get("max_side", 1500))
        max_tokens = int(self.spec.knobs.get("max_tokens", 2048))
        rep_pen = self.spec.knobs.get("repetition_penalty")
        no_think = bool(self.spec.knobs.get("no_think", False))

        im = _resize_image(img, max_side)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            im.save(tf.name)
            tmp = tf.name

        try:
            tpl_kwargs = {"enable_thinking": False} if no_think else {}
            try:
                formatted = apply_chat_template(self.processor, self.model.config, prompt, num_images=1, **tpl_kwargs)
            except TypeError:
                formatted = apply_chat_template(self.processor, self.model.config, prompt, num_images=1)

            mx.reset_peak_memory()
            gen_kwargs: dict[str, Any] = {
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "verbose": False,
            }
            if rep_pen is not None:
                gen_kwargs["repetition_penalty"] = float(rep_pen)

            t0 = time.perf_counter()
            res = generate(self.model, self.processor, formatted, [tmp], **gen_kwargs)
            elapsed = round(time.perf_counter() - t0, 2)
            text = (res.text if hasattr(res, "text") else str(res)).strip()
            tok = int(getattr(res, "generation_tokens", 0))
            tps = round(float(getattr(res, "generation_tps", 0.0)), 1)
            ram = round(mx.get_peak_memory() / 1e9, 2)
            return {
                "text": text,
                "elapsed_s": elapsed,
                "gen_tokens": tok,
                "gen_tps": tps,
                "peak_ram_gb": ram,
            }
        finally:
            Path(tmp).unlink(missing_ok=True)


class OpenAICompatReader(BaseReader):
    """Any OpenAI-compatible Vision API (OpenAI, OpenRouter, vLLM, Ollama, Gemini OpenAI endpoint)."""

    def read_image(self, img: Image.Image, prompt: str, page: PageMeta | None = None) -> dict[str, Any]:
        import httpx

        base_url = (self.spec.base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        key_env = self.spec.api_key_env or "OPENAI_API_KEY"
        api_key = os.getenv(key_env, "")
        if not api_key and "127.0.0.1" not in base_url and "localhost" not in base_url:
            raise RuntimeError(f"Missing API key in environment variable {key_env}")

        max_side = int(self.spec.knobs.get("max_side", 1500))
        max_tokens = int(self.spec.knobs.get("max_tokens", 2600))
        im = _resize_image(img, max_side)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": self.spec.model_id,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }
        # Ручки провайдера: например {"reasoning": {"effort": "low"}} на OpenRouter, чтобы модель
        # не тратила выходные токены на рассуждения (они платные и съедают max_tokens).
        extra = self.spec.knobs.get("extra_body") or {}
        if not isinstance(extra, dict):
            raise ValueError("knobs.extra_body должен быть словарём")
        payload.update(extra)
        timeout_s = float(self.spec.knobs.get("timeout_s", 300))
        retries = max(0, int(self.spec.knobs.get("retries", 2)))

        t0 = time.perf_counter()
        with httpx.Client(timeout=timeout_s) as client:
            for attempt in range(retries + 1):
                try:
                    resp = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
                except httpx.TransportError:
                    if attempt >= retries:
                        raise
                    time.sleep(2.0 * (attempt + 1))
                    continue
                # 429 и 5xx — временные; 4xx (кроме 429) повторять бессмысленно
                if (resp.status_code == 429 or resp.status_code >= 500) and attempt < retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                break
            data = resp.json()
        elapsed = round(time.perf_counter() - t0, 2)
        choice = data["choices"][0]
        text = (choice.get("message", {}).get("content") or "").strip()
        usage = data.get("usage") or {}
        reasoning = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        tok = max(0, int(usage.get("completion_tokens", len(text) // 4)) - reasoning)
        if choice.get("finish_reason") == "length":
            tok = max(tok, max_tokens)  # провайдер оборвал ответ: пусть метрики отметят обрезку
        tps = round(tok / max(elapsed, 1e-6), 1)
        out: dict[str, Any] = {
            "text": text,
            "elapsed_s": elapsed,
            "gen_tokens": tok,
            "gen_tps": tps,
            "peak_ram_gb": None,
        }
        if reasoning:
            out["reasoning_tokens"] = reasoning
        if usage.get("cost") is not None:
            out["cost_usd"] = float(usage["cost"])
        return out


class MockReader(BaseReader):
    """Deterministic zero-GPU dry-run adapter to test CLI workflows, evals, and health detectors."""

    def read_image(self, img: Image.Image, prompt: str, page: PageMeta | None = None) -> dict[str, Any]:
        speed = float(self.spec.knobs.get("speed_s", 0.12))
        time.sleep(min(speed, 0.25))
        gt = (page.gt_text if page and page.gt_text else "Таблица 73. Доход 347 732 млн теңге. Бөлінбеген құн (328 647).")

        if self.spec.knobs.get("simulate_loop"):
            head = gt[:120]
            text = head + "\n" + ("әлпіни " * 140)
            tok = 2590
        elif self.spec.knobs.get("simulate_cjk_leak"):
            # Simulate a zh/en-only model hallucinating Latin/CJK over Cyrillic
            text = re.sub(r"[әғқңөұүһі]", "e", gt.lower())
            text = re.sub(r"[а-я]{4,}", "厂这一 segment", text)
            tok = 420
        else:
            # High-quality realistic mock with tiny realistic punctuation variance
            text = gt.replace("—", "-")
            tok = max(80, len(text) // 4)

        return {
            "text": text,
            "elapsed_s": speed,
            "gen_tokens": tok,
            "gen_tps": round(tok / max(speed, 1e-4), 1),
            "peak_ram_gb": 1.8,
        }


class CpuOcrReader(BaseReader):
    """PP-OCRv5 на ONNX Runtime: CPU, любая ОС, ~13 MB весов."""

    _engine = None

    def read_image(self, img: Image.Image, prompt: str, page: PageMeta | None = None) -> dict[str, Any]:
        from parsebench.backends.cpu_ocr import CpuOCR

        if CpuOcrReader._engine is None:
            k = self.spec.knobs
            CpuOcrReader._engine = CpuOCR(threads=k.get("threads"), det_limit=int(k.get("det_limit", 1280)),
                                           min_side=int(k.get("min_side", 2000)))
        res = CpuOcrReader._engine.read_page(img)
        try:
            import resource
            import sys

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)
        except ImportError:  # Windows
            peak = None
        return {
            "text": res["text"],
            "elapsed_s": res["elapsed_s"],
            "gen_tokens": 0,
            "gen_tps": 0.0,
            "peak_ram_gb": round(peak, 2) if peak else None,
        }


def make_reader(spec: ComboSpec) -> BaseReader:
    if spec.adapter == "onnx_cpu":
        return CpuOcrReader(spec)
    if spec.adapter == "mlx_vlm":
        return MLXVLMReader(spec)
    if spec.adapter == "openai_compat":
        return OpenAICompatReader(spec)
    if spec.adapter == "mock":
        return MockReader(spec)
    raise ValueError(f"Unsupported reader adapter: {spec.adapter}")
