"""Core Pydantic schemas and deterministic cache keys for parsebench."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field


class ComboSpec(BaseModel):
    """Orthogonal specification of one document parsing pipeline combination."""

    id: str = Field(..., description="Short unique combo slug, e.g. paddle_quad")
    label: str = Field(..., description="Human-readable display name")
    dla: Literal["none", "ppv4", "heron"] = "none"
    rectify: Literal["none", "bbox", "quad"] = "none"
    adapter: Literal["mlx_vlm", "openai_compat", "onnx_cpu", "mock"] = "mlx_vlm"
    model_id: str = Field(..., description="HF repo ID or OpenAI-compatible model name")
    base_url: str | None = Field(default=None, description="Optional OpenAI-compatible base URL")
    api_key_env: str | None = Field(default=None, description="Env var name holding API key")
    knobs: dict[str, Any] = Field(default_factory=dict, description="Runtime knobs: max_soft_tokens, max_side, max_tokens, prompt, etc.")

    def cache_hash(self) -> str:
        payload = self.model_dump(exclude={"label"})
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]


class PageMeta(BaseModel):
    """Metadata and extracted reference text (if born-digital) for one sampled document page."""

    page_id: str
    source_file: str
    page_number: int = 1
    image_relpath: str
    width: int
    height: int
    image_sha256: str
    page_type: Literal["digital-clean", "dirty-cmap", "scanned"]
    complexity_score: float = 0.0
    dark_pixel_ratio: float = 0.0
    gt_text: str | None = None
    gt_source: Literal["pdf-text", "reference-file"] | None = None
    gt_chars: int = 0
    gt_numbers: int = 0
    detected_scripts: dict[str, int] = Field(default_factory=dict)
    notes: str = ""


class ZeroLabelHealth(BaseModel):
    """Deterministic reference-free diagnostics (work even on scans without GT)."""

    zlib_ratio: float = 1.0
    ngram4_repeat_ratio: float = 0.0
    loop_detected: bool = False
    target_script_ratio: float = 1.0
    foreign_leak_ratio: float = 0.0
    garbage_char_ratio: float = 0.0
    ink_chars_ratio: float = 0.0
    empty_or_refusal: bool = False
    truncated: bool = False
    num_count: int = 0
    consensus_num_anomaly: bool = False
    health_score: float = 100.0
    flags: list[str] = Field(default_factory=list)


class EvalScores(BaseModel):
    """Reference-based quality metrics (populated when GT is available)."""

    composite: float | None = None
    one_minus_ned: float | None = None
    token_f1: float | None = None
    num_f1: float | None = None
    diacritic_f1: float | None = None


class RunRecord(BaseModel):
    """Atomic persisted result for one (combo, page) execution."""

    combo_id: str
    combo_hash: str
    page_id: str
    page_sha256: str
    status: Literal["ok", "error"] = "ok"
    error: str | None = None
    elapsed_s: float = 0.0
    dla_ms: float = 0.0
    gen_tokens: int = 0
    max_call_tokens: int | None = None  # больше всего токенов за один вызов модели (для DLA — за один блок)
    gen_tps: float = 0.0
    peak_ram_gb: float | None = None
    blocks_count: int = 0
    cost_usd: float | None = None  # цена облачного вызова, если провайдер её вернул (OpenRouter)
    text: str = ""
    scores: EvalScores = Field(default_factory=EvalScores)
    health: ZeroLabelHealth = Field(default_factory=ZeroLabelHealth)


class BenchConfig(BaseModel):
    """Top-level parsebench.yaml configuration."""

    languages: list[str] = Field(default_factory=lambda: ["ru", "kk"])
    dpi: int = 150
    max_side: int = 3200
    sample_pages: int = 6
    max_latency_s: float | None = None
    min_num_f1: float | None = None
    combos: list[ComboSpec] = Field(default_factory=list)
