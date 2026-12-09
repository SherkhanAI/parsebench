"""Higher-level evaluation workflows (Higgsfield-CLI-style `parsebench workflow list/get`)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class WorkflowSpec(BaseModel):
    id: str
    name: str
    description: str
    languages: list[str]
    sample_pages: int = 6
    dpi: int = 150
    combos: list[str]
    recommended_constraints: dict[str, float] = Field(default_factory=dict)


BUILTIN_WORKFLOWS: dict[str, WorkflowSpec] = {
    "financial-ru-kk": WorkflowSpec(
        id="financial-ru-kk",
        name="Russian & Kazakh Financial Reports",
        description="Parallel RU/KK annual reports, dense financial tables, accounting negatives (328 647), and 9 Kazakh diacritics.",
        languages=["ru", "kk"],
        sample_pages=6,
        dpi=150,
        combos=["paddle_quad", "qwen35_4b", "granite_500m", "gemma4_1120"],
        recommended_constraints={"min_num_f1": 90.0},
    ),
    "scanned-mobile": WorkflowSpec(
        id="scanned-mobile",
        name="Skewed Mobile Photos & Scans (Zero-Label)",
        description="Compares no-DLA vs BBox vs Quad Homography rectification on skewed scans using zero-label health + blind A/B arena.",
        languages=["ru", "kk"],
        sample_pages=6,
        dpi=160,
        combos=["paddle_whole", "paddle_bbox", "paddle_quad", "qwen35_4b"],
    ),
    "fast-edge": WorkflowSpec(
        id="fast-edge",
        name="Fast Local Edge (<15s/page, <=4GB RAM)",
        description="Optimized for Apple Silicon laptops & cheap edge servers under strict latency and RAM budgets.",
        languages=["ru", "kk"],
        sample_pages=4,
        dpi=150,
        combos=["paddle_quad", "granite_500m"],
        recommended_constraints={"max_latency_s": 15.0},
    ),
    "gemma-tokens-ab": WorkflowSpec(
        id="gemma-tokens-ab",
        name="Gemma-4 Vision Token Budget A/B (280 vs 1120)",
        description="Controlled single-knob ablation proving how max_soft_tokens fixes repetition loops on dense tables.",
        languages=["ru", "kk"],
        sample_pages=4,
        dpi=150,
        combos=["gemma4_280", "gemma4_1120"],
    ),
    "dry-run": WorkflowSpec(
        id="dry-run",
        name="Zero-GPU Smoke Test (Mock Backends)",
        description="Instant CI/demo workflow testing loop detection, CJK leakage detection, HTML Arena, and code export without downloading weights.",
        languages=["ru", "kk"],
        sample_pages=4,
        dpi=150,
        combos=["mock_fast", "mock_loop", "mock_cjk_leak"],
    ),
}
