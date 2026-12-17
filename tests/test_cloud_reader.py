"""OpenAI-compatible reader: provider knobs, retries, truncation and cost, without network."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from parsebench.backends.readers import OpenAICompatReader
from parsebench.presets import BUILTIN_PRESETS

httpx = pytest.importorskip("httpx")


def _patch_client(monkeypatch, responses: list[httpx.Response], seen: list[dict]):
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"body": json.loads(request.content), "auth": request.headers.get("authorization")})
        return responses.pop(0)

    def fake_client(*args, **kwargs):
        seen.append({"timeout": kwargs.get("timeout")})
        return real_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx, "Client", fake_client)
    monkeypatch.setattr("time.sleep", lambda s: None)


def _ok(text: str, finish: str = "stop", **usage) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": finish}],
                                     "usage": usage})


def test_openrouter_preset_sends_reasoning_off_and_reports_cost(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    seen: list[dict] = []
    _patch_client(monkeypatch, [httpx.Response(429), _ok("Қаржылық есеп 1 250", completion_tokens=40, cost=0.0123,
                                                          completion_tokens_details={"reasoning_tokens": 10})], seen)
    spec = BUILTIN_PRESETS["gemini4_hydrogen"]
    out = OpenAICompatReader(spec).read_image(Image.new("RGB", (64, 64), "white"), "OCR")

    bodies = [s["body"] for s in seen if "body" in s]
    assert len(bodies) == 2  # 429 повторён
    assert bodies[0]["reasoning"] == {"effort": "low"} and bodies[0]["model"] == "google/gemini-4-hydrogen"
    assert seen[0]["timeout"] == 300.0
    assert out["text"] == "Қаржылық есеп 1 250"
    assert out["gen_tokens"] == 30  # рассуждения не считаются текстом страницы
    assert out["cost_usd"] == 0.0123


def test_cut_off_answer_is_marked_as_truncated(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    seen: list[dict] = []
    _patch_client(monkeypatch, [_ok("Баланс на 31 декабря", finish="length", completion_tokens=900)], seen)
    spec = BUILTIN_PRESETS["deepseek_v41_flash"]
    out = OpenAICompatReader(spec).read_image(Image.new("RGB", (64, 64), "white"), "OCR")
    assert out["gen_tokens"] >= int(spec.knobs["max_tokens"])


def test_cloud_presets_are_never_recommended_as_local():
    from parsebench.recommender import MODEL_META
    for pid in ("gemini4_hydrogen", "deepseek_v41_flash", "qwen4_max"):
        assert BUILTIN_PRESETS[pid].adapter == "openai_compat"
        assert pid not in MODEL_META  # local_pool берётся из MODEL_META: облако туда попадать не должно


def test_cloud_pages_run_in_parallel_and_keep_order(monkeypatch, tmp_path):
    import threading
    import time as _time

    from parsebench.backends import worker
    from parsebench.schema import ComboSpec, PageMeta

    pages = []
    for i in range(6):
        Image.new("RGB", (32, 32), "white").save(tmp_path / f"p{i}.png")
        pages.append(PageMeta(page_id=f"p{i}", source_file=f"p{i}.png", image_relpath=f"p{i}.png", width=32,
                              height=32, image_sha256=f"sha{i}", page_type="scanned", gt_text=f"текст {i}").model_dump())
    (tmp_path / "manifest.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")

    active, peak = 0, 0
    lock = threading.Lock()

    def fake_run_page(img, combo, dla, reader, page=None):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        _time.sleep(0.15)
        with lock:
            active -= 1
        return {"text": f"текст {page.page_id[1:]}", "elapsed_s": 0.15, "dla_ms": 0.0, "gen_tokens": 3,
                "gen_tps": 20.0, "peak_ram_gb": None, "blocks": 1, "max_call_tokens": 3, "cost_usd": 0.001}

    monkeypatch.setattr(worker, "run_page", fake_run_page)
    monkeypatch.setattr(worker, "make_reader", lambda combo: None)
    monkeypatch.setenv("PARSEBENCH_API_CONCURRENCY", "3")
    combo = ComboSpec(id="cloud_x", label="x", dla="none", rectify="none", adapter="openai_compat", model_id="m")

    recs = worker.run_combo_job(tmp_path, combo, ["ru"])
    assert [r.page_id for r in recs] == [f"p{i}" for i in range(6)]
    assert all(r.status == "ok" and r.cost_usd == 0.001 for r in recs)
    assert peak == 3  # не больше заданного, но и не по одной

    # второй прогон берёт всё из кэша
    recs2 = worker.run_combo_job(tmp_path, combo, ["ru"])
    assert [r.page_id for r in recs2] == [r.page_id for r in recs]
