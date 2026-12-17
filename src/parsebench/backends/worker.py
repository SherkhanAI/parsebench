"""Isolated per-combo worker (invoked in a subprocess to guarantee zero MLX/MPS memory leaks)."""

from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from parsebench.backends.dla import DLARunner
from parsebench.backends.pagerun import EXECUTOR_VERSION, run_page
from parsebench.backends.readers import make_reader
from parsebench.metrics import evaluate_zero_label, score_against_gt
from parsebench.schema import ComboSpec, PageMeta, RunRecord


_print_lock = threading.Lock()


def api_concurrency() -> int:
    """Сколько страниц одновременно отправлять в облачный API (PARSEBENCH_API_CONCURRENCY, по умолчанию 6)."""
    try:
        return max(1, min(32, int(os.getenv("PARSEBENCH_API_CONCURRENCY", "6"))))
    except ValueError:
        return 6


def run_combo_job(work_dir: Path, combo: ComboSpec, languages: list[str], force: bool = False) -> list[RunRecord]:
    """Execute one ComboSpec across all pages in work_dir/manifest.json with atomic per-page caching."""
    manifest_raw = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    pages = [PageMeta.model_validate(m) for m in manifest_raw]

    cache_dir = work_dir / "runs" / combo.id
    cache_dir.mkdir(parents=True, exist_ok=True)
    combo_hash = f"{combo.cache_hash()}-x{EXECUTOR_VERSION}"

    dla = DLARunner(combo.dla)
    reader = make_reader(combo)
    def one_page(page: PageMeta) -> RunRecord:
        rec_path = cache_dir / f"{page.page_id}.json"
        if not force and rec_path.exists():
            cached = RunRecord.model_validate_json(rec_path.read_text(encoding="utf-8"))
            if cached.combo_hash == combo_hash and cached.page_sha256 == page.image_sha256 and cached.status == "ok":
                with _print_lock:
                    print(json.dumps({"event": "cached", "combo": combo.id, "page": page.page_id, "score": cached.scores.composite, "health": cached.health.health_score}), flush=True)
                return cached

        img = Image.open(work_dir / page.image_relpath).convert("RGB")
        try:
            res = run_page(img, combo, dla, reader, page=page)
            full_text, elapsed, dla_ms = res["text"], res["elapsed_s"], res["dla_ms"]
            tot_tok, tps, peak_ram, blocks_n = res["gen_tokens"], res["gen_tps"], res["peak_ram_gb"], res["blocks"]
            max_call = res["max_call_tokens"]

            scores = score_against_gt(full_text, page.gt_text, languages) if page.gt_text else score_against_gt("", "", languages)
            if not page.gt_text:
                scores = scores.model_copy(update={"composite": None, "one_minus_ned": None, "token_f1": None, "num_f1": None, "diacritic_f1": None})

            health = evaluate_zero_label(
                full_text,
                page,
                languages,
                gen_tokens=max_call,  # обрезка — когда один вызов упёрся в лимит, а не сумма по блокам
                max_tokens=int(combo.knobs.get("max_tokens", 2600)),
            )
            rec = RunRecord(
                combo_id=combo.id,
                combo_hash=combo_hash,
                page_id=page.page_id,
                page_sha256=page.image_sha256,
                status="ok",
                elapsed_s=elapsed,
                dla_ms=dla_ms,
                gen_tokens=tot_tok,
                max_call_tokens=max_call,
                gen_tps=tps,
                peak_ram_gb=peak_ram,
                blocks_count=blocks_n,
                cost_usd=res.get("cost_usd"),
                text=full_text,
                scores=scores,
                health=health,
            )
        except Exception as exc:
            rec = RunRecord(
                combo_id=combo.id,
                combo_hash=combo_hash,
                page_id=page.page_id,
                page_sha256=page.image_sha256,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )

        # Atomic write so Ctrl+C never corrupts cache
        tmp_path = rec_path.with_suffix(".tmp")
        tmp_path.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
        tmp_path.replace(rec_path)
        with _print_lock:
            print(json.dumps({
                "event": "done",
                "combo": combo.id,
                "page": page.page_id,
                "status": rec.status,
                "elapsed_s": rec.elapsed_s,
                "score": rec.scores.composite,
                "health": rec.health.health_score,
                "flags": rec.health.flags,
                "error": rec.error,
            }, ensure_ascii=False), flush=True)
        return rec


    # Облачный API ждёт сеть, а не GPU: страницы можно слать параллельно. MLX/ONNX — строго по одной.
    workers = api_concurrency() if combo.adapter == "openai_compat" else 1
    if workers <= 1 or len(pages) <= 1:
        return [one_page(p) for p in pages]
    with ThreadPoolExecutor(max_workers=min(workers, len(pages))) as pool:
        return list(pool.map(one_page, pages))  # map сохраняет порядок страниц


def main() -> None:
    """CLI entry point for subprocess-per-combo execution."""
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    work_dir = Path(payload["work_dir"])
    combo = ComboSpec.model_validate(payload["combo"])
    languages = list(payload["languages"])
    force = bool(payload.get("force", False))
    run_combo_job(work_dir, combo, languages, force=force)


if __name__ == "__main__":
    main()
