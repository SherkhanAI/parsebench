"""Isolated per-combo worker (invoked in a subprocess to guarantee zero MLX/MPS memory leaks)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PIL import Image

from parsebench.backends.dla import DLARunner, rectify_crop
from parsebench.backends.readers import make_reader
from parsebench.metrics import evaluate_zero_label, score_against_gt
from parsebench.schema import ComboSpec, PageMeta, RunRecord


def _prompt_for_block(spec: ComboSpec, label: str) -> str:
    if "prompt" in spec.knobs:
        return str(spec.knobs["prompt"])
    low = label.lower()
    if "table" in low:
        return "Table Recognition:"
    if "formula" in low:
        return "Formula Recognition:"
    if "chart" in low:
        return "Chart Recognition:"
    if "seal" in low:
        return "Seal Recognition:"
    return "OCR:"


def run_combo_job(work_dir: Path, combo: ComboSpec, languages: list[str], force: bool = False) -> list[RunRecord]:
    """Execute one ComboSpec across all pages in work_dir/manifest.json with atomic per-page caching."""
    manifest_raw = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    pages = [PageMeta.model_validate(m) for m in manifest_raw]

    cache_dir = work_dir / "runs" / combo.id
    cache_dir.mkdir(parents=True, exist_ok=True)
    combo_hash = combo.cache_hash()

    dla = DLARunner(combo.dla)
    reader = make_reader(combo)
    records: list[RunRecord] = []

    for page in pages:
        rec_path = cache_dir / f"{page.page_id}.json"
        if not force and rec_path.exists():
            cached = RunRecord.model_validate_json(rec_path.read_text(encoding="utf-8"))
            if cached.combo_hash == combo_hash and cached.page_sha256 == page.image_sha256 and cached.status == "ok":
                print(json.dumps({"event": "cached", "combo": combo.id, "page": page.page_id, "score": cached.scores.composite, "health": cached.health.health_score}), flush=True)
                records.append(cached)
                continue

        img = Image.open(work_dir / page.image_relpath).convert("RGB")
        try:
            t_all = time.perf_counter()
            if combo.dla != "none":
                els, dla_ms = dla.detect(img, threshold=float(combo.knobs.get("dla_threshold", 0.45)))
                parts: list[str] = []
                tot_tok = 0
                peak_rams: list[float] = []
                pad = int(combo.knobs.get("pad", 8))
                for el in els:
                    crop = rectify_crop(img, el, combo.rectify, pad=pad)
                    out = reader.read_image(crop, _prompt_for_block(combo, el["label"]), page=page)
                    if out["text"]:
                        parts.append(out["text"])
                    tot_tok += int(out["gen_tokens"])
                    if out["peak_ram_gb"] is not None:
                        peak_rams.append(float(out["peak_ram_gb"]))
                full_text = "\n\n".join(parts)
                elapsed = round(time.perf_counter() - t_all, 2)
                tps = round(tot_tok / max(elapsed, 1e-6), 1)
                peak_ram = round(max(peak_rams), 2) if peak_rams else None
                blocks_n = len(els)
            else:
                prompt = str(combo.knobs.get("prompt", "OCR:"))
                out = reader.read_image(img, prompt, page=page)
                full_text = out["text"]
                elapsed = float(out["elapsed_s"])
                dla_ms = 0.0
                tot_tok = int(out["gen_tokens"])
                tps = float(out["gen_tps"])
                peak_ram = out["peak_ram_gb"]
                blocks_n = 1

            scores = score_against_gt(full_text, page.gt_text, languages) if page.gt_text else score_against_gt("", "", languages)
            if not page.gt_text:
                scores = scores.model_copy(update={"composite": None, "one_minus_ned": None, "token_f1": None, "num_f1": None, "diacritic_f1": None})

            health = evaluate_zero_label(
                full_text,
                page,
                languages,
                gen_tokens=tot_tok,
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
                gen_tps=tps,
                peak_ram_gb=peak_ram,
                blocks_count=blocks_n,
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
        records.append(rec)

    return records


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
