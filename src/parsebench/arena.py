"""Read-only projections of the eval artifacts for the terminal arena."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from parsebench.metrics import extract_numbers
from parsebench.schema import PageMeta, RunRecord


def number_delta(reference: str, prediction: str) -> tuple[list[str], list[str]]:
    expected, actual = (Counter(extract_numbers(t)) for t in (reference, prediction))
    return list((expected - actual).elements()), list((actual - expected).elements())


def fingerprint(root: Path) -> tuple:
    """Watch atomic worker writes, including retries with an unchanged file count."""
    files = [root / name for name in ("manifest.json", "combos.json", "run.json")]
    files.extend(sorted((root / "runs").glob("*/*.json")))
    return tuple((p, p.stat().st_mtime_ns) for p in files if p.is_file())


@dataclass
class Snapshot:
    rows: list[dict]
    pages: list[PageMeta]
    results: dict[tuple[str, str], RunRecord]
    winner: str | None
    complete: bool
    errors: int

    @classmethod
    def read(cls, root: Path) -> Snapshot:
        from parsebench.cli import _read_run_meta, _summarize_runs, pick_winner

        rows, _, pages, records = _summarize_runs(root)
        if not rows or not pages:
            raise ValueError("В прогоне нет моделей или страниц.")
        results = {(r.combo_id, r.page_id): r for r in records}
        decision = _read_run_meta(root).get("decision")
        complete = len(results) == len(rows) * len(pages) and bool(decision)
        winner = pick_winner(rows) if complete else None
        return cls(rows, pages, results, winner["combo_id"] if winner else None,
                   complete, sum(r.status == "error" for r in records))

    def series(self, model: str) -> list[RunRecord | None]:
        return [self.results.get((model, p.page_id)) for p in self.pages]

    def worst(self, model: str) -> int | None:
        scores = [(r.scores.composite, i) for i, r in enumerate(self.series(model))
                  if r and r.status == "ok" and r.scores.composite is not None]
        return min(scores)[1] if scores else None
