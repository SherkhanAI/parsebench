"""Сводит прогоны bench_v2 в таблицу «модель × тип документа» для рекомендателя.

  python research/bench/make_quality_table.py <out-папка eval run> research/bench/v2_data
  -> src/parsebench/data/doc_quality.json
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

KINDS = ("forms", "scan", "photo", "financial", "general")


def kind_of(pid: str) -> str:
    if pid.startswith("kzdoc_") or pid.startswith("rudoc_originals"):
        return "forms"  # справки, бланки, письма, договоры
    if pid.startswith(("rudoc_scan", "rudoc_low_quality", "rudoc_print_defects")):
        return "scan"
    if pid.startswith("rudoc_distortions") or pid.endswith("_photo"):
        return "photo"  # фото с телефона под углом
    return "financial"  # годовые отчёты: таблицы, инфографика, колонки


def main(out_dir: Path, bench: Path) -> None:
    ids = [m["id"] for m in json.loads((bench / "manifest.json").read_text(encoding="utf-8"))]
    table: dict[str, dict] = {}
    for run in sorted((out_dir / "runs").iterdir()):
        rows = []
        for pid in ids:
            f = run / f"{pid}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            s = r.get("scores") or {}
            if r.get("error") or s.get("composite") is None:
                continue
            rows.append((kind_of(pid), s["composite"], s.get("num_f1"), s.get("diacritic_f1"), r["elapsed_s"]))
        if len(rows) < len(ids):
            print(f"пропускаю {run.name}: {len(rows)}/{len(ids)} страниц")
            continue
        per = {}
        for k in KINDS:
            xs = [x for x in rows if k == "general" or x[0] == k]
            kk = [x[3] for x in xs if x[3] is not None]
            per[k] = {"pages": len(xs), "score": round(st.mean(x[1] for x in xs), 1),
                      "kk": round(st.mean(kk), 1) if kk else None,
                      "sec_page": round(st.median(x[4] for x in xs), 1)}
        table[run.name] = per
    doc = {"source": "research/bench/RESULTS_v2.md (bench_v2, 45 стр. RU/KK, Apple M5, parsebench eval run)",
           "kinds": {"forms": "справки, бланки, письма, договоры", "scan": "сканы, низкое качество, дефекты печати",
                     "photo": "фото с телефона под углом", "financial": "годовые отчёты, таблицы, инфографика",
                     "general": "все 45 страниц"},
           "models": table}
    dst = Path(__file__).resolve().parents[2] / "src/parsebench/data/doc_quality.json"
    dst.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    for m, per in table.items():
        print(f"{m:14}", "  ".join(f"{k}={v['score']}({v['pages']})" for k, v in per.items()))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
