"""Собрать эталон для этапа 2 из прогона учителя (DeepSeek V4.1 Flash) и сверочного OCR (PP-OCRv5).

Правила:
- страница с текстовым слоем PDF  -> эталон = текстовый слой (точные символы), gt_method="pdf-text-layer";
  заодно считаем, насколько учитель совпал со слоем (это его точность на нашем домене);
- скан без слоя -> эталон = ответ учителя, если он согласуется со сверочным OCR не хуже порога
  и не обрезан/не зациклен: gt_method="teacher", status="silver";
  иначе status="review": текст учителя кладём в review/ для человека, в pages/ эталона нет.

Запуск из корня репозитория:
  PYTHONPATH=src python research/golden_kk/make_golden.py \
      --teacher research/golden_kk/work --check research/golden_kk/work_ppocr --out research/golden_kk
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from parsebench.metrics import score_against_gt

LANGS = ["kk", "ru"]


def load_runs(work: Path, combo: str) -> dict[str, dict]:
    out = {}
    for f in sorted((work / "runs" / combo).glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out[d["page_id"]] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, required=True, help="рабочая папка eval run с прогоном учителя")
    ap.add_argument("--teacher-combo", default="deepseek_v41_flash")
    ap.add_argument("--check", type=Path, required=True, help="рабочая папка eval run со сверочным OCR")
    ap.add_argument("--check-combo", default="ppocr5_cpu")
    ap.add_argument("--threshold", type=float, default=65.0, help="мин. согласие учителя со сверочным OCR")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    manifest = {p["page_id"]: p for p in json.loads((args.teacher / "manifest.json").read_text(encoding="utf-8"))}
    teacher = load_runs(args.teacher, args.teacher_combo)
    check = load_runs(args.check, args.check_combo)

    pages_dir, review_dir = args.out / "pages", args.out / "review"
    for d in (pages_dir, review_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)

    rows = []
    for pid, meta in manifest.items():
        t = teacher.get(pid)
        c = check.get(pid)
        row = {
            "id": pid,
            "source_file": meta["source_file"],
            "page_number": meta["page_number"],
            "page_type": meta["page_type"],
            "teacher": args.teacher_combo,
            "teacher_status": t["status"] if t else "missing",
        }
        if not t or t["status"] != "ok":
            row.update(status="missing", gt_method=None)
            rows.append(row)
            continue
        flags = list(t.get("health", {}).get("flags") or [])
        agree = score_against_gt(t["text"], c["text"], LANGS).composite if c and c["status"] == "ok" and c["text"] else None
        row.update(agree_check=round(agree, 1) if agree is not None else None, teacher_flags=flags,
                   teacher_cost_usd=t.get("cost_usd"))
        img_src = args.teacher / meta["image_relpath"]
        layer = meta.get("gt_text") or ""
        # Слой есть, но покрывает малую часть страницы (таблицы нарисованы кривыми, в слое один колонтитул):
        # такой «эталон» хуже ответа учителя, страница идёт как скан.
        layer_incomplete = bool(layer) and len(t["text"]) >= 400 and len(layer) < 0.3 * len(t["text"])
        if layer_incomplete:
            flags = flags + ["textlayer_incomplete"]
            row["teacher_flags"] = flags
        if meta.get("gt_source") == "pdf-text" and layer and not layer_incomplete:
            # точный эталон из PDF; учитель здесь — объект проверки
            kk_doc = meta.get("detected_scripts", {}).get("kk", 0) > 0
            row.update(status="gold", gt_method="pdf-text-layer", lang="kk" if kk_doc else "ru",
                       teacher_vs_textlayer=t["scores"]["composite"],
                       teacher_num_f1=t["scores"]["num_f1"],
                       teacher_kk_dia=t["scores"]["diacritic_f1"] if kk_doc else None)
            gt = meta["gt_text"]
        else:
            bad = any(f.startswith(("truncated", "loop")) for f in flags) or agree is None or agree < args.threshold
            row["lang"] = "kk" if meta.get("detected_scripts", {}).get("kk", 0) > 0 or "_kk" in meta["source_file"] else "ru"
            row.update(status="review" if bad else "silver", gt_method="teacher")
            gt = t["text"]
            if bad:
                shutil.copy2(img_src, review_dir / img_src.name)
                (review_dir / f"{pid}.{args.teacher_combo}.txt").write_text(gt, encoding="utf-8")
                rows.append(row)
                continue
        shutil.copy2(img_src, pages_dir / img_src.name)
        (pages_dir / f"{Path(img_src.name).stem}.txt").write_text(gt, encoding="utf-8")
        rows.append(row)

    with (args.out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    print("status:", dict(Counter(r["status"] for r in rows)))
    gold = [r for r in rows if r["status"] == "gold"]
    if gold:
        avg = lambda k: sum(r[k] for r in gold if r.get(k) is not None) / max(1, sum(r.get(k) is not None for r in gold))
        print(f"учитель против текстового слоя ({len(gold)} стр.): балл {avg('teacher_vs_textlayer'):.1f}, "
              f"цифры {avg('teacher_num_f1'):.1f}, каз. буквы {avg('teacher_kk_dia'):.1f}")
    cost = sum(r.get("teacher_cost_usd") or 0 for r in rows)
    print(f"цена учителя: ${cost:.3f}")


if __name__ == "__main__":
    main()
