"""Собирает проверочный набор bench_v2: страницы + эталоны (name.txt) для `parsebench eval run`.

Источники (ревизии закреплены):
  A. bench_ab (8 страниц: инфографика, финтаблицы, 4 колонки, фото с перекосом) — doc-parsing/demo/bench_ab
  B. ещё страницы годовых отчётов Казахтелеком RU/KK и Kaspi RU, эталон из текстового слоя PDF
  C. Omar-2002/kz_benchmark_data (CC-BY-4.0): реальные казахские документы (справки, письма, бланки)
  D. metrika-labs/ru-ocr-benchmark-hard (Apache-2.0): русские договоры/справки — оригиналы, сканы,
     низкое качество, дефекты печати, искажения

Запуск:
  uv run --no-project --with huggingface_hub --with pypdfium2 --with pillow --with pyarrow \
      python research/bench/build_bench_v2.py --demo ../doc-parsing/demo --out research/bench/v2_data
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
from pathlib import Path

KZ_DS, KZ_REV = "Omar-2002/kz_benchmark_data", "3f48277f0f90d27e6360619d4b0e3aad50610c2b"
RU_DS, RU_REV = "metrika-labs/ru-ocr-benchmark-hard", "35c69fc442c92fd9d208e74ac679b8989cea2751"
KK = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
SEED = 20261215


def clean_pdf_text(txt: str) -> str:
    """Та же чистка, что в demo/ab_prepare.py: мягкие переносы, сайдбар и колонтитулы годового отчёта."""
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = txt.replace("kzAA\x02kzAA\x02", "kzAA- ").replace("kzAA\x02", "kzAA- ")
    txt = re.sub(r"(\w)\x02(\w)", r"\1-\2", txt).replace("\x02", "")
    txt = re.sub(r"[ \t]+", " ", txt)
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    side = {"Интегрированный годовой отчет", "Біріктірілген жылдық есеп", "62025"}
    out = []
    for i, line in enumerate(lines):
        if line.startswith("z "):
            line = "• " + line[2:]
        if line in side:
            continue
        if re.fullmatch(r"[1-6]", line) and i >= len(lines) - 8:
            continue
        if i == 0 and re.fullmatch(r"\d{1,3}", line):
            continue
        out.append(line)
    return "\n".join(out)


def put(out: Path, name: str, img_bytes: bytes | None, img_pil, text: str, ext: str, meta: dict, manifest: list):
    p = out / f"{name}.{ext}"
    if img_bytes is not None:
        p.write_bytes(img_bytes)
    else:
        img_pil.save(p)
    (out / f"{name}.txt").write_text(text.strip() + "\n", encoding="utf-8")
    manifest.append({"id": name, "file": p.name, "chars": len(text), "kk_letters": sum(c in KK for c in text),
                     "digits": sum(c.isdigit() for c in text), **meta})


def part_a(demo: Path, out: Path, manifest: list):
    for m in json.loads((demo / "bench_ab/manifest.json").read_text(encoding="utf-8")):
        src = demo / "bench_ab/pages" / m["png"]
        put(out, "ar_" + m["id"], src.read_bytes(), None, m["gt_text"], "png",
            {"source": "bench_ab", "license": "публичный годовой отчёт", "lang": m["lang"],
             "category": m["category"], "variant": "photo" if "photo" in m["id"] else "digital"}, manifest)


def part_b(demo: Path, out: Path, manifest: list, used: set[tuple[str, int]]):
    import pypdfium2 as pdfium
    rng = random.Random(SEED)
    plan = [("kztk_ar2025_rus.pdf", "kztk_ru", "ru", 4), ("kztk_ar2025_kaz.pdf", "kztk_kk", "kk", 4),
            ("kspi_ar2025_rus.pdf", "kspi_ru", "ru", 2)]
    for pdf, tag, lang, n in plan:
        doc = pdfium.PdfDocument(str(demo / "raw_pdfs" / pdf))
        cands = []
        for i in range(len(doc)):
            if (pdf, i + 1) in used:
                continue
            t = clean_pdf_text(doc[i].get_textpage().get_text_bounded())
            if len(t) < 900:
                continue
            dens = sum(c.isdigit() for c in t) / len(t)
            cands.append((i + 1, t, dens))
        # половина — «табличные» (много цифр), половина — «текстовые»
        cands.sort(key=lambda x: x[2])
        low, high = cands[: len(cands) // 3], cands[-len(cands) // 3:]
        pick = [(x, "table_heavy") for x in rng.sample(high, n // 2)] + \
               [(x, "prose") for x in rng.sample(low, n - n // 2)]
        for (pg, t, dens), cat in pick:
            img = doc[pg - 1].render(scale=145 / 72.0).to_pil().convert("RGB")
            put(out, f"ar_{tag}_p{pg}", None, img, t, "png",
                {"source": pdf, "license": "публичный годовой отчёт", "lang": lang,
                 "category": cat, "variant": "digital"}, manifest)
        doc.close()


def part_c(out: Path, manifest: list, n: int):
    import csv
    from huggingface_hub import hf_hub_download
    rows = list(csv.DictReader(open(hf_hub_download(KZ_DS, "real_non_handwritten_data/data.csv",
                                                    repo_type="dataset", revision=KZ_REV), encoding="utf-8")))
    ok = [r for r in rows if 300 <= len(r["text"]) <= 4000 and r["text"].count("_") / len(r["text"]) < 0.05
          and sum(c in KK for c in r["text"]) >= 5]
    for r in random.Random(SEED).sample(ok, n):
        rel = "real_non_handwritten_data/" + r["image_path"]
        b = Path(hf_hub_download(KZ_DS, rel, repo_type="dataset", revision=KZ_REV)).read_bytes()
        put(out, "kzdoc_" + Path(r["image_path"]).stem, b, None, r["text"], "jpg",
            {"source": f"{KZ_DS}@{KZ_REV[:8]}", "license": "CC-BY-4.0", "lang": "kk",
             "category": "official_doc", "variant": "real"}, manifest)


def part_d(out: Path, manifest: list, per_variant: int):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    t = pq.read_table(hf_hub_download(RU_DS, "pages/metadata.parquet", repo_type="dataset", revision=RU_REV),
                      columns=["id", "file_name", "source_page_id", "variant", "text"]).to_pylist() \
        if "file_name" in pq.read_schema(hf_hub_download(RU_DS, "pages/metadata.parquet", repo_type="dataset",
                                                         revision=RU_REV)).names else None
    if t is None:
        raise SystemExit("в metadata.parquet нет file_name — проверь схему")
    rng = random.Random(SEED)
    used_src: set[str] = set()
    by_var: dict[str, list] = {}
    for r in t:
        by_var.setdefault(r["variant"], []).append(r)
    for var in sorted(by_var):
        rows = [r for r in by_var[var] if r["source_page_id"] not in used_src]
        for r in rng.sample(rows, min(per_variant, len(rows))):
            used_src.add(r["source_page_id"])
            fn = r["file_name"] if r["file_name"].startswith("pages/") else "pages/" + r["file_name"]
            b = Path(hf_hub_download(RU_DS, fn, repo_type="dataset", revision=RU_REV)).read_bytes()
            put(out, f"rudoc_{var}_{r['id']}", b, None, r["text"], Path(fn).suffix.lstrip("."),
                {"source": f"{RU_DS}@{RU_REV[:8]}", "license": "Apache-2.0", "lang": "ru",
                 "category": "contract_or_cert", "variant": var}, manifest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kz", type=int, default=12)
    ap.add_argument("--ru-per-variant", type=int, default=3)
    a = ap.parse_args()
    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)
    manifest: list[dict] = []
    part_a(a.demo, a.out, manifest)
    used = {(m["pdf"], m["page"]) for m in json.loads((a.demo / "bench_ab/manifest.json").read_text(encoding="utf-8"))}
    part_b(a.demo, a.out, manifest, used)
    part_c(a.out, manifest, a.kz)
    part_d(a.out, manifest, a.ru_per_variant)
    (a.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(len(manifest), "страниц;", dict(Counter(m["source"].split("@")[0] for m in manifest)),
          dict(Counter(m["variant"] for m in manifest)))


if __name__ == "__main__":
    main()
