"""Stage 1 public bench: открытые страницы с эталоном для проверки учителя (DeepSeek V4.1 Flash) на kk / ru.

Собирает `pages/<id>.<ext>` + `pages/<id>.txt` (эталон рядом с картинкой, parsebench берёт его сам)
и `manifest.jsonl`. Источники (ревизии закреплены, выбор детерминирован, seed фиксирован):

  1. Omar-2002/kz_benchmark_data      (CC-BY-4.0 на разметку)  ~150 kk: печатные + ≤15 рукописных
  2. Omar-2002/ru_benchmark_data      (CC-BY-4.0 на разметку)  ~110 ru (+≤15 рукописных HWR200) + ≤20 kk/двуязычных
  3. metrika-labs/ru-ocr-benchmark-hard (Apache-2.0)            ru, 5 вариантов одной страницы
  4. ahmedheakl/DocAtlas-Bench        (CC-BY-4.0)              все kk-страницы, эталон из колонки markdown

Страницы bench_v2 (research/bench/v2_data) исключены по id источника. Облачные модели здесь не вызываются.

Запуск (из корня репозитория; скачанное — недоверенные данные, поэтому `python -I`):
  uv run --no-project --with huggingface_hub --with pyarrow --with pillow \
      python -I research/public_bench/build.py
  ... build.py --stats      # только размеры пулов кандидатов, без скачивания картинок
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import random
import re
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SEED = 20261217

KZ = dict(repo="Omar-2002/kz_benchmark_data", rev="3f48277f0f90d27e6360619d4b0e3aad50610c2b",
          license="CC-BY-4.0 (annotations); images web-collected, non-commercial research evaluation only")
RUB = dict(repo="Omar-2002/ru_benchmark_data", rev="6cc8ed1c3345db0874e27944c8d3d034fd342bd0",
           license="CC-BY-4.0 (annotations); images web-collected, non-commercial research evaluation only")
RUB_HW_LICENSE = "CC-BY-4.0 (selection) + Apache-2.0 (HWR200 images and transcriptions)"
MET = dict(repo="metrika-labs/ru-ocr-benchmark-hard", rev="35c69fc442c92fd9d208e74ac679b8989cea2751",
           license="Apache-2.0")
DOCA = dict(repo="ahmedheakl/DocAtlas-Bench", rev="54088436641ae3cc0cf1fef62ce3114e938bc74a",
            license="CC-BY-4.0")

# Сколько брать
KZ_PRINTED, KZ_HW_A, KZ_HW_B = 135, 8, 7      # HW_A: 0001–0030 (правлено руками), HW_B: 0031–0150
RU_PRINTED, RU_HW_PER_COND, RU_KK_MAX = 95, 5, 20
MET_PER_VARIANT_IMAGE_MODE = 20                # только для --metrika-dedupe image
MIN_GT, MAX_GT = 100, 6000                     # MAX_GT: запас под max_tokens=6000 у облачных пресетов
MIN_SIDE, MIN_LONG_SIDE = 200, 500

# bench_v2 (research/bench/v2_data/manifest.json): эти страницы сюда не попадают.
# Списки зашиты, потому что v2_data не в git; при наличии манифеста они сверяются с ним.
V2_KZ_STEMS = {"0226", "0249", "0516", "0611", "0647", "0867", "0925", "0949", "0967", "1183", "1184", "1348"}
V2_MET_IDS = {"0014", "0023", "0027", "0034", "0046", "0058", "0068", "0078", "0082",
              "0090", "0093", "0096", "0120", "0128", "0132"}

# Из карточек датасетов: страницы с известными проблемами эталона
KZ_BAD = {"0031", "0093", "0206", "0917", "1030", "1046", "1080"}          # filler runs
RU_BAD = {"004382", "004526", "002904"}  # PaddleOCR-VL label / манускрипт 1701 / MRZ-петля
# Проверено глазами: в «kk»-пуле ru_benchmark_data это не казахские документы
RU_KK_NOT_KAZAKH = {
    "003110": "Bashkir + Russian accreditation certificate (РЕСПУБЛИКАҺЫ, МӘҒАРИФ), not Kazakh",
    "000720": "Russian notebook cover; Kazakh only in illegible fine print",
    "004248": "Russian notebook cover; Kazakh only in illegible fine print",
}

KK_ALL = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
KK_STRICT = set("әғқңөұүһӘҒҚҢӨҰҮҺ")            # без і: она есть и в укр./дореформенном
ANNOT_RE = re.compile(r"\[[^\]\n]{2,60}\]")   # [Seal text], [signature], [dropdown menu] — пометки VLM
BOLD_LABEL_RE = re.compile(r"\*\*[^*\n]{1,40}:\*\*")  # **Left Side:**
FILL_RE = re.compile(r"(_{6,}|-{6,}|\.{6,}|…{3,}|={6,})")
FOREIGN_RE = re.compile(r"[\u0370-\u03ff\u0600-\u06ff\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
NOT_RU_RE = re.compile(r"[ѣѳѵїєґўЇЄҐЎ]")      # дореформенная орфография, укр., бел.
ID12_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")  # ИИН/БИН (kk) или ИНН физлица (ru): не тащим в облако
MD_TABLE_RE = re.compile(r"(?m)^\s*\|?\s*:?-{3,}")
CYR_RE = re.compile(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]")
LAT_RE = re.compile(r"[A-Za-z]")


# ---------------------------------------------------------------- GT: только кодировка и пробелы

def normalize_gt(txt: str) -> str:
    """NFC, единые переводы строк, невидимые символы и экзотические пробелы; слова и знаки не трогаем."""
    txt = unicodedata.normalize("NFC", txt)
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = re.sub(r"[\u00ad\u200b-\u200d\u2060\ufeff]", "", txt)           # soft hyphen, zero-width
    txt = re.sub(r"[\t\u00a0\u2000-\u200a\u202f\u205f\u3000]", " ", txt)   # табы, NBSP, тонкие пробелы
    txt = re.sub(r"[\u2010\u2011]", "-", txt)   # hyphen / non-breaking hyphen = тот же «-» на картинке
    txt = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", txt)
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in txt.split("\n")]
    txt = "\n".join(lines)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


# Латиница и кириллица, которые выглядят одинаково. В исходниках DocAtlas (DOCX) казахская «і» часто набрана
# латинской «i», а в рукописном kz есть «асыудаp» с латинской p: на картинке разницы нет, а токены и
# diacritic F1 ломаются. Это ошибка кодировки, поэтому чиним: в слове со смешанными алфавитами двойники
# приводятся к алфавиту, буквы которого (без двойников) в слове преобладают; при ничьей слово не трогаем.
LAT2CYR = dict(zip("aceopxyihABCEHIKMOPTX", "асеорхуіһАВСЕНІКМОРТХ"))
CYR2LAT = {v: k for k, v in LAT2CYR.items()}
CYR_LETTERS = "А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі"
WORD_RE = re.compile(rf"[A-Za-z{CYR_LETTERS}]+")


def fix_homoglyphs(txt: str) -> tuple[str, int]:
    fixes = 0

    def one(m: re.Match) -> str:
        nonlocal fixes
        w = m.group(0)
        if not (re.search(r"[A-Za-z]", w) and re.search(rf"[{CYR_LETTERS}]", w)):
            return w
        lat = sum(1 for c in w if c.isascii() and c not in LAT2CYR)
        cyr = sum(1 for c in w if not c.isascii() and c not in CYR2LAT)
        table = LAT2CYR if cyr > lat else (CYR2LAT if lat > cyr else None)
        if not table:
            return w
        new = "".join(table.get(c, c) for c in w)
        fixes += sum(a != b for a, b in zip(w, new))
        return new

    return WORD_RE.sub(one, txt), fixes


def clean_gt(txt: str) -> tuple[str, int]:
    return fix_homoglyphs(normalize_gt(txt))


RU_FUNC_RE = re.compile(r"(?<![\w-])(и|в|на|по|для|что|или|из|при|это|как)(?![\w-])", re.I)


def is_bilingual(txt: str) -> bool:
    """kk-страница с заметной долей русского текста: по служебным словам русского (буквы тут не помогают)."""
    return len(RU_FUNC_RE.findall(txt)) >= 5


def gt_stats(txt: str) -> dict:
    return {"gt_chars": len(txt), "gt_digits": sum(c.isdigit() for c in txt),
            "gt_kk_letters": sum(c in KK_ALL for c in txt), "gt_lines": txt.count("\n") + 1,
            "gt_has_md_table": bool(MD_TABLE_RE.search(txt)),
            "gt_has_html": bool(re.search(r"<(br|/?t[rdh]|/?table|/?b|/?i|sup|sub)\b[^>]*>", txt, re.I))}


def gt_problems(txt: str, lang: str) -> list[str]:
    """Причины не брать страницу (пустой список — страница годится)."""
    bad = []
    if len(txt) < MIN_GT:
        bad.append("short")
    if len(txt) > MAX_GT:
        bad.append("long")
    if ANNOT_RE.search(txt) or BOLD_LABEL_RE.search(txt):
        bad.append("vlm_annotation")
    if sum(len(m) for m in FILL_RE.findall(txt)) > 0.05 * max(len(txt), 1):
        bad.append("filler")
    if FOREIGN_RE.search(txt):
        bad.append("foreign_script")
    if ID12_RE.search(txt):
        bad.append("id12")
    cyr, lat = len(CYR_RE.findall(txt)), len(LAT_RE.findall(txt))
    if cyr < 0.6 * max(cyr + lat, 1):
        bad.append("latin_mostly")
    kk_strict, kk_all = sum(c in KK_STRICT for c in txt), sum(c in KK_ALL for c in txt)
    if lang == "kk" and (kk_strict < 2 or kk_all < 5):
        bad.append("no_kazakh")
    if lang == "ru":
        if NOT_RU_RE.search(txt) or (kk_strict == 0 and (txt.count("і") + txt.count("І")) >= 3):
            bad.append("not_russian")
        if kk_strict >= 1:
            bad.append("has_kazakh")
    return bad


def length_bucket(n: int) -> str:
    return "S" if n < 300 else ("M" if n < 900 else "L")


def numeric_kind(txt: str) -> str:
    return "num" if (MD_TABLE_RE.search(txt) or sum(c.isdigit() for c in txt) >= 0.05 * len(txt)) else "text"


# ---------------------------------------------------------------- DocAtlas: markdown -> plain text

class _TableText(HTMLParser):
    """Таблица -> строки: одна строка таблицы = одна строка текста, ячейки через пробел."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append(re.sub(r"\s+", " ", "".join(self.cell)).strip())
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


MD_ESC_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|<>~])")


def _md_block(text: str) -> list[str]:
    out = []
    for ln in text.split("\n"):
        ln = re.sub(r"^\s{0,3}#{1,6}\s+", "", ln)        # заголовок markdown
        ln = re.sub(r"^\s*[-*+]\s+", "", ln)              # маркер списка markdown (сам номер «1)» остаётся)
        ln = ln.replace("**", "")
        ln = MD_ESC_RE.sub(r"\1", ln)
        ln = html.unescape(ln)
        if ln.strip():
            out.append(ln.strip())
    return out


def docatlas_markdown_to_text(md: str) -> str:
    lines: list[str] = []
    pos = 0
    for m in re.finditer(r"<table\b.*?</table>", md, re.S | re.I):
        lines += _md_block(md[pos:m.start()])
        p = _TableText()
        p.feed(m.group(0))
        for row in p.rows:
            cells = [c for c in row if c]
            if cells:
                lines.append(" ".join(cells))
        pos = m.end()
    lines += _md_block(md[pos:])
    return "\n".join(lines)


# ---------------------------------------------------------------- картинки

def prepare_image(raw: bytes):
    """-> (bytes, ext, info) или (None, None, reason). JPEG/PNG оставляем байт-в-байт, остальное -> PNG."""
    from PIL import Image, ImageOps

    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception as e:  # noqa: BLE001 — битая картинка просто не берётся
        return None, None, f"unreadable:{type(e).__name__}"
    fmt, mode = im.format, im.mode
    w, h = ImageOps.exif_transpose(im).size
    if min(w, h) < MIN_SIDE or max(w, h) < MIN_LONG_SIDE:
        return None, None, f"small_image:{w}x{h}"
    info = {"width": w, "height": h, "image_format_src": fmt, "image_mode_src": mode, "image_converted": False}
    if fmt == "JPEG" and mode in ("RGB", "L"):
        return raw, "jpg", info
    if fmt == "PNG":
        return raw, "png", info
    # WebP / BMP / MPO / CMYK-JPEG: поворот из EXIF применяем сразу, т.к. в PNG его не будет
    buf = io.BytesIO()
    ImageOps.exif_transpose(im).convert("RGB").save(buf, format="PNG", optimize=False)
    info["image_converted"] = True
    return buf.getvalue(), "png", info


# ---------------------------------------------------------------- загрузка

class Hub:
    def __init__(self, cache: Path) -> None:
        self.cache = cache

    def file(self, ds: dict, path: str) -> Path:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(ds["repo"], path, repo_type="dataset", revision=ds["rev"],
                                    cache_dir=str(self.cache / "hf")))

    def csv_rows(self, ds: dict, path: str) -> list[dict]:
        with open(self.file(ds, path), encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))


def docatlas_kk_rows(cache: Path) -> list[dict]:
    """Только kk-строки DocAtlas-Bench: читаем лишь группы строк parquet, где они есть (~1 ГБ трафика один раз)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = cache / f"docatlas_kk_{DOCA['rev'][:8]}.parquet"
    if not out.exists():
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        cols = ["id", "image", "language", "language_name", "data_source", "markdown", "doctags", "annotation"]
        parts = []
        for shard in range(7):
            path = f"datasets/{DOCA['repo']}@{DOCA['rev']}/data/test-{shard:05d}-of-00007.parquet"
            with fs.open(path, "rb", block_size=8 << 20) as f:
                pf = pq.ParquetFile(f)
                langs = pf.read(columns=["language"]).column("language").to_pylist()
                start = 0
                for g in range(pf.metadata.num_row_groups):
                    n = pf.metadata.row_group(g).num_rows
                    idx = [k - start for k in range(start, start + n) if langs[k] == "kk"]
                    if idx:
                        t = pf.read_row_group(g, columns=cols).take(pa.array(idx))
                        t = t.append_column("_shard", pa.array([shard] * len(idx), pa.int32()))
                        t = t.append_column("_row", pa.array([start + k for k in idx], pa.int32()))
                        parts.append(t)
                    start += n
            print(f"  DocAtlas shard {shard}: kk rows so far {sum(p.num_rows for p in parts)}", flush=True)
        tmp = out.with_suffix(".tmp")
        pq.write_table(pa.concat_tables(parts), tmp)
        tmp.rename(out)
    return pq.read_table(out).to_pylist()


# ---------------------------------------------------------------- отбор

def allocate(sizes: dict[str, int], total: int, floor: int) -> dict[str, int]:
    """Пропорционально размерам страт (метод наибольших остатков), но не меньше floor на страту."""
    alloc = {k: min(floor, n) for k, n in sizes.items()}
    rest = total - sum(alloc.values())
    pool = {k: n - alloc[k] for k, n in sizes.items()}
    tot = sum(pool.values())
    if rest > 0 and tot > 0:
        raw = {k: rest * pool[k] / tot for k in pool}
        add = {k: min(pool[k], int(raw[k])) for k in pool}
        left = rest - sum(add.values())
        for k in sorted(pool, key=lambda k: (-(raw[k] - int(raw[k])), k)):
            if left <= 0:
                break
            if add[k] < pool[k]:
                add[k] += 1
                left -= 1
        for k in add:
            alloc[k] += add[k]
    return alloc


def take_stratified(strata: dict[str, list], total: int, floor: int, rng: random.Random, accept) -> list:
    """Детерминированно: порядок внутри страты — rng.shuffle; отказ accept() добирается из той же страты,
    а недобор страты — из остатка всех страт."""
    sizes = {k: len(v) for k, v in sorted(strata.items())}
    quota = allocate(sizes, total, floor)
    order = {k: rng.sample(v, len(v)) for k, v in sorted(strata.items())}
    chosen, leftovers = [], []
    for k in sorted(order):
        got = 0
        it = iter(order[k])
        for c in it:
            if got >= quota[k]:
                leftovers.append((k, c))
                leftovers.extend((k, x) for x in it)
                break
            p = accept(c, k)
            if p:
                chosen.append(p)
                got += 1
    rng.shuffle(leftovers)
    for k, c in leftovers:
        if len(chosen) >= total:
            break
        p = accept(c, k)
        if p:
            chosen.append(p)
    return chosen


class Builder:
    def __init__(self, out: Path, cache: Path, stats_only: bool, metrika_dedupe: str) -> None:
        self.out, self.pages = out, out / "pages"
        self.hub = Hub(cache)
        self.cache = cache
        self.stats_only = stats_only
        self.metrika_dedupe = metrika_dedupe
        self.manifest: list[dict] = []
        self.rejects: Counter = Counter()
        self.ids: set[str] = set()

    # общая запись страницы
    def emit(self, pid: str, raw: bytes, gt: str, meta: dict) -> dict | None:
        if self.stats_only:
            return {"id": pid, **meta}
        assert pid not in self.ids, pid
        data, ext, info = prepare_image(raw)
        if data is None:
            self.rejects[f"{meta['dataset']}:{info.split(':')[0]}"] += 1
            return None
        self.ids.add(pid)
        (self.pages / f"{pid}.{ext}").write_bytes(data)
        (self.pages / f"{pid}.txt").write_text(gt + "\n", encoding="utf-8")
        rec = {"id": pid, "file": f"{pid}.{ext}", **meta, **gt_stats(gt), **info,
               "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        self.manifest.append(rec)
        return rec

    # 1. kz_benchmark_data
    def part_kz(self) -> None:
        rng = random.Random(f"{SEED}:kz")
        rows = self.hub.csv_rows(KZ, "real_non_handwritten_data/data.csv")
        strata: dict[str, list] = defaultdict(list)
        seen_text: set[str] = set()
        for i, r in enumerate(rows):
            stem = Path(r["image_path"]).stem
            gt, hfix = clean_gt(r["text"])
            bad = gt_problems(gt, "kk")
            if stem in V2_KZ_STEMS:
                bad.append("in_bench_v2")
            if stem in KZ_BAD:
                bad.append("card_listed")
            if gt in seen_text:
                bad.append("dup_text")
            seen_text.add(gt)
            if bad:
                self.rejects.update(f"kz_nh:{b}" for b in bad)
                continue
            strata[f"{length_bucket(len(gt))}_{numeric_kind(gt)}"].append((i, r, stem, gt, hfix))

        def accept_nh(c, stratum):
            i, r, stem, gt, hfix = c
            rel = "real_non_handwritten_data/" + r["image_path"]
            raw = b"" if self.stats_only else self.file_bytes(KZ, rel)
            return self.emit(f"kzb_nh_{stem}", raw, gt, {
                "dataset": KZ["repo"], "revision": KZ["rev"], "license": KZ["license"],
                "source_file": rel, "source_row": i, "source_id": stem, "lang": "kk", "bilingual": is_bilingual(gt),
                "subset": "non_handwritten", "variant": "real", "stratum": stratum,
                "gt_origin": "vlm_unverified", "gt_tier": "vlm", "gt_homoglyph_fixes": hfix,
                "notes": "GT generated by a VLM, not verified by a human (dataset card)"})

        self.report("kz non_handwritten", strata)
        take_stratified(strata, KZ_PRINTED, 8, rng, accept_nh)

        # рукописные: ≤15, с человеческой правкой эталона
        hw = self.hub.csv_rows(KZ, "real_handwritten_data/data.csv")
        grp: dict[str, list] = defaultdict(list)
        for i, r in enumerate(hw):
            stem = Path(r["image_path"]).stem
            gt, hfix = clean_gt(r["text"])
            bad = [b for b in gt_problems(gt, "kk") if b != "foreign_script"]  # π, α в формулах легальны
            if stem == "0042":
                bad.append("single_line_first_pass")
            if bad:
                self.rejects.update(f"kz_hw:{b}" for b in bad)
                continue
            grp["A_0001-0030" if int(stem) <= 30 else "B_0031-0150"].append((i, r, stem, gt, hfix))
        self.report("kz handwritten", grp)
        rng = random.Random(f"{SEED}:kz_hw")
        for g, quota in (("A_0001-0030", KZ_HW_A), ("B_0031-0150", KZ_HW_B)):
            origin = ("vlm_draft_hand_corrected" if g.startswith("A") else "vlm_gemini_corrected_human_checked")
            got = 0
            for i, r, stem, gt, hfix in rng.sample(grp[g], len(grp[g])):
                if got >= quota:
                    break
                rel = "real_handwritten_data/" + r["image_path"]
                raw = b"" if self.stats_only else self.file_bytes(KZ, rel)
                if self.emit(f"kzb_hw_{stem}", raw, gt, {
                        "dataset": KZ["repo"], "revision": KZ["rev"], "license": KZ["license"],
                        "source_file": rel, "source_row": i, "source_id": stem, "lang": "kk", "bilingual": False,
                        "subset": "handwritten", "variant": "handwritten", "stratum": f"hw_{g}",
                        "gt_origin": origin, "gt_tier": "human", "gt_homoglyph_fixes": hfix,
                        "notes": "handwriting; GT drafted by a VLM and corrected/checked by a human (dataset card)"}):
                    got += 1

    # 2. ru_benchmark_data
    def part_ru(self) -> None:
        rng = random.Random(f"{SEED}:ru")
        rows = self.hub.csv_rows(RUB, "non_handwritten_real_data/data.csv")
        ru_strata: dict[str, list] = defaultdict(list)
        kk_strata: dict[str, list] = defaultdict(list)
        seen_text: set[str] = set()
        for i, r in enumerate(rows):
            stem = Path(r["image_path"]).stem
            gt, hfix = clean_gt(r["text"])
            is_kk = sum(c in KK_STRICT for c in gt) >= 3
            bad = gt_problems(gt, "kk" if is_kk else "ru")
            if stem in RU_BAD:
                bad.append("card_listed")
            if stem in RU_KK_NOT_KAZAKH:
                bad.append("not_kazakh_checked")
            if gt in seen_text:
                bad.append("dup_text")
            seen_text.add(gt)
            if bad:
                self.rejects.update(f"ru_nh{'_kk' if is_kk else ''}:{b}" for b in bad)
                continue
            if is_kk:
                idcard = bool(re.search(r"ЖЕКЕ\s+КУӘЛІК|УДОСТОВЕРЕНИЕ\s+ЛИЧНОСТИ|ПАСПОРТ|ТУҒАН\s+ЖЕРІ|МЕСТО\s+РОЖДЕНИЯ", gt))
                kk_strata["id_card" if idcard else "document"].append((i, r, stem, gt, hfix))
            else:
                ru_strata[f"{length_bucket(len(gt))}_{numeric_kind(gt)}"].append((i, r, stem, gt, hfix))

        def make_accept(kind: str):
            def accept(c, stratum):
                i, r, stem, gt, hfix = c
                rel = "non_handwritten_real_data/" + r["image_path"]
                raw = b"" if self.stats_only else self.file_bytes(RUB, rel)
                kk = kind == "kk"
                return self.emit(f"rub_{'kk' if kk else 'nh'}_{stem}", raw, gt, {
                    "dataset": RUB["repo"], "revision": RUB["rev"], "license": RUB["license"],
                    "source_file": rel, "source_row": i, "source_id": stem, "lang": "kk" if kk else "ru",
                    "bilingual": kk and is_bilingual(gt),
                    "subset": "non_handwritten_kk" if kk else "non_handwritten", "variant": "real",
                    "stratum": stratum, "gt_origin": "vlm_unverified", "gt_tier": "vlm", "gt_homoglyph_fixes": hfix,
                    "notes": "GT from Gemini 2.5, not fully verified by a human (dataset card)"})
            return accept

        self.report("ru non_handwritten (ru)", ru_strata)
        self.report("ru non_handwritten (kk/bilingual)", kk_strata)
        take_stratified(ru_strata, RU_PRINTED, 8, rng, make_accept("ru"))
        # kk: только документы. Удостоверения личности не берём: это фото карточек с размытыми полями,
        # а эталон Gemini «дочитывает» размытое (MRZ, номера), да и персональные данные не нужны в облаке.
        self.rejects["ru_nh_kk:id_card_photo"] += len(kk_strata.get("id_card", []))
        kk_docs = sorted(kk_strata.get("document", []), key=lambda c: c[2])
        acc, n = make_accept("kk"), 0
        for c in kk_docs:
            if n >= RU_KK_MAX:
                break
            if acc(c, "document"):
                n += 1

        # рукописные HWR200: человеческий эталон, по 5 на условие съёмки, разные авторы
        hw = self.hub.csv_rows(RUB, "handwritten_real_data/data.csv")
        by_cond: dict[str, list] = defaultdict(list)
        for i, r in enumerate(hw):
            stem = Path(r["image_path"]).stem
            m = re.match(r"w(\d+)_.+?_(scan|dark|light)_p\d+$", stem)
            gt, hfix = clean_gt(r["text"])
            bad = [b for b in gt_problems(gt, "ru") if b != "foreign_script"]
            if not m:
                bad.append("unparsed_name")
            if bad:
                self.rejects.update(f"ru_hw:{b}" for b in bad)
                continue
            by_cond[m.group(2)].append((i, r, stem, gt, m.group(1), hfix))
        self.report("ru handwritten (HWR200)", by_cond)
        rng = random.Random(f"{SEED}:ru_hw")
        writers: set[str] = set()
        for cond in sorted(by_cond):
            got = 0
            for i, r, stem, gt, w, hfix in rng.sample(by_cond[cond], len(by_cond[cond])):
                if got >= RU_HW_PER_COND:
                    break
                if w in writers:
                    continue
                rel = "handwritten_real_data/" + r["image_path"]
                raw = b"" if self.stats_only else self.file_bytes(RUB, rel)
                if self.emit(f"rub_hw_{stem}", raw, gt, {
                        "dataset": RUB["repo"], "revision": RUB["rev"], "license": RUB_HW_LICENSE,
                        "source_file": rel, "source_row": i, "source_id": stem, "lang": "ru", "bilingual": False,
                        "subset": "handwritten", "variant": cond, "stratum": f"hw_{cond}",
                        "gt_origin": "human_hwr200", "gt_tier": "human", "gt_homoglyph_fixes": hfix,
                        "notes": f"HWR200 writer w{w}; GT is one line without line breaks"}):
                    writers.add(w)
                    got += 1

    # 3. metrika ru-ocr-benchmark-hard
    def part_metrika(self) -> None:
        import pyarrow.parquet as pq

        rng = random.Random(f"{SEED}:metrika")
        t = pq.read_table(self.hub.file(MET, "pages/metadata.parquet"),
                          columns=["id", "file_name", "source_page_id", "variant", "text", "source_pdf"]).to_pylist()
        v2_src = {r["source_page_id"] for r in t if r["id"] in V2_MET_IDS}
        by_var: dict[str, list] = defaultdict(list)
        for i, r in enumerate(t):
            if (r["source_page_id"] in v2_src) if self.metrika_dedupe == "source" else (r["id"] in V2_MET_IDS):
                self.rejects["metrika:in_bench_v2"] += 1
                continue
            by_var[r["variant"]].append((i, r))
        self.report("metrika", by_var)
        for var in sorted(by_var):
            rows = sorted(by_var[var], key=lambda c: c[1]["id"])
            if self.metrika_dedupe == "image":
                rows = sorted(rng.sample(rows, min(MET_PER_VARIANT_IMAGE_MODE, len(rows))), key=lambda c: c[1]["id"])
            for i, r in rows:
                fn = r["file_name"] if r["file_name"].startswith("pages/") else "pages/" + r["file_name"]
                gt, hfix = clean_gt(r["text"])
                raw = b"" if self.stats_only else self.file_bytes(MET, fn)
                self.emit(f"met_{var}_{r['id']}", raw, gt, {
                    "dataset": MET["repo"], "revision": MET["rev"], "license": MET["license"],
                    "source_file": fn, "source_row": i, "source_id": r["id"], "lang": "ru", "bilingual": False,
                    "subset": "pages", "variant": var, "stratum": var, "source_page_id": r["source_page_id"],
                    "gt_origin": "source_pdf_char_level", "gt_tier": "exact", "gt_homoglyph_fixes": hfix,
                    "notes": f"source {r['source_pdf']}; GT is one line without line breaks"})

    # 4. DocAtlas-Bench (kk)
    def part_docatlas(self) -> None:
        rows = docatlas_kk_rows(self.cache)
        rows.sort(key=lambda r: r["id"])
        groups: dict[str, list] = defaultdict(list)
        for r in rows:
            gt, hfix = clean_gt(docatlas_markdown_to_text(r["markdown"] or ""))
            bad = [b for b in gt_problems(gt, "kk") if b != "id12"]
            if r["id"] in DOCA_EXCLUDE:
                bad.append("qc_" + DOCA_EXCLUDE[r["id"]].split(":")[0])
            if bad:
                self.rejects.update(f"docatlas:{b}" for b in bad)
                continue
            groups[r["data_source"]].append((r, gt, hfix))
        self.report("DocAtlas kk", groups)
        for src in sorted(groups):
            for r, gt, hfix in groups[src]:
                h, page = re.match(r"doc_([0-9a-f]{8})[0-9a-f]*(?:\.docx?__kk__\d+)?_p(\d+)$", r["id"]).groups()
                a = json.loads(r["annotation"])["page_info"]["page_attribute"]
                raw = b"" if self.stats_only else r["image"]["bytes"]
                self.emit(f"dat_{h}_p{page}", raw, gt, {
                    "dataset": DOCA["repo"], "revision": DOCA["rev"], "license": DOCA["license"],
                    "source_file": f"data/test-{r['_shard']:05d}-of-00007.parquet", "source_row": r["_row"],
                    "source_id": r["id"], "lang": "kk",
                    "bilingual": is_bilingual(gt),
                    "subset": src, "variant": a.get("layout", ""), "stratum": src,
                    "gt_origin": "docx_source_markdown", "gt_tier": "exact", "gt_homoglyph_fixes": hfix,
                    "notes": "GT = DocAtlas `markdown` column flattened to plain text (tables row by row); "
                             "one line per paragraph, not per visual line"})

    def file_bytes(self, ds: dict, rel: str) -> bytes:
        return self.hub.file(ds, rel).read_bytes()

    def report(self, name: str, strata: dict[str, list]) -> None:
        print(f"[{name}] пул кандидатов: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(strata.items())))


# Ручной контроль DocAtlas (OCR-сверка PP-OCRv5 + просмотр картинки): эталон не покрывает страницу
DOCA_EXCLUDE: dict[str, str] = {}


def check_v2_lists() -> None:
    p = REPO / "research/bench/v2_data/manifest.json"
    if not p.exists():
        return
    m = json.loads(p.read_text(encoding="utf-8"))
    kz = {x["id"].removeprefix("kzdoc_") for x in m if x["id"].startswith("kzdoc_")}
    met = {x["id"].rsplit("_", 1)[1] for x in m if x["id"].startswith("rudoc_")}
    if kz != V2_KZ_STEMS or met != V2_MET_IDS:
        sys.exit(f"bench_v2 manifest разошёлся с зашитыми списками: kz {sorted(kz ^ V2_KZ_STEMS)} "
                 f"metrika {sorted(met ^ V2_MET_IDS)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--cache", type=Path, default=HERE / "raw", help="кэш скачанного (недоверенные данные)")
    ap.add_argument("--stats", action="store_true", help="только пулы кандидатов, без картинок")
    ap.add_argument("--metrika-dedupe", choices=["source", "image"], default="source",
                    help="source: исключить исходные страницы bench_v2 целиком (все 5 вариантов); "
                         "image: исключить только сами картинки bench_v2 и взять по 20 на вариант")
    a = ap.parse_args()
    check_v2_lists()
    a.cache.mkdir(parents=True, exist_ok=True)
    b = Builder(a.out, a.cache, a.stats, a.metrika_dedupe)
    if not a.stats:
        if b.pages.exists():
            shutil.rmtree(b.pages)
        b.pages.mkdir(parents=True)
    b.part_kz()
    b.part_ru()
    b.part_metrika()
    b.part_docatlas()
    print("отброшено:", dict(sorted(b.rejects.items())))
    if a.stats:
        return
    with open(a.out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for rec in sorted(b.manifest, key=lambda r: r["id"]):
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=False) + "\n")
    cnt = Counter((m["dataset"].split("/")[1], m["lang"], m["subset"]) for m in b.manifest)
    print(f"\nвсего страниц: {len(b.manifest)}; размер pages/: "
          f"{sum(p.stat().st_size for p in b.pages.iterdir()) / 2**20:.1f} MB")
    print("| dataset | lang | subset | pages |\n|---|---|---|---:|")
    for k in sorted(cnt):
        print(f"| {k[0]} | {k[1]} | {k[2]} | {cnt[k]} |")
    tiers = Counter((m["lang"], m["gt_tier"]) for m in b.manifest)
    print("gt_tier:", dict(sorted(tiers.items())))


if __name__ == "__main__":
    main()
