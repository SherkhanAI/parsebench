"""Smart document page sampler, PDF text cleaner, and scan/dirty-CMap classifier."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageOps

from parsebench.docinput import CONVERTIBLE_EXTS, DocInputError, convert_heic, find_reference, list_documents, page_slug
from parsebench.marks import apply_regions, load_marks, marks_path, region_note, region_text
from parsebench.metrics import extract_numbers
from parsebench.schema import PageMeta

BLANK_DARK = 0.002  # доля тёмных пикселей, ниже которой страница считается пустой
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
KK_CHARS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
CYR_RE = re.compile(r"[А-Яа-яЁё]")
LAT_RE = re.compile(r"[A-Za-z]")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")


REF_NOTE_MARKED = "свой эталон берётся целиком"


def clean_reference_text(txt: str) -> str:
    """Эталон от человека: только переводы строк, управляющие символы и пробелы, строки не выкидываем."""
    txt = CTRL_RE.sub("", txt.replace("\r\n", "\n").replace("\r", "\n"))
    return "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in txt.splitlines() if ln.strip())


def clean_pdf_text(txt: str) -> tuple[str, int]:
    """Clean common PDF text-layer artifacts while counting dirty control/CMap chars."""
    dirty_hits = len(CTRL_RE.findall(txt))
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    # Common soft-hyphen / dash control artifacts in corporate PDFs
    txt = txt.replace("kzAA\x02kzAA\x02", "kzAA- ").replace("kzAA\x02", "kzAA- ")
    txt = re.sub(r"([A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІі])\x02([A-ZА-Я])", r"\1-\2", txt)
    txt = CTRL_RE.sub("", txt)
    txt = re.sub(r"[ \t]+", " ", txt)

    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    cleaned = []
    for i, ln in enumerate(lines):
        if ln.startswith("z "):
            ln = "• " + ln[2:]
        # Skip isolated 1-digit chapter/page nav artifacts at top/bottom
        if (i == 0 or i >= len(lines) - 6) and re.fullmatch(r"\d{1,3}", ln):
            continue
        if ln in {"62025", "Интегрированный годовой отчет", "Біріктірілген жылдық есеп"}:
            continue
        cleaned.append(ln)
    return "\n".join(cleaned), dirty_hits


def compute_dark_pixel_ratio(img: Image.Image) -> float:
    """Estimate fraction of non-white 'ink' pixels on a page (fast downsampled grayscale)."""
    thumb = img.convert("L")
    thumb.thumbnail((400, 400))
    px = thumb.tobytes()  # «L»: один байт на пиксель
    if not px:
        return 0.0
    dark = sum(1 for v in px if v < 215)
    return round(dark / len(px), 4)


def detect_scripts(txt: str) -> dict[str, int]:
    return {
        "cyr": len(CYR_RE.findall(txt)),
        "kk": sum(1 for c in txt if c in KK_CHARS),
        "lat": len(LAT_RE.findall(txt)),
        "cjk": len(CJK_RE.findall(txt)),
    }


# Картинки занимают большую часть листа, а в текстовом слое почти ничего (колонтитул):
# содержимое страницы — растр, слой не может быть эталоном.
RASTER_COVER = 0.35
RASTER_MAX_CHARS = 400


def image_cover(page) -> float:
    """Доля площади страницы PDF, занятая картинками (по рамкам объектов, без учёта перекрытий, ≤ 1)."""
    import pypdfium2.raw as pdfium_c

    try:
        w, h = page.get_size()
        area = max(w * h, 1.0)
        total = 0.0
        for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=3):
            left, bottom, right, top = obj.get_bounds()
            total += max(0.0, right - left) * max(0.0, top - bottom)
        return min(1.0, total / area)
    except Exception:
        return 0.0


def classify_page(gt_text: str | None, dirty_hits: int, dark_ratio: float, raster_cover: float = 0.0) -> str:
    """Classify page so dirty CMap or scanned pages don't poison reference GT scores."""
    if not gt_text or len(gt_text.strip()) < 40:
        return "scanned"
    if raster_cover >= RASTER_COVER and len(gt_text.strip()) < RASTER_MAX_CHARS:
        return "scanned"  # напр. отчётность KMG: таблица — картинка на пол-разворота, в слое только колонтитул
    ratio_dirty = dirty_hits / max(len(gt_text), 1)
    # High control-char density or PUA glyphs indicates broken CMap
    pua = sum(1 for c in gt_text if 0xE000 <= ord(c) <= 0xF8FF)
    if ratio_dirty > 0.03 or pua > 8:
        return "dirty-cmap"
    if dark_ratio > 0.05 and len(gt_text.strip()) < 80:
        return "scanned"
    return "digital-clean"


def score_complexity(gt_text: str | None, dark_ratio: float, scripts: dict[str, int]) -> float:
    """Rank pages by parsing difficulty: numbers, non-Latin diacritics, dense ink, length."""
    if not gt_text:
        # Scanned pages are automatically high-priority!
        return round(45.0 + min(40.0, dark_ratio * 180.0), 1)
    nums = len(extract_numbers(gt_text))
    kk = scripts.get("kk", 0)
    lines = gt_text.splitlines()
    short_lines = sum(1 for ln in lines if 2 <= len(ln) <= 35)
    table_hint = short_lines / max(len(lines), 1)
    score = (
        min(35.0, nums * 0.9)
        + min(25.0, kk * 0.15)
        + min(20.0, len(gt_text) / 140.0)
        + min(20.0, table_hint * 25.0)
    )
    return round(score, 1)


def inspect_documents(
    input_path: Path,
    out_dir: Path,
    sample_pages: int = 6,
    dpi: int = 150,
    max_side: int = 3200,  # страницу храним крупно: каждый ридер уменьшает под себя сам
    explicit_pages: list[int] | None = None,
) -> list[PageMeta]:
    """Scan a file or folder of PDFs/images, rank pages by complexity, and save a clean manifest."""
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    files = list_documents(input_path)

    candidates: list[tuple[float, dict]] = []
    marked_out: list[Path] = []  # документы, у которых разметка убрала все страницы

    used_stems: set[str] = set()
    for orig in files:
        marks = load_marks(orig)  # разметка лежит рядом с документом человека: отчёт.marks.json
        f = convert_heic(orig, out_dir / "converted") if orig.suffix.lower() in CONVERTIBLE_EXTS else orig
        stem = page_slug(f.stem)
        while stem in used_stems:  # «отчёт.pdf» и «отчёт.png» не должны затирать друг друга
            stem = f"{stem}_{hashlib.sha1(str(f).encode()).hexdigest()[:4]}"
        used_stems.add(stem)
        if f.suffix.lower() == ".pdf":
            doc = pdfium.PdfDocument(str(f))
            n_pages = len(doc)
            # Пропущенные в разметке страницы не распознаём совсем, даже если их назвали в --pages
            allowed = [i for i in range(n_pages) if not marks or marks.allows(i + 1)]
            # Scan either explicit pages or up to 60 evenly spaced pages for speed on 250p reports
            if explicit_pages:
                keep = set(allowed)
                indices = [p - 1 for p in explicit_pages if 1 <= p <= n_pages and p - 1 in keep]
            elif len(allowed) <= 40:
                indices = allowed
            else:
                step = max(1, len(allowed) // 45)
                indices = allowed[::step]
            if marks and not allowed:
                marked_out.append(orig)

            for idx in indices:
                page = doc[idx]
                regions = marks.regions_for(idx + 1) if marks else []
                full, dirty = clean_pdf_text(page.get_textpage().get_text_bounded())
                raster = image_cover(page)
                cleaned = full
                if regions:  # эталон — только текст размеченной части страницы
                    cleaned, _ = clean_pdf_text(region_text(page, regions))
                ref = find_reference(f, idx + 1, n_pages)
                scripts = detect_scripts(cleaned)
                # Cheap complexity estimate before full render
                has_text = len(full) >= 40 and bool(cleaned)
                prelim = score_complexity(cleaned if has_text else None, 0.15, scripts)
                candidates.append((prelim, {
                    "kind": "pdf",
                    "file": f,
                    "stem": stem,
                    "page_num": idx + 1,
                    "cleaned": cleaned,
                    "full": full,
                    "dirty": dirty,
                    "scripts": scripts,
                    "ref": ref,
                    "regions": regions,
                    "raster": raster,
                }))
            doc.close()
        else:
            if marks and not marks.allows(1):
                marked_out.append(orig)
                continue
            regions = marks.regions_for(1) if marks else []
            img = apply_regions(ImageOps.exif_transpose(Image.open(f)).convert("RGB"), regions)
            dark = compute_dark_pixel_ratio(img)
            prelim = score_complexity(None, dark, {}) if dark >= BLANK_DARK else 0.0
            candidates.append((prelim, {
                "kind": "image",
                "file": f,
                "stem": stem,
                "page_num": 1,
                "cleaned": None,
                "dirty": 0,
                "scripts": {},
                "ref": find_reference(orig, 1, 1),
                "orig": orig,
                "regions": regions,
            }))

    if not candidates and marked_out:
        name = marked_out[0].name
        raise DocInputError(f"Разметка пропускает все страницы: {marks_path(marked_out[0]).name}.",
                            f'Включите хотя бы одну страницу: parsebench mark "{name}"')

    # Самые сложные страницы, но с эталоном хотя бы половина выборки (если такие есть):
    # иначе «самыми сложными» всегда оказываются сканы, а точность на них посчитать нечем.
    candidates.sort(key=lambda x: -x[0])
    n = max(1, sample_pages)
    has_ref = [c for c in candidates if c[1]["ref"] or len(c[1]["cleaned"] or "") >= 80]
    reserve = min(len(has_ref), (n + 1) // 2)
    chosen = has_ref[:reserve]
    taken = {id(c) for c in chosen}
    for c in candidates:
        if len(chosen) >= n:
            break
        if id(c) not in taken:
            chosen.append(c)
    chosen.sort(key=lambda x: (x[1]["file"].name, x[1]["page_num"]))

    manifest: list[PageMeta] = []
    for _, item in chosen:
        f = item["file"]
        pnum = item["page_num"]
        page_id = f"{item['stem']}_p{pnum}" if item["kind"] == "pdf" else item["stem"]
        out_png = pages_dir / f"{page_id}.png"

        if item["kind"] == "pdf":
            doc = pdfium.PdfDocument(str(f))
            img = doc[pnum - 1].render(scale=dpi / 72.0).to_pil().convert("RGB")
            doc.close()
        else:
            img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        regions = item["regions"]
        page_dark = compute_dark_pixel_ratio(img) if regions else 0.0
        img = apply_regions(img, regions)  # обрезка по областям «parse», белые «skip»; меняет sha страницы

        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        img.save(out_png, optimize=True)

        dark = compute_dark_pixel_ratio(img)
        cleaned = item["cleaned"]
        if regions and item["kind"] == "pdf":
            # Тип страницы — по всему текстовому слою: короткий текст области не делает её «сканом»
            ptype = classify_page(item["full"], item["dirty"], page_dark, item.get("raster", 0.0))
            if ptype == "digital-clean" and not cleaned:
                ptype = "scanned"  # в выделенной части нет текстового слоя (например, вставленная картинка)
        else:
            ptype = classify_page(cleaned, item["dirty"], dark, item.get("raster", 0.0))
        gt = cleaned if ptype == "digital-clean" else None
        gt_source = "pdf-text" if gt else None
        scripts = item["scripts"]
        if item["ref"]:  # файл-эталон от человека важнее текстового слоя PDF
            ref_text = clean_reference_text(item["ref"].read_text(encoding="utf-8", errors="replace"))
            if ref_text:
                gt, gt_source, scripts = ref_text, "reference-file", detect_scripts(ref_text)
        c_score = score_complexity(gt, dark, scripts)
        sha = hashlib.sha256(out_png.read_bytes()).hexdigest()[:16]

        notes = []
        if dark < BLANK_DARK:
            notes.append("похоже на пустую страницу")
        if regions:
            notes.append(region_note(regions))
        if gt_source == "reference-file":
            notes.append(f"эталон: {item['ref'].name}")
            if regions:  # области меняют картинку, но не файл человека — балл занизится, если там вся страница
                notes.append(f"{REF_NOTE_MARKED}: оставьте в нём только размеченную часть")
        elif ptype == "scanned":
            notes.append("нет эталона: оценка только по здоровью вывода")
        elif ptype == "dirty-cmap":
            notes.append("битый текстовый слой PDF: оценка только по здоровью вывода")
        if gt:
            notes.append(f"чисел: {len(extract_numbers(gt))}")
            if scripts.get("kk", 0) > 0:
                notes.append(f"казахских букв: {scripts['kk']}")

        manifest.append(PageMeta(
            page_id=page_id,
            source_file=item.get("orig", f).name,
            page_number=pnum,
            image_relpath=f"pages/{page_id}.png",
            width=img.size[0],
            height=img.size[1],
            image_sha256=sha,
            page_type=ptype,  # type: ignore[arg-type]
            complexity_score=c_score,
            dark_pixel_ratio=dark,
            gt_text=gt,
            gt_source=gt_source,
            gt_chars=len(gt) if gt else 0,
            gt_numbers=len(extract_numbers(gt)) if gt else 0,
            detected_scripts=scripts,
            notes=", ".join(notes),
        ))

    (out_dir / "manifest.json").write_text(
        "[\n" + ",\n".join(m.model_dump_json(indent=2) for m in manifest) + "\n]\n",
        encoding="utf-8",
    )
    return manifest
