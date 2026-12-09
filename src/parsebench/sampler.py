"""Smart document page sampler, PDF text cleaner, and scan/dirty-CMap classifier."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from parsebench.metrics import extract_numbers
from parsebench.schema import PageMeta

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
KK_CHARS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
CYR_RE = re.compile(r"[А-Яа-яЁё]")
LAT_RE = re.compile(r"[A-Za-z]")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")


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
    px = list(thumb.getdata())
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


def classify_page(gt_text: str | None, dirty_hits: int, dark_ratio: float) -> str:
    """Classify page so dirty CMap or scanned pages don't poison reference GT scores."""
    if not gt_text or len(gt_text.strip()) < 40:
        return "scanned"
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
    max_side: int = 1500,
    explicit_pages: list[int] | None = None,
) -> list[PageMeta]:
    """Scan a file or folder of PDFs/images, rank pages by complexity, and save a clean manifest."""
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    files: list[Path] = []
    if input_path.is_file():
        files = [input_path]
    elif input_path.is_dir():
        for p in sorted(input_path.iterdir()):
            if p.suffix.lower() == ".pdf" or p.suffix.lower() in IMAGE_EXTS:
                files.append(p)
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if not files:
        raise ValueError(f"No PDF or image files found in {input_path}")

    candidates: list[tuple[float, dict]] = []

    for f in files:
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", f.stem).strip("_").lower()[:28]
        if f.suffix.lower() == ".pdf":
            doc = pdfium.PdfDocument(str(f))
            n_pages = len(doc)
            # Scan either explicit pages or up to 60 evenly spaced pages for speed on 250p reports
            if explicit_pages:
                indices = [p - 1 for p in explicit_pages if 1 <= p <= n_pages]
            elif n_pages <= 40:
                indices = list(range(n_pages))
            else:
                step = max(1, n_pages // 45)
                indices = list(range(0, n_pages, step))

            for idx in indices:
                page = doc[idx]
                raw_txt = page.get_textpage().get_text_bounded()
                cleaned, dirty = clean_pdf_text(raw_txt)
                scripts = detect_scripts(cleaned)
                # Cheap complexity estimate before full render
                prelim = score_complexity(cleaned if len(cleaned) >= 40 else None, 0.15, scripts)
                candidates.append((prelim, {
                    "kind": "pdf",
                    "file": f,
                    "stem": stem,
                    "page_num": idx + 1,
                    "cleaned": cleaned,
                    "dirty": dirty,
                    "scripts": scripts,
                }))
            doc.close()
        else:
            img = Image.open(f).convert("RGB")
            dark = compute_dark_pixel_ratio(img)
            prelim = score_complexity(None, dark, {})
            candidates.append((prelim, {
                "kind": "image",
                "file": f,
                "stem": stem,
                "page_num": 1,
                "cleaned": None,
                "dirty": 0,
                "scripts": {},
            }))

    # Pick top-N hardest diverse pages (preserving file order after selection)
    candidates.sort(key=lambda x: -x[0])
    chosen = candidates[: max(1, sample_pages)]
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
            img = Image.open(f).convert("RGB")

        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        img.save(out_png, optimize=True)

        dark = compute_dark_pixel_ratio(img)
        cleaned = item["cleaned"]
        ptype = classify_page(cleaned, item["dirty"], dark)
        gt = cleaned if ptype == "digital-clean" else None
        scripts = item["scripts"]
        c_score = score_complexity(gt, dark, scripts)
        sha = hashlib.sha256(out_png.read_bytes()).hexdigest()[:16]

        notes = []
        if ptype == "scanned":
            notes.append("no PDF text layer (zero-label eval)")
        elif ptype == "dirty-cmap":
            notes.append("dirty CMap detected (zero-label eval)")
        else:
            notes.append(f"{len(extract_numbers(gt or ''))} nums")
            if scripts.get("kk", 0) > 0:
                notes.append(f"{scripts['kk']} KK glyphs")

        manifest.append(PageMeta(
            page_id=page_id,
            source_file=f.name,
            page_number=pnum,
            image_relpath=f"pages/{page_id}.png",
            width=img.size[0],
            height=img.size[1],
            image_sha256=sha,
            page_type=ptype,  # type: ignore[arg-type]
            complexity_score=c_score,
            dark_pixel_ratio=dark,
            gt_text=gt,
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
