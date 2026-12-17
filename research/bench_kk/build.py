#!/usr/bin/env python3
"""bench_kk: golden set of Kazakh / Russian financial-report pages for `parsebench eval run`.

Re-runnable end to end:
  1. downloads the public PDFs listed in SOURCES into raw/ (sha256 pinned; a changed file aborts),
  2. extracts exact GT text from the clean PDF text layer (pypdfium2) for born-digital pages,
  3. renders each page and applies a seeded degradation (low DPI, scan, phone photo, stamps/noise),
  4. copies the hand-transcribed GT of genuinely scanned pages from gt_manual/,
  5. writes pages/<id>.{png,jpg} + pages/<id>.txt (+ pages/<id>.tables.md) and manifest.jsonl.

Run (downloaded files are untrusted data, hence `python -I`):
  uv run --project ../.. python -I build.py            # download + build everything
  uv run --project ../.. python -I build.py --candidates kegoc_fs24_kk   # page stats to choose pages
  uv run --project ../.. python -I build.py --only kk_kegoc_p40_digital  # rebuild one page

Only pypdfium2, Pillow and numpy are needed (all in the parsebench env).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PAGES = HERE / "pages"
MANUAL = HERE / "gt_manual"
MANIFEST = HERE / "manifest.jsonl"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
RETRIEVED = "2026-12-17"
DPI = 200
KK = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")

KASE_NOTE = ("mandatory public disclosure of a KASE-listed issuer, published on kase.kz; "
             "no open licence stated, copyright of the issuer")
KMG_NOTE = "public annual report on the issuer's site (ar2024.kmg.kz); no open licence stated, copyright of KMG"

# Every source: URL, publisher, what it is, language, publication date (HTTP Last-Modified / PDF metadata),
# GT text order ("lines" = visual line order from glyph boxes, good for single-column statements;
# "layer" = PDF content order, keeps the columns of magazine-style spreads together) and pinned sha256.
SOURCES: dict[str, dict] = {
    "kegoc_fs24_kk": dict(
        url="https://kase.kz/files/emitters/KEGC/9703-pril-1-12m-24-fs-kaz.pdf",
        publisher="АО «KEGOC» (Kazakhstan Electricity Grid Operating Company), via KASE",
        title="Шоғырландырылған қаржылық есептілік, 2024 (IFRS, аудитор RSM Qazaqstan)",
        lang="kk", published="2025-05-02", order="lines", note=KASE_NOTE,
        sha256="", spread=False),
    "kegoc_fs24_ru": dict(
        url="https://kase.kz/files/emitters/KEGC/kegcf6_2024_cons_rus.pdf",
        publisher="АО «KEGOC» (Kazakhstan Electricity Grid Operating Company), via KASE",
        title="Консолидированная финансовая отчётность, 2024 (МСФО, аудитор RSM Qazaqstan)",
        lang="ru", published="2025-05-02", order="lines", note=KASE_NOTE,
        sha256="", spread=False),
    "jusan_fs24_kk": dict(
        url="https://kase.kz/files/emitters/TSBN/6577-fs-kaz-conso-fhjb-24.pdf",
        publisher="АҚ «First Heartland Jusan Bank», via KASE",
        title="Шоғырландырылған қаржылық есептілік, 2024 (IFRS)",
        lang="kk", published="2025-05-19", order="lines", note=KASE_NOTE,
        sha256="", spread=False),
    "samruk_ar24_ru": dict(
        url="https://kase.kz/files/emitters/SKKZ/skkzp_2024_rus.pdf",
        publisher="АО «Самрук-Қазына», via KASE",
        title="Годовой отчёт 2024",
        lang="ru", published="2025-08-05", order="layer", note=KASE_NOTE,
        sha256="", spread=True),
}
_KMG_SECTIONS = {
    "fo": ("pdf/ar/{L}/strategic-report_financial-overview.pdf", "Қаржылық шолу / Финансовый обзор"),
    "ogp": ("pdf/ar/{L}/strategic-report_operating-review_oil-gas-production.pdf", "Мұнай-газ өндіру / Добыча"),
    "ds": ("pdf/ar/{L}/strategic-report_operating-review_downstream.pdf", "Даунстрим / Переработка"),
    "ph": ("pdf/ar/{L}/strategic-report_about-company_performance-highlights.pdf", "Негізгі көрсеткіштер / Ключевые показатели"),
    "st": ("pdf/ar/{L}/strategic-report_strategy_kmg-development-strategy.pdf", "Даму стратегиясы / Стратегия развития"),
    "sfp": ("pdf-cutted/ar/{L}/financial-statements/consolidated-statement-financial-position/page.pdf",
            "Қаржылық жағдай туралы есеп / Отчёт о финансовом положении (скан)"),
    "sci": ("pdf-cutted/ar/{L}/financial-statements/consolidated-statement-comprehensive-income/page.pdf",
            "Жиынтық кіріс туралы есеп / Отчёт о совокупном доходе (скан)"),
    "scf": ("pdf-cutted/ar/{L}/financial-statements/consolidated-statement-cash-flows/page.pdf",
            "Ақша қаражатының қозғалысы / Движение денежных средств (скан)"),
}
for _key, (_path, _title) in _KMG_SECTIONS.items():
    for _lang, _L in (("kk", "kz"), ("ru", "ru")):
        SOURCES[f"kmg_ar24_{_lang}_{_key}"] = dict(
            url=f"https://ar2024.kmg.kz/{_path.format(L=_L)}",
            publisher="АО НК «КазМунайГаз» (KMG)", title=f"Годовой отчёт 2024: {_title}",
            lang=_lang, published="2025-08-13", order="layer", note=KMG_NOTE, sha256="", spread=True)

HASHES_FILE = HERE / "sources.sha256.json"  # pinned after the first download


# ----------------------------------------------------------------------------- download

def _load_hashes() -> dict[str, str]:
    return json.loads(HASHES_FILE.read_text()) if HASHES_FILE.exists() else {}


def fetch(key: str, pin: bool = False) -> Path:
    src = SOURCES[key]
    RAW.mkdir(exist_ok=True)
    dst = RAW / f"{key}.pdf"
    if not dst.exists():
        req = urllib.request.Request(src["url"], headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 (fixed https URLs above)
            data = r.read()
        if not data.startswith(b"%PDF"):
            raise SystemExit(f"{key}: not a PDF at {src['url']}")
        dst.write_bytes(data)
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    hashes = _load_hashes()
    if key in hashes and hashes[key] != sha:
        raise SystemExit(f"{key}: sha256 changed ({sha[:12]} != pinned {hashes[key][:12]}); the publisher "
                         f"replaced the file - re-check the pages before re-pinning")
    if key not in hashes and pin:
        hashes[key] = sha
        HASHES_FILE.write_text(json.dumps(hashes, indent=1, sort_keys=True) + "\n")
    return dst


# ----------------------------------------------------------------------------- text extraction

CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
SPACES = re.compile(r"[\t\u00a0\u2000-\u200a\u202f\u205f]")


def clean_text(txt: str) -> str:
    """Same conventions as parsebench.sampler.clean_pdf_text, without dropping report-specific lines.

    - PDF soft hyphen (\\x02 at a line break): joined ("поло\\x02жительной" -> "положительной"), but kept
      as "-" before a capital letter; U+00AD removed;
    - NBSP / thin / hair spaces and tabs -> plain space, runs of spaces collapsed;
    - isolated page numbers (a line of 1-3 digits) in the first or last line are dropped.
    """
    txt = txt.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "").replace("\ufffe", "\x02")
    txt = re.sub(r"([A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі])\x02\n?([A-ZА-ЯЁӘҒҚҢӨҰҮҺІ])", r"\1-\2", txt)
    txt = re.sub(r"\x02\n?", "", txt)
    txt = CTRL.sub("", txt)
    txt = SPACES.sub(" ", txt)
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in txt.split("\n")]
    lines = [ln for ln in lines if ln]
    while lines and re.fullmatch(r"\d{1,3}", lines[-1]):
        lines.pop()
    while lines and re.fullmatch(r"\d{1,3}", lines[0]):
        lines.pop(0)
    return "\n".join(lines)


def page_box(page, half: str | None) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) in PDF points; half = 'L' / 'R' for one page of a two-page spread."""
    w, h = page.get_size()
    if half == "L":
        return 0.0, 0.0, w / 2, h
    if half == "R":
        return w / 2, 0.0, w, h
    return 0.0, 0.0, w, h


def text_layer(page, box) -> str:
    """PDF content order inside the box (keeps columns of spreads together)."""
    return page.get_textpage().get_text_bounded(*box)


def text_lines(page, box) -> str:
    """Visual line order from glyph boxes: glyphs grouped into lines by their vertical centre
    (loose boxes = font ascent..descent), sorted left to right. A space is inserted where the
    text layer has one between the two glyphs, or where the gap between them exceeds 0.2 em."""
    tp = page.get_textpage()
    l0, b0, r0, t0 = box
    n = tp.count_chars()
    chars = [tp.get_text_range(i, 1) for i in range(n)]
    glyphs = []
    for i, c in enumerate(chars):
        if not c or c.isspace():
            continue
        l, b, r, t = tp.get_charbox(i, loose=True)
        tl, _, tr, _ = tp.get_charbox(i)
        h = t - b
        cx, cy = (l + r) / 2, (b + t) / 2
        if h <= 0 or not (l0 <= cx <= r0 and b0 <= cy <= t0):
            continue
        if tr > tl:
            l, r = min(l, tl), max(r, tr)
        glyphs.append((l, r, cy, h, c, i))
    if not glyphs:
        return ""
    glyphs.sort(key=lambda g: (-g[2], g[0]))
    lines: list[list] = []
    for g in glyphs:
        if lines and abs(lines[-1][0] - g[2]) <= 0.4 * min(lines[-1][1], g[3]):
            lines[-1][2].append(g)
        else:
            lines.append([g[2], g[3], [g]])
    out = []
    for _, _, gs in lines:
        gs.sort(key=lambda g: g[0])
        s, prev = "", None
        for g in gs:
            if prev is not None:
                between = chars[prev[5] + 1:g[5]] if g[5] > prev[5] + 1 else []
                layer_space = bool(between) and all(not c or c.isspace() for c in between)
                other_run = g[5] != prev[5] + 1 and not between  # glyphs from different text runs / cells
                other_run = other_run or (bool(between) and not layer_space)
                if layer_space or other_run or g[0] - prev[1] > 0.2 * g[3]:
                    s += " "
            s += g[4]
            prev = g if prev is None or g[1] >= prev[1] else (prev[0], prev[1], prev[2], prev[3], prev[4], g[5])
        out.append(s)
    return "\n".join(out)


def extract_gt(pdf: Path, page_no: int, half: str | None, order: str) -> tuple[str, int]:
    doc = pdfium.PdfDocument(str(pdf))
    page = doc[page_no - 1]
    box = page_box(page, half)
    if order == "lines":  # every soft hyphen is printed at a visual line end: keep it as "-"
        raw = text_lines(page, box).replace("\x02", "-").replace("\ufffe", "-")
    else:
        raw = text_layer(page, box)
    dirty = len(CTRL.findall(raw.replace("\x02", "").replace("\ufffe", "")))
    doc.close()
    return clean_text(raw), dirty


def render(pdf: Path, page_no: int, half: str | None, dpi: int = DPI) -> Image.Image:
    doc = pdfium.PdfDocument(str(pdf))
    page = doc[page_no - 1]
    w, h = page.get_size()
    l, b, r, t = page_box(page, half)
    img = page.render(scale=dpi / 72.0, crop=(l, b, w - r, h - t)).to_pil().convert("RGB")
    doc.close()
    return img


# ----------------------------------------------------------------------------- candidates helper

SIGN_RE = re.compile(r"(Басқарма\s+Төраға|Бас\s+бухгалтер|Председател\w*\s+Правлени|Главн\w+\s+бухгалтер|"
                     r"Аудитор\s*/|Партнёр по аудиту|қол қойылды)", re.I)
INITIALS_RE = re.compile(r"[А-ЯӘҒҚҢӨҰҮҺІ][а-яәғқңөұүһі]+\s+[А-ЯӘҒҚҢӨҰҮҺІ]\.\s?[А-ЯӘҒҚҢӨҰҮҺІ]\.")
NEG_RE = re.compile(r"\(\s*\d{1,3}(?:[ .\u00a0]\d{3})+\s*\)")


def page_features(text: str) -> dict:
    return {
        "chars": len(text),
        "kk": sum(c in KK for c in text),
        "digits": sum(c.isdigit() for c in text),
        "negatives": len(NEG_RE.findall(text)),
        "lines": text.count("\n") + 1,
        "personal": bool(SIGN_RE.search(text)) or len(INITIALS_RE.findall(text)) >= 2,
    }


def candidates(key: str) -> None:
    pdf = fetch(key)
    doc = pdfium.PdfDocument(str(pdf))
    n = len(doc)
    doc.close()
    halves = ["L", "R"] if SOURCES[key]["spread"] else [None]
    for p in range(1, n + 1):
        for hf in halves:
            t, dirty = extract_gt(pdf, p, hf, SOURCES[key]["order"])
            f = page_features(t)
            print(f"{key} p{p}{hf or ''}: {f} dirty={dirty} | {t[:70]!r}")


# ----------------------------------------------------------------------------- degradations
# Every degradation is seeded by the page id, so a rebuild gives the same pixels on the same
# platform (Pillow / pdfium versions can still shift a few pixels: check sha256 in manifest.jsonl).

FONT_CANDIDATES = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                   "C:/Windows/Fonts/arialbd.ttf"]


def _font(size: int):
    for f in FONT_CANDIDATES:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return None


def _jpeg(img: Image.Image, q: int) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q, optimize=True)
    return buf.getvalue()


def _clip(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def deg_lowres(img: Image.Image, rng: random.Random) -> tuple[Image.Image, dict]:
    """Small render (fax / old e-mail attachment): 75-100 DPI, bilinear, heavy JPEG."""
    dpi = rng.choice([75, 85, 100])
    q = rng.randint(30, 55)
    w, h = img.size
    out = img.resize((round(w * dpi / DPI), round(h * dpi / DPI)), Image.Resampling.BILINEAR)
    return out, {"kind": "lowres", "dpi": dpi, "jpeg_q": q}


def deg_scan(img: Image.Image, rng: random.Random) -> tuple[Image.Image, dict]:
    """Office scanner: grey paper, lower contrast, blur, skew, noise; a third are photocopy-binarised."""
    p = {"kind": "scan", "contrast": round(rng.uniform(0.72, 0.9), 2), "paper": rng.randint(222, 242),
         "blur": round(rng.uniform(0.5, 1.0), 2), "skew_deg": round(rng.uniform(0.4, 2.2) * rng.choice([-1, 1]), 2),
         "noise_sigma": round(rng.uniform(4, 10), 1), "binarise": rng.random() < 0.34,
         "dpi": rng.choice([150, 200]), "jpeg_q": rng.randint(55, 75)}
    g = img.convert("L")
    if p["dpi"] != DPI:
        g = g.resize((round(g.width * p["dpi"] / DPI), round(g.height * p["dpi"] / DPI)), Image.Resampling.LANCZOS)
    a = np.asarray(g, np.float32)
    a = 255 - (255 - a) * p["contrast"]
    a = a * p["paper"] / 255.0
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    a *= 1 - 0.06 * (xx / a.shape[1]) * rng.uniform(0.5, 1.0)  # lid not fully closed: one side darker
    g = _clip(a).filter(ImageFilter.GaussianBlur(p["blur"]))
    g = g.rotate(p["skew_deg"], resample=Image.Resampling.BICUBIC, expand=True, fillcolor=p["paper"])
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    a = np.asarray(g, np.float32) + nrng.normal(0, p["noise_sigma"], (g.height, g.width))
    dots = nrng.random((g.height, g.width)) < 0.0004
    a[dots] = nrng.uniform(20, 120, dots.sum())
    g = _clip(a)
    if p["binarise"]:
        thr = rng.randint(140, 170)
        g = g.point(lambda v, t=thr: 255 if v > t else 0)
    return g, p


def _perspective_coeffs(dst: list[tuple[float, float]], src: list[tuple[float, float]]) -> list[float]:
    """Coefficients for Image.transform(PERSPECTIVE): maps output (dst) points to input (src) points."""
    m, v = [], []
    for (x, y), (u, w) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); v.append(u)
        m.append([0, 0, 0, x, y, 1, -w * x, -w * y]); v.append(w)
    return np.linalg.solve(np.array(m, float), np.array(v, float)).tolist()


def deg_photo(img: Image.Image, rng: random.Random) -> tuple[Image.Image, dict]:
    """Phone photo of a printed page on a desk: perspective, uneven light, shadow, defocus, colour noise."""
    p = {"kind": "photo", "long_side": rng.choice([1800, 2000, 2400]), "tilt": round(rng.uniform(0.03, 0.08), 3),
         "rot_deg": round(rng.uniform(-4, 4), 1), "light_min": round(rng.uniform(0.55, 0.8), 2),
         "shadow": rng.random() < 0.6, "defocus": round(rng.uniform(0.7, 1.5), 2),
         "noise_sigma": round(rng.uniform(3, 7), 1), "jpeg_q": rng.randint(70, 86)}
    W, H = img.size
    sc = p["long_side"] / (max(W, H) * 1.12)
    pw, ph = int(W * sc), int(H * sc)
    page = img.resize((pw, ph), Image.Resampling.LANCZOS)
    cw, chh = int(pw * 1.12), int(ph * 1.12)
    t = p["tilt"]
    ox, oy = (cw - pw) / 2, (chh - ph) / 2
    j = lambda: rng.uniform(0, t)  # noqa: E731
    dst = [(ox + j() * pw, oy + j() * ph), (ox + pw - j() * pw, oy + j() * ph),
           (ox + pw - j() * pw, oy + ph - j() * ph), (ox + j() * pw, oy + ph - j() * ph)]
    if rng.random() < 0.5:  # keystone: top edge narrower (camera below the page centre)
        k = rng.uniform(0.02, 0.06) * pw
        dst[0] = (dst[0][0] + k, dst[0][1]); dst[1] = (dst[1][0] - k, dst[1][1])
    desk = tuple(rng.randint(40, 110) for _ in range(3))
    coeffs = _perspective_coeffs(dst, [(0, 0), (pw, 0), (pw, ph), (0, ph)])
    warped = page.transform((cw, chh), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC, fillcolor=desk)
    warped = warped.rotate(p["rot_deg"], resample=Image.Resampling.BICUBIC, expand=False, fillcolor=desk)
    a = np.asarray(warped, np.float32)
    yy, xx = np.mgrid[0:chh, 0:cw]
    ang = rng.uniform(0, 2 * math.pi)
    grad = (np.cos(ang) * (xx / cw - 0.5) + np.sin(ang) * (yy / chh - 0.5)) + 0.5
    light = p["light_min"] + (1 - p["light_min"]) * np.clip(grad, 0, 1)
    r2 = ((xx / cw - 0.5) ** 2 + (yy / chh - 0.5) ** 2)
    light *= 1 - 0.35 * r2  # vignette
    if p["shadow"]:  # soft shadow of the phone / hand across one corner
        cx, cy = rng.uniform(0.6, 1.1) * cw, rng.uniform(0.6, 1.1) * chh
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(cw, chh)
        light *= 1 - 0.35 * np.clip(1 - d / rng.uniform(0.35, 0.55), 0, 1)
    warm = np.array([1.0, rng.uniform(0.93, 0.98), rng.uniform(0.82, 0.92)], np.float32)
    a = a * light[..., None] * warm
    img2 = _clip(a).filter(ImageFilter.GaussianBlur(p["defocus"]))
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    a = np.asarray(img2, np.float32) + nrng.normal(0, p["noise_sigma"], (chh, cw, 3))
    return _clip(a), p


def _stamp(size: int, rng: random.Random, color: tuple[int, int, int]) -> Image.Image:
    """Round ink stamp with generic text (no real organisation): returns an RGBA image."""
    s = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    c = size / 2
    for r, wdt in ((c - 4, 5), (c - 18, 2), (c * 0.42, 2)):
        d.ellipse((c - r, c - r, c + r, c + r), outline=color + (255,), width=wdt)
    font = _font(int(size * 0.075))
    ring = "КӨШІРМЕСІ ДҰРЫС * КОПИЯ ВЕРНА * ҮЛГІ * ОБРАЗЕЦ * "
    if font is not None:
        rr = c - 11
        n = len(ring)
        for i, ch in enumerate(ring):
            a = 2 * math.pi * i / n - math.pi / 2
            glyph = Image.new("RGBA", (int(size * 0.1), int(size * 0.1)), (0, 0, 0, 0))
            ImageDraw.Draw(glyph).text((glyph.width / 2, glyph.height / 2), ch, font=font,
                                       fill=color + (255,), anchor="mm")
            glyph = glyph.rotate(-math.degrees(a) - 90, resample=Image.Resampling.BICUBIC)
            s.alpha_composite(glyph, (int(c + rr * math.cos(a) - glyph.width / 2),
                                      int(c + rr * math.sin(a) - glyph.height / 2)))
        f2 = _font(int(size * 0.11))
        d.text((c, c - size * 0.06), "ҮЛГІ", font=f2, fill=color + (255,), anchor="mm")
        d.text((c, c + size * 0.08), "№ 000", font=f2, fill=color + (255,), anchor="mm")
    # ink unevenness
    a = np.asarray(s, np.float32)
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    a[..., 3] *= np.clip(nrng.normal(0.85, 0.25, a.shape[:2]), 0.15, 1.0)
    return Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))


def deg_stamp(img: Image.Image, rng: random.Random) -> tuple[Image.Image, dict]:
    """Archive copy: 1-2 ink stamps over the text, pen strokes, punch holes, fold line, speckle, light scan."""
    p = {"kind": "stamp_noise", "stamps": rng.choice([1, 2]), "pen": rng.random() < 0.7,
         "punch_holes": rng.random() < 0.6, "fold": rng.random() < 0.6, "fade": round(rng.uniform(0.75, 1.0), 2),
         "jpeg_q": rng.randint(68, 82)}
    W, H = img.size
    a = np.asarray(img.convert("RGB"), np.float32)
    a = 255 - (255 - a) * p["fade"]  # faded toner
    base = _clip(a).convert("RGBA")
    blues = [(30, 50, 160), (70, 40, 150), (25, 70, 170)]
    pos = []
    for _ in range(p["stamps"]):
        sz = int(W * rng.uniform(0.22, 0.32))
        st = _stamp(sz, rng, rng.choice(blues)).rotate(rng.uniform(-30, 30), resample=Image.Resampling.BICUBIC,
                                                       expand=True)
        x, y = int(rng.uniform(0.05, 0.95) * W - st.width / 2), int(rng.uniform(0.15, 0.9) * H - st.height / 2)
        base.alpha_composite(st, (max(0, min(W - st.width, x)), max(0, min(H - st.height, y))))
        pos.append([round(x / W, 3), round(y / H, 3)])
    p["stamp_xy"] = pos
    d = ImageDraw.Draw(base)
    if p["pen"]:  # ticks and a wavy underline in ballpoint blue
        for _ in range(rng.randint(1, 3)):
            x0, y0 = rng.uniform(0.05, 0.7) * W, rng.uniform(0.1, 0.9) * H
            ln = rng.uniform(0.1, 0.3) * W
            ph, amp = rng.uniform(0, 6), rng.uniform(3, 9)
            pts = [(x0 + t, y0 + amp * math.sin(ph + t / rng.uniform(12, 25))) for t in np.linspace(0, ln, 80)]
            d.line(pts, fill=(20, 40, 140, 200), width=rng.randint(2, 4), joint="curve")
    if p["punch_holes"]:
        for fy in (0.35, 0.65):
            cx, cy, r = 0.045 * W, fy * H, 0.018 * W
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(60, 60, 60, 255))
    out = base.convert("RGB")
    a = np.asarray(out, np.float32)
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    if p["fold"]:
        fy = int(rng.uniform(0.3, 0.7) * H)
        band = np.exp(-((np.arange(H) - fy) ** 2) / (2 * (H * 0.004) ** 2))
        a *= (1 - 0.22 * band)[:, None, None]
    dots = nrng.random(a.shape[:2]) < 0.0008
    a[dots] = nrng.uniform(0, 90, (dots.sum(), 1))
    a += nrng.normal(0, 4, a.shape)
    out = _clip(a).filter(ImageFilter.GaussianBlur(0.5))
    return out, p


DEGRADE = {"lowres": deg_lowres, "scan": deg_scan, "photo": deg_photo, "stamp_noise": deg_stamp}


# ----------------------------------------------------------------------------- page plan
# (source, page, half, group). Parallel kk/ru pages of the same report share the group and the
# degradation seed, so kk-vs-ru can be compared under identical conditions.
# Pages were chosen with --candidates + visual review: dense statements and notes with accounting
# negatives, multi-column report spreads, infographics; pages with signatures / name lists excluded.
SHORT = {"kegoc_fs24_kk": "kegoc", "kegoc_fs24_ru": "kegoc", "jusan_fs24_kk": "jusan",
         "samruk_ar24_ru": "samruk"}
PLAN: list[tuple[str, int, str | None, str]] = [
    # digital: clean 200 DPI render (control group)
    ("kegoc_fs24_kk", 40, None, "digital"), ("kegoc_fs24_ru", 40, None, "digital"),
    ("kmg_ar24_kk_fo", 3, "L", "digital"), ("kmg_ar24_ru_fo", 3, "L", "digital"),
    ("kmg_ar24_kk_ph", 1, "R", "digital"), ("kmg_ar24_ru_ph", 1, "R", "digital"),
    ("jusan_fs24_kk", 67, None, "digital"), ("jusan_fs24_kk", 20, None, "digital"),
    ("jusan_fs24_kk", 112, None, "digital"), ("kegoc_fs24_kk", 9, None, "digital"),
    ("kmg_ar24_kk_ogp", 3, "L", "digital"), ("kmg_ar24_kk_fo", 2, "R", "digital"),
    ("samruk_ar24_ru", 146, None, "digital"), ("samruk_ar24_ru", 12, "R", "digital"),
    # lowres: 75-100 DPI + heavy JPEG
    ("kegoc_fs24_kk", 37, None, "lowres"), ("kegoc_fs24_ru", 37, None, "lowres"),
    ("kmg_ar24_kk_st", 4, "R", "lowres"), ("kmg_ar24_ru_st", 4, "R", "lowres"),
    ("jusan_fs24_kk", 9, None, "lowres"), ("jusan_fs24_kk", 58, None, "lowres"),
    ("kegoc_fs24_kk", 41, None, "lowres"), ("kegoc_fs24_kk", 24, None, "lowres"),
    ("kmg_ar24_kk_ds", 1, "L", "lowres"), ("kmg_ar24_kk_fo", 5, "R", "lowres"),
    ("samruk_ar24_ru", 191, None, "lowres"), ("samruk_ar24_ru", 52, "R", "lowres"),
    # scan: office scanner / photocopy
    ("kegoc_fs24_kk", 53, None, "scan"), ("kegoc_fs24_ru", 53, None, "scan"),
    ("kegoc_fs24_kk", 17, None, "scan"), ("kegoc_fs24_ru", 17, None, "scan"),
    ("kegoc_fs24_kk", 12, None, "scan"), ("kegoc_fs24_kk", 57, None, "scan"),
    ("jusan_fs24_kk", 14, None, "scan"), ("jusan_fs24_kk", 79, None, "scan"),
    ("jusan_fs24_kk", 25, None, "scan"), ("kmg_ar24_kk_fo", 4, "R", "scan"),
    ("kmg_ar24_kk_ogp", 2, "R", "scan"), ("samruk_ar24_ru", 147, None, "scan"),
    # photo: phone photo of a printed page
    ("kmg_ar24_kk_fo", 3, "R", "photo"), ("kmg_ar24_ru_fo", 3, "R", "photo"),
    ("kmg_ar24_kk_ds", 2, "R", "photo"), ("kmg_ar24_ru_ds", 2, "R", "photo"),
    ("kegoc_fs24_kk", 48, None, "photo"), ("kegoc_fs24_ru", 48, None, "photo"),
    ("jusan_fs24_kk", 11, None, "photo"), ("jusan_fs24_kk", 46, None, "photo"),
    ("kegoc_fs24_kk", 39, None, "photo"), ("kmg_ar24_kk_ds", 3, "R", "photo"),
    ("samruk_ar24_ru", 52, "L", "photo"), ("samruk_ar24_ru", 171, None, "photo"),
    # stamp_noise: stamps, pen marks, punch holes, fold, speckle
    ("kegoc_fs24_kk", 62, None, "stamp_noise"), ("kegoc_fs24_ru", 62, None, "stamp_noise"),
    ("jusan_fs24_kk", 90, None, "stamp_noise"), ("jusan_fs24_kk", 62, None, "stamp_noise"),
    ("jusan_fs24_kk", 71, None, "stamp_noise"), ("kegoc_fs24_kk", 45, None, "stamp_noise"),
    ("kegoc_fs24_kk", 66, None, "stamp_noise"), ("kmg_ar24_kk_fo", 6, "L", "stamp_noise"),
    ("samruk_ar24_ru", 55, "L", "stamp_noise"), ("samruk_ar24_ru", 157, "L", "stamp_noise"),
]

# Genuinely scanned pages (image-only in the published PDF). GT transcribed by Claude from the image
# (gt_manual/<id>.txt, tables in gt_manual/<id>.tables.md). crop = (x0, y0, x1, y1) as fractions of the
# (half-)page: signature blocks with personal names are cut off and are not part of the GT.
REAL_SCANS: list[tuple[str, int, str | None, tuple[float, float, float, float]]] = [
    # KEGOC 2024 consolidated FS (kk and ru files): audit report and primary statements are scans
    ("kegoc_fs24_kk", 3, None, (0, 0, 1, 1)),        # auditor's report p.1 (prose)
    ("kegoc_fs24_ru", 3, None, (0, 0, 1, 1)),
    ("kegoc_fs24_kk", 4, None, (0, 0, 1, 1)),        # key audit matter, two columns
    ("kegoc_fs24_ru", 9, None, (0, 0, 1, 1)),        # balance sheet: assets
    ("kegoc_fs24_kk", 10, None, (0, 0, 1, 0.664)),   # balance sheet: equity and liabilities
    ("kegoc_fs24_ru", 10, None, (0, 0, 1, 0.659)),
    ("kegoc_fs24_kk", 11, None, (0, 0, 1, 0.742)),   # comprehensive income
    ("kegoc_fs24_ru", 11, None, (0, 0, 1, 0.744)),
    ("kegoc_fs24_ru", 12, None, (0, 0, 1, 1)),       # cash flows
    ("kegoc_fs24_kk", 14, None, (0, 0, 1, 0.585)),   # changes in equity
    # Jusan Bank 2024 consolidated FS (kk): OCI continuation page
    ("jusan_fs24_kk", 10, None, (0, 0, 1, 0.703)),
    # KMG annual report 2024, statement of financial position (scans placed in a two-page spread)
    ("kmg_ar24_kk_sfp", 1, "L", (0, 0, 1, 1)),
    ("kmg_ar24_ru_sfp", 1, "L", (0, 0, 1, 1)),
    ("kmg_ar24_kk_sfp", 1, "R", (0, 0, 1, 0.773)),
    ("kmg_ar24_ru_sfp", 1, "R", (0, 0, 1, 0.766)),
]


def short(key: str) -> str:
    return SHORT.get(key) or "kmg" + key.rsplit("_", 1)[-1]


def page_id(key: str, page: int, half: str | None, group: str) -> str:
    return f"{SOURCES[key]['lang']}_{short(key)}_p{page}{half or ''}_{group}"


NUM_TOKEN = re.compile(r"^\(?-?\d[\d.,  ]*\)?%?$|^[–—-]$")


def table_stats(text: str) -> tuple[bool, str]:
    """has_table: >= 4 lines carrying >= 2 numeric cells; content: table / mixed / prose."""
    lines = text.splitlines()
    numeric = 0
    for ln in lines:
        toks = ln.split()
        if sum(bool(NUM_TOKEN.match(t)) for t in toks) >= 2:
            numeric += 1
    has = numeric >= 4
    frac = numeric / max(len(lines), 1)
    return has, ("table" if has and frac >= 0.35 else "mixed" if has else "prose")


def extract_numbers(txt: str) -> list[str]:
    """Copy of parsebench.metrics.extract_numbers (kept here so the builder has no package import)."""
    clean = re.sub(r"<[^>]+>", " ", txt)
    clean = re.sub(r"\(\s*((?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?%?)\s*\)", r"-\1", clean)
    raw = re.findall(r"(?<!\w)-?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?%?(?!\w)", clean)
    out = []
    for n in raw:
        v = re.sub(r"[ \u00a0\u202f]", "", n).replace(",", ".")
        if len(v.lstrip("-").replace(".", "").replace("%", "")) >= 2:
            out.append(v)
    return out


def record(pid: str, key: str, page: int, half: str | None, group: str, img_path: Path, gt: str,
           degradation: dict, gt_method: str, gt_order: str, tables: Path | None, extra: dict) -> dict:
    src = SOURCES[key]
    has_table, content = table_stats(gt)
    im = Image.open(img_path)
    return {
        "id": pid, "file": img_path.name, "source_key": key, "source_url": src["url"],
        "publisher": src["publisher"], "doc_title": src["title"], "doc_lang": src["lang"],
        "published": src["published"], "retrieved": RETRIEVED, "license_note": src["note"],
        "page_number": page, "half": half, "group": group, "degradation": degradation,
        "gt_method": gt_method, "gt_order": gt_order, "has_table": has_table or bool(tables),
        "content": extra.pop("content", None) or content,
        "tables_file": tables.name if tables else None,
        "width": im.width, "height": im.height,
        "sha256": hashlib.sha256(img_path.read_bytes()).hexdigest(),
        "gt_chars": len(gt), "gt_kk_letters": sum(c in KK for c in gt),
        "gt_numbers": len(extract_numbers(gt)), "gt_negatives": len(NEG_RE.findall(gt)),
        **extra,
    }


def build_synthetic(key: str, page: int, half: str | None, group: str) -> dict:
    pid = page_id(key, page, half, group)
    pdf = fetch(key, pin=True)
    gt, dirty = extract_gt(pdf, page, half, SOURCES[key]["order"])
    feats = page_features(gt)
    if dirty or len(gt) < 200 or feats["personal"]:
        raise SystemExit(f"{pid}: rejected (dirty={dirty}, chars={len(gt)}, personal={feats['personal']})")
    if SOURCES[key]["lang"] == "kk" and feats["kk"] < 0.02 * len(gt):
        raise SystemExit(f"{pid}: too few Kazakh letters in the text layer ({feats['kk']}) - broken CMap?")
    img = render(pdf, page, half)
    if group == "digital":
        out, deg = img, {"kind": "none", "dpi": DPI}
        path = PAGES / f"{pid}.png"
        out.save(path, optimize=True)
    else:
        seed = f"{short(key)}_p{page}{half or ''}_{group}"  # same seed for kk/ru twins
        out, deg = DEGRADE[group](img, random.Random(seed))
        path = PAGES / f"{pid}.jpg"
        path.write_bytes(_jpeg(out, deg["jpeg_q"]))
    (PAGES / f"{pid}.txt").write_text(gt + "\n", encoding="utf-8")
    twin = None
    other = key.replace("_kk", "_ru") if "_kk" in key else key.replace("_ru", "_kk")
    if other != key and other in SOURCES and (other, page, half, group) in PLAN:
        twin = page_id(other, page, half, group)
    return record(pid, key, page, half, group, path, gt, deg, "pdf-text-layer", SOURCES[key]["order"], None,
                  {"parallel_id": twin})


def build_real(key: str, page: int, half: str | None, crop: tuple[float, float, float, float]) -> dict | None:
    pid = page_id(key, page, half, "real_scan")
    gt_file, tab_file = MANUAL / f"{pid}.txt", MANUAL / f"{pid}.tables.md"
    if not gt_file.exists():
        print(f"  skip {pid}: no {gt_file.relative_to(HERE)} yet")
        return None
    pdf = fetch(key, pin=True)
    img = render(pdf, page, half)
    W, H = img.size
    x0, y0, x1, y1 = crop
    img = img.crop((round(x0 * W), round(y0 * H), round(x1 * W), round(y1 * H)))
    a = np.asarray(img, np.int16)
    if np.abs(a[..., 0] - a[..., 2]).mean() < 4:  # grey scan: store as L to keep the PNG small
        img = img.convert("L")
    path = PAGES / f"{pid}.png"
    img.save(path, optimize=True)
    gt = clean_text(gt_file.read_text(encoding="utf-8"))
    (PAGES / f"{pid}.txt").write_text(gt + "\n", encoding="utf-8")
    tables = None
    if tab_file.exists():
        tables = PAGES / tab_file.name
        tables.write_text(tab_file.read_text(encoding="utf-8"), encoding="utf-8")
    uncertain = gt_file.with_suffix(".notes")
    other = key.replace("_kk", "_ru") if "_kk" in key else key.replace("_ru", "_kk")
    twin = page_id(other, page, half, "real_scan") if any(
        (k, p, h) == (other, page, half) for k, p, h, _ in REAL_SCANS) else None
    extra = {"crop": list(crop), "parallel_id": twin,
             "uncertain": uncertain.read_text(encoding="utf-8").strip() if uncertain.exists() else ""}
    return record(pid, key, page, half, "real_scan", path, gt, {"kind": "none (genuine scan)", "dpi": DPI},
                  "claude-transcribed", "manual", tables, extra)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", metavar="SOURCE", help="print page stats of one source and exit")
    ap.add_argument("--only", help="rebuild only page ids containing this substring")
    ap.add_argument("--download-only", action="store_true")
    a = ap.parse_args()
    if a.candidates:
        candidates(a.candidates)
        return
    keys = sorted({k for k, *_ in PLAN} | {k for k, *_ in REAL_SCANS})
    for k in keys:
        fetch(k, pin=True)
    if a.download_only:
        return
    PAGES.mkdir(exist_ok=True)
    old = {}
    if MANIFEST.exists():
        old = {r["id"]: r for r in map(json.loads, MANIFEST.read_text(encoding="utf-8").splitlines()) if r}
    recs: dict[str, dict] = {}
    for key, page, half, group in PLAN:
        pid = page_id(key, page, half, group)
        if a.only and a.only not in pid:
            if pid in old:
                recs[pid] = old[pid]
            continue
        print("build", pid)
        recs[pid] = build_synthetic(key, page, half, group)
    for key, page, half, crop in REAL_SCANS:
        pid = page_id(key, page, half, "real_scan")
        if a.only and a.only not in pid:
            if pid in old:
                recs[pid] = old[pid]
            continue
        print("build", pid)
        r = build_real(key, page, half, crop)
        if r:
            recs[pid] = r
    MANIFEST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs.values()), encoding="utf-8")
    from collections import Counter
    print(len(recs), "pages;", dict(Counter(r["group"] for r in recs.values())),
          dict(Counter(r["doc_lang"] for r in recs.values())))
    total = sum((PAGES / r["file"]).stat().st_size for r in recs.values())
    print(f"images: {total / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
