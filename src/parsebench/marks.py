"""Разметка документа: какие страницы распознавать и какие области страницы брать или скрывать.

Разметка лежит рядом с документом, как и файлы-эталоны:
    отчёт.pdf → отчёт.marks.json
    чек.jpg   → чек.marks.json

Схема (версия 1), координаты области — доли страницы 0..1 от левого верхнего угла,
как страница видна на экране (с учётом поворота PDF):
    {"version": 1,
     "pages": {"include": "all" | [1, 2, 5], "skip": [3]},
     "regions": {"2": [{"box": [x0, y0, x1, y1], "mode": "parse" | "skip"}]}}

- «parse» — распознать только эту область (несколько областей объединяются);
- «skip» — закрасить область белым и убрать её текст из эталона (шапка, печать, подпись).
Файл-эталон от человека (`отчёт.p3.txt`) разметка не меняет: он описывает страницу сам.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from parsebench.docinput import CONVERTIBLE_EXTS, DOC_EXTS, DocInputError, list_documents

SUFFIX = ".marks.json"
MIN_SIDE = 0.005  # область меньше 0.5% стороны страницы — случайный клик, а не выделение
# pdfium не потокобезопасен: сервер разметки и арена открывают PDF только под этим замком
PDF_LOCK = threading.RLock()


class MarksError(DocInputError):
    """Файл разметки не читается или не прошёл проверку."""


class Region(BaseModel):
    model_config = ConfigDict(extra="forbid")

    box: tuple[float, float, float, float]
    mode: Literal["parse", "skip"] = "parse"

    @field_validator("box")
    @classmethod
    def _box(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        if not all(math.isfinite(c) for c in v):
            raise ValueError("координаты области должны быть числами")
        if not all(-1e-6 <= c <= 1 + 1e-6 for c in v):
            raise ValueError("координаты области — доли страницы от 0 до 1")
        x0, x1 = sorted((v[0], v[2]))
        y0, y1 = sorted((v[1], v[3]))
        if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
            raise ValueError("область слишком маленькая")
        return tuple(round(min(1.0, max(0.0, c)), 4) for c in (x0, y0, x1, y1))  # type: ignore[return-value]

    def contains(self, fx: float, fy: float) -> bool:
        x0, y0, x1, y1 = self.box
        return x0 <= fx <= x1 and y0 <= fy <= y1


class PageChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include: Literal["all"] | list[int] = "all"
    skip: list[int] = Field(default_factory=list)

    @field_validator("include", "skip")
    @classmethod
    def _pages(cls, v):
        if v == "all":
            return v
        if any(p < 1 for p in v):
            raise ValueError("номера страниц начинаются с 1")
        return sorted(set(v))


class Marks(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    pages: PageChoice = Field(default_factory=PageChoice)
    regions: dict[int, list[Region]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _regions(self) -> Marks:
        if any(p < 1 for p in self.regions):
            raise ValueError("номера страниц начинаются с 1")
        self.regions = {p: r for p, r in sorted(self.regions.items()) if r}
        return self

    @property
    def empty(self) -> bool:
        return self.pages.include == "all" and not self.pages.skip and not self.regions

    def allows(self, page: int) -> bool:
        inc = self.pages.include
        return (inc == "all" or page in inc) and page not in self.pages.skip

    def regions_for(self, page: int) -> list[Region]:
        return self.regions.get(page, [])

    def check_pages(self, n_pages: int) -> None:
        """Номера страниц не больше, чем в документе (например, PDF заменили другим)."""
        inc = self.pages.include
        used = set(self.pages.skip) | set(self.regions) | (set() if inc == "all" else set(inc))
        extra = sorted(p for p in used if p > n_pages)
        if extra:
            raise ValueError(f"в документе {n_pages} стр., а в разметке есть стр. {extra[0]}")

    def summary(self, n_pages: int) -> dict:
        selected = [p for p in range(1, n_pages + 1) if self.allows(p)]
        regions = [r for p in selected for r in self.regions_for(p)]
        parse = sum(r.mode == "parse" for r in regions)
        return {"pages_total": n_pages, "pages_selected": len(selected), "regions": len(regions),
                "regions_parse": parse, "regions_skip": len(regions) - parse}

    def describe(self, n_pages: int) -> str:
        """«5 из 12 стр., 2 области» — одна строка для терминала и арены."""
        s = self.summary(n_pages)
        k, r = s["pages_selected"], s["regions"]
        areas = f"{r} {_plural(r, 'область', 'области', 'областей')}"
        if n_pages == 1:
            return "страница пропущена" if not k else areas if r else "вся страница"
        text = f"все {n_pages} стр." if k == n_pages else f"{k} из {n_pages} стр."
        return f"{text}, {areas}" if r else text


def _plural(n: int, one: str, few: str, many: str) -> str:
    tail = n % 100
    if 11 <= tail <= 14:
        return many
    return one if n % 10 == 1 else few if n % 10 in (2, 3, 4) else many


def explain(exc: ValidationError) -> str:
    """Первая ошибка pydantic одной строкой: где и что не так."""
    err = exc.errors()[0]
    where = ".".join(str(x) for x in err["loc"]) or "файл"
    ru = {"extra_forbidden": "лишнее поле", "missing": "нет обязательного поля",
          "int_parsing": "нужно целое число", "int_from_float": "нужно целое число",
          "float_parsing": "нужно число", "list_type": "нужен список", "dict_type": "нужен объект",
          "model_type": "нужен объект"}
    if "box" in err["loc"] and err["type"] in ("missing", "too_short", "too_long", "tuple_type"):
        where = ".".join(str(x) for x in err["loc"][:err["loc"].index("box") + 1])
        msg = "нужно 4 числа [x0, y0, x1, y1]"
    elif err["type"] == "literal_error":
        msg = "допустимо: " + str(err.get("ctx", {}).get("expected", ""))
    else:
        msg = ru.get(err["type"]) or str(err.get("msg", "")).removeprefix("Value error, ")
    return f"{where}: {msg}"


# ── Файл рядом с документом ───────────────────────────────────────────────────

def marks_path(doc: Path) -> Path:
    return doc.with_name(doc.stem + SUFFIX)


def markable(doc: Path | None) -> bool:
    """Размечать можно один PDF или одно фото (папку — по файлу)."""
    return bool(doc) and doc.is_file() and doc.suffix.lower() in DOC_EXTS | CONVERTIBLE_EXTS


def _hint(doc: Path) -> str:
    return f'Откройте разметку заново: parsebench mark "{doc.name}" — или удалите {marks_path(doc).name}.'


def parse_marks(data: object) -> Marks:
    try:
        return Marks.model_validate(data)
    except ValidationError as exc:
        raise ValueError(explain(exc)) from None


def load_marks(doc: Path) -> Marks | None:
    """Разметка документа или None, если файла нет. Битый файл — MarksError с подсказкой."""
    path = marks_path(doc)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise MarksError(f"Не читается файл разметки {path.name}.", _hint(doc)) from None
    try:
        return parse_marks(data)
    except ValueError as exc:
        raise MarksError(f"Ошибка в файле разметки {path.name}: {exc}", _hint(doc)) from None


def dump_marks(marks: Marks) -> str:
    text = json.dumps(marks.model_dump(mode="json"), ensure_ascii=False, indent=2)
    # списки чисел — в одну строку, чтобы файл читался глазами
    return re.sub(r"\[\s+([-\d.,\s]*?)\s+\]",
                  lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]", text) + "\n"


def save_marks(doc: Path, marks: Marks) -> Path | None:
    """Атомарно записать разметку. Пустая разметка удаляет файл: документ снова целиком."""
    path = marks_path(doc)
    if marks.empty:
        path.unlink(missing_ok=True)
        return None
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(dump_marks(marks), encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def page_count(doc: Path) -> int:
    if doc.suffix.lower() != ".pdf":
        return 1
    import pypdfium2 as pdfium

    with PDF_LOCK:
        pdf = pdfium.PdfDocument(str(doc))
        try:
            return len(pdf)
        finally:
            pdf.close()


def _documents(path: Path) -> list[Path]:
    try:
        return list_documents(path)
    except DocInputError:
        return []


def marks_fingerprint(path: Path) -> list[list[str]]:
    """Отпечаток файлов разметки: изменилась разметка — страницы и эталоны пересобираются."""
    folder = path if path.is_dir() else path.parent
    out = []
    for doc in _documents(path):
        p = marks_path(doc)
        if p.is_file():
            out.append([str(p.relative_to(folder)), hashlib.sha256(p.read_bytes()).hexdigest()[:16]])
    return out


def marks_report(path: Path) -> list[dict]:
    """Какая разметка будет применена к документам: для --json и строки плана в терминале."""
    out = []
    for doc in _documents(path):
        try:
            m = load_marks(doc)
            if m:
                n = page_count(doc)
                out.append({"document": doc.name, "marks_file": marks_path(doc).name,
                            "describe": m.describe(n), **m.summary(n)})
        except (MarksError, OSError, ValueError):
            continue  # ошибку файла покажет отбор страниц с подсказкой
    return out


# ── Применение к странице ─────────────────────────────────────────────────────

def keep_point(regions: list[Region], fx: float, fy: float) -> bool:
    """Точка страницы остаётся, если она в одной из областей «parse» (если они есть) и не в «skip»."""
    parse = [r for r in regions if r.mode == "parse"]
    if parse and not any(r.contains(fx, fy) for r in parse):
        return False
    return not any(r.contains(fx, fy) for r in regions if r.mode == "skip")


def crop_box(regions: list[Region]) -> tuple[float, float, float, float] | None:
    boxes = [r.box for r in regions if r.mode == "parse"]
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def apply_regions(img: Image.Image, regions: list[Region]) -> Image.Image:
    """Модель видит только области «parse» (обрезка по их общей рамке) без закрашенных «skip»."""
    if not regions:
        return img
    w, h = img.size

    def px(box):  # наружу до целого пикселя: частично попавший пиксель тоже наш
        return (max(0, math.floor(box[0] * w)), max(0, math.floor(box[1] * h)),
                min(w, math.ceil(box[2] * w)), min(h, math.ceil(box[3] * h)))

    parse = [r for r in regions if r.mode == "parse"]
    if parse:
        out = Image.new("RGB", img.size, "white")
        for r in parse:
            x0, y0, x1, y1 = px(r.box)
            out.paste(img.crop((x0, y0, x1, y1)), (x0, y0))
    else:
        out = img.copy()
    draw = ImageDraw.Draw(out)
    for r in regions:
        if r.mode == "skip":
            x0, y0, x1, y1 = px(r.box)
            if x1 > x0 and y1 > y0:
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill="white")
    box = crop_box(regions)
    return out.crop(px(box)) if box else out


def region_text(page, regions: list[Region]) -> str:
    """Текстовый слой PDF только из размеченной части: символ остаётся, если его центр в области.

    Координаты символов pdfium — в пунктах PDF (начало внизу слева), области — доли видимой
    страницы (начало вверху слева), поэтому учитываем рамку страницы и поворот /Rotate.
    """
    import pypdfium2.raw as pdfium_c

    tp = page.get_textpage()
    left, bottom, right, top = page.get_bbox()
    w, h = (right - left) or 1.0, (top - bottom) or 1.0
    rot = page.get_rotation() % 360

    def frac(x: float, y: float) -> tuple[float, float]:
        if rot == 90:
            return (y - bottom) / h, (x - left) / w
        if rot == 180:
            return (right - x) / w, (y - bottom) / h
        if rot == 270:
            return (top - y) / h, (right - x) / w
        return (x - left) / w, (top - y) / h

    out: list[str] = []
    gap = ""
    for i in range(tp.count_chars()):
        ch = chr(pdfium_c.FPDFText_GetUnicode(tp, i))
        if ch in "\r\n":
            gap = "\n"
            continue
        if ch.isspace():
            gap = gap or " "
            continue
        x0, y0, x1, y1 = tp.get_charbox(i)
        if keep_point(regions, *frac((x0 + x1) / 2, (y0 + y1) / 2)):
            if out and gap:
                out.append(gap)
            out.append(ch)
            gap = ""
        else:
            gap = gap or " "  # вырезанное слово не склеивает соседей
    tp.close()
    # pdfium может отдать половинки суррогатной пары: склеиваем, одиночные заменяем
    return "".join(out).encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def region_note(regions: list[Region]) -> str:
    parse = sum(r.mode == "parse" for r in regions)
    skip = len(regions) - parse
    parts = []
    if parse:
        parts.append("только выделенная область" if parse == 1 else f"только {parse} {_plural(parse, 'область', 'области', 'областей')}")
    if skip:
        parts.append(f"скрыто областей: {skip}")
    return "разметка: " + ", ".join(parts)

