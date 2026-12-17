"""A quick, read-only look at the person's document before models are picked.

Everything here is measured from the file itself (page count, PDF text layer,
alphabets in that text). Nothing is guessed from the file name.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from parsebench.docinput import DOC_EXTS, CONVERTIBLE_EXTS, find_reference, list_documents
from parsebench.sampler import detect_scripts

LANG_RU = {"ru": "русский", "kk": "казахский", "en": "английский"}
MAX_PAGES = 6
MAX_FILES = 8


@dataclass
class DocFacts:
    files: int = 0
    pages: int = 0
    text_pages: int = 0
    images: int = 0
    references: int = 0
    scripts: dict[str, int] = field(default_factory=dict)

    @property
    def languages(self) -> list[str]:
        """Alphabets seen in the text layer. Empty when there is no text to read."""
        s = self.scripts
        cyr, kk, lat = s.get("cyr", 0), s.get("kk", 0), s.get("lat", 0)
        out = []
        if cyr - kk >= 40:
            out.append("ru")
        if kk >= 3:
            out.append("kk")
        if lat >= 40 and lat >= 0.15 * (cyr + lat):
            out.append("en")
        return out

    @property
    def scanned(self) -> bool:
        return self.pages > 0 and self.text_pages == 0

    @property
    def docs(self) -> str:
        return "scanned" if self.scanned else "general"

    def summary(self) -> str:
        parts = []
        if self.files > 1:
            parts.append(f"{self.files} файлов")
        parts.append(f"{self.pages} стр." if self.pages else "страниц не найдено")
        if self.text_pages:
            parts.append("есть текстовый слой, точность проверим по нему")
        elif self.references:
            parts.append("есть файл-эталон, точность проверим по нему")
        elif self.images and not self.text_pages:
            parts.append("фото или скан, эталона нет")
        else:
            parts.append("скан без текста, эталона нет")
        if self.languages:
            parts.append(" + ".join(LANG_RU.get(x, x) for x in self.languages))
        return "  ·  ".join(parts)


def inspect(path: Path) -> DocFacts:
    import pypdfium2 as pdfium

    facts = DocFacts()
    files = list_documents(path) if path.is_dir() else [path]
    facts.files = len(files)
    text = []
    for f in files[:MAX_FILES]:
        ext = f.suffix.lower()
        if ext == ".pdf":
            try:
                doc = pdfium.PdfDocument(str(f))
            except Exception:
                continue
            n = len(doc)
            facts.pages += n
            for i in range(min(n, MAX_PAGES)):
                page_text = doc[i].get_textpage().get_text_bounded().strip()
                if len(page_text) >= 80:
                    facts.text_pages += 1
                    text.append(page_text)
                if find_reference(f, i + 1, n):
                    facts.references += 1
            doc.close()
        elif ext in DOC_EXTS or ext in CONVERTIBLE_EXTS:
            facts.pages += 1
            facts.images += 1
            ref = find_reference(f, 1, 1)
            if ref:
                facts.references += 1
                text.append(ref.read_text(encoding="utf-8", errors="replace"))
    facts.pages += sum(1 for f in files[MAX_FILES:])  # unopened files count at least once
    facts.scripts = detect_scripts("\n".join(text))
    return facts
