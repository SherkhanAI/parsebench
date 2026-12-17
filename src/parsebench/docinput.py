"""Вход документа: нормализация пути, поддерживаемые форматы, HEIC с iPhone и файлы-эталоны.

Эталон (reference) — правильный текст страницы, по которому считается точность.
- PDF с текстовым слоем: эталон берётся из самого PDF.
- Скан или фото: положите рядом текстовый файл с тем же именем:
    чек.jpg      → чек.txt  (или чек.md)
    отчёт.pdf, стр. 3 → отчёт.p3.txt
  Без эталона оценка идёт только по «здоровью» вывода (H): петли, мусор, чужие алфавиты.
"""

from __future__ import annotations

import difflib
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
CONVERTIBLE_EXTS = {".heic", ".heif"}  # фото с iPhone: конвертируем через macOS sips
DOC_EXTS = {".pdf"} | IMAGE_EXTS
REF_EXTS = (".txt", ".md")
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".parsebench", "dist", "build"}
MAX_FILES = 500


class DocInputError(ValueError):
    """Понятная пользователю ошибка входа с подсказкой."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


def normalize_path(raw: str | Path) -> Path:
    """Путь в том виде, как его вставляет терминал: кавычки, `\\ ` после drag&drop, `~`, file://."""
    s = str(raw).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    if s.startswith("file://"):
        from urllib.parse import urlparse
        from urllib.request import url2pathname

        s = url2pathname(urlparse(s).path)  # на Windows file:///C:/x → C:\x
    if os.name != "nt" and not Path(s).expanduser().exists():
        s = re.sub(r"\\(.)", r"\1", s)
    return Path(s).expanduser()


def check_input(path: Path) -> Path:
    """Проверить, что путь существует и формат поддерживается; иначе DocInputError с подсказкой."""
    if not path.exists():
        hint = "Проверьте путь или запустите без аргумента — откроется выбор файла."
        parent = path.parent if str(path.parent) not in ("", ".") or path.parent.exists() else Path(".")
        if parent.exists():
            names = [p.name for p in parent.iterdir() if p.suffix.lower() in DOC_EXTS | CONVERTIBLE_EXTS]
            close = difflib.get_close_matches(path.name, names, n=3, cutoff=0.5)
            if close:
                hint = "Возможно, вы имели в виду: " + ", ".join(close)
        raise DocInputError(f"Файл или папка не найдены: {path}", hint)
    if path.is_file():
        ext = path.suffix.lower()
        if ext in CONVERTIBLE_EXTS and not _can_convert():
            raise DocInputError(f"Формат {ext} (фото iPhone) здесь не читается.", "Сохраните фото как JPEG или PNG.")
        if ext not in DOC_EXTS | CONVERTIBLE_EXTS:
            raise DocInputError(
                f"Формат {ext or '(без расширения)'} не поддерживается.",
                "Поддерживаются PDF, PNG, JPG, WEBP, TIFF и HEIC. Word/Excel сохраните в PDF.",
            )
    return path


def _can_convert() -> bool:
    return platform.system() == "Darwin" and shutil.which("sips") is not None


def convert_heic(src: Path, cache_dir: Path) -> Path:
    """HEIC → JPEG через встроенную в macOS утилиту sips (без новых зависимостей)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / (src.stem + ".jpg")
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        res = subprocess.run(["sips", "-s", "format", "jpeg", str(src), "--out", str(dst)], capture_output=True, text=True)
        if res.returncode != 0 or not dst.exists():
            raise DocInputError(f"Не удалось конвертировать {src.name} в JPEG.", "Сохраните фото как JPEG вручную.")
    return dst


def list_documents(path: Path) -> list[Path]:
    """Файл → [файл]; папка → документы внутри, включая подпапки (до MAX_FILES)."""
    if path.is_file():
        return [path]
    found: list[Path] = []
    for p in sorted(path.rglob("*"), key=lambda x: str(x).lower()):
        if any(part.startswith(".") or part in SKIP_DIRS for part in p.relative_to(path).parts[:-1]):
            continue
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in DOC_EXTS | CONVERTIBLE_EXTS:
            found.append(p)
            if len(found) >= MAX_FILES:
                break
    if not found:
        raise DocInputError(f"В папке нет PDF или картинок: {path}", "Поддерживаются PDF, PNG, JPG, WEBP, TIFF и HEIC.")
    return found


def find_reference(doc: Path, page_number: int, n_pages: int) -> Path | None:
    """Файл-эталон рядом с документом: `<имя>.p<N>.txt`, `<имя>_p<N>.txt`, а для одностраничных — `<имя>.txt`."""
    names = [f"{doc.stem}.p{page_number}", f"{doc.stem}_p{page_number}"]
    if n_pages == 1:
        names.append(doc.stem)
    for name in names:
        for ext in REF_EXTS:
            p = doc.with_name(name + ext)
            if p.is_file() and p.stat().st_size > 0:
                return p
    return None


def page_slug(stem: str) -> str:
    """Безопасное имя страницы: буквы любых алфавитов, цифры, `_` и `-`."""
    slug = re.sub(r"[^\w-]+", "_", stem, flags=re.UNICODE).strip("_").lower()[:40]
    return slug or "doc"


def is_work_dir(path: Path) -> bool:
    """Папка результатов parsebench (там лежат служебные картинки страниц, а не документы человека)."""
    return (path / "manifest.json").exists() or (path / "combos.json").exists()


def describe(path: Path) -> str:
    """Короткая подпись для списка выбора: что внутри и можно ли измерить точность."""
    size = path.stat().st_size if path.is_file() else 0
    sz = f"{size / 2**20:.1f} MB" if size >= 2**20 / 10 else f"{max(1, size // 1024)} KB"
    if path.is_dir():
        try:
            n = len(list_documents(path))
        except DocInputError:
            n = 0
        return f"папка · документов: {n}"
    if path.suffix.lower() == ".pdf":
        try:
            import pypdfium2 as pdfium

            doc = pdfium.PdfDocument(str(path))
            n = len(doc)
            text = len(doc[0].get_textpage().get_text_bounded().strip()) if n else 0
            doc.close()
        except Exception:
            return "PDF · не открывается"
        ref = "есть текст" if text >= 80 or find_reference(path, 1, n) else "скан, без эталона"
        return f"PDF · {n} стр. · {ref} · {sz}"
    ref = "есть эталон" if find_reference(path, 1, 1) else "без эталона"
    return f"фото · {ref} · {sz}"


def reference_fingerprint(path: Path) -> list[list]:
    """Отпечаток файлов-эталонов рядом с документами: изменился — список страниц пересобирается."""
    folder = path if path.is_dir() else path.parent
    pattern = "**/*" if path.is_dir() else f"{path.stem}*"
    out = []
    for p in sorted(folder.glob(pattern)):
        if p.is_file() and p.suffix.lower() in REF_EXTS:
            st = p.stat()
            out.append([str(p.relative_to(folder)), st.st_size, int(st.st_mtime)])
    return out
