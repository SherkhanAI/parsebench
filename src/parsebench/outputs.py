"""Save one model's OCR output independently of the benchmark winner."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import webbrowser
from pathlib import Path
from urllib.parse import urlencode

from parsebench.arena import Snapshot

FORMATS = {"txt": "TXT    Обычный текст", "md": "MD     Markdown с заголовками страниц",
           "json": "JSON   Текст, источник и номер страницы"}


def suggested_name(s: Snapshot, model: str, index: int | None, fmt: str) -> str:
    sources = {p.source_file for p in s.pages}
    stem = Path(s.pages[index or 0].source_file).stem if index is not None or len(sources) == 1 else "parsebench"
    scope = f"p{s.pages[index].page_number}" if index is not None else f"{len(s.pages)}pages"
    return re.sub(r"[^\w.-]+", "_", f"{stem[:65]}-{model[:40]}-{scope}") + "." + fmt


def export_text(s: Snapshot, model: str, index: int | None, fmt: str) -> str:
    pages = range(len(s.pages)) if index is None else [index]
    return _render(s, [(i, model) for i in pages], fmt, model)


def export_assembled(s: Snapshot, picks: dict[str, str | None], fmt: str) -> str:
    """One document where every page may come from a different model."""
    return _render(s, [(i, picks.get(p.page_id)) for i, p in enumerate(s.pages)], fmt, None)


def _render(s: Snapshot, chosen: list[tuple[int, str | None]], fmt: str, model: str | None) -> str:
    if fmt not in FORMATS:
        raise ValueError("Выберите TXT, Markdown или JSON.")
    entries = []
    for i, name in chosen:
        page = s.pages[i]
        rec = s.results.get((name, page.page_id)) if name else None
        if not rec or rec.status != "ok":
            raise ValueError("Есть страницы без результата. Выберите успешную страницу или другую модель.")
        entries.append(dict(source=page.source_file, page=page.page_number, id=page.page_id,
                            model=name, text=rec.text))
    if fmt == "json":
        if model:
            for e in entries:
                del e["model"]
            return json.dumps({"model": model, "pages": entries}, ensure_ascii=False, indent=2) + "\n"
        models = sorted({e["model"] for e in entries})
        return json.dumps({"model": "assembled", "models": models, "pages": entries},
                          ensure_ascii=False, indent=2) + "\n"
    if fmt == "md":
        tail = (lambda e: "") if model else (lambda e: f" · {e['model']}")
        return "\n\n".join(f"## {e['source']} · стр. {e['page']}{tail(e)}\n\n{e['text']}" for e in entries)
    return "\n\n".join(e["text"] for e in entries)


def save_new(path: Path, content: str) -> None:
    # Never overwrite a document, reference file or an earlier export.
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)


def mac_dialog(kind: str, name: str = "") -> Path | None:
    """Pass suggested names as argv, never as AppleScript source."""
    commands = {
        "file": 'choose file with prompt "Выберите документ для parsebench" of type {"pdf","png","jpeg","jpg","webp","tiff","tif","heic","heif"}',
        "folder": 'choose folder with prompt "Выберите папку с документами"',
        "save": 'choose file name with prompt "Сохранить результат OCR" default name (item 1 of argv)',
    }
    script = f"on run argv\nactivate\nset chosen to {commands[kind]}\nreturn POSIX path of chosen\nend run"
    proc = subprocess.run(["/usr/bin/osascript", "-e", script, name], capture_output=True, text=True)
    if proc.returncode:
        if "-128" in proc.stderr:
            return None
        raise OSError("Не удалось открыть системное окно macOS. Используйте ввод пути.")
    return Path(proc.stdout.rstrip("\n")) if proc.stdout.strip() else None


def open_local(path: Path, params: dict | None = None) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл или каталог {path}")
    uri = path.resolve().as_uri()
    if params:
        uri += "#" + urlencode(params)
    if sys.platform == "darwin":
        if subprocess.run(["/usr/bin/open", uri], capture_output=True).returncode:
            raise OSError(f"Не удалось открыть {path}")
    elif sys.platform == "win32" and path.is_dir():
        import os
        os.startfile(str(path.resolve()))
    elif not webbrowser.open(uri):
        raise OSError(f"Откройте вручную {path}")


def open_url(url: str) -> None:
    """Open a local http page in the default browser without printing into the terminal or the TUI."""
    if sys.platform == "darwin":
        if subprocess.run(["/usr/bin/open", url], capture_output=True).returncode:
            raise OSError(f"Не удалось открыть браузер. Откройте адрес вручную: {url}")
        return
    if sys.platform == "win32":
        import os
        os.startfile(url)
        return
    import shutil
    opener = shutil.which("xdg-open")
    if opener:
        subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    elif not webbrowser.open(url):
        raise OSError(f"Не удалось открыть браузер. Откройте адрес вручную: {url}")


def comparison_report(root: Path) -> Path:
    """Old reports lack page links. Rebuild beside the cache without replacing the original."""
    import tempfile
    from parsebench.reporter import build_html_report

    current = root / "report.html"
    if current.is_file():
        with current.open("rb") as stream:
            if b'name="parsebench-compare"' in stream.read(1536):
                return current
    # Keep an imported run read-only even when it has no usable report.
    folder = Path(".parsebench")
    folder.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="compare-", suffix=".html", dir=folder, delete=False) as f:
        path = Path(f.name)
    try:
        return build_html_report(root, path)
    except Exception:
        path.unlink(missing_ok=True)
        raise
