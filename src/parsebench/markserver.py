"""Страница разметки в браузере: локальный сервер только на 127.0.0.1, случайный порт и токен в адресе.

Страница — один HTML-файл без внешних скриптов и шрифтов (`data/mark.html`). Картинки страниц
рисуются по запросу, поэтому PDF на 250 страниц открывается сразу. Сохранение — POST с JSON:
сервер проверяет его моделью `Marks` и пишет `<имя>.marks.json` рядом с документом.
"""

from __future__ import annotations

import hmac
import io
import json
import secrets
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps

from parsebench.docinput import CONVERTIBLE_EXTS, convert_heic
from parsebench.marks import PDF_LOCK, Marks, MarksError, load_marks, marks_path, parse_marks, save_marks

TEMPLATE = Path(__file__).resolve().parent / "data" / "mark.html"
TIMEOUT_MIN = 30
MAX_BODY = 2 * 2**20  # разметка 500 страниц с областями — десятки KB
CACHE_BYTES = 64 * 2**20
CSP = ("default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def _safe_json(obj) -> str:
    """JSON внутри <script>: без выхода из тега."""
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return s.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


class MarkSession:
    """Одна сессия разметки: start() → адрес, wait() → итог или None, stop() — всегда в конце."""

    def __init__(self, doc: Path):
        self.doc = Path(doc)
        self.token = secrets.token_urlsafe(18)
        self.done = threading.Event()
        self.result: dict | None = None
        self.warning = ""
        self.n_pages = 0
        self._pdf = None
        self._image: Image.Image | None = None
        self._cache: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self._cache_size = 0
        self._server: ThreadingHTTPServer | None = None
        self._tmp = None

    # ── жизненный цикл ──

    def start(self) -> str:
        import pypdfium2 as pdfium

        source = self.doc
        if source.suffix.lower() in CONVERTIBLE_EXTS:
            import tempfile

            self._tmp = tempfile.TemporaryDirectory(prefix="parsebench-mark-")
            source = convert_heic(source, Path(self._tmp.name))
        with PDF_LOCK:
            if source.suffix.lower() == ".pdf":
                self._pdf = pdfium.PdfDocument(str(source))
                self.n_pages = len(self._pdf)
                sizes = [list(self._pdf.get_page_size(i)) for i in range(self.n_pages)]
            else:
                self._image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
                self.n_pages = 1
                sizes = [list(self._image.size)]
        if not self.n_pages:
            raise ValueError("В PDF нет страниц.")
        try:
            marks = load_marks(self.doc) or Marks()
            marks.check_pages(self.n_pages)
        except (MarksError, ValueError) as exc:
            self.warning = f"Старая разметка не подошла ({exc}). Начнём заново — сохранение её заменит."
            marks = Marks()
        self.html = self._page(marks, sizes).encode("utf-8")
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self._server.session = self  # type: ignore[attr-defined]
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
        return self.url

    @property
    def port(self) -> int:
        return self._server.server_address[1] if self._server else 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/{self.token}/"

    def wait(self, timeout: float | None = None) -> dict | None:
        """Ждать сохранения или отмены. Короткие шаги ожидания — чтобы Ctrl+C срабатывал сразу."""
        end = None if timeout is None else time.monotonic() + timeout
        while not self.done.is_set():
            left = 0.5 if end is None else min(0.5, end - time.monotonic())
            if left <= 0:
                break
            self.done.wait(left)
        return self.result

    def stop(self) -> None:
        self.done.set()
        server, self._server = self._server, None
        if server:
            server.shutdown()
            server.server_close()
        with PDF_LOCK:
            if self._pdf is not None:
                self._pdf.close()
                self._pdf = None
        if self._tmp:
            self._tmp.cleanup()
            self._tmp = None

    # ── данные страницы ──

    def _page(self, marks: Marks, sizes: list[list[float]]) -> str:
        data = {
            "name": self.doc.name,
            "kind": "pdf" if self._pdf is not None else "image",
            "pages": self.n_pages,
            "sizes": [[round(w, 1), round(h, 1)] for w, h in sizes],
            "marks": marks.model_dump(mode="json"),
            "marksFile": marks_path(self.doc).name,
            "warning": self.warning,
        }
        html = TEMPLATE.read_text(encoding="utf-8")
        return html.replace("__TITLE__", _escape(self.doc.name)).replace("__MARK_DATA__", _safe_json(data))

    def render(self, page: int, width: int) -> bytes:
        """JPEG страницы шириной width (кэш по размеру), в том же виде, что увидит отбор страниц."""
        width = max(120, min(2000, width // 40 * 40))
        key = (page, width)
        with PDF_LOCK:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            if self._pdf is not None:
                pg = self._pdf[page - 1]
                img = pg.render(scale=width / max(1.0, pg.get_width())).to_pil().convert("RGB")
                pg.close()
            else:
                img = self._image.copy()
                if img.width > width:
                    img = img.resize((width, max(1, round(img.height * width / img.width))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82, optimize=True)
            data = buf.getvalue()
            self._cache[key] = data
            self._cache_size += len(data)
            while self._cache_size > CACHE_BYTES and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._cache_size -= len(old)
            return data

    def save(self, data: object) -> dict:
        marks = parse_marks(data)
        marks.check_pages(self.n_pages)
        path = save_marks(self.doc, marks)
        summary = marks.summary(self.n_pages)
        self.result = {"saved": True, "cleared": path is None, "marks_file": str(marks_path(self.doc).resolve()),
                       "describe": marks.describe(self.n_pages), "summary": summary,
                       "marks": marks.model_dump(mode="json")}
        return self.result

    def cancel(self) -> None:
        self.result = {"saved": False, "cancelled": True}


class _Handler(BaseHTTPRequestHandler):
    server_version = "parsebench"
    sys_version = ""
    protocol_version = "HTTP/1.0"  # без keep-alive: соединение закрывается после ответа

    def log_message(self, *args) -> None:  # не печатаем в терминал (и в арену Textual)
        pass

    @property
    def session(self) -> MarkSession:
        return self.server.session  # type: ignore[attr-defined]

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, code: int, message: str, hint: str | None = None) -> None:
        self._json(code, {"error": {"message": message, "hint": hint, "code": code}})

    def _route(self) -> str | None:
        """Часть пути после токена; None — запрос чужой (ответ уже отправлен)."""
        host = self.headers.get("Host", "")
        if host not in (f"127.0.0.1:{self.session.port}", f"localhost:{self.session.port}"):
            self._error(HTTPStatus.FORBIDDEN, "Неверный адрес.")  # защита от DNS rebinding
            return None
        parts = urlsplit(self.path).path.split("/", 2)
        token = parts[1] if len(parts) > 1 else ""
        if not hmac.compare_digest(token.encode(), self.session.token.encode()):
            self._error(HTTPStatus.FORBIDDEN, "Ссылка устарела.", "Откройте адрес, который напечатал parsebench mark.")
            return None
        if len(parts) == 2:  # /<token> → /<token>/, чтобы работали относительные ссылки
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", f"/{token}/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        return parts[2]

    def do_GET(self) -> None:
        rest = self._route()
        if rest is None:
            return
        if rest == "":
            self._send(HTTPStatus.OK, self.session.html, "text/html; charset=utf-8")
            return
        if rest.startswith("page/"):
            try:
                page = int(rest.removeprefix("page/"))
                width = int(parse_qs(urlsplit(self.path).query).get("w", ["360"])[0])
            except ValueError:
                page = width = 0
            if not 1 <= page <= self.session.n_pages:
                self._error(HTTPStatus.NOT_FOUND, "Нет такой страницы.")
                return
            try:
                self._send(HTTPStatus.OK, self.session.render(page, width), "image/jpeg")
            except Exception as exc:  # битая страница PDF не должна ронять сервер
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Не удалось показать страницу {page}: {exc}")
            return
        self._error(HTTPStatus.NOT_FOUND, "Нет такой страницы.")

    do_HEAD = do_GET

    def _read_body(self) -> bytes | None:
        """Сразу дочитать тело (до MAX_BODY). Иначе ответ об ошибке и закрытие сокета с непрочитанным телом
        Windows превращает в обрыв соединения (WinError 10053) вместо кода 403/415."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None
        if not 0 < length <= MAX_BODY:
            return None
        return self.rfile.read(length)

    def do_POST(self) -> None:
        body = self._read_body()
        rest = self._route()
        if rest is None:
            return
        if rest not in ("save", "cancel"):
            self._error(HTTPStatus.NOT_FOUND, "Нет такого действия.")
            return
        if self.session.done.is_set():
            self._error(HTTPStatus.CONFLICT, "Разметка уже закрыта.", "Запустите parsebench mark ещё раз.")
            return
        if rest == "cancel":
            self.session.cancel()
            self._json(HTTPStatus.OK, {"ok": True, "cancelled": True})
            self.session.done.set()
            return
        # application/json нельзя отправить с чужого сайта без preflight, а его мы не разрешаем
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Ожидался JSON.")
            return
        if body is None:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Слишком большой или пустой запрос.")
            return
        try:
            data = json.loads(body.decode("utf-8"))
            result = self.session.save(data)
        except (ValueError, UnicodeDecodeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, f"Разметка не сохранена: {exc}", "Проверьте области и попробуйте ещё раз.")
            return
        except OSError as exc:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Не удалось записать файл разметки: {exc}",
                        "Проверьте, что папка документа доступна для записи.")
            return
        self._json(HTTPStatus.OK, {"ok": True, **{k: result[k] for k in ("cleared", "describe", "summary")},
                                   "marks_file": marks_path(self.session.doc).name})
        self.session.done.set()  # ответ уже отправлен: терминал может завершаться
