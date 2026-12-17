"""Разметка страниц и областей: схема, отбор страниц, обрезка и эталон, сервер сохранения, CLI."""
import json
import urllib.error
import urllib.request
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image
from typer.testing import CliRunner

from parsebench.docinput import DocInputError
from parsebench.marks import (Marks, MarksError, Region, apply_regions, load_marks, marks_fingerprint,
                              marks_path, parse_marks, region_text, save_marks)
from parsebench.sampler import inspect_documents


def make_pdf(path: Path, pages: list[list[tuple]], size=(600, 800), rotate=0) -> Path:
    """Настоящий PDF с текстовым слоем (Helvetica) без новых зависимостей: (x, y, кегль, текст) в пунктах."""
    n = len(pages)
    font = 3 + 2 * n
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{3 + 2 * i} 0 R" for i in range(n)), n)).encode()]
    for i, items in enumerate(pages):
        rot = f" /Rotate {rotate}" if rotate else ""
        objs.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size[0]} {size[1]}]{rot} "
                     f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {4 + 2 * i} 0 R >>").encode())
        stream = "".join(f"BT /F1 {fs} Tf {x} {y} Td ({t}) Tj ET\n" for x, y, fs, t in items).encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(bytes(out))
    return path


def page_items(n: int) -> list[tuple]:
    return [(50, 760, 14, f"HEADER ACME Corp page {n}"),
            (50, 600, 12, f"Total revenue 1250 tenge for the quarter number {n} of the year"),
            (50, 580, 12, "Net profit 300"),
            (50, 100, 10, "Signature stamp 999")]


@pytest.fixture
def report(tmp_path):
    return make_pdf(tmp_path / "report.pdf", [page_items(i) for i in range(1, 5)])


HEADER = {"box": [0, 0, 1, 0.1], "mode": "skip"}            # верх страницы: шапка
BODY = {"box": [0.05, 0.2, 0.9, 0.3], "mode": "parse"}      # строки Total revenue и Net profit


def test_schema_round_trip_and_validation(report):
    data = {"version": 1, "pages": {"include": "all", "skip": [3, 2, 3]},
            "regions": {"1": [HEADER], "4": [{"box": [0.9, 0.3, 0.05, 0.2], "mode": "parse"}], "2": []}}
    marks = parse_marks(data)
    assert marks.pages.skip == [2, 3] and set(marks.regions) == {1, 4}
    assert marks.regions[4][0].box == (0.05, 0.2, 0.9, 0.3)  # углы упорядочены
    assert marks.allows(1) and not marks.allows(2)
    assert marks.describe(4) == "2 из 4 стр., 2 области"
    assert marks.summary(4) == {"pages_total": 4, "pages_selected": 2, "regions": 2, "regions_parse": 1, "regions_skip": 1}

    path = save_marks(report, marks)
    assert path == report.with_name("report.marks.json") == marks_path(report)
    assert load_marks(report) == marks
    assert '"box": [0.0, 0.0, 1.0, 0.1]' in path.read_text(encoding="utf-8")  # читается глазами
    assert save_marks(report, Marks()) is None and not path.exists()  # пустая разметка — документ целиком
    assert load_marks(report) is None

    for bad, words in [({"version": 2}, "version"), ({"regions": {"1": [{"box": [0, 0, 1.5, 1]}]}}, "от 0 до 1"),
                       ({"regions": {"1": [{"box": [0, 0, 0.001, 1]}]}}, "маленькая"),
                       ({"regions": {"1": [{"box": [0, 0, 1, 1], "mode": "hide"}]}}, "допустимо"),
                       ({"pages": {"skip": [0]}}, "с 1"), ({"pages": {"include": "some"}}, "pages.include"),
                       ({"regions": {"1": [{"box": [0, 0, 1]}]}}, "4 числа"), ({"comment": "x"}, "лишнее поле")]:
        with pytest.raises(ValueError, match=words):
            parse_marks(bad)
    with pytest.raises(ValueError, match="в документе 4 стр."):
        parse_marks({"pages": {"skip": [9]}}).check_pages(4)

    marks_path(report).write_text("{broken", encoding="utf-8")
    with pytest.raises(MarksError) as err:
        load_marks(report)
    assert "parsebench mark" in err.value.hint
    marks_path(report).write_text(json.dumps({"regions": {"1": [{"box": [0, 0, 2, 2]}]}}), encoding="utf-8")
    with pytest.raises(DocInputError, match="report.marks.json"):  # отбор страниц покажет ту же ошибку
        inspect_documents(report, report.parent / "out")


def test_sampler_applies_page_include_and_skip(report, tmp_path):
    save_marks(report, parse_marks({"pages": {"skip": [2]}}))
    pages = inspect_documents(report, tmp_path / "a", sample_pages=6)
    assert [p.page_number for p in pages] == [1, 3, 4]
    # Пропуск сильнее --pages: «весь PDF» из арены тоже берёт только размеченные страницы
    pages = inspect_documents(report, tmp_path / "b", sample_pages=6, explicit_pages=[1, 2, 3, 4])
    assert [p.page_number for p in pages] == [1, 3, 4]
    save_marks(report, parse_marks({"pages": {"include": [2, 4], "skip": [4]}}))
    assert [p.page_number for p in inspect_documents(report, tmp_path / "c", sample_pages=6)] == [2]
    save_marks(report, parse_marks({"pages": {"include": []}}))
    with pytest.raises(DocInputError, match="пропускает все страницы") as err:
        inspect_documents(report, tmp_path / "d")
    assert 'parsebench mark "report.pdf"' in err.value.hint


def test_regions_crop_mask_and_bounded_reference(report, tmp_path):
    out = tmp_path / "out"
    [plain] = inspect_documents(report, tmp_path / "plain", sample_pages=1, explicit_pages=[1])
    assert "HEADER ACME" in plain.gt_text and "разметка" not in plain.notes
    save_marks(report, parse_marks({"regions": {"1": [HEADER], "3": [BODY]}}))
    pages = {p.page_number: p for p in inspect_documents(report, out, sample_pages=6)}

    one = pages[1]  # шапка скрыта: в эталоне её нет, на картинке верх белый
    assert one.page_type == "digital-clean" and one.gt_source == "pdf-text"
    assert "HEADER" not in one.gt_text and "Total revenue 1250" in one.gt_text and "Signature stamp 999" in one.gt_text
    assert "скрыто областей: 1" in one.notes
    img = Image.open(out / one.image_relpath).convert("L")
    assert (one.width, one.height) == (plain.width, plain.height)
    assert img.crop((0, 0, img.width, int(img.height * 0.1))).getextrema() == (255, 255)
    assert one.image_sha256 != plain.image_sha256  # другой кадр → кэш распознавания не переиспользуется

    three = pages[3]  # только выделенная область: обрезка и эталон из той же области
    assert three.gt_text.splitlines() == ["Total revenue 1250 tenge for the quarter number 3 of the year", "Net profit 300"]
    assert "только выделенная область" in three.notes
    assert abs(three.width - plain.width * 0.85) <= 2 and abs(three.height - plain.height * 0.1) <= 2
    assert Image.open(out / three.image_relpath).convert("L").getextrema()[0] < 128  # текст на месте

    assert pages[2].gt_text == pages[4].gt_text.replace("4", "2")  # без разметки — как раньше


def test_short_text_area_keeps_pdf_reference(tmp_path):
    """Маленькая область цифр на цифровом PDF — не «скан»: эталон из текстового слоя остаётся."""
    doc = make_pdf(tmp_path / "invoice.pdf", [page_items(1)])
    save_marks(doc, parse_marks({"regions": {"1": [{"box": [0.05, 0.25, 0.5, 0.29], "mode": "parse"}]}}))
    [page] = inspect_documents(doc, tmp_path / "out", sample_pages=1)
    assert page.page_type == "digital-clean" and page.gt_text == "Net profit 300"
    save_marks(doc, parse_marks({"regions": {"1": [{"box": [0.5, 0.5, 0.9, 0.8], "mode": "parse"}]}}))
    [empty] = inspect_documents(doc, tmp_path / "out2", sample_pages=1)
    assert empty.page_type == "scanned" and empty.gt_text is None  # в области нет текста — нечем сверять


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_region_text_matches_pdfium_rectangle_on_rotated_pages(tmp_path, rotate):
    """Доли видимой страницы переводятся в пункты PDF так же, как это делает сам pdfium."""
    import pypdfium2.raw as pdfium_c

    doc = make_pdf(tmp_path / f"r{rotate}.pdf", [page_items(1)], rotate=rotate)
    pdf = pdfium.PdfDocument(str(doc))
    page = pdf[0]
    size = 100_000  # «экран» с высоким разрешением: округление до пикселя не влияет
    w, h = (size, int(size * 800 / 600)) if rotate in (0, 180) else (int(size * 800 / 600), size)
    corners = []
    for x, y in ((40, 570), (520, 615)):  # строки Total revenue и Net profit в пунктах PDF
        dx, dy = pdfium_c.c_int(), pdfium_c.c_int()
        pdfium_c.FPDF_PageToDevice(page, 0, 0, w, h, 0, x, y, dx, dy)
        corners.append((dx.value / w, dy.value / h))
    (ax, ay), (bx, by) = corners
    box = Region(box=(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)), mode="parse")
    expected = page.get_textpage().get_text_bounded(40, 570, 520, 615).replace("\r\n", "\n")
    got = region_text(page, [box])
    pdf.close()
    assert sorted(got.splitlines()) == sorted(expected.splitlines())
    assert sorted(got.splitlines()) == ["Net profit 300", "Total revenue 1250 tenge for the quarter number 1 of the year"]


def test_apply_regions_on_photo_and_reference_file_untouched(tmp_path):
    img = Image.new("RGB", (400, 300), "black")
    skip = Region(box=(0, 0, 0.5, 0.5), mode="skip")
    out = apply_regions(img, [skip])
    assert out.size == (400, 300) and out.getpixel((10, 10)) == (255, 255, 255) and out.getpixel((300, 200)) == (0, 0, 0)
    parse = [Region(box=(0, 0, 0.25, 0.5)), Region(box=(0.75, 0.5, 1, 1))]
    out = apply_regions(img, parse)
    assert out.size == (400, 300)  # общая рамка двух областей
    assert out.getpixel((300, 50)) == (255, 255, 255) and out.getpixel((50, 50)) == (0, 0, 0)

    photo = tmp_path / "чек.png"
    img.save(photo)
    (tmp_path / "чек.txt").write_text("Итого 1 250,00", encoding="utf-8")
    save_marks(photo, parse_marks({"regions": {"1": [{"box": [0, 0, 0.5, 0.5], "mode": "parse"}]}}))
    [page] = inspect_documents(photo, tmp_path / "out", sample_pages=1)
    assert (page.width, page.height) == (200, 150)
    assert page.gt_source == "reference-file" and page.gt_text == "Итого 1 250,00"  # эталон человека как есть
    assert "свой эталон берётся целиком" in page.notes  # предупреждаем: области не обрезают файл человека


def test_changing_marks_invalidates_page_cache(report, tmp_path):
    from parsebench.cli import app

    out = tmp_path / "o"

    def run():
        res = CliRunner().invoke(app, ["eval", "run", str(report), "--workflow", "dry-run", "--out", str(out), "--json"])
        assert res.exit_code == 0, res.output
        return json.loads(res.stdout), json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    first, m1 = run()
    meta = json.loads((out / ".source_meta.json").read_text(encoding="utf-8"))
    assert "marks" not in meta and first["marks"] == []  # без разметки ключ кэша прежний
    assert marks_fingerprint(report) == []
    save_marks(report, parse_marks({"pages": {"skip": [4]}, "regions": {"1": [HEADER]}}))
    second, m2 = run()
    assert [p["page_number"] for p in m2] == [1, 2, 3]
    assert {p["page_id"]: p["image_sha256"] for p in m2}["report_p1"] != m1[0]["image_sha256"]
    assert m2[1]["image_sha256"] == m1[1]["image_sha256"]  # страницы без областей — тот же кадр, кэш OCR живёт
    assert second["marks"][0]["describe"] == "3 из 4 стр., 1 область"
    assert json.loads((out / ".source_meta.json").read_text(encoding="utf-8"))["marks"] == marks_fingerprint(report)


def _request(url, data=None, headers=None, method=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, res.headers.get("Content-Type", ""), res.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def test_save_endpoint_checks_token_and_validates(report):
    from parsebench.markserver import MarkSession

    session = MarkSession(report)
    url = session.start()
    try:
        assert url.startswith("http://127.0.0.1:") and session.token in url
        code, ctype, body = _request(url)
        assert code == 200 and "text/html" in ctype and b"report.pdf" in body and b"__MARK_DATA__" not in body
        assert b"<script src" not in body and b"https://" not in body  # без CDN: всё внутри страницы
        code, ctype, body = _request(url + "page/2?w=300")
        assert code == 200 and ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
        assert _request(url + "page/9")[0] == 404

        good = json.dumps({"version": 1, "pages": {"include": "all", "skip": [2]}, "regions": {"1": [HEADER]}}).encode()
        js = {"Content-Type": "application/json"}
        wrong = url.replace(session.token, "x" * len(session.token))
        assert _request(wrong)[0] == 403
        assert _request(wrong + "save", good, js)[0] == 403
        assert _request(url + "save", good, {**js, "Host": "evil.example:80"})[0] == 403  # DNS rebinding
        assert _request(url + "save", good, {"Content-Type": "text/plain"})[0] == 415
        code, _, body = _request(url + "save", json.dumps({"regions": {"1": [{"box": [0, 0, 3, 3]}]}}).encode(), js)
        assert code == 400 and "от 0 до 1" in json.loads(body)["error"]["message"]
        code, _, body = _request(url + "save", json.dumps({"pages": {"skip": [7]}}).encode(), js)
        assert code == 400 and "4 стр." in json.loads(body)["error"]["message"]
        assert not marks_path(report).exists() and not session.done.is_set()

        code, _, body = _request(url + "save", good, js)
        assert code == 200 and json.loads(body)["describe"] == "3 из 4 стр., 1 область"
        result = session.wait(5)
        assert result["saved"] and result["summary"]["pages_selected"] == 3
        assert load_marks(report) == parse_marks(json.loads(good))
        assert _request(url + "save", good, js)[0] == 409  # одно сохранение на сессию
    finally:
        session.stop()
    with pytest.raises(OSError):
        urllib.request.urlopen(url, timeout=2)  # сервер закрыт


def test_session_starts_fresh_when_old_marks_are_broken(report):
    from parsebench.markserver import MarkSession

    marks_path(report).write_text("{oops", encoding="utf-8")
    session = MarkSession(report)
    try:
        session.start()
        assert "Начнём заново" in session.warning and session.wait(0.01) is None
        session.cancel()
    finally:
        session.stop()
    assert marks_path(report).read_text(encoding="utf-8") == "{oops"  # отмена ничего не пишет


def test_mark_command_json_lines(report, monkeypatch):
    """Агент получает адрес сразу, итог — второй строкой; без --no-open браузер не нужен в тесте."""
    from parsebench import cli, markserver

    class Fake:
        def __init__(self, doc):
            self.doc, self.n_pages, self.warning = doc, 4, ""

        def start(self):
            return "http://127.0.0.1:1/token/"

        def wait(self, timeout):
            return {"saved": True, "cleared": False, "marks_file": str(marks_path(self.doc)),
                    "describe": "3 из 4 стр.", "summary": {"pages_selected": 3}}

        def stop(self):
            pass

    monkeypatch.setattr(markserver, "MarkSession", Fake)
    res = CliRunner().invoke(cli.app, ["mark", str(report), "--no-open", "--json"])
    assert res.exit_code == 0, res.output
    ready, saved = [json.loads(line) for line in res.stdout.splitlines()]
    assert ready["event"] == "ready" and ready["url"].endswith("/token/") and ready["pages"] == 4
    assert saved["event"] == "saved" and saved["describe"] == "3 из 4 стр."
    res = CliRunner().invoke(cli.app, ["mark", str(report.parent), "--json"])
    assert res.exit_code == 2 and "одного файла" in json.loads(res.stdout)["error"]["message"]


def test_raster_page_with_header_only_text_layer_is_a_scan(tmp_path):
    """Отчётность KMG: таблица — картинка, в текстовом слое один колонтитул. Такой слой не эталон."""
    import pypdfium2 as pdfium
    from PIL import Image

    from parsebench.sampler import classify_page, image_cover

    header = "«ҚазМұнайГаз» ҰК АҚ-ның 2024 жылға арналған жылдық есебі. Қаржылық есептілік. Қосымшалар"
    assert classify_page(header, 0, 0.1, raster_cover=0.5) == "scanned"
    assert classify_page(header, 0, 0.1, raster_cover=0.1) == "digital-clean"
    assert classify_page(header * 10, 0, 0.1, raster_cover=0.5) == "digital-clean"  # текст есть — фото не мешает

    pdf_path = tmp_path / "scan.pdf"
    Image.new("RGB", (600, 800), "white").save(pdf_path)  # PDF из одной картинки во весь лист
    with pdfium.PdfDocument(str(pdf_path)) as pdf:
        assert image_cover(pdf[0]) > 0.9
