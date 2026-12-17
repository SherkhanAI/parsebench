import os
from pathlib import Path

import pytest
from PIL import Image

from parsebench.docinput import DocInputError, check_input, find_reference, normalize_path, page_slug
from parsebench.sampler import inspect_documents


def _img(path: Path) -> Path:
    im = Image.new("RGB", (400, 300), "white")
    for x in range(50, 350):
        for y in range(100, 110):
            im.putpixel((x, y), (0, 0, 0))
    im.save(path)
    return path


def test_normalize_drag_and_drop(tmp_path):
    f = _img(tmp_path / "мой скан.png")
    assert normalize_path(f"'{f}'") == f
    if os.name != "nt":  # «\ » — экранирование пробела в терминалах macOS/Linux
        assert normalize_path(str(f).replace(" ", "\\ ")) == f
    assert normalize_path(f.as_uri()) == f


def test_friendly_errors(tmp_path):
    _img(tmp_path / "счёт фактура.png")
    with pytest.raises(DocInputError) as e:
        check_input(tmp_path / "счет фактура.png")
    assert "счёт фактура.png" in (e.value.hint or "")
    (tmp_path / "a.docx").write_text("x", encoding="utf-8")
    with pytest.raises(DocInputError):
        check_input(tmp_path / "a.docx")


def test_cyrillic_names_do_not_collide(tmp_path):
    _img(tmp_path / "акт сверки.png")
    _img(tmp_path / "акт-сверки.png")
    pages = inspect_documents(tmp_path, tmp_path / "out", sample_pages=5)
    ids = [p.page_id for p in pages]
    assert len(ids) == 2 and len(set(ids)) == 2 and all(ids)
    assert page_slug("!!!") == "doc"


def test_reference_file_is_used(tmp_path):
    _img(tmp_path / "чек.png")
    (tmp_path / "чек.txt").write_text("Итого 1 250,00 тенге\nНДС 12%", encoding="utf-8")
    assert find_reference(tmp_path / "чек.png", 1, 1) == tmp_path / "чек.txt"
    [page] = inspect_documents(tmp_path / "чек.png", tmp_path / "out", sample_pages=1)
    assert page.gt_source == "reference-file" and "1 250,00" in page.gt_text


def test_blank_page_flagged(tmp_path):
    Image.new("RGB", (400, 300), "white").save(tmp_path / "blank.png")
    [page] = inspect_documents(tmp_path / "blank.png", tmp_path / "out", sample_pages=1)
    assert "пуст" in page.notes


def test_phone_photo_is_turned_upright_by_exif(tmp_path):
    im = Image.new("RGB", (400, 300), "white")
    for x in range(50, 350):
        for y in range(100, 140):
            im.putpixel((x, y), (0, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # снято боком: повернуть на 90°
    im.save(tmp_path / "photo.jpg", exif=exif)
    [page] = inspect_documents(tmp_path / "photo.jpg", tmp_path / "out", sample_pages=1)
    assert Image.open(tmp_path / "out" / page.image_relpath).size == (300, 400)


def test_reference_text_keeps_every_line_of_the_person():
    from parsebench.sampler import clean_reference_text

    text = clean_reference_text("12\r\nИнтегрированный годовой отчет\n\n z  итог\x02 1250\n62025\n7")
    assert text.splitlines() == ["12", "Интегрированный годовой отчет", "z итог 1250", "62025", "7"]
