# bench_v2 — проверочный набор RU/KK (45 страниц)

Сборка (страницы в git не лежат, только скрипт; ~44 MB):

```bash
uv run --no-project --with huggingface_hub --with pypdfium2 --with pillow --with pyarrow \
    python research/bench/build_bench_v2.py --demo ../doc-parsing/demo --out research/bench/v2_data
parsebench eval run research/bench/v2_data --combos ppocr5_cpu,paddle_bbox,qwen35_4b --sample 45 --lang ru,kk
```

Рядом с каждой страницей лежит эталон `name.txt`; `manifest.json` хранит источник, лицензию, язык, категорию и вариант.

| Часть | Страниц | Что это | Эталон | Лицензия |
|---|---|---|---|---|
| bench_ab | 8 | инфографика, финтаблицы, 4 колонки, фото с перекосом (Казахтелеком, Kaspi) | текстовый слой PDF, чистка вручную | публичные годовые отчёты |
| годовые отчёты | 10 | Казахтелеком RU/KK, Kaspi RU: таблицы и текст (seed 20261215) | текстовый слой PDF | публичные годовые отчёты |
| [Omar-2002/kz_benchmark_data](https://huggingface.co/datasets/Omar-2002/kz_benchmark_data) @3f48277f | 12 | реальные казахские справки, письма, бланки | ручная разметка набора | CC-BY-4.0 |
| [metrika-labs/ru-ocr-benchmark-hard](https://huggingface.co/datasets/metrika-labs/ru-ocr-benchmark-hard) @35c69fc4 | 15 | русские договоры и справки: оригинал, скан, низкое качество, дефекты печати, искажения (по 3) | посимвольная разметка набора | Apache-2.0 |

Ограничения:
- Эталон из PDF-слоя идёт в порядке слоя, а не в порядке чтения — метрика порядка (1−NED) на годовых отчётах шумная.
- В metrika-labs эталон без переносов строк (одна строка), в kz_benchmark_data — с переносами.
- Рукописных страниц нет (в kz_benchmark_data есть подмножество `handwritten`, пока не включено).
