<h1 align="center">parsebench</h1>

<p align="center">
  Локальный подбор, сравнение и экспорт OCR-пайплайнов на ваших PDF и сканах.
</p>

<p align="center">
  <a href="https://github.com/SherkhanAI/parsebench/actions/workflows/ci.yml"><img src="https://github.com/SherkhanAI/parsebench/actions/workflows/ci.yml/badge.svg" alt="Статус CI"></a>
  <a href="https://github.com/SherkhanAI/parsebench/blob/main/LICENSE"><img src="https://img.shields.io/github/license/SherkhanAI/parsebench" alt="Лицензия Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://github.com/SherkhanAI/parsebench/blob/main/README.md">English</a> | <strong>Русский</strong>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/SherkhanAI/parsebench/main/docs/demo.gif" alt="parsebench смотрит на скан и компьютер, подбирает три локальные модели и показывает, какая прочитала страницы лучше" width="800"><br>
  <sub>Настоящий прогон на синтетическом скане из двух страниц (русский счёт + казахская справка), Apple M5: проверка документа и компьютера, план, результаты.</sub>
</p>

---

## Что делает parsebench

- **Смотрит на документ и компьютер.** Определяет число страниц, текстовый слой PDF и алфавиты в файле, а также проверяет процессор, RAM, GPU, свободное место на диске и установленные движки.
- **Подбирает модели под ваш компьютер и объясняет выбор.** Сопоставляет описание задачи (или три коротких вопроса: язык, тип документов, приоритет) с замерами и характеристиками компьютера, показывая оценку скорости, памяти и причины, почему другие модели не подошли.
- **Прогоняет их на ваших страницах.** Запускает модели на выборке страниц (или на всём PDF) в изолированных подпроцессах с постраничным кэшем. Поддерживаются PDF, PNG, JPG, WEBP, TIFF и HEIC (фото с iPhone на macOS через `sips`).
- **Показывает, кто прочитал лучше.** Считает точность там, где есть эталон (чистый текстовый слой PDF или файл `.txt`/`.md` рядом со сканом), и прогоняет четыре детерминированные проверки здоровья вывода там, где эталона нет. Собирает автономный локальный `report.html` со сравнением бок о бок и слепым голосованием.
- **Даёт отметить, что важно.** `parsebench mark отчёт.pdf` открывает локальную страницу в браузере: щёлкните страницу, чтобы пропустить её, или обведите рамкой область, которую нужно распознать, или шапку, печать и подпись, которые нужно скрыть. Следующие проверки возьмут разметку сами.
- **Собирает итоговый документ из лучших ответов по страницам.** Выберите ответ любой модели на нужной странице (`Пробел`), для остальных parsebench подставит лучший вариант автоматически — и сохраните один файл TXT, Markdown или JSON (`Ctrl+S`) или экспортируйте победителя в отдельный Python-код (`pipeline.py`).
- **Работает локально по умолчанию.** Документы не покидают ваш компьютер, пока вы сами явно не включите внешний OpenAI-compatible Vision API.

<table>
  <tr>
    <td width="50%"><img src="https://raw.githubusercontent.com/SherkhanAI/parsebench/main/docs/plan.png" alt="Экран плана: три модели, точность, скорость, память и причина выбора"></td>
    <td width="50%"><img src="https://raw.githubusercontent.com/SherkhanAI/parsebench/main/docs/results.png" alt="Экран результатов: таблица моделей, балл страницы и распознанный текст"></td>
  </tr>
  <tr>
    <td align="center"><sub>План: почему выбрана каждая модель</sub></td>
    <td align="center"><sub>Результаты: кто прочитал ваши страницы лучше</sub></td>
  </tr>
</table>

---

## Установка

Нужен Python 3.11 или новее. В базовую установку уже входят терминальный интерфейс Textual и CPU-движок `ppocr5_cpu` (ONNX Runtime, 13 MB весов), поэтому всё работает и без видеокарты.

Установите из GitHub с помощью [uv](https://docs.astral.sh/uv/). Запустите `parsebench` и выберите PDF или фото. При первом распознавании загрузятся веса модели.

```bash
uv tool install --python 3.12 "parsebench @ git+https://github.com/SherkhanAI/parsebench.git@main"
parsebench
```

Базовая установка даёт одну CPU-модель. Для сравнения с локальными VLM на Mac с Apple Silicon используйте расширенную установку.

```bash
uv tool install --force --python 3.12 "parsebench[all] @ git+https://github.com/SherkhanAI/parsebench.git@main"
```

<details>
<summary>Дополнительные пакеты (extras) и установка из исходников</summary>

```bash
pipx install "parsebench @ git+https://github.com/SherkhanAI/parsebench.git@main"
# или
curl -fsSL https://raw.githubusercontent.com/SherkhanAI/parsebench/main/install.sh | sh
```

По [`pyproject.toml`](https://github.com/SherkhanAI/parsebench/blob/main/pyproject.toml):

- `parsebench[mlx]` — локальные модели Apple Silicon (`mlx`, `mlx-vlm`, `mlx-lm`; только `darwin/arm64`)
- `parsebench[torch]` — детекция разметки страницы (`torch`, `torchvision`, `transformers`)
- `parsebench[cv]` — OpenCV и NumPy (также входят в базу для CPU OCR)
- `parsebench[api]` — клиент OpenAI-compatible Vision API (`httpx`)
- `parsebench[all]` — всё перечисленное выше

Из локального клона репозитория:

```bash
uv run --locked --no-editable parsebench
python -m pip install .              # база + CPU OCR
python -m pip install ".[mlx,torch]" # Apple Silicon MLX + PP-DocLayoutV4
```

</details>

---

## Быстрый старт

### 1. Интерактивная арена (по умолчанию)

Запустите `parsebench` в терминале — откроется интерфейс Textual из четырёх экранов. При перенаправлении вывода и в подкомандах CLI остаётся неинтерактивным.

```bash
parsebench                   # запустить интерактивную арену
parsebench tui ./docs        # сразу открыть документ, папку или готовый прогон
parsebench --no-motion       # отключить анимации (или PARSEBENCH_REDUCE_MOTION=1)
parsebench --classic         # классический пошаговый мастер
```

**Экраны:**

1. **Старт (`Подбор OCR`)** — опишите задачу своими словами (или нажмите `Ctrl+P`, чтобы выбрать язык, тип документов и приоритет в трёх меню). Прикрепите файл через `Ctrl+O` (Finder на macOS) или `Ctrl+L` (ввод, вставка или перетаскивание пути), либо выберите недавний прогон/файл стрелками `↑` `↓`.
2. **План (`План проверки`)** — посмотрите разобранную задачу, профиль компьютера и до трёх локальных моделей с баллом точности, оценкой времени, памяти и схемой этапов. `Пробел` включает и выключает модель, `-` / `+` меняют выборку (`1`–`16` страниц), `E` возвращает к описанию, `P` открывает три вопроса, `O` меняет файл.
3. **Подтверждение (`Подтверждение`)** — проверьте языки, число страниц, DPI и ограничения перед запуском. Для одного PDF клавиша `A` переключает выборку и весь документ целиком (`--pages all`). Клавиша `M` открывает [разметку страниц и областей](#3-разметка-страниц-и-областей-parsebench-mark) в браузере, после сохранения строка `Разметка` показывает итог (`5 из 12 стр., 2 области`). `Enter` запускает локальный прогон в папке `.parsebench/arena-*`.
4. **Результаты (`Арена OCR`) и разбор страницы (`Разбор страницы`)** — прогресс и таблица моделей (балл, `Num-F1`, с/стр, RAM, успехи/ошибки) плюс шкала качества по страницам. `Enter` открывает эталон и распознанный текст рядом, показывая пропущенные и лишние числа. `Пробел` закрепляет ответ модели на текущей странице в собранном документе, `Ctrl+S` сохраняет текст, `H` открывает `report.html`, `F` открывает папку прогона.

**Основные клавиши:**

| Экран | Клавиши | Действие |
|---|---|---|
| Старт | `Ctrl+P` · `Ctrl+O` · `Ctrl+L` · `Tab` | Выбрать ответы · открыть файл (Finder на macOS) · ввести путь · подставить пример |
| План | `↑` `↓` · `Пробел` · `-` `+` · `M` · `Enter` | Выбрать модель · вкл/выкл модель · размер выборки (1–16 стр.) · разметить страницы и области · далее |
| Подтверждение | `A` · `M` · `Enter` · `Esc` | Весь PDF / выборка · разметить страницы и области · запустить локальную оценку · назад к плану |
| Результаты | `↑` `↓` · `←` `→` · `W` · `S` | Выбрать модель · соседняя страница · худшая страница · сводка по прогону / по странице |
| Результаты / Текст | `Enter` · `Пробел` · `Ctrl+S` · `H` · `F` | Текст страницы целиком · взять модель на эту страницу · сохранить TXT/MD/JSON · открыть HTML · папка |
| Везде | `Esc` · `Q` | Назад (или остановить прогон) · выход (при активном прогоне нажмите `Q` дважды) |

<details>
<summary>Подробности арены: собранный документ, просмотр готового прогона и ввод путей</summary>

- **Собранный документ (`Ctrl+S`):** если запускалось несколько моделей, `Ctrl+S` предлагает собрать один файл из разных ответов. Для страниц, отмеченных `Пробелом`, берётся выбранная модель; для остальных страниц с эталоном — лучший балл на странице; без эталона — лидер прогона (Health не измеряет точность). В Markdown модель указана в заголовке страницы, в JSON — в поле каждой страницы.
- **Просмотр готового прогона:** передайте папку с `manifest.json` и `combos.json` (`parsebench tui .parsebench`). Арена обновляет данные каждые 2 секунды и не изменяет файлы в открытой папке. До появления `run.json` и всех результатов статус остаётся предварительным.
- **Пути и папки на macOS:** чтобы выбрать папку в Finder, нажмите `Ctrl+L`, затем `Ctrl+F`. Перетаскивание файла в терминал (кавычки, `\ `, `file://`) разбирается автоматически.
- **HTML-отчёт:** кнопка «Скачать TXT» внутри `report.html` сохраняет текст одной страницы выбранной модели.

</details>

### 2. Главные команды CLI

```bash
# 1. Проверить CPU, RAM, GPU, диск, установленные движки и кэш моделей
parsebench doctor

# 2. Подобрать модели под компьютер и задачу (и сохранить parsebench.yaml)
parsebench recommend "сканы счетов на казахском с телефона, быстрее 10 сек" --save parsebench.yaml

# 3. Запустить сравнение моделей в изолированных процессах и открыть report.html
parsebench eval run ./my_pdfs --lang ru,kk --sample 4 --out .parsebench --open

# 4. Экспортировать победителя в отдельный Python-код (pipeline.py + runtime)
parsebench pipeline export .parsebench --winner --out ./ocr_service
```

<details>
<summary>Полный справочник CLI, готовые сценарии, автодополнение и бенчмарк decision-моделей</summary>

#### Каталог, данные, отчёты и конфиг

```bash
parsebench model list                           # список пресетов (--adapter mlx_vlm|openai_compat|onnx_cpu|mock)
parsebench model get paddle_quad                # схема, параметры и хэш кэша одного пресета
parsebench workflow list                        # готовые сценарии оценки
parsebench workflow get financial-ru-kk         # состав и ограничения сценария
parsebench init --lang ru,kk --out parsebench.yaml
parsebench dataset inspect ./my_pdfs --sample 6 --out .parsebench
parsebench mark отчёт.pdf                       # разметить страницы и области в браузере → отчёт.marks.json
parsebench mark отчёт.pdf --no-open --timeout 60    # только напечатать локальный адрес, ждать до 60 мин
parsebench eval run ./my_pdfs --workflow financial-ru-kk --out .parsebench --open
parsebench eval run ./my_pdfs --config parsebench.yaml --max-latency 10 --min-num-f1 90
parsebench eval run report.pdf --pages all --out .parsebench
parsebench eval report .parsebench --open       # пересобрать таблицу и report.html из кэша
parsebench pipeline export .parsebench --combo paddle_quad --out ./ocr_service
```

Если не указывать `--combos`, `--workflow` и `--config`, `eval run` сам подбирает локальные модели под текущий компьютер (как минимум `ppocr5_cpu`). Флаг `--force` сбрасывает кэш `(combo, page)`.

#### Готовые сценарии (`parsebench workflow list`)

| ID сценария | Назначение | Модели |
|---|---|---|
| `financial-ru-kk` | Финотчёты RU + KK, плотные таблицы, отрицательные суммы в скобках (`min_num_f1 >= 90`) | `paddle_quad, qwen35_4b, granite_500m, gemma4_1120` |
| `scanned-mobile` | Кривые сканы и фото с телефона (без DLA vs BBox vs Quad) | `paddle_whole, paddle_bbox, paddle_quad, qwen35_4b` |
| `fast-edge` | Быстрый локальный режим на Apple Silicon (`<= 15 с/стр`) | `paddle_quad, granite_500m` |
| `gemma-tokens-ab` | A/B-проверка одного параметра `max_soft_tokens` в Gemma-4 (`280` vs `1120`) | `gemma4_280, gemma4_1120` |
| `dry-run` | Мгновенная проверка без GPU: детекторы, HTML-арена и экспорт | `mock_fast, mock_loop, mock_cjk_leak` |

#### Автодополнение и вывод без цвета

```bash
parsebench --install-completion                     # Tab дополняет команды, --combos, --workflow, --lang
parsebench eval run docs/ -c ppocr5_cpu,pa<Tab>     # → paddle_bbox / paddle_quad / paddle_whole
parsebench --no-color eval run docs/                # или NO_COLOR=1 для логов и CI
```

Правила оформления терминального вывода — в [`DESIGN.md`](https://github.com/SherkhanAI/parsebench/blob/main/DESIGN.md).

#### Decision-модели (`decide`: роутинг результатов OCR, T3)

Команда `decide` собирает из готовых прогонов датасет решений (`accept`, `retry_other_combo`, `raise_tokens`, `human_review`, `unsure`) и сравнивает классификаторы (accuracy, macro-F1, ECE, Brier, Decision Score, долю отказов, задержку и срезы `ru`/`kk`/`en`):

```bash
parsebench decide label .parsebench -o labels_t3.jsonl
parsebench decide bench labels_t3.jsonl \
  -m rules \
  -m mlx:mlx-community/Qwen3.5-4B-MLX-4bit \
  -m decider:perplexity-ai/pplx-decider-flash-v1.3 \
  --abstain-below 0.7 -o bench_t3.json
```

Спецификации моделей: `rules`, `mlx:<hf_repo>`, `decider:<hf_repo>`, `openai:<model>@<base_url>`. Обзор моделей: [`research/decision_models.md`](https://github.com/SherkhanAI/parsebench/blob/main/research/decision_models.md).

</details>

### 3. Разметка страниц и областей (`parsebench mark`)

В отчётах часто есть обложка, приложения, шапки, печати и подписи, которые распознавать не нужно, или важна только одна таблица. Отметьте это один раз:

```bash
parsebench mark отчёт.pdf               # откроет локальную страницу в браузере
parsebench mark отчёт.pdf --no-open     # только напечатать адрес (удалённый терминал, AI-агенты)
```

- **Страницы:** щёлкните страницу, чтобы пропустить её, ещё раз — вернуть (`Shift` — сразу диапазон).
- **Области:** кнопка «Области» под страницей, затем обведите мышью рамку: «Распознать только это» (клавиша `1`) или «Скрыть это» — шапку, печать, подпись (клавиша `2`). «На все страницы» копирует рамки на все выбранные страницы, `V` показывает страницу так, как её увидит модель.
- **Сохранение:** разметка ложится рядом с документом в `отчёт.marks.json`, команда печатает итог. `eval run`, `dataset inspect` и арена применяют её сами, без флагов. В арене нажмите `M` на экране плана или подтверждения.

Пропущенные страницы не распознаются никогда, даже с `--pages` или «весь PDF». Страница с областями «распознать» обрезается по ним, области «скрыть» закрашиваются белым, а эталон из текстового слоя PDF берётся из той же части страницы (символ входит, если его центр внутри). Ваши файлы-эталоны (`отчёт.p3.txt`) используются как есть, поэтому они должны описывать размеченную часть. После изменения разметки заново рисуются только затронутые страницы, кэш OCR для остальных сохраняется.

<details>
<summary>Формат файла разметки (для скриптов и AI-агентов)</summary>

```json
{"version": 1,
 "pages": {"include": "all", "skip": [1, 12]},
 "regions": {"3": [{"box": [0.05, 0.12, 0.95, 0.55], "mode": "parse"},
                   {"box": [0.6, 0.85, 0.95, 0.98], "mode": "skip"}]}}
```

`include` — `"all"` или список страниц (с 1), `skip` важнее. `box` — `[x0, y0, x1, y1]` в долях (0..1) страницы, как она видна на экране, от левого верхнего угла. У фото страница `1`. Страницу отдаёт маленький сервер на `127.0.0.1` со случайным портом и случайным токеном в адресе; она не грузит внешние скрипты и шрифты и закрывается после сохранения, `Ctrl+C` или `--timeout` (по умолчанию 30 минут).

</details>

---

## Как подбираются модели

Замер на **bench_v2** (45 страниц RU/KK, Apple M5, `parsebench eval run`, один оценщик; для `ppocr5_cpu` включено увеличение мелких кадров `min_side=2000`). Ниже показаны пять из семи групп набора; полная таблица — в [`research/bench/RESULTS_v2.md`](https://github.com/SherkhanAI/parsebench/blob/main/research/bench/RESULTS_v2.md).

| Группа документов (стр.) | `ppocr5_cpu` | `paddle_bbox` | `paddle_quad` | `qwen35_4b` | `granite_500m` |
|---|---:|---:|---:|---:|---:|
| KZ реальные документы (12) | 77.8 | 78.9 | 77.5 | **84.6** | 74.6 |
| RU скан (3) | 98.3 | 92.7 | 92.6 | **99.3** | 92.3 |
| RU низкое качество (3) | 88.0 | 80.6 | 81.6 | **92.5** | 83.8 |
| RU фото под углом (3) | 93.7 | 69.8 | 91.0 | **95.4** | 90.5 |
| Годовые отчёты (18) | 79.6 | 80.6 | 80.1 | **80.8** | 77.7 |
| **Всего (45)** | 82.9 | 79.9 | 80.8 | **86.5** | 80.6 |
| Цифры (`Num-F1`) | **91.4** | 85.5 | 86.4 | 91.2 | 86.2 |
| Казахские буквы | 86.1\* | 83.8 | 82.6 | **91.8** | 82.2 |
| Скорость (с/стр, M5) | **1.4** | 11.0 | 9.2 | 26.1 | 18.8 |

<sub>* По A/B-прогону с <code>min_side=2000</code>; остальные строки <code>ppocr5_cpu</code> по группам RU и годовым отчётам не изменились. Две не вошедшие группы по 3 страницы (RU оригинал и RU дефекты печати) приведены в <a href="https://github.com/SherkhanAI/parsebench/blob/main/research/bench/RESULTS_v2.md">RESULTS_v2.md</a>. Выборки RU по 3 страницы небольшие, поэтому проверяйте модели на своих документах через <code>eval run</code>.</sub>

Сводный балл каждой страницы считается по шкале от 0 до 100: `composite = 0.40 * Token-F1 + 0.35 * Num-F1 + 0.25 * (1 - NED)`, где `Num-F1` приводит числа с пробелами и бухгалтерские минусы в скобках вроде `(328 647)` к `-328647`. При подборе `parsebench recommend` сначала отсеивает пресеты, не проходящие по RAM, установленным движкам, поддержке казахского или лимиту скорости, а затем сортирует оставшиеся по их баллу на нужном типе документов (`forms`, `scanned`, `photo`, `financial` или `general` из [`doc_quality.json`](https://github.com/SherkhanAI/parsebench/blob/main/src/parsebench/data/doc_quality.json)) минус штраф за медленность: `балл − λ · log10(с/стр)`, где `λ = 8` для режима «быстро», `3` для «баланса» и `0` для «точности». На фото под углом выпрямление Quad поднимает Paddle с `69.8` (`paddle_bbox`) до `91.0` (`paddle_quad`), а на чистых сканах `ppocr5_cpu` уступает `qwen35_4b` около одного балла, работая примерно в 19 раз быстрее.

---

## Модели

Встроенные пресеты из [`src/parsebench/presets.py`](https://github.com/SherkhanAI/parsebench/blob/main/src/parsebench/presets.py) и [`MODELS.md`](https://github.com/SherkhanAI/parsebench/blob/main/MODELS.md). Для пяти моделей указана измеренная скорость на Apple M5 (`bench_v2`), для остальных — оценка из каталога (`оценка`).

| ID пресета | Что это | На чём работает | Скорость |
|---|---|---|---|
| `ppocr5_cpu` | PP-OCRv5: детектор строк + кириллический распознаватель (ONNX, 13 MB, Apache-2.0) | CPU на macOS, Linux, Windows (базовая установка, от 2 GB RAM) | 1.4 с/стр |
| `paddle_quad` | PP-DocLayoutV4 + выпрямление Quad + PaddleOCR-VL-1.8 (0.9B, 8-bit) | Apple Silicon (`[all]`: MLX + PyTorch + OpenCV, от 8 GB RAM) | 9.2 с/стр |
| `paddle_bbox` | PP-DocLayoutV4 + прямоугольные блоки + PaddleOCR-VL-1.8 (0.9B, 8-bit) | Apple Silicon (`[mlx,torch]`, от 8 GB RAM) | 11.0 с/стр |
| `paddle_whole` | PaddleOCR-VL-1.8 (0.9B, 8-bit) на целой странице без разметки | Apple Silicon (`[mlx]`, от 8 GB RAM) | ~6.5 с/стр (оценка) |
| `qwen35_4b` | Qwen3.5-4B (MLX 4-bit VLM, вся страница, `no_think=True`) | Apple Silicon (`[mlx]`, от 12 GB RAM) | 26.1 с/стр |
| `granite_500m` | IBM Granite-Docling v2 500M (MLX VLM, вся страница) | Apple Silicon (`[mlx]`, от 6 GB RAM) | 18.8 с/стр |
| `gemma4_1120` | Gemma-4-12B (MLX 4-bit VLM, `max_soft_tokens=1120`, `repetition_penalty=1.05`) | Apple Silicon (`[mlx]`, от 20 GB RAM) | ~60 с/стр (оценка) |
| `gemma4_280` | Gemma-4-12B (MLX 4-bit VLM, `max_soft_tokens=280`, базовый для A/B) | Apple Silicon (`[mlx]`, от 20 GB RAM) | ~120 с/стр (оценка) |
| `qwen35_9b` | Qwen3.5-9B | Apple Silicon (`[mlx]`, ≥16 GB RAM) | ~60 с/стр (оценка) |
| `chandra2` | Chandra OCR 2 | Apple Silicon (`[mlx]`, ≥12 GB RAM) | ~50 с/стр (оценка) |
| `ovisocr3` | OvisOCR3 | Apple Silicon (`[mlx]`, ≥8 GB RAM) | ~12 с/стр (оценка) |
| `deepseek_v41_flash`, `qwen4_max`, `gemini4_hydrogen` | OpenRouter | `[api]` + `OPENROUTER_API_KEY` | [bench_kk](https://github.com/SherkhanAI/parsebench/blob/main/research/bench_kk/RESULTS.md) |
| `openai_gpt4o_mini` | OpenAI-compatible Vision API (`gpt-4o-mini` или свой `base_url`: vLLM, OpenRouter, Ollama) | Внешний или свой сервер API (`[api]` + ключ или `base_url`) | ~4.5 с/стр (оценка) |
| `mock_fast` / `mock_loop` / `mock_cjk_leak` | Детерминированные заглушки для тестов (норма, петля повторений, утечка CJK) | Любой CPU (базовая установка, без скачивания) | ~0.1–0.3 с/стр |

Полные параметры и паспорта моделей: [`MODELS.md`](https://github.com/SherkhanAI/parsebench/blob/main/MODELS.md) или `parsebench model list --json`.

---

## Для AI-агентов

Для вызова из агента используйте команды с `--json`. В stdout идёт только JSON без баннера и ANSI-кодов, а при ошибке возвращается `{"error": {"message", "hint", "code"}}` и ненулевой код выхода.

Вместе со [`skills/parsebench/SKILL.md`](https://github.com/SherkhanAI/parsebench/blob/main/skills/parsebench/SKILL.md) и [`MODELS.md`](https://github.com/SherkhanAI/parsebench/blob/main/MODELS.md) агенты вроде **Claude Code, Antigravity, Cursor и Codex** могут проверить компьютер, передать структурированные параметры (`parsebench recommend --schema` / `--intents`), запустить оценку и экспортировать пайплайн:

```bash
parsebench doctor --json
parsebench recommend --lang kk,ru --docs financial --where local --ram 16 --json
parsebench eval run ./my_pdfs --workflow financial-ru-kk --out .parsebench --json
parsebench pipeline export .parsebench --winner --out ./ocr_service --json
parsebench mark отчёт.pdf --no-open --json      # строка 1: {"event": "ready", "url"}; строка 2: итог сохранения
```

`mark --json` — единственная потоковая команда: сразу печатает `url` для человека, а после сохранения — вторую JSON-строку (`saved`, `summary`, `marks`). Агент может и сам записать `отчёт.marks.json` по [формату выше](#3-разметка-страниц-и-областей-parsebench-mark); `eval run --json` перечисляет применённую разметку в поле `marks`.

В ответе `recommend --json` поле `recommendation.intent_sources` показывает источник каждого параметра (`flag`, `text`, `model`, `default`, `hardware`), а `clarify_ru` подсказывает, что стоит уточнить у человека перед долгим прогоном. Облако никогда не включается автоматически по тексту запроса — агент передаёт `--where cloud` только после явного согласия пользователя.

---

## Приватность

- **Документы остаются локально по умолчанию.** В интерактивной арене облачные модели отключены. Команда `parsebench recommend` не включает облако по тексту запроса — только при явном флаге `--where cloud`. Локальная модель разбора запроса (`t1_student.json`, 0.37 MB на чистом Python) работает оффлайн.
- **Скачивание весов моделей.** При первом запуске локальной модели (`ppocr5_cpu`, MLX VLM или PyTorch DLA) веса скачиваются с Hugging Face в локальный кэш (`~/.cache/huggingface/hub` или `HF_HUB_CACHE`). У `ppocr5_cpu` ревизии закреплены, а для полностью оффлайн-машин можно указать папку с ONNX-файлами через `PARSEBENCH_CPU_OCR_DIR`. Во время загрузки весов документы никуда не отправляются.
- **Внешние API.** При выборе `openai_gpt4o_mini`, пресета OpenRouter или своей конфигурации `openai_compat` изображения отправляются на заданный адрес. Проверьте его перед запуском. В режиме `--json` предупреждение не печатается. Команда `recommend --llm` с настроенным API может передать текст задачи и характеристики компьютера. Для локального подбора используйте `--where local`.
- **Страница разметки.** `parsebench mark` отдаёт страницу только на `127.0.0.1` со случайным токеном в адресе. Картинки страниц рисуются на вашем компьютере и никуда не отправляются.
- **Передача `report.html`.** HTML-отчёт открывается локально по `file://` без внешних скриптов и CDN, но содержит внутри изображения страниц, распознанный текст и доступные эталоны. Учитывайте это перед тем, как пересылать `report.html`.

---

## Частые вопросы

**У меня нет видеокарты. Программа запустится?**
Да. В базовую установку входит `ppocr5_cpu` (PP-OCRv5 на ONNX Runtime, 13 MB весов, около 0.8–0.9 GB RAM). Он работает на процессоре в macOS, Linux и Windows. Локальные VLM (`paddle_*`, `qwen35_4b`, `granite_500m`, `gemma4_*`) требуют Apple Silicon (MLX).

**Поддерживаются ли казахские буквы?**
Да. `ppocr5_cpu` (официальный кириллический словарь PaddlePaddle) и основные локальные и API-пресеты (`paddle_*`, `qwen35_4b`, `granite_500m`, `gemma4_1120`, `openai_gpt4o_mini`) поддерживают все 9 казахских букв (`ә, ғ, қ, ң, ө, ұ, ү, һ, і`). Когда в `--lang` указан `kk`, parsebench отдельно считает точность казахских букв (`diacritic_f1`) и не предлагает модели без их поддержки. На `bench_v2` результат по казахским буквам — `91.8` у `qwen35_4b` и `86.1` у `ppocr5_cpu`.

**Откуда берётся эталон, если у меня только сканы или фото с телефона?**
У PDF с чистым текстовым слоем эталон извлекается из самого файла (страницы с битой кодировкой CMap отсеиваются). Для скана или фото можно положить рядом текстовый файл с тем же именем: `чек.jpg` → `чек.txt` (или `чек.md`), для 3-й страницы PDF — `отчёт.p3.txt`. Если эталона нет, parsebench не выдумывает балл точности: он прогоняет четыре детерминированные проверки здоровья вывода (петли повторений, утечка иероглифов и низкая доля кириллицы, пустой вывод/отказ/обрезка по лимиту токенов, аномальная потеря чисел относительно других моделей) и предлагает сравнить ответы в арене или через слепое A/B-голосование в `report.html`.

**Работает ли на Windows?**
На Windows в CI проверяются юнит- и TUI-тесты, сборка и установка wheel (Python 3.11 и 3.13), базовые CLI-команды (`--version`, `--help`, `doctor`, `recommend`, UTF-8 `--json`) и полный прогон CPU OCR (`ppocr5_cpu`) на изображении PNG. Пресеты MLX доступны только на macOS Apple Silicon, системные окна Finder — только на macOS (на Windows и Linux путь вводится вручную), а конвертация HEIC использует встроенную в macOS утилиту `sips` (на Windows и Linux сохраните фото с iPhone в JPG или PNG).

**Какие форматы файлов поддерживаются?**
PDF, PNG, JPG/JPEG, WEBP, TIFF и HEIC/HEIF (на macOS через `sips`). Можно передать один файл или папку (до 500 документов). Файлы Word и Excel предварительно сохраните в PDF.

---

## Участие в разработке и лицензия

Будем рады правкам, сообщениям об ошибках и новым пресетам моделей — смотрите [`CONTRIBUTING.md`](https://github.com/SherkhanAI/parsebench/blob/main/CONTRIBUTING.md) и [`DESIGN.md`](https://github.com/SherkhanAI/parsebench/blob/main/DESIGN.md).

Лицензия Apache 2.0 — см. [`LICENSE`](https://github.com/SherkhanAI/parsebench/blob/main/LICENSE).
