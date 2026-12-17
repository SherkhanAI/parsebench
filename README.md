# `parsebench` CLI

> Terminal & agent-native CLI optimizer for **Document Parsing** (`DLA × Rectification × OCR/VLM × Vision-Token Knobs`) — built with `<noun> <verb> --json` ergonomics inspired by `higgsfield-ai/cli`.

```text
   ____   _    ____  ____  _____  ____  _____ _   _  ____ _   _   v0.4.0
  |  _ \ / \  |  _ \/ ___|| ____|| __ )| ____| \ | |/ ___| | | |
  | |_) / _ \ | |_) \___ \|  _|  |  _ \|  _| |  \| | |   | |_| |
  |  __/ ___ \|  _ < ___) | |___ | |_) | |___| |\  | |___|  _  |
  |_| /_/   \_\_| \_\____/|_____||____/|_____|_| \_|\____|_| |_|

  Подбор и A/B-тест парсинга документов  |  DLA x Выпрямление x OCR/VLM
```

Benchmark combinations on **your own private PDFs or scans** locally (Apple Silicon MLX, PyTorch DLA, OpenCV Quad Homography) or via any OpenAI-compatible Vision API (vLLM, OpenRouter, OpenAI), inspect results in a standalone single-file HTML A/B Arena (with **Blind Human Voting** for scans without Ground Truth), and export the winning production `pipeline.py` in one command.

---

## Install Globally

### Install this branch with uv

The Textual interface and local CPU engine are included. The installer uses the
public `feat/t1-intent-model` branch until these changes land on `main`.

```bash
uv tool install "git+https://github.com/SherkhanAI/parsebench.git@feat/t1-intent-model"
parsebench
```

For Apple Silicon with MLX, layout detection and the optional API adapter, use
this command instead. Use `--force` to replace an existing installation.

```bash
uv tool install --python 3.12 "parsebench[all] @ git+https://github.com/SherkhanAI/parsebench.git@feat/t1-intent-model"
```

### macOS / Linux

```bash
curl -fsSL https://raw.githubusercontent.com/SherkhanAI/parsebench/feat/t1-intent-model/install.sh | PARSEBENCH_REF=feat/t1-intent-model sh
```

### pip

```bash
python -m pip install "git+https://github.com/SherkhanAI/parsebench.git@feat/t1-intent-model"
```

---

## Quickstart

### Interactive mode

Run `parsebench` in a terminal and describe the documents in your own words.
Review the suggested pipelines, select a document, then confirm to start OCR.
To use the previous step-by-step wizard with Finder and manual configuration,
run `parsebench --classic`. Piped output and JSON commands stay non-interactive.

```bash
parsebench
parsebench --no-motion
parsebench tui ./docs
parsebench --classic
```

Or run the hardware-aware recommender directly from the CLI:

```bash
parsebench recommend "сканы счетов на казахском с телефона, быстрее 10 сек" --save parsebench.yaml
parsebench recommend "годовые финотчёты с таблицами" --ram 8 --json
```

### Command Mode (Scripts & Power Users)

```bash
# 1. Check hardware & installed backends
parsebench doctor

# 2. Browse curated workflows & model presets
parsebench workflow list
parsebench model list

# 3. Inspect & auto-sample the hardest pages from your PDFs/scans
parsebench dataset inspect ./my_pdfs --sample 6 --out .parsebench

# 4. Run combination evals (isolated subprocess per combo + atomic per-page cache)
parsebench eval run ./my_pdfs --workflow financial-ru-kk --out .parsebench --open

# 5. Export the winning combination as clean, standalone Python code
parsebench pipeline export .parsebench --winner --out ./ocr_service
```

---

### Decision models (T3: what to do with an OCR result)

`decide` turns finished eval runs into a labelled routing set (`accept / retry_other_combo / raise_tokens / human_review / unsure`) and benchmarks decision models that return a probability per option.

```bash
# Draft labels from rules (uses the reference text when there is one). Review them and set "verified": true.
parsebench decide label .parsebench -o labels_t3.jsonl

# Compare models: accuracy, macro-F1, ECE, Brier, AA Decision Score, abstention, latency, ru/kk/en slices
parsebench decide bench labels_t3.jsonl \
  -m rules \
  -m mlx:mlx-community/Qwen3.5-4B-MLX-4bit \
  -m decider:perplexity-ai/pplx-decider-flash-v1.3 \
  --abstain-below 0.7 -o bench_t3.json
```

Model specs: `rules` (reference-free baseline), `mlx:<repo>` (any causal LM via `mlx-lm`, letter-probability readout), `decider:<repo>` (native Perplexity Decider / Cloudflare Clef checkpoints via torch), `openai:<model>@<base_url>` (logprobs). Model research: `research/decision_models.md`.

## Agent-Native Mode (`--json` + `SKILL.md`)

Every command supports `--json` for deterministic machine-readable stdout (zero banner / zero ANSI escapes), paired with [`skills/parsebench/SKILL.md`](./skills/parsebench/SKILL.md) and [`MODELS.md`](./MODELS.md) so **Claude Code, Antigravity, Cursor, and Codex** can orchestrate `parsebench` directly:

```bash
parsebench doctor --json
parsebench workflow get financial-ru-kk --json
parsebench eval run ./my_pdfs --workflow dry-run --json
parsebench pipeline export .parsebench --winner --out ./ocr_service --json
```

---

## Why `parsebench`?
- **Global leaderboards lie on real enterprise docs:** e.g. `TeleOCR` (`96.87` on OmniDocBench v1.6) drops to `26.0` (`0.2%` Kazakh glyphs) on Cyrillic financial reports.
- **Hidden config knobs swing quality by +60 pts:** `Gemma-4-12B` jumps from `20.4 → 80.1` (`2.4×` faster) from one flag (`max_soft_tokens=1120`).
- **Combinations beat raw model size:** `PP-DocLayoutV4 (Quad)` + `PaddleOCR-VL-1.8 (0.9B)` ties 4B VLMs and beats 12B VLMs at **8× the speed** with native bounding boxes.
- **Works even on scans with NO Ground Truth:** 4 deterministic zero-label health checks (`zlib` + 4-gram loop detector, script/CJK leakage detector, ink-to-chars + truncation, cross-combo consensus anomalies) + **Blind Human A/B Arena** inside `report.html`.

## License

Apache-2.0 — see [LICENSE](./LICENSE).


## Эталон для сканов и фото

Точность считается только там, где известен правильный текст страницы:
- **PDF с текстовым слоем**: эталон берётся из самого PDF.
- **Скан или фото**: положите рядом текстовый файл с тем же именем, и он станет эталоном:
  - `чек.jpg` → `чек.txt` (или `чек.md`);
  - `отчёт.pdf`, страница 3 → `отчёт.p3.txt`.

Без эталона модели сравниваются только по здоровью вывода (петли, мусор, чужие алфавиты), и parsebench прямо пишет об этом в итоге.
Поддерживаются PDF, PNG, JPG, WEBP, TIFF и HEIC (фото iPhone, конвертируется встроенной в macOS утилитой `sips`).
Путь можно перетащить в окно терминала: кавычки и `\ ` разбираются.


## CPU-движок для любого компьютера (`ppocr5_cpu`)

PP-OCRv5 (детектор строк + кириллический распознаватель) на ONNX Runtime: Windows, Linux, macOS, без GPU и без PyTorch.
Веса — официальные ONNX от PaddlePaddle (Apache-2.0, ревизии закреплены), 13 MB, скачиваются при первом запуске.
Словарь включает все 9 казахских букв.

Замер на 8 страницах RU/KK с эталонами (`doc-parsing/demo/bench_ab`: инфографика, финтаблицы, 4 колонки, фото с перекосом),
Apple M5, все модели через `parsebench eval run` с одним оценщиком:

| Пресет | Итог | Цифры | Каз. буквы | с/стр | RAM |
|---|---|---|---|---|---|
| `qwen35_4b` (MLX) | 87.8 | 96.5 | 96.6 | 26.7 | 4.4 GB |
| `paddle_bbox` (MLX + DLA) | 85.2 | 96.2 | 92.2 | 7.5 | 2.0 GB |
| `ppocr5_cpu` (CPU, любая ОС) | 84.4 | 97.7 | 98.8 | 1.3 | 0.9 GB |
| `paddle_quad` (MLX + DLA + Quad) | 84.4 | 95.5 | 87.8 | 7.4 | 2.0 GB |
| `granite_500m` (MLX) | 79.8 | 85.4 | 93.4 | 13.1 | — |

Слабое место — порядок чтения таблиц и многоколоночных страниц (1−NED). Пиковая память ~0.9 GB.


## Автодополнение и вывод без цвета

```bash
parsebench --install-completion        # Tab дополняет команды, --combos, --workflow, --lang
parsebench eval run docs/ -c ppocr5_cpu,pa<Tab>   # → paddle_bbox / paddle_quad / paddle_whole
parsebench --no-color eval run docs/   # или NO_COLOR=1 — для логов и CI
```

Правила оформления CLI — в [DESIGN.md](DESIGN.md).

## Подбор по описанию задачи и интерактивная арена OCR

Из корня репозитория можно запустить арену в отдельном окружении с Textual.

```bash
uv run --locked --no-editable parsebench
uv run --locked --no-editable parsebench tui ./docs
uv run --locked --no-editable parsebench tui .parsebench
```

Для установки из исходников через pip используйте `python -m pip install .`.
На Apple Silicon для сравнения с MLX и PP-DocLayoutV4 установите `".[mlx,torch]"`.
Команда `parsebench` открывает Textual. Классический мастер доступен через `parsebench --classic`.

**Выберите ответы или опишите задачу.** Нажмите Ctrl+P или кликните «Выбрать ответы».
Укажите язык, тип документа и приоритет. Стрелки переключают варианты, Enter
подтверждает, Esc возвращает на шаг назад. В плане клавиша P снова откроет вопросы.

**Свободный ввод.** Например, «Сканы на русском и казахском, качество важнее скорости».
Tab подставляет следующий пример. Локальная модель T1 и правила разбирают запрос.
По параметрам задачи и профилю компьютера арена предлагает до трёх локальных
вариантов. Оценки времени и памяти взяты из каталога. Схема показывает этапы
выделенной модели. При первом подборе Tab сразу открывает план.
Анимацию можно отключить через `parsebench --no-motion` или
`PARSEBENCH_REDUCE_MOTION=1`. Время и число готовых страниц останутся видны.

**Проверьте план.** Стрелки ↑ ↓ меняют схему, E возвращает к описанию, пробел
включает и выключает модель. Клавиши `+` и `-` задают размер выборки от 1 до 16 страниц.
Enter открывает выбор документа, ещё одно подтверждение запускает проверку.
При запуске учитываются языки, DPI, лимит времени и порог Num-F1 из плана.
Для порога Num-F1 нужен эталон. Без него модель не сможет пройти это ограничение.

**Можно начать с файла.** На Mac нажмите Ctrl+O для системного выбора документа.
В плане нажмите O. Для выбора папки на Mac используйте Ctrl+L, затем Ctrl+F.
Можно перетащить документ в поле, вставить путь через Ctrl+L или передать его
в командной строке. Без описания используются RU и KK и выборка до трёх страниц.
Для одного PDF нажмите A на экране подтверждения, чтобы распознать все страницы
(`parsebench eval run файл.pdf --pages all`). Повторное нажатие A вернёт выборку.
Новый прогон создаётся в `.parsebench/arena-*`. При первом использовании могут
скачаться веса. Облачные OCR-сервисы в этом режиме отключены.

**Просмотр.** Передайте папку с `manifest.json` и `combos.json` от `eval run`.
Арена обновляет данные каждые две секунды и не записывает файлы в открытый прогон.
До появления итогового `run.json` и всех результатов статус остаётся предварительным.
Без эталона доступна диагностика Health. Точность в этом случае неизвестна.

| Клавиши | Действие |
|---|---|
| ↑ ↓ | Выбрать модель |
| ← → | Перейти к соседней странице |
| W | Найти страницу с минимальным сводным баллом у выбранной модели |
| S | Переключить таблицу между средними значениями и текущей страницей |
| Enter | Открыть эталон и распознанный текст рядом |
| Ctrl+S | Сохранить ответ выделенной модели за текущую страницу или за все обработанные страницы в TXT, Markdown или JSON |
| Пробел | Взять ответ выделенной модели на текущей странице в собранный документ. Повторное нажатие возвращает автовыбор |
| H | Открыть локальный HTML на текущей странице. Если моделей несколько, выбрать вторую для сравнения |
| F | Открыть папку прогона |
| Esc | Вернуться |
| Q | Выйти. Для остановки своего активного прогона требуется повторное нажатие |

**Собранный документ.** Если моделей несколько, Ctrl+S предлагает собрать один файл из разных ответов.
Для каждой страницы берётся модель, выбранная пробелом. Для остальных страниц с эталоном выбирается лучший балл на странице.
Без эталона используется лидер прогона: Health не показывает точность и не подходит для выбора.
В Markdown у заголовка страницы указана модель. В JSON модель записана для каждой страницы.

В HTML кнопка «Скачать TXT» сохраняет текст одной страницы выбранной модели.
Сам отчёт содержит изображения документов, распознанный текст и доступные эталоны.
Учитывайте это, если собираетесь поделиться HTML-файлом.

## Как рекомендатель выбирает модели

Порядок моделей — по измеренному качеству на похожих документах (bench_v2, 45 стр. RU/KK, `src/parsebench/data/doc_quality.json`)
минус штраф за медленность: `балл − λ·log10(с/стр)`, λ = 8 при «быстро», 3 при «баланс», 0 при «точность».
Тип документов берётся из `--docs` (`forms`, `scanned`, `photo`, `financial`, `general`) или из текста запроса
(«справки», «фото с телефона», «скан», «отчёт»). Балл показывается в таблице рекомендаций и в JSON (`bench_score`).

| Тип | CPU | Paddle BBox | Paddle Quad | Qwen3.5-4B | Granite 500M |
|---|---|---|---|---|---|
| справки, бланки, договоры (15) | 82.0 | 79.6 | 78.5 | **87.6** | 79.6 |
| сканы, плохие копии (9) | 87.2 | 82.1 | 82.7 | **93.2** | 84.6 |
| фото с телефона (4) | 91.9 | 72.0 | 88.0 | **92.2** | 89.7 |
| финотчёты (17) | 79.2 | **80.7** | 80.2 | 80.6 | 77.1 |
| с/стр (M5) | **1.4** | 11 | 9 | 26 | 19 |

Обновить таблицу после нового прогона: `python research/bench/make_quality_table.py <out> research/bench/v2_data`.
