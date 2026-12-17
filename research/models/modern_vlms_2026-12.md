# Какие крупные VLM для разбора документов добавить в `parsebench` (снимок 17.12.2026)

> **Проверка (Claude, 2026-12-17).** Все HF-репозитории ниже проверены через `hf models info` (существуют, не gated). У каждого MLX-репо проверены размер safetensors в `main` и `config.json` (тип модели, квантизация). Цены взяты из `https://openrouter.ai/api/v1/models` (17.12.2026).
> **Пометки у чисел:** **[off]** — официальный лидерборд, число видел сам по ссылке. **[card]** — карточка автора модели (самоотчёт). **[3p]** — локальный прогон другого вендора (Baidu, картинки в карточке PaddleOCR-VL-1.8). **[est]** — наша оценка, не проверена. Скорости и RAM на M5 — везде **[est]**.
> Машиночитаемый реестр: [`candidates.json`](./candidates.json) (20 записей, у каждого числа есть `status` и `source_url`).

## 0. Главное

1. **Версия OmniDocBench.** В журнале README последней указана **v1.7** (30.04.2026). Сама таблица end-to-end подписана `v1.6_full`; последние строки добавлены 17.12.2026. Числа v1.5 с этой таблицей **не сравнимы**.
2. **Верх OmniDocBench занимают модели около 1B.** Наш `PaddleOCR-VL-1.8` там **3-й (97.43)** [off]. Лучшие универсальные VLM набирают 92–95: Gemini 3 Pro 92.91 [off], Qwen3.8-Max 94.82 [3p]. Значит, «крупнее» на этом бенче не означает «лучше».
3. **В OmniDocBench нет кириллицы** (только zh/en). На нашем bench_v2 PaddleOCR-VL-1.8 (79.9–80.8) проиграл Qwen3.5-4B (86.5). Поэтому сигнал по ru/kk берём из двух источников. Первый — **MDPBench** (17 языков, есть колонка RU; официальный лидерборд обновлён 17.12.2026). Второй — 90-языковой бенч Datalab, единственный публичный, где есть **kk**.
4. **Часть топ-10 OmniDocBench проваливается на нелатинице.** TeleOCR и OXR-1.0 дают non-Latin 37.5 и 43.3 [3p]. Ki-OCR и Lingee-OCR — дообучения OXR-1.0 (это видно по тегам `base_model`). Эти модели не берём.
5. **Пять кандидатов на архитектуре `qwen3_5` запускаются нашим адаптером `mlx_vlm` без нового кода**, так же как `qwen35_4b`: Chandra OCR 2, OvisOCR3, PepperOCR-VL, Qwen3.5-9B, Qwen3.8-27B. На M5 с 24 GB удобный потолок — около 10 GB весов. Модели 27B, 31B и 35B-A3B в 4 бит весят 16–32 GB, поэтому для нас это только хостинг.

## 1. Сравнение с текущими моделями

| | OmniDocBench | MDPBench RU [off] | наш bench_v2 (всего / KZ) |
|---|---|---|---|
| `paddle_*` = PaddleOCR-VL-1.8 | 97.43 [off] | **89.9** | 79.9–80.8 / 77.5–78.9 |
| `qwen35_4b` = Qwen3.5-4B | 86.2 (v1.5) [card] | 54.7 (у 9B-собрата) | **86.5 / 84.6** |

Вывод: публичные бенчи ставят модели по разбору структуры (таблицы, формулы, порядок чтения). Наш composite сильнее штрафует за потерю казахских букв и цифр. Поэтому места моделей на бенчах и у нас расходятся. Решение принимает только наш прогон.

## 2. Ранжированный шортлист (открытые веса)

ODB = OmniDocBench: Overall / Text Edit / Table TEDS / Reading-order Edit. RAM — это веса плюс около 1.3 GB накладных (так у `qwen35_4b`) [est].

| # | Модель (HF) | Парам. | Лицензия | MLX на Hub (квант, веса) | RAM 4/8 бит | ODB | Кириллица | Как запускать |
|---|---|---|---|---|---|---|---|---|
| 1 | `datalab-to/chandra-ocr-2` | 5.3B | Modified OpenRAIL-M: бесплатно для исследований и компаний, у которых и выручка, и финансирование меньше $2M; иначе нужна коммерческая лицензия | `mlx-community/chandra-ocr-2-oQ8` (8 бит, 5.14 GB); `1qh/chandra-ocr-2-4bit-mlx` (3.03 GB) | 4.5 / 6.5 | нет данных (olmOCR-bench 85.8 [card]) | **kk 80.5%**, ru 85.5%, uk 91.0% против Gemini 2.5 Flash kk 77.2% [card, FULL_BENCHMARKS]; MDPBench RU 74.0 [off] | `mlx_vlm`, ~40–60 с/стр [est] |
| 2 | `ATH-MaaS/OvisOCR3` | 0.85B | Apache-2.0 (основа Qwen3.5-0.8B) | `fwgpiyawudk/OvisOCR3-mlx-8bit` (8 бит, 1.01 GB, сторонняя) или своя конвертация | 2.0 / 2.3 | **96.69** / 0.0258 / 94.99 / 0.1133 [off] | MDPBench **RU 88.3**, overall 88.8 [off]; по kk данных нет | `mlx_vlm`, ~8–15 с/стр [est] |
| 3 | `Qwen/Qwen3.5-9B` | 9.65B | Apache-2.0 | `mlx-community/Qwen3.5-9B-MLX-4bit` (5.95 GB); `…-MLX-8bit` (10.43 GB) | 7.3 / 11.8 | 87.7 (v1.5) против 86.2 у 4B [card]; CC-OCR 79.3 против 76.7 [card] | MDPBench RU 54.7 [off]; 4B-собрат — лучший на нашем KZ | `mlx_vlm`, ~50–70 с/стр в 4 бит [est] |
| 4 | `Qwen/Qwen3.8-27B` | 27.8B | Apache-2.0 | `mlx-community/Qwen3.8-27B-4bit` (16.05 GB — на 24 GB впритык) | 17.5 / — | 91.1 (v1.5) [card] | прямых данных нет; в семействе Qwen3.8-Flash-Next RU 77.6, Qwen3.5-397B RU 80.2 [off] | `openai_compat` через OpenRouter `qwen/qwen3.8-27b`, ~$2.30 / 1k стр |
| 5 | `sionic-ai/PepperOCR-VL` | 4.54B | **AGPL-3.0** (основа Qwen3.5-4B, Apache) | нет; конвертировать: `mlx_vlm.convert … -q --q-bits 8` | 4.4 / 6.2 | нет данных | MDPBench **RU 83.8**, overall 82.3 [off] — дообучение нашего победителя | `mlx_vlm` после конвертации |
| 6 | `Uzhi-AI/Uzhi-OCR-Luma-3.1` | 0.85B | Apache-2.0 (основа OvisOCR3) | нет (есть GGUF) | — / 2.3 | **97.52** / 0.0231 / 96.07 / 0.1074 [off], место №1 | нет; в карточке языки en и zh. Своё №1 модель получила со своим «1.5-stage» конвейером | пресет OvisOCR3 с другим `model_id` |
| 7 | `zenosai/MonkeyOCRv2-B-Parsing` | 0.88B | Apache-2.0 | нет (свой код, `trust_remote_code`) | — | 91.80 / 0.0636 / 88.26 / 0.1337 [off] (строка «MonkeyOCR V2») | MDPBench RU 80.1 [off] | только vLLM на GPU + `openai_compat` |
| 8 | `dots-studio/dots.mocr` | 3.04B | MIT | `mlx-community/dots.mocr-8bit` (4.41 GB) / `-4bit` (3.52 GB) | 4.8 / 5.7 | в карточке только часть метрик v1.5 | MDPBench RU 71.2 [off] | `mlx_vlm` |

**Пока не берём.**
- `baidu/Qianfan-OCR` (4.7B, Apache): ODB 93.90 [off]. В карточке заявлено «192 языка, включая кириллицу», но числа по RU нет. Архитектура своя (`qianfan_ocr`), загрузится ли MLX-конвертация — не проверено.
- `google/gemma-4-26B-A4B-it`: QAT 4 бит = 15.6 GB, впритык на 24 GB. По OCR в карточке есть только средний edit distance на ODB v1.5 — 0.149.
- `tencent/Youtu-Parsing-Omni`: ODB 97.11 и лучший Table TEDS 97.13 [off]. Но лицензия запрещает использование в ЕС, архитектура своя, данных по кириллице нет.
- `sionic-ai/Wasabi-30B`: **№1 по RU на MDPBench — 92.3** [off]. Но лицензия AGPL, архитектура `muse_glimmer` требует собирать vLLM из исходников, MLX нет. Следим за проектом.
- `Qwen/Qwen4-35B-A3B` (вышла 03.12.2026): с n-gram-эмбеддингами весит 56.8B, MLX 4 бит = 32 GB. Цифр по OCR в тексте карточки нет (они только на картинке). Самый дешёвый хостинг: $0.26 за 1k стр. [est]
- TeleOCR, OXR-1.0, Ki-OCR, Lingee-OCR — проваливаются на нелатинице (см. §0). GLM-OCR и MinerU2.5-Pro слабы на RU: 64.2 и 62.6 [off].

## 3. Дешёвые сильные хостинговые VLM (эталон или учитель)

Допущение для цены [est]: 1.5k входных и 1.5k выходных токенов на страницу, reasoning выключен. Цены за 1M токенов взяты с OpenRouter и проверены.

| Модель (id на OpenRouter) | $ вход/выход за 1M | ≈ $ за 1k стр. | ODB v1.6 | Кириллица | Примечание |
|---|---|---|---|---|---|
| `google/gemini-3-flash-preview` | 0.50 / 3.00 (batch 0.25 / 1.50) | **5.25** (batch 2.63) | 92.62 / 0.066 / 89.29 / 0.172 [off] | у Flash RU-данных нет | единственный «Flash-класс» с официальной цифрой ODB |
| `qwen/qwen3.8-27b` | 0.035 / 1.50 | **2.30** | 91.1 (v1.5) [card] | см. §2 #4 | открытые веса Apache: позже можно поднять у себя |
| `qwen/qwen3.5-397b-a17b` | 0.45 / 3.00 | 5.2 | нет данных | MDPBench **RU 80.2** [off] | открытые веса Apache |
| `qwen/qwen3.8-max-0902` | 2.00 / 6.00 (batch 1.15 / 3.45) | 12 (batch **6.9**) | 94.82 / 0.0394 / 92.71 / 0.1353 [3p] | MDPBench 85.43, non-Latin 81.93 [3p] | лучший общий ODB в прогоне Baidu |
| `google/gemini-3.1-pro-preview` | 2.00 / 12.00 (batch 1.00 / 6.00) | 21 (batch 10.5) + thinking | у Gemini 3 Pro: 92.91 / 0.064 / 89.15 / 0.165 [off] | у Gemini 3 Pro **RU 84.9** [off] — лучший RU среди общих VLM | для 3.1 Pro отдельных цифр нет |

Избегать.
- `z-ai/glm-5.3-flash`: стоит всего $0.47 за 1k стр., но на MDPBench набирает 36.5, non-Latin 18.1 [3p].
- Mistral OCR 4/4.1: $4 за 1k стр., batch $2 (по mistral.ai/pricing). RU всего 70.6 [off].
- GPT-5.2: ODB 86.59, RU 60.7 [off].

Не проверены на OCR, хотя дёшевы ($0.90 за 1k стр. [est]): `openai/gpt-6-luna`, `anthropic/claude-haiku-5.5`. Дорогой эталон: `google/gemini-4-argon` ($4/$20 за 1M, около $36 за 1k стр.). В прогоне Baidu у него лучший non-Latin MDPBench среди общих моделей — 88.62 [3p].

Для сравнения — Datalab API (хостинг Chandra): $1.33, $4 и $10 за 1k стр. на тарифах fast, balanced и accurate.

## 4. Что добавить следующим (пресеты для `BUILTIN_PRESETS`)

Сначала гоняем на текущих 45 страницах bench_v2 те же группы, что и раньше. Казахские буквы и Num-F1 смотрим отдельно.

```python
OVIS_MD_PROMPT = (  # дословно из ATH-MaaS/OvisOCR3/prompts/document_markdown.txt
    "Extract all readable content from the image in natural human reading order and output the result as a "
    "single Markdown document. For charts or images, represent them using an HTML image tag: "
    '<img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding '
    "box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. "
    "Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing."
)
CHANDRA_OCR_PROMPT = ...  # дословно OCR_PROMPT из github.com/datalab-to/chandra/blob/master/chandra/prompts.py

"chandra2": ComboSpec(id="chandra2", label="Chandra OCR 2 (5.3B, MLX 8-bit)", dla="none", rectify="none",
    adapter="mlx_vlm", model_id="mlx-community/chandra-ocr-2-oQ8",
    knobs={"max_side": 1600, "max_tokens": 4096, "prompt": CHANDRA_OCR_PROMPT, "no_think": True}),
"ovisocr3": ComboSpec(id="ovisocr3", label="OvisOCR3 (0.85B, MLX 8-bit)", dla="none", rectify="none",
    adapter="mlx_vlm", model_id="fwgpiyawudk/OvisOCR3-mlx-8bit",   # лучше своя конвертация, см. ниже
    knobs={"max_side": 1800, "max_tokens": 4096, "prompt": OVIS_MD_PROMPT, "no_think": True}),
"qwen35_9b": ComboSpec(id="qwen35_9b", label="Qwen3.5-9B (MLX 4-bit)", dla="none", rectify="none",
    adapter="mlx_vlm", model_id="mlx-community/Qwen3.5-9B-MLX-4bit",
    knobs={"max_side": 1450, "max_tokens": 2600, "prompt": GENERAL_PROMPT, "no_think": True}),  # те же ручки, что у qwen35_4b
"qwen38_27b_or": ComboSpec(id="qwen38_27b_or", label="Qwen3.8-27B (OpenRouter)", dla="none", rectify="none",
    adapter="openai_compat", model_id="qwen/qwen3.8-27b", base_url="https://openrouter.ai/api/v1",
    api_key_env="OPENROUTER_API_KEY",
    knobs={"max_side": 1600, "max_tokens": 3000, "prompt": GENERAL_PROMPT,
           "extra_body": {"reasoning": {"enabled": False}}}),
```

Заметки к пресетам.
- **Chandra и OvisOCR3 отдают HTML-таблицы.** `metrics.py` уже вырезает теги (`re.sub(r"<[^>]+>", " ", s)`), так что баллы будут сопоставимы. `max_side`/`max_tokens` выбраны по их коду: у Chandra `MIN_IMAGE_DIM=1536`, `MAX_OUTPUT_TOKENS=12384`; у OvisOCR3 `max_pixels=2880²`, `max_tokens=16384`. Ограничение 4096 токенов нужно проверить по флагу `truncated`.
- **OvisOCR3 лучше конвертировать самим, а не брать стороннюю MLX-сборку.** Команда: `python -m mlx_vlm.convert --hf-path ATH-MaaS/OvisOCR3 -q --q-bits 8 --mlx-path ~/models/OvisOCR3-mlx-8bit`. Тот же пресет с `Uzhi-AI/Uzhi-OCR-Luma-3.1` (тоже после конвертации) почти ничего не стоит как дополнительный A/B. Для Chandra есть 4-битная сборка `1qh/chandra-ocr-2-4bit-mlx`, если 8 бит окажется медленным.
- **Нужна небольшая правка кода** (я её не делал). `OpenAICompatReader` пока не передаёт ручку `extra_body` и держит таймаут 120 с. Без правки Qwen3.8 и Gemini включат reasoning по умолчанию: это лишние выходные токены, деньги и риск обрезки.
- **`MODEL_META` [est].**

  | пресет | min_ram_gb | est_ram_gb | download_gb | est_sec_page | kk |
  |---|---|---|---|---|---|
  | `chandra2` | 12 | 6.5 | 5.1 | 50 | True |
  | `ovisocr3` | 8 | 2.3 | 1.0 | 12 | не проверено |
  | `qwen35_9b` | 16 | 7.3 | 6.0 | 60 | True |

  Хостинговый `qwen38_27b_or` = `requires_local_mlx: False`. Его можно отправлять только для страниц, которые разрешено выносить наружу.
- **Опционально пятым — `PepperOCR-VL`.** Это та же база, что у нашего победителя, плюс OCR-дообучение (RU 83.8 [off]). Он отвечает на вопрос «помогает ли OCR-тюнинг на ru/kk». Перед этим нужно согласовать AGPL с юристами.

## 5. Учитель для эталонной разметки: Gemini 3.x Pro

**Выбор: `google/gemini-3.1-pro-preview` (OpenRouter, `openai_compat`).** Ручки: `max_side` 2000, `max_tokens` 8000, `reasoning.effort=low`, таймаут ≥ 300 с.

Почему. Поколение Gemini 3 Pro — единственная frontier-модель с официальными цифрами одновременно по OmniDocBench (92.91) и по русскому (MDPBench RU 84.9, лучший результат среди общих VLM). Семейство Gemini лидирует по нелатинице и в прогоне Baidu: у Gemini 4 Argon 88.62.

Стоимость: около $21 за 1k стр., в batch около $10.5, плюс thinking. Весь bench_v2 из 45 страниц обойдётся меньше чем в $2.

Протокол.
1. Второй голос — `qwen/qwen3.8-max-0902` в batch (около $6.9 за 1k стр.).
2. Где модели расходятся в числах или казахских буквах, страница идёт на ручную сверку. Спорные страницы дополнительно прогоняем через `google/gemini-4-argon`.
3. **Все KZ-страницы сверять вручную.** Публичного балла по казахскому нет ни у одной хостинговой модели. Единственная цифра — Gemini 2.5 Flash kk 77.2% в бенче Datalab.

## 6. Риски

- **Лицензии для банка.** Чистые: Apache и MIT (OvisOCR3, Qwen, MonkeyOCRv2, dots). С ограничениями:
  - Chandra: бесплатна только при выручке и финансировании меньше $2M;
  - PepperOCR-VL и Wasabi: AGPL;
  - Youtu-Parsing-Omni: запрет на использование в ЕС.
  Для бенчмарка этого хватает, для прода — нет.
- **MLX-конвертации мелких авторов** (`fwgpiyawudk`, `1qh` и т.п.) у источника не проверены. Надёжнее конвертировать самим или брать `mlx-community` / `lmstudio-community`.
- **Хостинг выносит документы за периметр.** Использовать только для публичных годовых отчётов и бенч-страниц.
- **Цифры по Paddle-1.8 в нашем bench_v2 и на MDPBench сильно расходятся** (79.9 против 89.9). Возможно, дело в обвязке DLA/промпта у нас, а не в модели — стоит проверить до выводов.
- **«Kazakh» в CMLOCRBench у PaddleOCR-VL-1.8 — это казахский как язык нацменьшинства КНР.** По всей видимости, он записан арабской графикой (это наш вывод). Для кириллического kk это не доказательство.
- **Побочная находка (не VLM):** `metrika-labs/PP-OCRv6_medium_rec_cyrillic_onnx` (Apache-2.0, теги `ru`/`kk`). На ru-ocr-benchmark-hard у неё 1-NED 0.974 против 0.841 у PP-OCRv5 Cyrillic (самоотчёт создателя бенча). Это кандидат на замену модели в `ppocr5_cpu`.

## Источники

- OmniDocBench (лидерборд и журнал версий): https://github.com/opendatalab/OmniDocBench
- MDPBench, официальный лидерборд: https://huggingface.co/spaces/Delores-Lin/MDPBench-leaderboard (`leaderboard.json`, updated 2026-12-17)
- Карточка MDPBench: https://huggingface.co/datasets/Delores-Lin/MDPBench
- Прогоны Baidu [3p]: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8 (картинки `omnidocbench_v1.6.png`, `mdpbench.png`)
- Chandra 2: https://huggingface.co/datalab-to/chandra-ocr-2 · https://github.com/datalab-to/chandra/blob/master/FULL_BENCHMARKS.md · https://github.com/datalab-to/chandra/blob/master/chandra/prompts.py
- Карточки моделей:
  - https://huggingface.co/ATH-MaaS/OvisOCR3
  - https://huggingface.co/Uzhi-AI/Uzhi-OCR-Luma-3.1
  - https://huggingface.co/sionic-ai/PepperOCR-VL
  - https://huggingface.co/sionic-ai/Wasabi-30B
  - https://huggingface.co/zenosai/MonkeyOCRv2-B-Parsing
  - https://huggingface.co/baidu/Qianfan-OCR
  - https://huggingface.co/Qwen/Qwen3.5-9B
  - https://huggingface.co/Qwen/Qwen3.8-27B
  - https://huggingface.co/Qwen/Qwen3.6-35B-A3B
  - https://huggingface.co/Qwen/Qwen4-35B-A3B
  - https://huggingface.co/google/gemma-4-26B-A4B-it
  - https://huggingface.co/tencent/Youtu-Parsing-Omni
- Цены: https://openrouter.ai/api/v1/models · https://mistral.ai/pricing/api/ · https://www.datalab.to/pricing
- RU OCR CPU: https://huggingface.co/datasets/metrika-labs/ru-ocr-benchmark-hard
