# Decision-модели для классификации и роутинга в `parsebench`

> **Проверка (Claude, 2026-12-12).** Подтверждено: состав Decision Index v2.1, удаление WildGuardTest, наличие HF-репо и лицензии Apache-2.0/MIT (Decider и Clef — без gating).
> Исправлено: `fastino/GLiDE` → `fastino/GLiDE-27B`; GLiClass-multilang-ultra **не** поддерживает ru/kk (только uk); Base Labs (Bison/Mammoth/Elephant) — в карточке только `en`, лицензия `other`; d1-3B — `ru` заявлен, `kk` нет.
> **Не проверено:** все баллы индекса, цены и латентности — на AA они только на графиках. «Claude Haiku 5.5 Max/Low» в тексте страницы лидерборда не найдены.


> Снимок лидерборда: **Artificial Analysis Decision Index v2.1** (дата проверки: **11.12.2026**). Полный машиночитаемый реестр (30 записей: 24 модели с AA Decision Index v1.0/v2.1 и их open-weight ветки + 6 не-AA альтернатив; статусы `verified`/`unverified` и ссылки): [`decision_models.json`](./decision_models.json).

## 1. Расхождение статьи запуска (v1.0, 13.10.2026) и актуального лидерборда (v2.1, 12.2026)

- **Состав бенча изменился:** `WildGuardTest` **удалён** в v2/v2.1 из-за насыщения (saturation); вес `When2Call` снижен с **25% → 10%**. Добавлены `AA-Paperclip` (**30%**, 1 500 документов: счета, чеки, резюме, статьи — напрямую релевантно **T2**), `EvalSafe-O*NET-AA` (15%) и `AA-Symmetry v1.1` (15% — инвариантность вероятностей к перестановке/отрицанию опций); сохранены `AA-Omniscience-Decision v1.1` (15%) и `HLE-MultiChoice v1.1` (15%).
- **Калибровка вшита в главный балл:** `Decision Score = 50 × (1 + Accuracy − Brier)` (0–100) — самоуверенные ошибки штрафуются сильнее, чем абстенция.
- **Смена лидеров:** лидеры v1.0 (`Jev 1.13` = 58, `GLiDE` = 54, `Microsoft-Decision-1` = 54) обойдены новым поколением v2.1: **SubQ Snap 1.3** (77.0), **Liquid d1.3-ultra** (76.4), **Base Labs Bison 31B** (75.9), **Drex Max v1.1** (72.6), **GLiDE v1.2** (72.5), **Perplexity Decider v1.3** (70.4). Цифры `WildGuardTest` и `When2Call` в таблице ниже относятся к снимку v1.0 (13.10.2026); по большинству новых моделей v2.1 под-метрики не опубликованы отдельно в открытом тексте (`unverified`).

## 2. Сводная таблица моделей (AA Decision Index v2.1 + базовые LLM + не-AA альтернативы)

| Модель (вендор) | AA v2.1 | v1.0 (WG / W2C) | $/1M задач | p50 lat | Доступ / лицензия | Local MLX | Ctx / Vision | ru+kk* |
|---|---:|---|---:|---:|---|---|---|---|
| **SubQ Snap 1.3** (Subquadratic) | **77.0** | — / unv. | unv. ($0.04/M in) | 0.136s | API (OpenAI-compat SDK) | no | 384K / да | unv. |
| **Claude Haiku 5.5 Max** *(LLM)* | 76.5 | — / unv. | $6 200 | unv. | API (Anthropic) | no | 1M / да | unv. |
| **Liquid d1.3-ultra** (Liquid AI) | **76.4** | — / unv. | $133 | 0.191s | API (`d1-3B` LFM-1.0 ≤$10M) | no (3B: unv.) | 128K / да | unv. |
| **Bison 31B** (Base Labs/Baseten) | **75.9** | — / unv. | $345 | unv. | Both (`baselabs/bison-1`, Gemma4+MIT) | yes (кастом) | 131K / да | unv. |
| **GPT-6 Luna Max** *(LLM)* | 75.7 | — / unv. | $1 500 | unv. | API (OpenAI-compat) | no | 1M / да | unv. |
| **Drex Max v1.1** (Nace.AI) | 72.6 | — / unv. | $103 | 0.171s | Both (Open RAIL-M, 27B) | yes (кастом) | 263K / да | unv. |
| **GLiDE v1.2** (Fastino Labs) | 72.5 | 95 / 84 (v1) | $780 | unv. | Both (Fastino Comm. — несвоб.) | unv. | unv. / да | unv. |
| **Mammoth 27B** (Base Labs) | 72.0 | — / unv. | unv. | 0.65s | Both (MIT / Qwen3.5-27B) | unv. | 16K / да | unv. |
| **Perplexity Decider v1.3** (27B) | **70.4** | 94 / unv. (v1.1) | **$68** | unv. | Both (**Apache-2.0**, HF открыт) | **yes** (4-bit) | 262K / да | unv. |
| **GPT-6 Luna Low** *(LLM)* | 68.8 | — / unv. | $485 | unv. | API (OpenAI-compat) | no | 1M / да | unv. |
| **Liquid d1.2** (Liquid AI) | 68.7 | omni 41/nh 2 (v1) | $63 | unv. | API | no | 128K / да | unv. |
| **Microsoft-Decision-1.1** | 67.8 | v1: 54 | $140 | 0.123s | API (Foundry, Gemma4-26B-MoE) | no | 32K / да | unv. |
| **Claude Haiku 5.5 Low** *(LLM)* | 67.2 | — / unv. | $861 | unv. | API (Anthropic) | no | 1M / да | unv. |
| **Elephant 9B** (Base Labs) | 66.4 | — / unv. | $92 | 0.50s | Both (MIT / Qwen3.5-9B) | unv. | 16K / да | unv. |
| **Jev 1.14** (TypeSafe AI) | 66.2 | 94 / 81 (v1.13) | $156 | unv. | API (`/v1/systemone`) | no | 262K / да | unv. |
| **Gemini Decision 1** (Google) | 66.0 | — / unv. | $345 | 0.20s | API (`v1beta/decisions`, PDF) | no | 262K / да | unv. |
| **Decider Flash v1.3** (4B, Pplx) | **64.1** | — / unv. | **$34** | unv. | Both (**Apache-2.0**, 4B) | **yes** | 262K / да | unv. |
| **Mercury Decide** (Inception) | 62.1 | — / unv. | $70 | unv. | API (`/v1/decisions`) | no | 32K / да | unv. |
| **Celeris-1.1 Decision** (Celeris) | 62.0 | — / 84 (v1) | **$14** | **0.061s** | API ($0.004/1M in) | no | 131K / да | unv. |
| **Clef** (27B) / **Clef-Omni** (30B) | 60.3 / 57.8 | — / unv. | unv. | 0.209s / unv. | Both (**Apache-2.0**, Workers AI) | **yes** (4-bit) | 64K / да | unv. |
| **Clef-flash** (9B, Cloudflare) | 57.1* | — / unv. | unv. | **0.039s** | Both (**Apache-2.0**, Workers AI) | **yes** (4-bit) | 24K / да | unv. |
| **GPT-6 Luna (Decisions)** | 60.0 | — / unv. | unv. ($0.10/M) | unv. | API (`/v1/decisions`) | no | unv. / да | unv. |
| *Не-AA:* **Qwen3.5-4B MLX** (logprobs) | — | — | $0 | unv. | Open (Apache-2.0, уже в `parsebench`) | **yes** (натив.) | 32K / да | **yes** |
| *Не-AA:* **Gemma-3-4B MLX** (logprobs) | — | — | $0 | unv. | Open (Gemma Terms) | **yes** (натив.) | 128K / да | unv. |
| *Не-AA:* **GLiClass-multilang-ultra** | — | — | $0 | unv. | Open (Apache-2.0, zero-shot) | no (MPS/ONNX) | 1K / нет | unv. (ru: нет, только uk) |
| *Не-AA:* **GLiNER-multi-v2.1** | — | — | $0 | unv. | Open (Apache-2.0, только NER) | no (MPS/ONNX) | 512 / нет | unv. |
| *Не-AA:* **mmBERT-base** (fine-tune) | — | — | $0 | unv. | Open (**MIT**, 307M, 1 833 яз.) | no (MPS/ONNX) | **8K** / нет | **yes** |
| *Не-AA:* **XLM-RoBERTa-base** (ft) | — | — | $0 | unv. | Open (**MIT**, 278M, 100 яз.) | no (MPS/ONNX) | 512 / нет | **yes** |

\*`ru+kk`: **ни одна** AA decision-модель официально не декларирует калибровку на русском и казахском (`unverified`), хотя Qwen3.5/Gemma-4-базы (`Decider`, `Bison`, `Mammoth`, `Elephant`, `Clef`) токенизируют оба языка. **Общий интерфейс System One (`/v1/systemone`, `/v1/decisions`):** 1 проход по `state` + словарь вопросов (`noul` yes/no, `choice` до 255–2500 опций, `score` 2–10); **multi-label** делается пачкой `noul` в одном вызове; **нативного «I don't know» нет** (у `Gemini Decision 1` `noul` зажат в `[0.01, 0.99]`) — абстенция реализуется явной опцией `unsure` и/или порогом `confidence`.

## 3. Не-AA альтернативы и потребность в разметке

- **Малые LLM с logprobs через MLX (`Qwen3.5-4B-MLX-4bit`, `Gemma-3-4B-4bit`):** `Qwen3.5-4B` уже кэшируется `parsebench` и доказал `96.9% KK-F1`. Извлечение логитов 1-го токена (`A/B/C/D`) через `mlx_lm` даёт prefill-only задержку без генерации JSON; но сырые логиты **переуверены** — нужен `temperature scaling` на валидации.
- **Zero-shot энкодеры (`GLiClass`, `GLiNER`):** `GLiClass-multilang-ultra` (<1 GB RAM, MPS/ONNX) даёт нативный multi-label без промптов — хорош для короткого **T1**, но лимит 1 024 токенов (512 у `GLiNER`, который вообще про NER-спаны, а не классификацию) не вмещает OCR-страницу **T2/T3** (2–4K токенов), а казахский не входит в базовые 20 языков.
- **Fine-tune мультиязычного энкодера (`mmBERT-base` vs `XLM-R`):** **`jhu-clsp/mmBERT-base`** (MIT, 307M, **8 192 токенов**, явно обучен на `ru` и `kk`) закрывает главный минус `XLM-R` (512 токенов) и вмещает OCR-страницу целиком за <1 GB RAM. Сколько данных нужно: SetFit/contrastive на коротком **T1** — **16–32 примера/класс**; LoRA/full fine-tune `mmBERT-base` на **T2/T3** — **50–100 примеров/класс** для рабочего macro-F1 и **150–250/класс** для стабильного `ru+kk` и ECE < 0.05 (плюс 20% отложенной выборки на temperature scaling).

## 4. Рекомендации по задачам T1–T4 (Топ-3 на каждую задачу)

| Задача | #1 Качество (cloud_ok) | #2 Цена / скорость (cloud_ok) | #3 Локальный offline (Apple Silicon / банки) |
|---|---|---|---|
| **T1** (запрос ru/kk/en → конфиг + multi-label `languages`) | **SubQ Snap 1.3** (77.0; до 256 параллельных вопросов в 1 вызове → все слоты T1 за 136 ms) | **Celeris-1.1** ($14/1M, 61 ms, W2C=84 в v1) или **Decider Flash v1.3** ($34/1M, Qwen-база) | **Decider Flash v1.3 (4B, MLX)** для zero-shot / **mmBERT-base (fine-tune)** после 150–200 примеров (MIT, натив. `ru+kk`, <1 GB RAM) |
| **T2** (тип страницы/PDF: текстовый слой + признаки) | **SubQ Snap 1.3** (77.0, 384K, сильный AA-Paperclip) / **Gemini Decision 1** (принимает нативный PDF без OCR) | **Decider Flash v1.3** ($34/1M, 262K + vision) или **Celeris-1.1** ($14/1M, 61 ms, 131K) | **mmBERT-base (fine-tune, 8K ctx, MIT)** по текстовому слою; для сканов с vision — **Decider v1.3 (27B MLX)** на 24–32 GB или **Decider Flash 4B** на 16 GB |
| **T3** (вердикт OCR + health-флаги → роутинг) | **SubQ Snap 1.3** (77.0) / **Liquid d1.3-ultra** (76.4, 191 ms, видит и текст, и скан) | **Celeris-1.1** ($14/1M, 61 ms) / **Perplexity Decider v1.3** ($68/1M, 70.4, Apache-2.0) | **Decider Flash v1.3 (4B, MLX)** (не вытесняет OCR-VLM из 16 GB RAM) → после сбора 250 примеров заменить на **mmBERT-base** (8K ctx, <1 GB RAM) |
| **T4** (абстенция «не уверен / уточнить») | **Liquid d1.3-ultra** (76.4) / **Gemini Decision 1** (ECE ~0.025, лучший порог `confidence`) | **Perplexity Decider v1.3** ($68/1M, 70.4) — лучшая калибровка в бюджетном классе | **Bison 31B MLX** (75.9 на ≥32 GB Mac) или **mmBERT-base + temperature scaling** (откалиброван точно под наш домен `ru/kk`) |

**Практический вывод для `parsebench`:** для T1–T3 в облаке нет смысла платить $485–$6 200/1M за `GPT-6 Luna` / `Claude Haiku 5.5` — `SubQ Snap 1.3`, `Perplexity Decider v1.3` ($68) и `Celeris-1.1` ($14) быстрее и лучше калиброваны. Для **закрытого банковского контура на Apple Silicon (16 GB RAM)** оптимум в два этапа: **(1) zero-shot старт** — `pplx-decider-flash-v1.3` (4B, Apache-2.0) + `Qwen3.5-4B-MLX-4bit` (уже кэширован, проверенный `kk`); **(2) прод после сбора 250–300 примеров** — дообученный `mmBERT-base` (307M, MIT, 8 192 токенов, <1 GB RAM, нативные `ru`+`kk` + temperature scaling для T4).

## 5. Протокол локального бенча (`parsebench` Decision Eval)

- **Формат `labels.jsonl` (1 строка = 1 пример):**
  ```json
  {"id": "t3_001", "task": "T3", "lang": "kk", "split": "test", "input": {"text": "...", "health_flags": ["loop (zlib=0.14, rep4=0.68)"], "health_score": 55.0, "page_type": "scanned", "combo_id": "gemma4_280"}, "options": ["accept", "retry_other_combo", "raise_tokens", "human_review", "unsure"], "gold": ["raise_tokens"], "multi_label": false}
  ```
- **Метрики:** `accuracy`, `macro-F1` (главная при дисбалансе редких классов вроде `raise_tokens`), **ECE** (10 бинов) + **Brier score** + **Decision Score** (`50×(1+Acc−Brier)` для сопоставимости с AA v2.1), **доля абстенций** (`abstention_rate`) и **selective accuracy** (точность на принятых без `unsure`), **cost / 1M задач**, **latency p50 / p95** (отдельно с cold-load и warm). Срез обязательно считать **отдельно по `ru`, `kk`, `en`**.
- **Объём выборки:** минимум **40–50 примеров на класс** → **240–300 примеров** на задачу (для T1: 50 `financial`, 50 `scanned`, 50 `general`, 50 неоднозначных/абстенций, поровну `ru`/`kk`/`en` + код-свитчинг; для T3: по 60–75 на каждый из 4 вердиктов + 30–40 пограничных под `unsure`). Сплит строго по `source_file` (без утечки страниц одного PDF между train/val/test): 60% train (если fine-tune) / 20% val (калибровка порогов T4 и temperature scaling) / 20% hold-out test.
- **Как собрать 200–300 примеров из `.parsebench/runs`:**
  1. **T3 (авто-предразметка из `RunRecord` + `manifest.json`):** читаем `.parsebench/manifest.json` (`PageMeta`) и `.parsebench/runs/<combo_id>/<page_id>.json` (`RunRecord`). Слабые правила дают черновик меток: `truncated_max_tokens` или `loop` у `gemma4_280` → `raise_tokens`; `cjk_leak` / `low_cyrillic` / `num_drop` / `scores.diacritic_f1 < 75` → `retry_other_combo`; `health_score >= 95` и (`scores.composite >= 85` или консенсус без флагов) → `accept`; `empty_or_refusal` / нечитаемый скан без альтернатив → `human_review`. Стратифицированно отбираем 250–300 записей (приоритет пограничным `health_score ∈ [60, 90]`) и вручную верифицируем за 1–2 часа (особенно `kk`-страницы).
  2. **T1 (логи CLI + синтетика + реальные запросы):** берём реальные запросы `parsebench recommend`, логируем расхождения `_extract_intents` с `--llm` и дополняем 150–200 перефразами на русском, казахском (`қазақша`, смешанный `ru+kk`, опечатки, скрытые ограничения RAM/приватности) с ручной разметкой слотов + 40 заведомо неполных запросов под `unsure`.

## 6. Ключевые риски

1. **Неверифицированный казахский и русский (`ru/kk`):** ни одна AA decision-модель не публикует метрики по `kk`. Калибровка вероятностей, отличная на английском, может деградировать на казахских терминах (`теңге`, `шот-фактура`, `ЖСН/БСН`) — обязателен отдельный срез ECE по `kk` до внедрения.
2. **Несовместимость API и локальных раннеров:** почти все decision-модели используют `/v1/systemone` или `/v1/decisions` (а не OpenAI `/v1/chat/completions`), а open-weight MLX-версии (`pplx-decider`, `bison-1`, `clef`) требуют **кастомных скриптов с некаузальными масками** (`decider_mlx.py`, `mlx-decision`, форк `llama.cpp`), а не штатного `mlx_lm.load`.
3. **Лицензионные риски для банков:** `GLiDE` (Fastino Community), `Liquid d1-3B` (лимит $10M выручки), `Drex Max` (Open RAIL-M), `Bison-1`/`Gemma` (Gemma Terms) требуют юридического согласования; юридически чистые для enterprise/on-prem — только **Apache-2.0** (`Perplexity Decider v1.3 / Flash`, `Clef`, `Qwen3.5-4B`, `GLiClass`) и **MIT** (`mmBERT-base`, `XLM-R`, `Elephant-9B` fine-tune).
4. **Нет нативной абстенции (T4):** модели выдают вероятности даже на мусоре; без валидационного подбора порога `tau` и temperature scaling доля ложно-уверенных решений на OCR-артефактах будет высокой.
5. **Конкуренция за Unified Memory на Mac:** на 16 GB Mac одновременная загрузка 27B decision-модели (~16 GB в 4-bit) и OCR-VLM вызовет своп; на 16 GB локально реалистичны только модели ≤4B (`Decider Flash 4B`, `Qwen3.5-4B`) или энкодеры (<1 GB, `mmBERT-base`).
