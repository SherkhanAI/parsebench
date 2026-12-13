# Задание для Antigravity CLI (Gemini): какие decision-модели подходят parsebench для классификации

## Контекст (прочитай сначала)
- Репозиторий: `parsebench/` — CLI для подбора OCR/VLM-пайплайнов (`README.md`, `MODELS.md`, `skills/parsebench/SKILL.md`).
- Сейчас «Decision Engine» = регулярки + подстроки в `src/parsebench/recommender.py::_extract_intents`
  и опциональный `--llm` (`_try_tiny_llm_override`: захардкожены `gpt-4o-mini` и `Qwen2.5-0.5B-Instruct-4bit`, ошибки глотаются).
- Хотим заменить/дополнить это **decision-моделями**: один вызов → вероятность для каждого варианта из фиксированного списка.
- Отправная точка: https://artificialanalysis.ai/articles/artificial-analysis-decision-index (статья о запуске, 13.10.2026).
  Актуальные цифры — на лидерборде https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index
  и в методологии https://artificialanalysis.ai/methodology/decision-index .
  Индекс = AA-Omniscience-Decision (знания + «не знаю»), HLE-MultiChoice (рассуждение), When2Call (выбор действия ≈ роутинг),
  WildGuardTest (классификация). **Для нас важнее всего WildGuardTest + When2Call + калибровка**, а не общий балл.

## Наши задачи классификации (под них и оцениваем)
| ID | Что классифицируем | Вход | Метки (пример) |
|---|---|---|---|
| T1 | Запрос пользователя → параметры конфигурации | короткий текст ru/kk/en | doc_type{financial,scanned,general}, priority{fast,accuracy,balanced}, privacy{local_only,cloud_ok}, languages (multi-label) |
| T2 | Тип страницы/документа | текстовый слой PDF + простые признаки | {invoice, financial_report, contract, id_doc, table_heavy, other} |
| T3 | Вердикт по результату OCR (роутинг) | OCR-текст + health-флаги (`loop`, `cjk_leak`, `truncated`…) | {accept, retry_other_combo, raise_tokens, human_review} |
| T4 | Абстенция | любой из T1–T3 | обязательный вариант «не уверен / уточнить» |

## Что сделать
1. **Собери полный список моделей** с лидерборда Decision Index (не только из текста статьи). В статье упомянуты:
   Jev 1.13, GLiDE (Fastino Labs), Microsoft-Decision-1, Perplexity Decider v1.1 27B, Celeris-1 Decision,
   Mercury Decide (Inception), d1 (Liquid AI), Clef, GPT-6 Luna (Decisions), модель Cloudflare; базовые LLM — Claude Haiku 5.5 (Low), GPT-6 Luna (Low).
2. **По каждой модели проверь по первоисточникам** (сайт/доки вендора, HF-карточка, страница AA), и пометь каждое поле `verified` или `unverified` со ссылкой:
   - баллы: Index, WildGuardTest, When2Call, AA-Omniscience accuracy / non-hallucination, калибровка;
   - цена за 1M задач и/или за токен, медианная задержка;
   - доступ: API (какой, OpenAI-совместимый ли), open weights (лицензия, HF repo id, размер), можно ли запустить **локально на Apple Silicon (MLX/llama.cpp)** — важно для банковских документов без интернета;
   - интерфейс: максимум вариантов в одном вызове, multi-label или только single-label, отдаёт ли вероятности по всем вариантам, есть ли встроенный «I don't know»;
   - языки: есть ли заявленная поддержка **русского и казахского**; длина контекста (влезет ли страница OCR-текста ~2–4k токенов);
   - только текст или принимает изображения.
3. **Добавь не-AA альтернативы** для честного сравнения: малые LLM с logprobs по меткам (Qwen/Gemma малых размеров через MLX),
   zero-shot энкодеры (семейство GLiNER/GLiClass), fine-tune мультиязычного энкодера (XLM-R / mmBERT-подобные) — с оценкой, сколько размеченных примеров нужно.
4. **Сопоставь модели с T1–T4**: для каждой задачи топ-3 (лучший по качеству, лучший по цене/скорости, лучший локальный) и почему.
5. **Предложи протокол нашего бенча**: формат `labels.jsonl`, метрики (accuracy, macro-F1, ECE/калибровка, доля абстенций, cost/1M, p50/p95 latency), сколько примеров на класс, как собрать 200–300 примеров для T1/T3 из наших `.parsebench/runs`.

## Результат (положи в `parsebench/research/`)
- `decision_models.md` — сводная таблица + рекомендации по T1–T4 + риски (≤ 2 страницы текста).
- `decision_models.json` — массив объектов:
  ```json
  {"id": "", "vendor": "", "access": "api|open_weights|both", "hf_repo": null, "license": null,
   "local_mlx": "yes|no|unknown", "api_base_url": null, "openai_compatible": null,
   "max_options": null, "multi_label": null, "returns_probs": null, "langs_ru_kk": "yes|no|unknown",
   "context_tokens": null, "image_input": false,
   "aa": {"index": null, "wildguard": null, "when2call": null, "omni_acc": null, "non_halluc": null, "calibration_note": null},
   "cost_per_1m_tasks_usd": null, "median_latency_s": null,
   "fit": {"T1": "", "T2": "", "T3": "", "T4": ""},
   "sources": [{"field": "", "url": "", "status": "verified|unverified"}]}
  ```

## Правила
- **Код не трогай**, только файлы в `research/`.
- Не выдумывай: нет данных — `null` / `unknown` и пометка `unverified`. Числа копируй как в источнике, с датой.
- Статья — снимок на запуск; если лидерборд расходится со статьёй, бери лидерборд и отметь расхождение.
- Не отправляй наши документы и ключи во внешние сервисы; только публичные страницы.
