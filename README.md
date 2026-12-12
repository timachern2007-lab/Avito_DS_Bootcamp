# Avito Price Extraction — Extractive QA Ensemble

Решение задачи извлечения максимальной цены, предложенной покупателем в диалоге на Авито (4 вертикали: `Goods`, `Transport`, `Realty`, `Services`).

**Итоговый результат:** `0.89926` Macro-F1 на публичном лидерборде Stepik (`0.8976` на локальной валидации без подбора гиперпараметров ансамбля).

## Метрики по вертикалям

| Модель / этап | Local Val Macro-F1 | Goods | Transport | Realty | Services |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ai-forever/ruRoberta-large` (solo) | 0.8908 | 0.9399 | 0.9420 | 0.8903 | 0.7912 |
| `ai-forever/ruRoberta-large` (+ `clean_span`) | 0.8924 | 0.9399 | 0.9420 | 0.8966 | 0.7912 |
| `ai-forever/ruBert-large` (v2) | 0.8584 | 0.9142 | 0.9345 | 0.8827 | 0.7021 |
| `FacebookAI/xlm-roberta-base` (v2) | 0.8519 | 0.9094 | 0.9240 | 0.8707 | 0.7033 |
| **3-Model Anchor Consensus (`vote_3.py`) — Val** | **0.8976** | **0.9386** | **0.9443** | **0.9034** | **0.8043** |
| **3-Model Anchor Consensus (`vote_3.py`) — Stepik LB** | **0.89926** | **0.922** | **0.938** | **0.933** | **0.804** |

## Подход и ключевые решения

1. **Постановка задачи как Buyer-Masked Extractive QA:**
   * Диалог сериализуется с префиксами `Покупатель:` / `Продавец:`, в запрос подаётся русскоязычное название вертикали.
   * На логиты начала/конца накладывается маска валидных позиций: разрешены только `[CLS]` (класс `NONE`) и токены сообщений покупателя.
   * При декодировании запрещены спаны, пересекающие границу между разными сообщениями покупателя.
   * Длинные диалоги обрабатываются скользящим окном (`max_length=512`, `stride=128`), ускорение обучения достигнуто за счёт length-bucket batching и `bf16` на Apple Silicon (MPS).

2. **Регуляризация и борьба с дисбалансом вертикалей (`train_qa_v2.py`):**
   * Взвешивание лосса по вертикалям (`Services: 2.0`, `Realty: 1.3`, `Goods: 1.0`, `Transport: 1.0`).
   * Masked Label Smoothing строго по валидным токенам, Multi-Sample Dropout (×5) и дополнительная бинарная голова `has_price` на `[CLS]`.
   * Безопасная нормализация краёв спана (`rstrip(",?;:!")` с сохранением точек в сокращениях `тыс.`, `руб.`).

3. **Ансамбль трёх ортогональных архитектур (`vote_3.py`):**
   * Объединены три разных токенизатора: **BPE 50k** (`ruRoberta-large`), **WordPiece 120k** (`ruBert-large`) и **SentencePiece 250k** (`XLM-RoBERTa-base`).
   * Из-за разницы качества в `Services` мягкое усреднение вероятностей вносило шум от более слабых моделей. Наилучший и непереобучаемый результат дало правило **`vote_rescue` (0 гиперпараметров)**: `ruRoberta-large` выступает якорем, а `ruBert-large` и `XLM-RoBERTa-base` переопределяют её ответ только при **точном совпадении** извлечённого спана (спасают пропуски `FN` и уточняют границы без роста `FP`).

## Структура проекта

* `train_qa.py` — обучение базовой QA-модели (`ruRoberta-large`).
* `train_qa_v2.py` — улучшенный пайплайн (Masked Label Smoothing, Multi-Sample Dropout, бинарная голова, сохранение `top-3` кандидатов).
* `vote_3.py` — сборка финального ансамбля и генерация сабмита `outputs/answer_vote_3.csv`.
* `analyze_errors.py` — диагностика ошибок (`WrongSpan`, `FP`, `FN`) по вертикалям.

## Воспроизведение

Поместите файлы соревнования (`train.csv`, `val.csv`, `test.csv`) в папку `data/`, установите зависимости и запустите обучение:

```bash
pip install -r requirements.txt

# 1. Якорная модель: ruRoberta-large
python train_qa.py

# 2. Вторая архитектура: ruBert-large
python train_qa_v2.py --model ai-forever/ruBert-large --run-name rubert_large

# 3. Третья архитектура: XLM-RoBERTa-base
python train_qa_v2.py \
  --model FacebookAI/xlm-roberta-base \
  --run-name xlm_roberta \
  --lr 3e-5 \
  --label-smoothing 0.02 \
  --cls-loss-weight 0.2 \
  --no-grad-ckpt

# 4. Финальный ансамбль и сабмит
python vote_3.py
```
## Веса обученных моделей

Чекпоинты всех трёх моделей (сжатые в `bf16` без потери качества) загружены в **[GitHub Releases (v1.0)]([https://github.com/timachern2007-lab/avito-price-extraction/releases/tag/v1.0](https://github.com/timachern2007-lab/Avito_DS_Bootcamp/releases/tag/v1.0))**.

| Модель | Файл в релизе | Путь для инференса |
| :--- | :--- | :--- |
| `ai-forever/ruRoberta-large` | `ruroberta_qa_bf16.pt` | `models/ruroberta_qa/best_model.pt` |
| `ai-forever/ruBert-large` | `rubert_large_bf16.pt` | `models/rubert_large/best_model.pt` |
| `FacebookAI/xlm-roberta-base` | `xlm_roberta_bf16.pt` | `models/xlm_roberta/best_model.pt` |

### Инференс без переобучения

Скачайте файлы из релиза, разложите их по путям из таблицы выше и запустите генерацию предсказаний:

```bash
python train_qa.py --eval-only
python train_qa_v2.py --model ai-forever/ruBert-large --run-name rubert_large --eval-only
python train_qa_v2.py --model FacebookAI/xlm-roberta-base --run-name xlm_roberta --eval-only
python vote_3.py
```
