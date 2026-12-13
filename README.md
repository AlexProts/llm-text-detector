# Детектор сгенерированного веб-текста

Учебный проект [ЦУ × GigaChat](https://docs.google.com/document/d/1b9TwmlMdw-5nM6za_UOgJqbkq5CmkgUEwfKeB8PyVLo/edit?tab=t.0#heading=h.cqbfbfh4eqrc).

## Удивительный факт

Если прогнать README.md и RESULTS.md через выбранную мной модель то она скажет что оба файла... сгенерированные..........

## Офлайн-разметка

Проверено на Python 3.11.16 и macOS arm64. Для текущего TF‑IDF-бейзлайна достаточно CPU, CUDA и GPU не нужны. Вход — UTF‑8 JSONL со строковыми полями `id` и `text`, выход — CSV с колонками `id,score,pred`. Обрабатываются первые 10 000 символов. Вызовов внешних API при разметке нет.

Для разметки выбранной моделью с символьными и словесными признаками:

```bash
.venv/bin/python predict.py --model artifacts/char-word.pkl --input input.jsonl --output predictions.csv
```

Скачайте архив весов из [раздела Releases](https://github.com/AlexProts/llm-text-detector/releases) и распакуйте в корень репозитория. Архив создаёт файлы в `artifacts/` и содержит контрольные суммы SHA-256. Веса также можно воспроизвести командой `python train_detector.py` после установки зависимостей и загрузки `official/public.parquet`.

Файл весов исходного бейзлайна находится в `artifacts/official-tfidf.pkl`. Для новой копии проекта его можно подготовить локально из [официальной папки задания](https://drive.google.com/drive/folders/1ZUaKYoCDNjFp4iaxyY7tbgSiGPFEnSTo). Скачайте `baseline_tfidf.py`, `evaluate.py`, `public.parquet`, `sample_input.jsonl` и `sample_predictions.csv` из этой папки в локальную директорию `official/`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p artifacts
python official/baseline_tfidf.py train --public official/public.parquet --model artifacts/official-tfidf.pkl
python predict.py --input official/sample_input.jsonl --output artifacts/sample.csv
```

Для проверки интерфейса на всей публичной выборке:

```bash
python -c 'import pandas as pd; pd.read_parquet("official/public.parquet")[["id","text"]].to_json("artifacts/public.jsonl",orient="records",lines=True,force_ascii=False)'
python predict.py --input artifacts/public.jsonl --output artifacts/fit-public.csv
python official/evaluate.py --labels official/public.parquet --predictions artifacts/fit-public.csv
```

Последняя команда проверяет совместимость с официальным оценщиком. Эти предсказания получены от модели, обученной на тех же документах. Для оценки обобщения используйте протокол ниже.

## Протокол исследования

`experiment.py` строит пять внешних фолдов с группировкой по хосту URL после удаления префикса `www.`. Хост используется только для разбиения. Для каждого внешнего фолда модель обучается на части остальных доменов, отдельные домены этой части используются для выбора порога по F1. Предсказания на внешних фолдах объединяются. Метрики и групповые интервалы для AP и ROC-AUC рассчитывает официальный `evaluate.py`.

```bash
python experiment.py
python -m pip install -r requirements-research.txt
python -c 'from huggingface_hub import snapshot_download; snapshot_download("intfloat/multilingual-e5-small", local_dir="artifacts/e5-small", allow_patterns=["config.json","model.safetensors","tokenizer.json","tokenizer_config.json","sentencepiece.bpe.model","special_tokens_map.json"])'
python embed.py --device mps
python experiment.py --embeddings artifacts/e5.npz --only e5
python experiment.py --only style --leave-generator-out --n-boot 0
python experiment.py --embeddings artifacts/e5.npz --only e5 --leave-generator-out --n-boot 0
```

На CPU замените `--device mps` на `--device cpu`. E5 использует усреднение эмбеддингов токенов по маске и контекст до 256 токенов. В leave-one-generator-out каждый генератор полностью исключается из обучения и подбора порога. Метрики считаются на его текстах и человеческих документах из внешних фолдов.

Для пилота zero-shot нужен запущенный Ollama с локальной моделью `qwen-local:latest` либо другой явно выбранной моделью. Пилот берёт по 12 документов из каждой комбинации RU/EN и human/LLM. Укажите `--per-stratum 0` для полного прогона. Подвыборка сбалансирована по классам, поэтому её AP следует сравнивать только с AP на тех же идентификаторах.

```bash
python judge.py --model qwen-local:latest
```

Результаты запусков сохраняются в `artifacts/`. Выбранная модель указана в команде разметки в начале README. Исходный CPU-бейзлайн доступен по умолчанию для воспроизведения сравнения.

## Парный корпус и срезы Common Crawl

В PyCharm откройте эту папку и выберите интерпретатор `.venv/bin/python`. Все пути ниже отсчитываются от этой папки. Для сбора источников и скачивания весов нужна сеть. Генерация использует отдельный локальный сервер Ollama, а разметка в `predict.py` выполняется офлайн.

```bash
python corpus.py sources
OLLAMA_HOST=127.0.0.1:11485 OLLAMA_MODELS="$PWD/artifacts/ollama-models" ollama serve
```

Во втором терминале в папке проекта:

```bash
export OLLAMA_HOST=127.0.0.1:11485
ollama pull qwen2.5:3b
ollama pull gemma3:1b
ollama pull llama3.2:1b
python corpus.py generate
python corpus_check.py
```

Готовый пилот находится в [data/paired.jsonl](data/paired.jsonl), а агрегированные метрики — в [results/](results/). Для проверки опубликованного корпуса используйте `python corpus_check.py --corpus data/paired.jsonl`.

`corpus.py generate` сохраняет результат после каждой пары и продолжает работу по идентификаторам. Источники и протокол описаны в [карточке корпуса](DATA_CARD.md).

```bash
python -m pip install -r requirements-crawl.txt
python cc_share.py collect
OPENBLAS_NUM_THREADS=1 python cc_share.py estimate
```

Оценка относится к выборке WET, по умолчанию по трём файлам из одного снимка в год. В каждом файле берутся первые 750 подходящих записей длиной от 300 байт. Положительные предсказания корректируются с учётом чувствительности и частоты ложных срабатываний на отложенных доменах публичной выборки. Интервалы в CSV учитывают неопределённость трёх долей при биномиальном допущении. Порядок записей WET, сдвиг доменов и различия между генераторами в интервал не входят. Пустое значение означает, что для ячейки или калибровки не хватило данных либо у детектора не подтверждено разделение классов.

После генерации корпуса команда `python robustness.py` сравнивает скоры до и после перефразирования и лёгкого редактирования на восьми документах. Сервер Ollama должен быть запущен с теми же настройками. Человеческий текст после редакторской правки рассматривается как пограничный случай. В выходе сохраняется его исходная метка отдельно от нового предсказания.

`python code_domain.py` измеряет ложные срабатывания на фиксированных главах документации Python 3.8. Фрагменты с маркерами кода и без них подсчитываются отдельно.

Чтобы прогнать Llama 3.2 1B в режиме zero-shot по всей публичной выборке, используйте `bash run_judge.sh`. Нужны скачанные веса `llama3.2:1b` и `llama-server` (проверено на 1.1.1, сборка 12977). Команда сохраняет промежуточный CSV и продолжает по идентификаторам при повторном запуске. Judge использует первые 620 символов и ответ по шкале от 0 до 4, с порогом 3. Предсказания можно проверить официальным оценщиком:

```bash
python official/evaluate.py --labels official/public.parquet --predictions artifacts/judge-llama.csv
```

Команда `python train_detector.py` сохраняет модель с символьными и словесными признаками в `artifacts/char-word.pkl`. Чтобы явно выбрать эти веса при разметке, передайте `--model artifacts/char-word.pkl` в `predict.py`.

Скрипт оценки сохраняет основную таблицу `cc_share.csv` и таблицу чувствительности `cc_share_historical.csv` с исторической калибровкой. Вторая использует 2018–2020 годы для оценки FPR и исключает их из скорректированных строк. Сравнение и результаты независимого контроля 2021 года описаны в отчёте.
