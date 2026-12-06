# Predictive Maintenance: прогноз отказа двигателя за 7 циклов (NASA C-MAPSS FD001)

Итоговая аттестация по курсу «Инженер-архитектор в сфере искусственного интеллекта». Тема: Manufacturing / Predictive Maintenance.

Система по данным сенсоров в реальном времени оценивает вероятность отказа турбовентиляторного двигателя в ближайшие 7 циклов. Данные проходят слои PostgreSQL, offline/online feature store (PostgreSQL + Redis) и поток Kafka. Модель обслуживается через FastAPI в Docker, качество и дрейф мониторятся.

## Результат

| Требование | Цель | Факт (test, 20 двигателей; 95 % CI по двигателям) |
|---|---|---|
| Recall (отказ в 7 циклах) | ≥ 0.85 | **0.963** (0.938–0.988) |
| False Positive Rate | < 0.15 | **0.022** (0.013–0.032) |
| Инференс p95 | < 50 мс | ≈ 2 мс (модель), ≈ 4 мс (API в Docker с Redis) |

Финальная модель — **логистическая регрессия после HPO** (порог 0.135). Порог выбран по out-of-fold предсказаниям train как минимум стоимости ошибок (FN:FP = 10:1) при Recall ≥ 0.85 и FPR < 0.15 на худшем фолде. Её сравнивали с Random Forest, LightGBM и MLP. Гипотезы H1 (инженерные признаки) и H3 (порог по стоимости) подтверждены, H2 (бустинг лучше LR) и H4 (MLP лучше бустинга) отклонены. Подробности — в [отчёте](docs/report.pdf).

## Документы

| Документ | Содержание |
|---|---|
| [docs/report.pdf](docs/report.pdf) ([md](docs/report.md)) | отчёт ИА: 7 разделов, 10 страниц |
| [docs/presentation.pdf](docs/presentation.pdf) ([pptx](docs/presentation.pptx)) | презентация по шаблону курса, 14 слайдов |
| [docs/requirements.md](docs/requirements.md) | бизнес- и ML-метрики, FR/NFR |
| [docs/architecture.md](docs/architecture.md), [architecture.png](docs/architecture.png) | компоненты, потоки данных, API, мониторинг |
| [docs/experiments.md](docs/experiments.md) | гипотезы H1–H4, сравнение моделей, план A/B |
| [docs/self_assessment.md](docs/self_assessment.md) | соответствие критериям оценивания и ожидаемые баллы |
| [models/model_card.md](models/model_card.md) | карточка финальной модели |

## Структура

```
predictive_maintenance/
├── api/            FastAPI: схемы Pydantic, эндпоинты прогноза и мониторинга
├── data/           raw (файлы C-MAPSS, не в git), processed (экспорт слоёв), samples (10 двигателей для тестов)
├── deployment/     Dockerfile, docker-compose.yml
├── docs/           отчёт, презентация, требования, архитектура, эксперименты, figures/
├── models/         final_model.joblib, baseline_model.joblib, профили, метрики, requirements-model.txt
├── notebooks/      01 данные и EDA · 02 baseline · 03 эксперименты и HPO · 04 финальная модель
├── scripts/        генерация ноутбуков, диаграммы, отчёта, презентации; материализация Redis
├── sql/            schema.sql (слои), layers.sql (триггеры, функции, витрина), queries.sql (аналитика)
├── src/            data (очистка, признаки, качество), feature_store, models, monitoring, utils, etl_pipeline.py
├── streaming/      Kafka: topics, producer, consumer
└── tests/          unit + integration (73 теста)
```

## Запуск

### 1. Окружение

```powershell
cd predictive_maintenance
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt     # runtime: requirements.txt
copy .env.example .env                  # секреты только в .env
```

### 2. Инфраструктура и данные

```powershell
docker compose -f deployment/docker-compose.yml up -d postgres redis kafka
python -m src.etl_pipeline              # скачивание FD001 → raw → cleaned → features → enriched → feature store → mart
python -m src.models.train --n-iter 10  # 4 модели × HPO, гипотезы, A/B, артефакты (~3 мин)
python scripts/materialize_online.py    # последние векторы признаков → Redis
```

PostgreSQL проброшен на порт **5433**, чтобы не конфликтовать с локальным сервером. Без БД можно собрать только локальные файлы: `python -m src.etl_pipeline --skip-db`.

### 3. API

```powershell
docker compose -f deployment/docker-compose.yml up -d --build api      # или: uvicorn api.main:app --port 8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"entity_id\": \"FD001:1\"}"
```

Документация OpenAPI: http://localhost:8000/docs. Эндпоинты: `/health`, `/model/info`, `/predict`, `/predict/reading`, `/predict/batch`, `/features/{entity_id}`, `/monitoring/metrics`, `/monitoring/drift`.

### 4. Поток Kafka

```powershell
docker compose -f deployment/docker-compose.yml --profile streaming up -d --scale consumer=2 consumer
docker compose -f deployment/docker-compose.yml --profile streaming run --rm producer   # 2 000 показаний парка + 5 невалидных
docker compose -f deployment/docker-compose.yml --profile streaming logs consumer
curl http://localhost:8000/monitoring/metrics
```

Producer читает показания эксплуатационного парка (`FD001_OPS`) из PostgreSQL. Сообщения маршрутизируются по ключу `entity_id` в 3 партиции, отправляются асинхронно с повторами, невалидные уходят в DLQ. Consumer'ы одной группы делят партиции и фиксируют offset только после записи в PostgreSQL и Redis.

Весь pipeline в контейнерах: `docker compose -f deployment/docker-compose.yml --profile pipeline run --rm etl` (аналогично `trainer`, `materialize`).

### 5. Тесты, ноутбуки, документы

```powershell
pytest                                   # 73 теста, покрытие ≈ 80 % (порог 60 %); integration пропускаются без Docker-стека
python scripts/build_notebooks.py; jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
python scripts/make_architecture_png.py
python scripts/export_report_pdf.py      # report.md → report.pdf (Edge headless)
python scripts/build_presentation.py     # шаблон курса → presentation.pptx + presentation.pdf
```

## Ключевые решения

- **RAW неизменяем:** триггеры запрещают UPDATE/DELETE/TRUNCATE, каждая загрузка — партия с md5. Повторная загрузка файла не дублирует данные.
- **Выбросы — это сигнал:** IQR-выбросы сосредоточены перед отказом (доля класса 1 — 29 % против 0.5 %), поэтому они помечаются, а не удаляются.
- **Без утечек:** split и CV по двигателям; порог и выбор модели — только по train.
- **Train/serve parity:** одна функция `compute_features` для batch и online (история 5 показаний в Redis), совпадение проверено тестом.
- **Мониторинг дрейфа с учётом стадии жизни:** PSI потока против всего train реагирует на «возраст парка». Дрейф датчиков проверяется на сопоставимом сегменте (PSI 0.07).

## Перенос на сетевое оборудование

Исходная идея автора — прогноз отказов коммутаторов по flap портов, штормам, CPU, нагреву и оптическому уровню. Она ложится на ту же архитектуру: сенсоры заменяются метриками телеметрии, индексы здоровья подсистем — агрегатами аномалий (оптика, питание, нагрев, порты), метки берутся из тикетов замены и RMA. Публичного размеченного датасета для этого домена нет, поэтому проект обучен и проверен на NASA C-MAPSS.
