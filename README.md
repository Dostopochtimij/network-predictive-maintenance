# Predictive Maintenance (NASA C-MAPSS)

Система предиктивного обслуживания оборудования: прогноз отказа двигателя в горизонте **7 циклов** по данным сенсоров NASA C-MAPSS (FD001).

Курс: *Инженер-архитектор в сфере искусственного интеллекта* — итоговая аттестация (Manufacturing / Predictive Maintenance).

## Бизнес-цели

| Метрика | Цель |
|---------|------|
| Recall | ≥ 0.85 |
| False Positive Rate | < 0.15 |
| Inference latency (p95) | < 50 ms |

## Структура

```
predictive_maintenance/
├── api/                 # FastAPI serving
├── data/                # raw / processed / samples
├── deployment/          # Dockerfile + docker-compose
├── docs/                # требования, архитектура, эксперименты, отчёт
├── models/              # артефакты модели
├── notebooks/           # EDA и ML эксперименты
├── sql/                 # схемы слоёв и feature store
├── src/                 # ETL, features, models, feature store
├── streaming/           # Kafka producer/consumer
└── tests/
```

## Быстрый старт (локально без Docker)

```bash
cd predictive_maintenance
py -3 -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env

# данные + признаки (без PostgreSQL)
python -m src.etl_pipeline --skip-db

# обучение
python -m src.models.train

# API
uvicorn api.main:app --reload --port 8000
```

Финальная модель (факт): **LightGBM HPO** — Recall 0.875, FPR 0.010, latency ≪ 50 ms.


Проверка:

```bash
curl http://localhost:8000/health
pytest -q --cov=src --cov=api --cov-report=term-missing
```

## Полный стек (Docker Compose)

> PostgreSQL проброшен на хост как **5433→5432**, чтобы не конфликтовать с локальным Postgres на 5432.

```bash
cd deployment
docker compose up -d postgres redis kafka
# локально (порт 5433 уже в .env.example)
python -m src.etl_pipeline
python scripts/materialize_online.py --limit 50
python -m streaming.producer --limit 100
python -m streaming.consumer --max-messages 100

# API-контейнер (нужен собранный models/final_model.joblib)
docker compose up -d --build api
```

Сервисы: PostgreSQL (слои raw/cleaned/features/enriched + offline feature store), Redis (online features), Kafka, FastAPI.

## Слои данных (PostgreSQL)

1. `raw.sensor_readings` — исходные строки C-MAPSS  
2. `cleaned.sensor_readings` — без дублей/константных сенсоров, выбросы  
3. `features.engine_features` — RUL, `will_fail_within_7`, rolling/delta  
4. `enriched.engine_features` — + метаданные (web scrape)  
5. `feature_store.offline_features` — offline FS; Redis — online FS  

## ML

- Baseline: Logistic Regression / Decision Tree  
- Эксперименты: Random Forest, Gradient Boosting, SVM, LightGBM/XGBoost  
- HPO: RandomizedSearchCV + GroupKFold по `unit_id`  
- Финал: лучшая модель по Recall/FPR + threshold tuning → `models/final_model.joblib`

Ноутбуки: `notebooks/01_*.ipynb` … `04_*.ipynb`.

## Документация

- [Требования](docs/requirements.md)  
- [Архитектура](docs/architecture.md)  
- [План экспериментов / A/B](docs/experiments.md)  
- [Отчёт](docs/report.md)

## Переносимость на сетевое оборудование

Тот же паттерн PdM применим к телеметрии сети (flap порта, storm, CPU, температура, optical power): рост аномалий → рост риска отказа. В проекте используется размеченный NASA C-MAPSS для воспроизводимого обучения.
