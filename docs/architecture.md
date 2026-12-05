# Архитектура решения Predictive Maintenance

## 1. Обзор

Система реализует полный ML-конвейер: сбор сырых сенсорных данных → слои данных в PostgreSQL → Feature Store (offline/online) → обучение моделей → REST API инференса → потоковая доставка через Kafka → мониторинг.

## 2. Диаграмма компонентов

```mermaid
flowchart TB
  subgraph sources [DataSources]
    csv[NASA_CMAPSS_CSV]
    scrape[WebScrape_enrichment]
  end

  subgraph storage [Storage]
    raw[(PG_raw)]
    cleaned[(PG_cleaned)]
    features[(PG_features)]
    enriched[(PG_enriched)]
    offlineFS[(PG_feature_store)]
    redis[(Redis_online)]
  end

  subgraph processing [Processing]
    etl[ETL_pipeline]
    fe[Feature_engineering]
    kafkaProd[Kafka_producer]
    kafka[Kafka_broker]
    kafkaCons[Kafka_consumer]
  end

  subgraph ml [ML]
    train[Train_evaluate]
    artifacts[Model_artifacts]
    monitor[Model_monitoring]
  end

  subgraph serving [Serving]
    api[FastAPI]
  end

  csv --> etl --> raw --> cleaned --> features --> enriched
  scrape --> enriched
  enriched --> offlineFS
  offlineFS --> redis
  offlineFS --> train --> artifacts
  artifacts --> api
  redis --> api
  kafkaProd --> kafka --> kafkaCons --> redis
  api --> monitor
  train --> monitor
```

## 3. Компоненты

| Компонент | Технология | Назначение |
|-----------|------------|------------|
| Источник данных | NASA C-MAPSS FD001 | Сенсоры двигателя + операционные настройки |
| Raw / Cleaned / Features / Enriched | PostgreSQL | Логические слои данных |
| Offline Feature Store | PostgreSQL (`feature_store`) | Исторические признаки entity×timestamp |
| Online Feature Store | Redis | Низколатентное чтение для API |
| Обучение | scikit-learn, XGBoost, LightGBM | Baseline + эксперименты + финал |
| Serving API | FastAPI + Pydantic | Валидация входа, predict, health, latency |
| Streaming | Kafka (KRaft) | Producer из БД, consumer group → store |
| Оркестрация | Docker Compose | Postgres, Redis, Kafka, API, workers |
| Мониторинг | логи API + метрики latency/count | Контроль деградации и SLO |

## 4. Потоки данных

1. **Batch ETL:** CSV → `raw.sensor_readings` → очистка → `cleaned` → FE → `features` / `enriched` → materialize offline FS.
2. **Online path:** Kafka message → consumer → upsert Redis → API читает признаки → модель → ответ.
3. **Training path:** SQL/CSV features → notebooks/scripts → `models/final_model.joblib`.

## 5. API обслуживания модели

- `GET /health` — живость сервиса и наличие модели
- `POST /predict` — вероятность отказа и бинарный класс по порогу
- `GET /metrics` — счётчики запросов и p95 latency (упрощённый мониторинг)

## 6. Мониторинг модели

- Логирование latency каждого инференса
- Счётчики positive/negative предсказаний
- Сравнение offline метрик (Recall/FPR) при переобучении в отчёте экспериментов
