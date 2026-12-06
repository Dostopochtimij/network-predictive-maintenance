# Архитектура решения Predictive Maintenance

![Архитектура](architecture.png)

Диаграмма генерируется скриптом `python scripts/make_architecture_png.py`.

## 1. Компоненты

| Компонент | Технология | Назначение | Код |
|---|---|---|---|
| Источники | NASA C-MAPSS FD001 (train, test, RUL), catalog.data.gov | траектории до отказа, парк в эксплуатации, метаданные | `src/data/download.py`, `src/feature_store/enrichment.py` |
| ETL | pandas, SQLAlchemy | raw → cleaned → features → enriched → backfill → mart | `src/etl_pipeline.py` |
| Хранилище слоёв | PostgreSQL 16 | схемы `raw`, `cleaned`, `features`, `enriched`, `feature_store`, `mart` | `sql/schema.sql`, `sql/layers.sql` |
| Offline FS | PostgreSQL | реестр признаков, широкая таблица entity × cycle, `backfill_offline()`, `get_feature_history()` | `src/feature_store/offline.py` |
| Online FS | Redis 7 | вектор 32 признаков (TTL 7 дней) и история 5 показаний на двигатель | `src/feature_store/online.py` |
| Поток | Apache Kafka 3.7 (KRaft) | `sensor.readings` ×3, `sensor.readings.dlq`, `maintenance.alerts` | `streaming/` |
| Обучение и оценка | scikit-learn, LightGBM, SciPy | HPO, порог по OOF, гипотезы, A/B, глубокая оценка | `src/models/train.py`, `stats.py`, `metrics.py` |
| Артефакты | joblib, JSON | модель + порог + список признаков, baseline, профиль дрейфа, версии | `models/`, `src/models/loader.py` |
| Serving | FastAPI, Pydantic v2, Uvicorn | прогноз и чтение признаков | `api/` |
| Мониторинг | API, materialized view | latency, ошибки, alert rate, поток, PSI, lead time | `api/main.py`, `src/monitoring/drift.py`, `mart.*` |
| Развёртывание | Docker, Docker Compose | 9 сервисов, профили `pipeline` и `streaming` | `deployment/` |

## 2. Потоки данных

1. **Batch ETL.** Файлы → `raw.load_batches` и `raw.sensor_readings` (по md5, неизменяемо) → очистка (`cleaning_log`, `quality_report`) → `features` → `enriched` (+ индексы здоровья, справочник, scraping) → `feature_store.backfill_offline()` → `mart.refresh_all()`.
2. **Обучение.** `data/processed/engine_features.parquet` (экспорт enriched-слоя) или `OfflineFeatureStore.get_training_dataset()` → `train.py` → артефакты в `models/`.
3. **Материализация.** `scripts/materialize_online.py`: последние векторы из `v_latest_features` → Redis.
4. **Поток.** Producer читает показания парка (`FD001_OPS`) из БД → Kafka (ключ `entity_id`, партиция `crc32 % 3`, acks=all, idempotence) → consumer group → валидация (невалидные → DLQ) → признаки по истории Redis → upsert PG (`source='stream'`) + Redis → **commit** → прогноз → `maintenance.alerts`.
5. **Запрос.** `POST /predict {"entity_id"}` → Redis → модель → вероятность, флаг, уровень риска, задержка.

## 3. API

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/health` | состояние модели и Redis |
| GET | `/model/info` | имя, версия, порог, признаки, метрики |
| POST | `/predict` | прогноз по `entity_id` (online store) или по вектору `features` (ровно одно из двух) |
| POST | `/predict/reading` | сырое показание → признаки онлайн → прогноз (повтор цикла → 409) |
| POST | `/predict/batch` | до 1000 векторов |
| GET | `/features/{entity_id}` | текущий вектор признаков из Redis |
| GET | `/monitoring/metrics` | запросы, ошибки, alert rate, latency p50/p95/p99, статистика потока |
| GET | `/monitoring/drift` | PSI по окну последних 1000 запросов против профиля train |

Ошибки: 404 — нет признаков для двигателя, 409 — дубликат цикла, 422 — невалидный вход (диапазоны, лишние поля, NaN/Inf), 503 — модель или Redis недоступны.

## 4. Надёжность потока

- **Producer:** `acks=all`, `enable.idempotence=true`, сжатие lz4, delivery callbacks (асинхронно). Неудачные сообщения повторяются с экспоненциальной задержкой, после исчерпания попыток пишутся в журнал `producer_failed.jsonl`.
- **Consumer:** `enable.auto.commit=false`, стратегия `cooperative-sticky`. Синхронный commit конкретного сообщения выполняется только после успешной записи в PG и Redis. При сбое хранилища — повторы, затем `seek` назад без commit. Невалидные сообщения уходят в DLQ и коммитятся. Дубликаты (тот же или более ранний цикл) отсеиваются, при этом недостающая запись в PG дописывается.
- **Проверено:** 2 consumer'а поделили 3 партиции; 2 000 сообщений → 1 995 обработано, 5 в DLQ, 498 повторов отсеяно, lag 0.

## 5. Мониторинг модели

| Сигнал | Источник | Порог / действие |
|---|---|---|
| Latency p95 | `/monitoring/metrics` | < 50 мс (guardrail A/B) |
| Доля ошибок API | `/monitoring/metrics` | < 1 % |
| Alert rate | `/monitoring/metrics` | резкий рост → проверка дрейфа |
| PSI признаков | `/monitoring/drift` | 0.1 — warning, 0.25 — alert; дрейф датчиков сравнивается на сопоставимом сегменте жизни |
| Онлайн-Recall | журнал ТО против алертов | падение ниже 0.85 → переобучение |
| Lead time | `mart.v_fleet_health_overview` | бизнес-KPI парка |
