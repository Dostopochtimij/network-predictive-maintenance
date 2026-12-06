# Архитектура решения: предиктивное обслуживание коммутаторов

![Архитектура](architecture.png)

Диаграмма генерируется скриптом `python scripts/make_architecture_png.py`.

## 1. Компоненты

| Компонент | Технология | Назначение | Код |
|---|---|---|---|
| Источники | генератор парка (NetBox-инвентарь, SNMP/syslog-поллер, service desk) | 588 коммутаторов на 500 площадках, суточная телеметрия 2025 – январь 2026, заявки об аварийных заменах | `src/data/simulator.py`, `src/data/catalog.py` |
| Веб-обогащение | requests + BeautifulSoup, Open-Meteo API | рабочая температура, MTBF, наличие вентилятора со страниц dlink.ru / tp-link.com; дневная погода региона (жара, грозы) | `src/feature_store/enrichment.py`, снимки в `data/reference/` |
| ETL | pandas, SQLAlchemy (COPY) | raw → cleaned → features → enriched → backfill → mart | `src/etl_pipeline.py`, `src/data/quality.py`, `src/data/features.py` |
| Хранилище слоёв | PostgreSQL 16 | схемы `raw`, `cleaned`, `features`, `enriched`, `feature_store`, `mart` | `sql/schema.sql`, `sql/layers.sql` |
| Offline FS | PostgreSQL | реестр 41 признака (7 групп), таблица устройство × дата, `backfill_offline(dataset, from, to)`, `get_feature_history()` | `src/feature_store/offline.py` |
| Online FS | Redis 7 | вектор признаков, история 36 суток очищенных показаний, атрибуты устройства, погода | `src/feature_store/online.py` |
| Поток | Apache Kafka 3.7 (KRaft) | `switch.telemetry` ×3, `switch.telemetry.dlq`, `noc.alerts` | `streaming/` |
| Обучение и оценка | scikit-learn, LightGBM, SciPy | HPO, порог по OOF, гипотезы H1–H4, A/B, глубокая оценка, out-of-time | `src/models/train.py`, `stats.py`, `metrics.py` |
| Артефакты | joblib, JSON | модель + порог + список признаков, baseline, профиль дрейфа, версии | `models/`, `src/models/loader.py` |
| Serving | FastAPI, Pydantic v2, Uvicorn | прогноз, топ риска парка, чтение признаков | `api/` |
| Мониторинг | API, materialized view | latency, ошибки, alert rate, поток, PSI, AFR, опережение предупреждений | `api/main.py`, `src/monitoring/drift.py`, `mart.*` |
| Развёртывание | Docker, Docker Compose | 9 сервисов, профили `pipeline` и `streaming` | `deployment/` |

## 2. Потоки данных

1. **Batch ETL.**
   - Файлы инвентаря, телеметрии и заявок → `raw.load_batches` + `raw.*`. Загрузка идёт по md5, слой неизменяем.
   - Очистка: 13 шагов. Пишутся `cleaning_log` и `quality_report`.
   - `features`: метка, окна 7/30 суток, тренды, атрибуты.
   - `enriched`: характеристики моделей, погода, индексы здоровья подсистем, счётчик аномалий.
   - Затем `feature_store.backfill_offline('HIST')` и `mart.refresh_all()`.
2. **Обучение.** `data/processed/device_features.parquet` (экспорт enriched-слоя) или `OfflineFeatureStore.get_training_dataset()` → `train.py` → артефакты в `models/`.
3. **Материализация.** `scripts/materialize_online.py`:
   - последние векторы из `v_latest_features`;
   - история 36 суток из `cleaned`;
   - атрибуты устройств и погода → Redis.
4. **Поток.**
   - Producer читает январь 2026 из `raw.switch_telemetry` → Kafka. Ключ `SW-xxxx`, партиция `crc32 % 3`, acks=all, idempotence.
   - Consumer group проверяет схему; невалидные сообщения и неизвестные устройства уходят в DLQ.
   - Сбои датчиков заменяются на NULL, как в batch-очистке.
   - Признаки считаются по истории из Redis, затем upsert в PG (`source='stream'`) и Redis.
   - Только после этого **commit**, затем прогноз → `noc.alerts` с подозреваемой подсистемой и подавлением повторов на 7 суток.
5. **Запрос.** `POST /predict {"entity_id": "SW-0017"}` → Redis → модель. Ответ: вероятность, флаг, уровень риска, подозреваемая подсистема, задержка.

## 3. Признаки и train/serve parity

Онлайн-путь (`latest_device_features`, numpy) повторяет batch-расчёт (`compute_features` + `add_health_indices`, pandas) для одного устройства:
- импутация пропусков (ffill до 3 суток, затем медиана модели);
- окна 7 и 30 суток, тренды;
- статические атрибуты и веб-признаки;
- robust z относительно профиля модели;
- индексы здоровья и `anomaly_count_7d`.

Окно истории — 36 суток: `anomaly_count_7d` суммирует 7 дней, и для каждого из них нужно своё 30-дневное окно. Совпадение с batch проверено на 1 981 шаге (расхождение < 1e-13) и закреплено тестом `test_online_features_equal_batch`. Обновление одного устройства занимает ≈ 1.5 мс.

## 4. API

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/health` | состояние модели и Redis |
| GET | `/model/info` | имя, версия, порог, признаки, метрики |
| POST | `/predict` | прогноз по `entity_id` (online store) или по вектору `features` (ровно одно из двух) |
| POST | `/predict/reading` | суточное показание коммутатора → признаки онлайн → прогноз (повтор даты → 409, неизвестное устройство → 404) |
| POST | `/predict/batch` | до 1000 векторов |
| GET | `/fleet/top-risk?limit=N&max_age_days=2` | N устройств с наибольшим риском по свежим векторам Redis; устарелые (замолчавшие коммутаторы) считаются в поле `stale` |
| GET | `/features/{entity_id}` | текущий вектор признаков из Redis |
| GET | `/monitoring/metrics` | запросы, ошибки, alert rate, latency p50/p95/p99, статистика потока |
| GET | `/monitoring/drift` | PSI по окну последних 1000 запросов против профиля train |

Коды ошибок:
- 404 — нет признаков или устройства;
- 409 — дубликат даты;
- 422 — невалидный вход: диапазоны метрик, лишние поля, формат `SW-xxxx`, NaN/Inf;
- 503 — модель или Redis недоступны.

## 5. Надёжность потока

- **Producer:**
  - `acks=all`, `enable.idempotence=true`, сжатие lz4;
  - асинхронные delivery callbacks;
  - неудачные сообщения повторяются с экспоненциальной задержкой, после исчерпания попыток пишутся в журнал `producer_failed.jsonl`.
- **Consumer:**
  - `enable.auto.commit=false`, стратегия `cooperative-sticky`;
  - синхронный commit конкретного сообщения — только после записи в PG и Redis;
  - при сбое хранилища — повторы, затем `seek` назад без commit;
  - невалидные сообщения уходят в DLQ и коммитятся;
  - повтор той же или более ранней даты отсеивается, недостающая запись в PG при этом дописывается.
- **Проверено в Docker Compose** (2 consumer, январь 2026, `--inject-invalid 5`):
  - отправлено 15 503 сообщения, обработано 15 498, в DLQ ушло 5, исправлено глюков SNMP 41;
  - при подключении второго consumer произошла кооперативная ребалансировка: ему досталась партиция 0, первый оставил 1 и 2; дубли после ребалансировки (58) отсеяны идемпотентной записью;
  - выдано 263 тревоги (≈ 8.5 в сутки на 500 коммутаторов), 403 повтора подавлены 7-дневным окном;
  - интеграционный тест `test_kafka_end_to_end` проверяет тот же путь на временном топике.

## 6. Мониторинг модели

| Сигнал | Источник | Порог / действие |
|---|---|---|
| Latency p95 | `/monitoring/metrics` | < 50 мс (guardrail A/B) |
| Доля ошибок API | `/monitoring/metrics` | < 1 % |
| Alert rate | `/monitoring/metrics`, `noc.alerts` | рост → проверка дрейфа и погоды (грозовой фронт даёт законный всплеск) |
| PSI признаков | `/monitoring/drift` | 0.1 — warning, 0.25 — alert; сравнение с профилем того же сезона |
| Онлайн-Recall | заявки service desk против тревог | падение ниже 0.85 → переобучение |
| AFR, опережение | `mart.v_model_reliability`, `mart.v_fleet_health_overview` | бизнес-KPI парка |
