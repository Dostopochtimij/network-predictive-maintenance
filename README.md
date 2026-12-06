# Predictive Maintenance: прогноз отказа коммутатора доступа за 7 суток

Итоговая аттестация по курсу «Инженер-архитектор в сфере искусственного интеллекта». Тема: Predictive Maintenance сетевого оборудования.

Система каждый день по телеметрии SNMP/syslog оценивает для каждого коммутатора вероятность отказа в ближайшие 7 суток, то есть аварийной замены коммутатора или SFP. Парк — D-Link DES-1100-24 / 1210-28/ME / 1228/ME / 3052 / 3200-28 и TP-Link T2600G-28TS / T2700G-28TQ.

Модель учитывает признаки деградации из опыта эксплуатации:
- флапы портов и аплинка, штормы;
- КЗ или обрыв по диагностике кабеля, выгорание портов в грозу;
- перестроения кольца STP/ERPS;
- CPU, нагрев, уровень оптики SFP, перезагрузки.

Правило «чем больше аномалий, тем выше риск» вошло в признаки как индексы здоровья подсистем и счётчик аномалий.

Данные проходят слои PostgreSQL, offline/online feature store (PostgreSQL + Redis) и поток Kafka. Тревоги уходят в NOC с подсказкой подсистемы (power / thermal / ports / optics). Модель обслуживается через FastAPI в Docker, качество и дрейф мониторятся.

## Результат

| Требование | Цель | Факт (test, 116 устройств, 19 отказов; 95 % CI по устройствам) |
|---|---|---|
| Recall (отказ в 7 суток) | ≥ 0.85 | **0.954** (0.880–1.000); предупреждены 19 из 19 отказов, медиана опережения 25 суток |
| False Positive Rate | < 0.15 | **0.097** (0.075–0.117) |
| Инференс p95 | < 50 мс | 18 мс (модель), 22 мс (API в Docker с Redis) |
| Январь 2026 (out-of-time) | — | 5 из 5 отказов, FPR 0.044 |

Финальная модель — **Random Forest после HPO** (порог 0.0011). Её сравнивали с логистической регрессией (baseline), LightGBM и MLP. Порог выбран по out-of-fold предсказаниям train: Recall ≥ 0.85 и FPR < 0.15 на худшем фолде, затем минимум стоимости ошибок (FN:FP = 10:1). Гипотеза H3 (порог под бизнес-ограничения против 0.5) подтверждена. H1 (инженерные признаки) и H4 (веб-обогащение) статистически не подтверждены. H2 (бустинг лучше LR) отклонена. Подробности — в [отчёте](docs/report.pdf).

**Данные синтетические.** Публичного размеченного датасета отказов коммутаторов нет. Генератор `src/data/simulator.py` моделирует 500 площадок и 588 устройств за 2025 – январь 2026. Он использует реальную погоду Москвы (Open-Meteo) и характеристики моделей с сайтов производителей. Механизмы отказа: БП, перегрев, грозовой пробой, деградация SFP и внезапные отказы. Сырые файлы получают дефекты реального поллера: дубли, пропуски, глюки датчиков, разнобой написаний.

## Документы

| Документ | Содержание |
|---|---|
| [docs/report.pdf](docs/report.pdf) ([md](docs/report.md)) | отчёт ИА: 7 разделов |
| [docs/presentation.pdf](docs/presentation.pdf) ([pptx](docs/presentation.pptx)) | презентация по шаблону курса |
| [docs/requirements.md](docs/requirements.md) | бизнес- и ML-метрики, FR/NFR, допущения |
| [docs/architecture.md](docs/architecture.md), [architecture.png](docs/architecture.png) | компоненты, потоки данных, API, надёжность потока, мониторинг |
| [docs/experiments.md](docs/experiments.md) | гипотезы H1–H4, сравнение моделей, план A/B |
| [docs/self_assessment.md](docs/self_assessment.md) | соответствие критериям оценивания |
| [models/model_card.md](models/model_card.md) | карточка финальной модели |
| [sql/queries.sql](sql/queries.sql) | аналитические запросы к слоям |

## Структура

```
predictive_maintenance/
├── api/            FastAPI: схемы Pydantic, прогноз, топ риска парка, мониторинг
├── data/           raw (генерируется, не в git), reference (снимки даташитов и погоды), samples (10 устройств), processed
├── deployment/     Dockerfile, docker-compose.yml
├── docs/           отчёт, презентация, требования, архитектура, эксперименты, figures/
├── models/         final_model.joblib, baseline_model.joblib, профили, метрики, model_card.md, requirements-model.txt
├── notebooks/      01 данные и EDA · 02 baseline · 03 эксперименты и HPO · 04 финальная модель и мониторинг
├── scripts/        генерация ноутбуков, диаграммы, отчёта, презентации; материализация Redis
├── sql/            schema.sql (слои), layers.sql (триггеры, функции feature store, витрина), queries.sql
├── src/            data (генератор, каталог моделей, очистка, признаки, качество), feature_store, models, monitoring, etl_pipeline.py
├── streaming/      Kafka: topics, producer, consumer
└── tests/          unit + integration (146 тестов)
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

### 2. Инфраструктура, данные, обучение

```powershell
docker compose -f deployment/docker-compose.yml up -d postgres redis kafka
python -m src.etl_pipeline              # генерация парка (seed 42) → raw → cleaned → features → enriched → feature store → mart
python -m src.models.train --n-iter 10  # 4 модели × HPO, гипотезы, A/B, out-of-time, артефакты (~35 мин)
python scripts/materialize_online.py    # последние векторы признаков и история 36 суток → Redis
```

PostgreSQL проброшен на порт **5433**, чтобы не конфликтовать с локальным сервером. Без БД можно собрать только локальные файлы: `python -m src.etl_pipeline --skip-db`. Снимки даташитов и погоды обновляются командой `python -m src.feature_store.enrichment --refresh-snapshots`: web scraping dlink.ru и tp-link.com плюс Open-Meteo.

### 3. API

```powershell
docker compose -f deployment/docker-compose.yml up -d --build api      # или: uvicorn api.main:app --port 8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"entity_id\": \"SW-0017\"}"
curl "http://localhost:8000/fleet/top-risk?limit=10"
```

Документация OpenAPI: http://localhost:8000/docs. Эндпоинты:
- `/health`, `/model/info`;
- `/predict` (по `entity_id` или вектору), `/predict/reading` (суточное показание), `/predict/batch`;
- `/fleet/top-risk`, `/features/{entity_id}`;
- `/monitoring/metrics`, `/monitoring/drift`.

### 4. Поток Kafka

```powershell
docker compose -f deployment/docker-compose.yml --profile streaming up -d --scale consumer=2 consumer
docker compose -f deployment/docker-compose.yml --profile streaming run --rm producer   # январь 2026: 7 суток + 5 испорченных сообщений
docker compose -f deployment/docker-compose.yml --profile streaming logs consumer
curl http://localhost:8000/monitoring/metrics
```

**Producer** читает суточную телеметрию января 2026 из PostgreSQL. Сообщения маршрутизируются по ключу `SW-xxxx` в 3 партиции `switch.telemetry` и отправляются асинхронно с повторами (`acks=all`, idempotence).

**Consumer'ы одной группы** делят партиции и обрабатывают сообщения так:
- невалидные сообщения уходят в DLQ;
- глюки SNMP чинятся;
- признаки считаются по истории из Redis;
- offset фиксируется только после записи в PostgreSQL и Redis;
- тревоги публикуются в `noc.alerts` с подавлением повторов на 7 суток.

Весь pipeline можно запустить в контейнерах: `docker compose -f deployment/docker-compose.yml --profile pipeline run --rm etl` (аналогично `trainer`, `materialize`).

### 5. Тесты, ноутбуки, документы

```powershell
pytest                                   # 146 тестов, покрытие 85 % (порог 60 %); integration пропускаются без Docker-стека (unit: 83 %)
python scripts/build_notebooks.py; jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
python scripts/make_architecture_png.py
python scripts/export_report_pdf.py      # report.md → report.pdf (Edge headless)
python scripts/build_presentation.py     # шаблон курса → presentation.pptx + presentation.pdf
```

## Ключевые решения

- **RAW неизменяем:** триггеры запрещают UPDATE/DELETE/TRUNCATE, каждая загрузка — партия с md5. Повторная загрузка файла не дублирует данные.
- **Выбросы — это сигнал:** всплески флапов и CRC перед отказом помечаются, а не удаляются. Значения вне физического диапазона (−128 °C, CPU 255 %) заменяются на NULL.
- **Структурные пропуски** (нет датчика температуры, нет DDM) не импутируются как сбой: для них есть флаги доступности.
- **Без утечек:** split и CV по устройствам; порог и выбор модели — только по train.
- **Train/serve parity:** одна функция признаков для batch и online, история 36 суток в Redis. Совпадение проверено тестом.
- **Мониторинг дрейфа с учётом сезона:** PSI против годового профиля реагирует на погоду в любом месяце. Решение о переобучении принимается по дрейфу телеметрии против профиля того же сезона вместе с онлайн-Recall.
