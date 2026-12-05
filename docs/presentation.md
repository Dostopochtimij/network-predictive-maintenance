# Презентация: Predictive Maintenance (NASA C-MAPSS)

> Экспортируйте в PDF/PPTX по шаблону курса при наличии фирменного файла.

---

## Слайд 1. Титул
**Предиктивное обслуживание оборудования**  
Итоговая аттестация — Инженер-архитектор ИИ  
Тема: Manufacturing / Predictive Maintenance

---

## Слайд 2. Бизнес-задача
- Предсказать отказ двигателя в горизонте **7 циклов**
- Recall ≥ 0.85, FPR < 0.15, latency < 50 ms
- Аналогия: сетевое оборудование (flap, storm, CPU, temp, optics)

---

## Слайд 3. Архитектура
CSV → PostgreSQL слои → Feature Store (PG + Redis) → ML → FastAPI  
+ Kafka producer/consumer + мониторинг

---

## Слайд 4. Данные и слои
- Raw / Cleaned / Features / Enriched
- RUL, `will_fail_within_7`, rolling mean/std, delta
- Offline FS + Online Redis + web enrichment

---

## Слайд 5. Эксперименты
- Baseline: Logistic Regression / Decision Tree
- RF, Gradient Boosting, SVM, LightGBM/XGBoost + HPO
- Threshold tuning под бизнес-метрики
- A/B: финал vs baseline LR, sticky по unit_id

---

## Слайд 6. Результаты
- Финал: **LightGBM HPO**
- Recall ≈ **0.875**, FPR ≈ **0.010**, ROC-AUC ≈ **0.995**
- Inference: единицы ms ≪ 50 ms

---

## Слайд 7. Демо / деплой
- `docker compose up` (Postgres, Redis, Kafka, API)
- `POST /predict`, `/health`, `/metrics`
- Тесты coverage > 60%

---

## Слайд 8. Выводы
- Полный контур архитектора ИИ закрыт
- Ограничение: FD001 (один режим)
- Next: drift monitoring, FD002–004, сетевой размеченный датасет
