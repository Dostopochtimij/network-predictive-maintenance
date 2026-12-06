"""Generate the project notebooks (01-04) as .ipynb files.

Prerequisites: docker compose (postgres) running, `python -m src.etl_pipeline` and
`python -m src.models.train` finished. Then execute:
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = r"""
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

FIG = ROOT / 'docs' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option('display.max_columns', 40)
pd.set_option('display.width', 160)
sns.set_theme(style='whitegrid')
"""


def nb(cells: list[tuple[str, str]]) -> dict:
    out = []
    for i, (kind, source) in enumerate(cells):
        lines = source.strip("\n").split("\n")
        cell = {"id": f"cell-{i:02d}", "cell_type": kind, "metadata": {}, "source": [line + "\n" for line in lines[:-1]] + [lines[-1]]}
        if kind == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        out.append(cell)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": out,
    }


def write(name: str, cells: list[tuple[str, str]]) -> None:
    path = NB_DIR / name
    path.write_text(json.dumps(nb(cells), indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", path)


DATA_PREPARATION = [
    (
        "markdown",
        """# 01. Данные: загрузка в PostgreSQL, EDA, очистка, слои

**Задача:** предсказать отказ коммутатора доступа (D-Link DES-1100/1210/1228/3052/3200, TP-Link T2600G/T2700G) в ближайшие 7 суток по суточной телеметрии SNMP/syslog.

**Данные.** Синтетический парк провайдера: 500 площадок (чердак, подъезд, подвал, узел связи), 2025 год — история (HIST), январь 2026 — эксплуатационный период (OPS), который проигрывается через Kafka. Генератор использует реальную погоду региона (Open-Meteo) и характеристики моделей из даташитов, а также пять механизмов отказа: блок питания (psu), перегрев (thermal), выгорание портов от грозы (port_surge), деградация оптики (optics) и внезапный отказ без предвестников (sudden). В сырые файлы намеренно добавлены грязные данные: дубли, сбои датчиков, разное написание моделей и площадок.

Ноутбук читает данные из PostgreSQL, куда их загрузил `python -m src.etl_pipeline`:

| Слой | Таблицы | Назначение |
|---|---|---|
| RAW | `raw.load_batches`, `raw.device_inventory`, `raw.switch_telemetry`, `raw.failure_tickets` | неизменяемые исходные данные + метаданные загрузки (md5, размер, строки) |
| Cleaned | `cleaned.*`, `cleaned.cleaning_log`, `cleaned.quality_report` | дедупликация, валидация диапазонов, нормализация категорий, импутация |
| Features | `features.device_daily` | метка (суток до заявки об отказе), окна 7/30 суток, тренды, атрибуты устройства |
| Enriched | `enriched.model_specs`, `enriched.weather_daily`, `enriched.device_daily` | характеристики из даташитов и погода (web scraping / API), индексы здоровья, счётчик аномалий |
| Feature store / Mart | `feature_store.*`, `mart.*` | offline-хранилище признаков, витрина состояния парка |""",
    ),
    (
        "code",
        SETUP
        + r"""
from sqlalchemy import text
from sklearn.metrics import roc_auc_score
from src.utils.db import get_engine
from src.data.catalog import catalog_frame, SITE_TYPE_LABELS
from src.data.columns import METRICS, METRIC_DICTIONARY, FEATURE_COLUMNS, SELECTION_DROPPED, TARGET_COLUMN, HEALTH_INDEX_COLUMNS
from src.etl_pipeline import read_raw_batch

engine = get_engine()
def q(sql, **params):
    return pd.read_sql(text(sql), engine, params=params)
""",
    ),
    ("markdown", "## 1. RAW-слой: партии загрузки и неизменяемость"),
    (
        "code",
        r"""
batches = q('SELECT batch_id, source_system, source_file, file_md5, file_size_bytes, row_count, loaded_at FROM raw.load_batches ORDER BY batch_id')
display(batches)
display(q('SELECT dataset, COUNT(*) AS rows, COUNT(DISTINCT device_id) AS devices, MIN(obs_date) AS first_day, MAX(obs_date) AS last_day '
          'FROM raw.switch_telemetry GROUP BY dataset ORDER BY dataset'))
""",
    ),
    (
        "code",
        r"""
# Проверка триггера: изменение RAW должно отклоняться (транзакция в любом случае откатывается)
for stmt in ['UPDATE raw.switch_telemetry SET temp_c = 0 WHERE id = (SELECT MIN(id) FROM raw.switch_telemetry)',
             'DELETE FROM raw.failure_tickets WHERE id = (SELECT MIN(id) FROM raw.failure_tickets)']:
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            conn.execute(text(stmt))
            print('ВНИМАНИЕ: операция прошла —', stmt.split()[0])
        except Exception as exc:
            print(f'{stmt.split()[0]:6s} отклонён:', str(getattr(exc, 'orig', exc)).splitlines()[0])
        finally:
            trans.rollback()
""",
    ),
    (
        "markdown",
        "Повторный запуск ETL с тем же файлом не создаёт новую партию: файл узнаётся по md5 (`file_md5 UNIQUE`). Так загрузка идемпотентна и каждая строка прослеживается до исходного файла.",
    ),
    ("markdown", "## 2. Парк: модели, размещение, инвентарь"),
    (
        "code",
        r"""
display(catalog_frame())
inv_batch = int(batches.loc[batches['source_file'].str.contains('inventory'), 'batch_id'].iloc[-1])
inv_raw = read_raw_batch(engine, 'inventory', inv_batch)
print('RAW инвентарь:', inv_raw.shape, '| дублей device_id:', int(inv_raw.duplicated('device_id').sum()))
print('Написания моделей в RAW:', inv_raw['model'].nunique(), '→ в каталоге', len(catalog_frame()))
display(inv_raw['model'].value_counts().to_frame('RAW: строк').head(20))
""",
    ),
    (
        "code",
        r"""
inv = q('SELECT * FROM cleaned.device_inventory')
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
inv['model'].value_counts().sort_values().plot.barh(ax=axes[0], color='steelblue')
axes[0].set_title(f'Парк по моделям (cleaned, {len(inv)} устройств с заменами)')
pd.crosstab(inv['site_type'].map(SITE_TYPE_LABELS), inv['uplink_fiber'].map({True: 'оптика', False: 'медь'})).plot.bar(ax=axes[1], stacked=True, rot=0)
axes[1].set_title('Размещение и тип аплинка'); axes[1].set_xlabel('')
plt.tight_layout(); plt.savefig(FIG / '01_fleet.png', dpi=120); plt.show()
print('Без заземления:', f"{(~inv['grounding_ok']).mean():.0%}", '| с ИБП:', f"{inv['has_ups'].mean():.0%}", '| в кольце:', f"{inv['ring_member'].mean():.0%}")
""",
    ),
    ("markdown", "## 3. EDA сырой телеметрии (HIST, 2025)"),
    (
        "code",
        r"""
tel_batch = int(batches.loc[batches['source_file'].str.contains('telemetry_2025'), 'batch_id'].iloc[-1])
raw = read_raw_batch(engine, 'telemetry', tel_batch)
print('Размер:', raw.shape, '| устройств:', raw['device_id'].nunique())
print('Дубли (device_id, obs_date):', int(raw.duplicated(['device_id', 'obs_date']).sum()))
lo = pd.Series({m: METRIC_DICTIONARY[m]['range'][0] for m in METRICS})
hi = pd.Series({m: METRIC_DICTIONARY[m]['range'][1] for m in METRICS})
summary = pd.concat([
    raw[METRICS].isna().mean().mul(100).rename('nan_%'),
    ((raw[METRICS] < lo) | (raw[METRICS] > hi)).sum().rename('вне_диапазона'),
    raw[METRICS].describe().T[['50%', 'min', 'max']],
    pd.Series({m: METRIC_DICTIONARY[m]['subsystem'] for m in METRICS}, name='подсистема'),
], axis=1)
display(summary.round(2))
print('Варианты прошивок (первые 10):', raw['firmware'].value_counts().head(10).to_dict())
""",
    ),
    (
        "markdown",
        """Что видно в сырых данных:
- **Структурные пропуски.** Температура есть не у всех моделей, DDM (оптический уровень) — только у оптических аплинков на моделях с поддержкой, диагностика кабеля — не у всех моделей. Такие NULL не ошибка, их нельзя импутировать медианой парка: признаки `temp_available` / `rx_available` сообщают модели, что датчика нет.
- **Сбои опроса.** Значения вне физического диапазона (−128 °C, отрицательные счётчики после переполнения и т. п.) — артефакты SNMP. Очистка заменяет их на NULL с последующей импутацией, ровно так же это делает потоковый consumer (`repair_reading`).
- **Дубли** (device_id, obs_date) — повторная выгрузка поллера.""",
    ),
    ("markdown", "## 4. Отказы, погода и баланс классов"),
    (
        "code",
        r"""
tickets = q('SELECT * FROM cleaned.failure_tickets')
tickets['failure_date'] = pd.to_datetime(tickets['failure_date'])
display(pd.crosstab(tickets['dataset'], tickets['failure_mode'], margins=True, margins_name='всего'))
weather = q('SELECT * FROM enriched.weather_daily ORDER BY date')
weather['date'] = pd.to_datetime(weather['date'])
w = weather.assign(month=weather['date'].dt.to_period('M').astype(str)).groupby('month').agg(thunder_days=('thunderstorm', 'sum'), temp_max=('temp_max_c', 'max'))
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
pd.crosstab(tickets['failure_date'].dt.to_period('M').astype(str), tickets['failure_mode']).plot.bar(stacked=True, ax=axes[0])
axes[0].set_title('Заявки об отказах по месяцам и причинам'); axes[0].set_xlabel('')
w['thunder_days'].plot.bar(ax=axes[1], color='slateblue', alpha=0.7, label='грозовых дней')
ax2 = axes[1].twinx(); ax2.plot(range(len(w)), w['temp_max'], color='tomato', marker='o', label='макс. t воздуха'); ax2.grid(False)
axes[1].set_title('Погода региона (Open-Meteo): грозы и жара'); axes[1].set_xlabel('')
axes[1].legend(loc='upper left'); ax2.legend(loc='upper right')
plt.tight_layout(); plt.savefig(FIG / '01_failures_weather.png', dpi=120); plt.show()
""",
    ),
    (
        "code",
        r"""
days = weather[['date', 'thunderstorm']].copy()
days['thunder_3d'] = days['thunderstorm'].astype(int).rolling(3, min_periods=1).max()
by_mode = tickets.groupby(['failure_date', 'failure_mode']).size().unstack(fill_value=0)
days = days.join(by_mode, on='date').fillna(0)
cmp = days.groupby('thunder_3d')[['port_surge', 'psu', 'thermal', 'optics']].mean().rename(index={0: 'нет грозы 3 суток', 1: 'гроза за 3 суток'})
display(cmp.round(3).rename_axis('отказов в день'))
print(f"Выгорание портов в грозовые периоды чаще в {cmp.loc['гроза за 3 суток', 'port_surge'] / cmp.loc['нет грозы 3 суток', 'port_surge']:.1f} раза")
""",
    ),
    (
        "code",
        r"""
display(q("SELECT dataset, label_status, will_fail_within_7, COUNT(*) AS rows FROM enriched.device_daily GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"))
""",
    ),
    (
        "markdown",
        "Метка `will_fail_within_7 = 1`, если до ближайшей заявки об аварийной замене ≤ 7 суток. Последние 7 суток каждого периода — `censored`: исход ещё не известен, в обучение и оценку они не идут. Доля положительных строк около 0.4 %, поэтому основная метрика качества ранжирования — PR-AUC, а не accuracy/ROC-AUC.",
    ),
    ("markdown", "## 5. Предвестники отказа: «чем больше аномалий, тем выше риск»"),
    (
        "code",
        r"""
enr = q("SELECT * FROM enriched.device_daily WHERE dataset = 'HIST'")
enr['obs_date'] = pd.to_datetime(enr['obs_date'])
near = enr[enr['days_to_failure'].le(30)].copy()
near['failure_date'] = near['obs_date'] + pd.to_timedelta(near['days_to_failure'].astype(int), unit='D')
near = near.merge(tickets[['device_id', 'failure_date', 'failure_mode']], on=['device_id', 'failure_date'], how='left')
healthy = enr[enr['days_to_failure'].isna() | (enr['days_to_failure'] > 60)]
signals = {'psu': ('reboots_7d', 'перезагрузки за 7 сут'), 'thermal': ('temp_max_7d', 'макс. t платы за 7 сут, °C'),
           'port_surge': ('port_flaps_7d_log', 'log флапов портов за 7 сут'), 'optics': ('rx_drop_30d', 'падение rx SFP, дБ')}
fig, axes = plt.subplots(1, 5, figsize=(22, 3.8))
for ax, (mode, (col, label)) in zip(axes, signals.items()):
    g = near[near['failure_mode'] == mode].groupby('days_to_failure')[col].mean()
    ax.plot(g.index, g.values, marker='o', color='crimson', label=f'перед отказом {mode}')
    ax.axhline(healthy[col].mean(), ls='--', color='grey', label='здоровые дни')
    ax.axvspan(0, 7, color='orange', alpha=0.12)
    ax.invert_xaxis(); ax.set_title(label); ax.set_xlabel('суток до отказа'); ax.legend(fontsize=8)
known = enr[enr['label_status'] == 'known']
risk = known.groupby(known['anomaly_count_7d'].clip(upper=40) // 5 * 5)[TARGET_COLUMN].mean().mul(100)
risk.plot.bar(ax=axes[4], color='darkred', rot=0)
axes[4].set_title('Доля дней «отказ ≤ 7 сут», %'); axes[4].set_xlabel('anomaly_count_7d (корзины по 5)')
plt.tight_layout(); plt.savefig(FIG / '01_precursors.png', dpi=120); plt.show()
""",
    ),
    (
        "markdown",
        """- **psu**: за 1–3 недели до отказа блока питания растут перезагрузки и потери опроса (просадки питания); у устройств без ИБП и на чердаках отказов больше.
- **thermal**: перегрев развивается вместе с жарой; для моделей без вентилятора и на чердаках запас до предела из даташита (`temp_margin_c`) мал.
- **port_surge**: грозы → флапы портов, ошибки CRC, КЗ/обрыв пары по диагностике кабеля, срабатывания storm control.
- **optics**: rx-уровень SFP плавно падает (деградация лазера, грязный коннектор), растут флапы аплинка и перестроения кольца STP/ERPS.
- **Счётчик аномалий** (число метрик с robust z > 3 относительно профиля той же модели, сумма за 7 суток) монотонно связан с риском — это и есть правило «чем больше аномалий, тем выше риск». Его используем как статус-кво мониторинга (контрольная группа A/B) и как признак модели.""",
    ),
    ("markdown", "## 6. Очистка и качество данных"),
    (
        "code",
        r"""
display(q("SELECT step_no, table_name, step, rule, rows_before, rows_after, rows_affected FROM cleaned.cleaning_log "
          "WHERE run_id = (SELECT run_id FROM cleaned.cleaning_log ORDER BY run_at DESC LIMIT 1) ORDER BY step_no"))
quality = q("SELECT layer, completeness, uniqueness, validity, consistency, timeliness, overall FROM cleaned.quality_report "
            "WHERE run_id = (SELECT run_id FROM cleaned.quality_report ORDER BY measured_at DESC LIMIT 1) ORDER BY layer")
display(quality)
""",
    ),
    ("markdown", "## 7. Отбор признаков"),
    (
        "code",
        r"""
sel = q("SELECT temp_c, temp_max_7d, mem_used_pct, util_max_7d, will_fail_within_7 FROM features.device_daily "
        "WHERE dataset = 'HIST' AND label_status = 'known'")
y_sel = sel[TARGET_COLUMN].astype(int)
print('corr(temp_c, temp_max_7d) =', round(sel['temp_c'].corr(sel['temp_max_7d']), 3))
dropped = pd.DataFrame({c: {'ROC-AUC': roc_auc_score(y_sel, sel[c].fillna(sel[c].median())), 'причина': SELECTION_DROPPED[c]}
                        for c in ['temp_c', 'mem_used_pct', 'util_max_7d']}).T
display(dropped)

y = known[TARGET_COLUMN].astype(int)
auc = pd.Series({c: roc_auc_score(y, known[c].fillna(known[c].median())) for c in FEATURE_COLUMNS})
separability = (auc - 0.5).abs().add(0.5).sort_values()
fig, ax = plt.subplots(figsize=(9, 9))
colors = ['darkred' if c in HEALTH_INDEX_COLUMNS or c.startswith('anomaly') else 'steelblue' for c in separability.index]
separability.plot.barh(ax=ax, color=colors)
ax.axvline(0.5, color='grey', ls='--'); ax.set_xlim(0.45, 1)
ax.set_title(f'Одномерная разделимость {len(FEATURE_COLUMNS)} отобранных признаков: max(AUC, 1−AUC)\n(красные — индексы здоровья и счётчики аномалий)')
plt.tight_layout(); plt.savefig(FIG / '01_feature_auc.png', dpi=120); plt.show()
corr = known[FEATURE_COLUMNS].corr().abs()
pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().sort_values(ascending=False).head(8)
display(pairs.rename('|r|').round(3).to_frame())
""",
    ),
    ("markdown", "## 8. Слои, Feature Store и витрина"),
    (
        "code",
        r"""
counts = q('''
SELECT 'raw.switch_telemetry' AS table_name, COUNT(*) AS rows FROM raw.switch_telemetry
UNION ALL SELECT 'cleaned.switch_telemetry', COUNT(*) FROM cleaned.switch_telemetry
UNION ALL SELECT 'features.device_daily', COUNT(*) FROM features.device_daily
UNION ALL SELECT 'enriched.device_daily', COUNT(*) FROM enriched.device_daily
UNION ALL SELECT 'feature_store.device_features_offline', COUNT(*) FROM feature_store.device_features_offline
UNION ALL SELECT 'mart.device_health_snapshot', COUNT(*) FROM mart.device_health_snapshot''')
display(counts)
display(q('SELECT feature_group, source_layer, COUNT(*) AS features FROM feature_store.feature_registry WHERE is_active GROUP BY 1, 2 ORDER BY 1'))
display(q("SELECT * FROM feature_store.get_feature_history('SW-0017', 'anomaly_count_7d', DATE '2025-12-20')"))
""",
    ),
    (
        "code",
        r"""
display(q('SELECT health_status, COUNT(*) AS devices FROM mart.device_health_snapshot WHERE decommission_date IS NULL GROUP BY 1 ORDER BY 2'))
display(q('SELECT * FROM mart.v_fleet_health_overview'))
rel = q('SELECT * FROM mart.v_model_reliability')
afr = rel.groupby('model').apply(lambda g: 100 * g['failures'].sum() / g['device_years'].astype(float).sum()).sort_values()
site = rel.groupby('site_type').apply(lambda g: 100 * g['failures'].sum() / g['device_years'].astype(float).sum()).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
afr.plot.barh(ax=axes[0], color='teal'); axes[0].set_title('Годовая частота отказов (AFR), % по моделям')
site.rename(index=SITE_TYPE_LABELS).plot.barh(ax=axes[1], color='peru'); axes[1].set_title('AFR, % по типу размещения')
plt.tight_layout(); plt.savefig(FIG / '01_mart_reliability.png', dpi=120); plt.show()
""",
    ),
    ("markdown", "## Выводы\n__CONCLUSIONS_01__"),
]

BASELINE = [
    (
        "markdown",
        """# 02. Baseline: логистическая регрессия

Разбиение по устройствам (80/20 device_id, `train_test_device_split`): один коммутатор целиком в train или в test, иначе соседние сутки одного устройства дают утечку. Валидация — GroupKFold(5) по device_id.

Порог выбирается на **out-of-fold** предсказаниях train: минимум ожидаемой стоимости ошибок (пропуск отказа = 10, ложный выезд = 1) при ограничениях Recall ≥ 0.85 и FPR < 0.15 на худшем фолде. Test используется только для проверки.""",
    ),
    (
        "code",
        SETUP
        + r"""
import logging
logging.basicConfig(level=logging.WARNING, force=True)
from sklearn.metrics import ConfusionMatrixDisplay
from src.data.columns import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.features import train_test_device_split
from src.models.metrics import classification_report_dict, expected_cost, false_positive_rate
from src.models.train import BASELINE, SEED, anomaly_rule, error_analysis, load_dataset, load_tickets, model_specs, run_candidate

df = load_dataset('HIST')
train_df, test_df = train_test_device_split(df, test_ratio=0.2, seed=SEED)
data = {'train': train_df.reset_index(drop=True), 'test': test_df.reset_index(drop=True)}
split = pd.DataFrame({k: {'rows': len(v), 'devices': v['device_id'].nunique(), 'positive_rows': int(v[TARGET_COLUMN].sum()),
                          'positive_rate_%': 100 * v[TARGET_COLUMN].mean()} for k, v in data.items()}).T
display(split.round(3))
""",
    ),
    (
        "code",
        r"""
res = run_candidate(BASELINE, model_specs()[BASELINE].factory(), data)
print(f"CV PR-AUC по фолдам: {np.round(res['cv_fold_pr_auc'], 3)} → {res['cv_pr_auc_mean']:.3f} ± {res['cv_pr_auc_std']:.3f}")
print('OOF порог:', f"{res['threshold']:.4g}", '| выполним на худшем фолде:', res['oof_feasible'],
      '| worst-fold recall / FPR:', round(res['oof_metrics']['worst_fold_recall'], 3), '/', round(res['oof_metrics']['worst_fold_fpr'], 4))
""",
    ),
    (
        "code",
        r"""
y_tr = data['train'][TARGET_COLUMN].to_numpy()
oof = res['oof_proba']
grid = np.unique(np.concatenate([np.geomspace(1e-3, 0.99, 120), [res['threshold']]]))
curve = pd.DataFrame([{'threshold': t,
                       'recall': classification_report_dict(y_tr, (oof >= t).astype(int))['recall'],
                       'fpr': false_positive_rate(y_tr, (oof >= t).astype(int)),
                       'cost_per_1000': expected_cost(y_tr, (oof >= t).astype(int))} for t in grid])
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
curve.plot(x='threshold', y=['recall', 'fpr'], ax=ax[0], logx=True)
ax[0].axhline(0.85, color='green', ls=':'); ax[0].axhline(0.15, color='red', ls=':')
curve.plot(x='threshold', y='cost_per_1000', ax=ax[1], color='purple', logx=True)
for a in ax:
    a.axvline(0.5, color='grey', ls='--', label='0.5'); a.axvline(res['threshold'], color='black', label='OOF-порог'); a.legend()
ax[0].set_title('OOF: Recall и FPR (зелёная — цель Recall, красная — лимит FPR)'); ax[1].set_title('Ожидаемая стоимость ошибок на 1000 устройство-суток')
plt.tight_layout(); plt.savefig(FIG / '02_baseline_threshold.png', dpi=120); plt.show()
""",
    ),
    (
        "code",
        r"""
y_te = data['test'][TARGET_COLUMN].to_numpy()
proba = res['test_proba']
rows = {}
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (label, thr) in zip(ax, [('0.5', 0.5), ('OOF', res['threshold'])]):
    pred = (proba >= thr).astype(int)
    m = classification_report_dict(y_te, pred, proba)
    rows[f'порог {label} = {thr:.4g}'] = {k: m[k] for k in ['recall', 'fpr', 'precision', 'f1', 'pr_auc', 'roc_auc', 'cost_per_1000']}
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=a, colorbar=False)
    a.set_title(f'Порог {thr:.4g}')
plt.tight_layout(); plt.show()
display(pd.DataFrame(rows).T.round(4))
""",
    ),
    ("markdown", "## Сравнение со статус-кво: правило по счётчику аномалий"),
    (
        "code",
        r"""
rule = anomaly_rule(data)
print(f"Правило: тревога при anomaly_count_7d ≥ {rule['k']} (k выбран на train по тем же ограничениям)")
display(pd.DataFrame({'правило аномалий': rule['test_metrics'], 'baseline LR': rows[f"порог OOF = {res['threshold']:.4g}"]}).T.round(4))
score = data['train']['anomaly_count_7d'].to_numpy()
probe = pd.DataFrame([{'k': k, 'recall': classification_report_dict(y_tr, (score >= k).astype(int))['recall'],
                       'fpr': false_positive_rate(y_tr, (score >= k).astype(int))} for k in range(4, 25, 2)]).set_index('k')
display(probe.T.round(3))
""",
    ),
    ("markdown", "## Анализ ошибок baseline"),
    (
        "code",
        r"""
frame = data['test'][['device_id', 'obs_date', 'days_to_failure', TARGET_COLUMN]].copy()
frame['proba'], frame['pred'] = proba, (proba >= res['threshold']).astype(int)
err = error_analysis(frame, load_tickets())
print('FN по суткам до отказа:', err['fn_by_days_to_failure'])
print('FP по суткам до отказа:', err['fp_by_days_to_failure'], f"| доля ранних предупреждений (≤ 30 сут): {err['fp_early_warning_share']:.2f}")
print(f"Отказов поймано за ≤ 7 суток: {err['failures_detected_share']:.0%} из {err['failures_total']}, медиана опережения первой тревоги: {err['median_first_alert_lead_days']} сут")
display(pd.DataFrame(err['by_failure_mode']).T)
coef = pd.Series(res['estimator'].named_steps['clf'].coef_[0], index=FEATURE_COLUMNS)
coef.reindex(coef.abs().sort_values().index).tail(15).plot.barh(figsize=(8, 5), title='Коэффициенты LR (стандартизованные признаки), top-15', color='slateblue')
plt.tight_layout(); plt.savefig(FIG / '02_baseline_coefficients.png', dpi=120); plt.show()
""",
    ),
    ("markdown", "## Выводы\n__CONCLUSIONS_02__"),
]

EXPERIMENTS = [
    (
        "markdown",
        """# 03. Эксперименты: baseline + 3 алгоритма, HPO, проверка гипотез

Пайплайн `python -m src.models.train --n-iter 10` запускается до ноутбука (≈ 35 минут, основное время — Random Forest). Результаты сохраняются в `models/`, журнал — в `data/processed/train_log.txt`. Этапы:
1. Для каждой модели (LR, Random Forest, LightGBM, MLP): параметры по умолчанию, затем `RandomizedSearchCV` (10 итераций, GroupKFold(5) по device_id, метрика PR-AUC).
2. Порог по OOF-предсказаниям (минимум стоимости при ограничениях Recall/FPR на худшем фолде).
3. Финальная модель выбирается **без test**: сначала выполнимость бизнес-ограничений на OOF, затем лучший CV PR-AUC.
4. Гипотезы H1–H4 проверяются статистически: bootstrap по устройствам, McNemar, Mann-Whitney по фолдам.""",
    ),
    (
        "code",
        SETUP
        + r"""
exp = json.loads((ROOT / 'models' / 'experiment_results.json').read_text(encoding='utf-8'))
final = json.loads((ROOT / 'models' / 'final_metrics.json').read_text(encoding='utf-8'))
print('Финальная модель:', final['model_name'], '| порог', f"{final['threshold']:.4g}", '| бизнес-цели выполнены:', final['meets_business_targets'])
print('HPO:', final['hpo'])
rows = []
for name, r in exp.items():
    t = r['test_metrics']
    rows.append({'model': name, 'cv_pr_auc': r['cv_pr_auc_mean'], 'cv_std': r['cv_pr_auc_std'], 'threshold': r['threshold'],
                 'oof_feasible': r['oof_feasible'], 'worst_fold_recall': r['oof_metrics']['worst_fold_recall'],
                 'worst_fold_fpr': r['oof_metrics']['worst_fold_fpr'], 'test_recall': t['recall'], 'test_fpr': t['fpr'],
                 'test_precision': t['precision'], 'test_pr_auc': t['pr_auc'], 'cost_per_1000': t['cost_per_1000'],
                 'fit_s': r['fit_seconds'], 'hpo_s': r['hpo_seconds']})
cmp = pd.DataFrame(rows).set_index('model')
cmp.to_csv(ROOT / 'models' / 'experiments_comparison.csv')
display(cmp.round(4))
""",
    ),
    (
        "code",
        r"""
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
base = [n for n in exp if not n.endswith('_hpo') and n + '_hpo' in exp]
pd.DataFrame({'default': [exp[n]['cv_pr_auc_mean'] for n in base], 'HPO': [exp[n + '_hpo']['cv_pr_auc_mean'] for n in base]},
             index=base).plot.bar(ax=ax[0], rot=0)
ax[0].set_title('CV PR-AUC: параметры по умолчанию vs HPO')
folds = pd.DataFrame({n.replace('_hpo', ''): exp[n]['cv_fold_pr_auc'] for n in exp if n.endswith('_hpo')})
sns.boxplot(data=folds, ax=ax[1]); sns.stripplot(data=folds, ax=ax[1], color='black', size=4)
ax[1].set_title('PR-AUC по 5 фолдам GroupKFold (после HPO)')
plt.tight_layout(); plt.savefig(FIG / '03_experiments_comparison.png', dpi=120); plt.show()
for name in [n for n in exp if n.endswith('_hpo')]:
    print(f"{name:26s} HPO {exp[name]['hpo_seconds']:6.1f}s  best_params = {exp[name]['best_params']}")
""",
    ),
    ("markdown", "## Проверка гипотез"),
    (
        "code",
        r"""
hyp = json.loads((ROOT / 'models' / 'hypotheses.json').read_text(encoding='utf-8'))
def evidence(key, h):
    if key in ('H1', 'H4'):
        d = h['delta_pr_auc']
        return f"ΔPR-AUC={d['diff']:+.4f}, CI [{d['ci_low']:.4f}; {d['ci_high']:.4f}], фолды MW p={h['fold_test']['p_value']:.3f}"
    if key == 'H2':
        d = h['delta_pr_auc']
        return f"McNemar p={h['mcnemar']['p_value']:.3f}, ΔPR-AUC={d['diff']:+.4f}, CI [{d['ci_low']:.4f}; {d['ci_high']:.4f}]"
    d = h['delta_cost_per_1000']
    return (f"Δcost={d['diff']:+.1f}, CI [{d['ci_low']:.1f}; {d['ci_high']:.1f}]; recall 0.5→tuned: "
            f"{h['threshold_default']['recall']:.3f}→{h['threshold_tuned']['recall']:.3f}")
table = pd.DataFrame([{'H': k, 'гипотеза': h['statement'], 'критерий': h['criterion'], 'результат': evidence(k, h),
                       'статус': 'подтверждена' if h['confirmed'] else 'не подтверждена'} for k, h in hyp.items()]).set_index('H')
with pd.option_context('display.max_colwidth', 140):
    display(table)
""",
    ),
    (
        "code",
        r"""
pairs = {'H1: сырые суточные метрики → инженерные признаки': (hyp['H1']['raw_features'], hyp['H1']['engineered_features']),
         'H2: LR (HPO) → LightGBM (HPO)': (hyp['H2']['baseline'], hyp['H2']['lightgbm_hpo']),
         'H4: без веб-обогащения → с обогащением': (hyp['H4']['without_web'], hyp['H4']['with_web'])}
display(pd.DataFrame({k: {'CV PR-AUC до': a['cv_pr_auc'], 'CV PR-AUC после': b['cv_pr_auc'],
                          'test PR-AUC до': a['test']['pr_auc'], 'test PR-AUC после': b['test']['pr_auc']} for k, (a, b) in pairs.items()}).T.round(4))
""",
    ),
    ("markdown", "## Интерпретация и выбор модели\n__CONCLUSIONS_03__"),
]

FINAL = [
    (
        "markdown",
        """# 04. Финальная модель: глубокая оценка и подготовка к развёртыванию

Артефакт загружается через `src.models.loader.load_model`: проверяются обязательные ключи, порог, уникальность признаков и пробный `predict_proba`. Дальше: доверительные интервалы, важность признаков, ошибки по механизмам отказа, калибровка, задержка, out-of-time проверка на январе 2026, план A/B и мониторинг дрейфа.""",
    ),
    (
        "code",
        SETUP
        + r"""
import time
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve
from src.data.columns import TARGET_COLUMN
from src.data.features import suspected_subsystem
from src.models.loader import load_model, load_training_profile
from src.models.train import load_dataset
from src.monitoring.drift import build_profile, drift_report

art = load_model()
metrics = json.loads((ROOT / 'models' / 'final_metrics.json').read_text(encoding='utf-8'))
preds = pd.read_csv(ROOT / 'data' / 'processed' / 'test_predictions.csv', parse_dates=['obs_date'])
print({k: art[k] for k in ['model_name', 'model_version', 'threshold', 'failure_horizon', 'trained_at']})
print('Признаков:', len(art['feature_columns']), '| версии:', art['versions'])
""",
    ),
    (
        "code",
        r"""
y = preds[TARGET_COLUMN].to_numpy()
final_col = f"proba_{art['model_name']}"
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for col in [c for c in preds.columns if c.startswith('proba_')]:
    p, r, _ = precision_recall_curve(y, preds[col])
    ax[0].plot(r, p, lw=2.5 if col == final_col else 1, label=col[6:])
ax[0].set(title='Precision-Recall (test, 20% устройств)', xlabel='Recall', ylabel='Precision'); ax[0].axvline(0.85, color='green', ls=':')
ax[0].legend(fontsize=8)
ConfusionMatrixDisplay.from_predictions(y, (preds[final_col] >= art['threshold']).astype(int), ax=ax[1], colorbar=False)
ax[1].set_title(f"{art['model_name']} @ {art['threshold']:.4g}")
plt.tight_layout(); plt.savefig(FIG / '04_final_curves.png', dpi=120); plt.show()
ci = pd.DataFrame(metrics['bootstrap_ci_95']).T
ci.insert(0, 'test', [metrics['test_metrics'][k] for k in ci.index])
display(ci.round(4))
print('Бизнес-цели (Recall ≥ 0.85, FPR < 0.15, p95 < 50 мс):', metrics['meets_business_targets'])
""",
    ),
    (
        "code",
        r"""
imp = pd.DataFrame(metrics['permutation_importance']).set_index('feature').head(15)
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
imp['importance'].iloc[::-1].plot.barh(xerr=imp['std'].iloc[::-1], ax=ax[0], color='teal')
ax[0].set_title('Permutation importance (падение PR-AUC), top-15')
events = pd.DataFrame(metrics['error_analysis']['events'])
shown = events[events['detected_within_horizon']].groupby('failure_mode').head(1).head(5)
for _, ev in shown.iterrows():
    fdate = pd.Timestamp(ev['failure_date'])
    d = preds[(preds['device_id'] == ev['device_id']) & (preds['obs_date'] < fdate) & (preds['obs_date'] >= fdate - pd.Timedelta(days=30))]
    ax[1].plot((fdate - d['obs_date']).dt.days, d[final_col], marker='.', label=f"SW-{int(ev['device_id']):04d} ({ev['failure_mode']})")
ax[1].axhline(art['threshold'], color='black', ls='--', label='порог'); ax[1].axvspan(0, 7, color='orange', alpha=0.12)
ax[1].set(xlim=(30, 0), yscale='log', title='Вероятность отказа в последние 30 суток перед заявкой', xlabel='суток до отказа')
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / '04_importance_trajectories.png', dpi=120); plt.show()
""",
    ),
    ("markdown", "## Анализ ошибок и калибровка"),
    (
        "code",
        r"""
err = metrics['error_analysis']
print('FN:', err['false_negatives'], '| по суткам до отказа:', err['fn_by_days_to_failure'])
print('FP:', err['false_positives'], '| по суткам до отказа:', err['fp_by_days_to_failure'], f"| ранние предупреждения (≤ 30 сут): {err['fp_early_warning_share']:.0%}")
print(f"Отказов поймано за ≤ 7 суток: {err['failures_detected_share']:.0%} из {err['failures_total']}, медиана опережения первой тревоги {err['median_first_alert_lead_days']} сут")
print(f"Устройств с ложными тревогами вдали от отказа: {err['devices_with_false_alarms']} из {err['devices_total']}")
display(pd.DataFrame(err['by_failure_mode']).T.assign(share=lambda d: (d['detected'] / d['failures']).round(2)))
display(pd.DataFrame(metrics['reliability']).round(4))
""",
    ),
    (
        "code",
        r"""
# Подсказка инженеру: какая подсистема виновата (по максимальному индексу здоровья)
test = load_dataset('HIST').merge(preds[['device_id', 'obs_date']].assign(obs_date=lambda d: d['obs_date'].dt.date), on=['device_id', 'obs_date'])
test['proba'] = art['model'].predict_proba(test[art['feature_columns']].astype(float))[:, 1]
alerts = test[test['proba'] >= art['threshold']].copy()
alerts['suspected'] = [suspected_subsystem(r) for r in alerts[art['feature_columns']].to_dict(orient='records')]
ev = events.dropna(subset=['failure_mode']).assign(failure_date=lambda d: pd.to_datetime(d['failure_date']))
alerts['failure_date'] = pd.to_datetime(alerts['obs_date']) + pd.to_timedelta(alerts['days_to_failure'].fillna(10_000), unit='D')
hit = alerts[alerts['days_to_failure'] <= 7].merge(ev[['device_id', 'failure_date', 'failure_mode']], on=['device_id', 'failure_date'])
display(pd.crosstab(hit['failure_mode'], hit['suspected'], normalize='index').round(2))
""",
    ),
    ("markdown", "## Задержка инференса"),
    (
        "code",
        r"""
sample = test[art['feature_columns']].astype(float).sample(300, random_state=0)
timings = []
for i in range(len(sample)):
    t0 = time.perf_counter(); art['model'].predict_proba(sample.iloc[[i]]); timings.append((time.perf_counter() - t0) * 1000)
print(f"Локально сейчас: p50 {np.percentile(timings, 50):.2f} мс, p95 {np.percentile(timings, 95):.2f} мс")
print('При обучении:', {k: round(v, 2) for k, v in metrics['latency'].items()})
""",
    ),
    (
        "markdown",
        "## Out-of-time проверка: январь 2026\nПериод, который проигрывается через Kafka. Признаки считаются с историей декабря, метки — по январским заявкам; модель этот период не видела ни при обучении, ни при выборе порога.",
    ),
    (
        "code",
        r"""
ops = metrics['operating_period']
print('Строк:', ops['rows'], '| устройств:', ops['devices'], '| положительных строк:', ops['positive_rows'])
print('Построчно:', ops['row_level'])
print(f"Отказов: {ops['failures']}, поймано за ≤ 7 суток: {ops['failures_detected']}; устройств с ложными тревогами: {ops['devices_with_false_alarms']}")
display(pd.DataFrame(ops['events']))
""",
    ),
    ("markdown", "## A/B-тест: план и офлайн-прокси"),
    (
        "code",
        r"""
ab = metrics['ab_test']
with pd.option_context('display.max_colwidth', 160):
    display(pd.Series(ab['design']).to_frame('design'))
print('Контроль (правило по счётчику аномалий) на test:', ab['control_rule_test_metrics'])
proxy = ab['offline_proxy']
display(pd.DataFrame({'A: правило аномалий': proxy['arm_a'], 'B: ML-модель': proxy['arm_b']}).round(4))
print('z-тест FPR:', proxy['fpr_test'])
print('z-тест Recall:', proxy['recall_test'])
print('Стоимость по устройствам (Mann-Whitney):', proxy['cost_test_by_unit'])
print('Размер выборки:', ab['sample_size'])
""",
    ),
    ("markdown", "## Мониторинг дрейфа (PSI)"),
    (
        "code",
        r"""
profile = load_training_profile()
hist = load_dataset('HIST', known_only=False)
ops_feats = load_dataset('OPS', known_only=False)
month = pd.to_datetime(hist['obs_date']).dt.month
january_profile = build_profile(hist[month == 1], art['feature_columns'])
reports = {
    'январь 2026 (OPS) vs профиль train': drift_report(profile, ops_feats),
    'январь 2025 vs профиль train': drift_report(profile, hist[month == 1]),
    'июль 2025 vs профиль train': drift_report(profile, hist[month == 7]),
    'январь 2026 vs профиль января 2025': drift_report(january_profile, ops_feats),
}
display(pd.DataFrame({k: {'max_psi': r['max_psi'], 'status': r['status'], 'drifted_features': len(r['drifted_features'])}
                      for k, r in reports.items()}).T)
psi = pd.DataFrame({k: {f: v['psi'] for f, v in r['features'].items()} for k, r in reports.items()})
psi.sort_values('январь 2026 (OPS) vs профиль train').tail(10).plot.barh(figsize=(10, 5.5), title='PSI по признакам (пороги 0.1 / 0.25)')
plt.axvline(0.1, color='orange', ls='--'); plt.axvline(0.25, color='red', ls='--')
plt.tight_layout(); plt.savefig(FIG / '04_drift_psi.png', dpi=120); plt.show()
""",
    ),
    ("markdown", "__CONCLUSIONS_DRIFT__"),
    ("markdown", "## Артефакты развёртывания"),
    (
        "code",
        r"""
for f in sorted((ROOT / 'models').iterdir()):
    if f.is_file() and f.name != '.gitkeep':
        print(f'{f.name:28s} {f.stat().st_size / 1024:8.1f} KB')
print()
print((ROOT / 'models' / 'requirements-model.txt').read_text())
""",
    ),
    ("markdown", "## Выводы\n__CONCLUSIONS_04__"),
]

CONCLUSIONS = {
    "__CONCLUSIONS_01__": """- **RAW.** 5 партий: инвентарь, телеметрия 2025 и января 2026, заявки. Всего 197 087 суточных показаний 588 устройств и 108 заявок об аварийной замене. Триггеры отклоняют UPDATE/DELETE, md5 делает загрузку идемпотентной.
- **Грязные данные найдены и исправлены:**
  - 727 дублей (device_id, obs_date);
  - 31 написание 7 моделей, нормализованные площадки и прошивки (9 068 строк);
  - 356 значений вне физического диапазона (−128 °C, 255 % CPU, отрицательные счётчики) заменены на NULL;
  - пропуски импутированы, выбросы помечены, а не удалены.

  Итоговое качество: 99.60 → 99.79 по 5 измерениям.
- **Сезонность отказов.** Выгорание портов приходится на грозовые июль–август (в 12.5 раза чаще в грозовые периоды), перегрев — на летнюю жару, отказы БП идут круглый год. Это подтверждает идеи предметной области: флапы, штормы, КЗ/обрыв по диагностике кабеля, грозы, нагрев, оптический уровень, перезагрузки.
- **Предвестники** видны за 2–4 недели. Счётчик одновременных аномалий монотонно связан с риском: при `anomaly_count_7d` ≥ 35 отказ в 7 суток наступает примерно в половине случаев. Счётчики аномалий и индексы здоровья — самые разделяющие признаки (AUC до 0.91).
- **Класс «отказ»** — 0.4 % устройство-суток. Метрика модели — PR-AUC, разбиение и CV — по устройствам.
- **Признаки.** Отобран 41 признак: исключены коллинеарная `temp_c` и неинформативные `mem_used_pct`, `util_max_7d`. Признаки сгруппированы в 7 групп реестра feature store.
- **Витрина.** AFR выше всего у DES-3052 (вентилятор, 48 портов) и на чердаках. Правило «anomaly_count_7d ≥ 12» предупреждает за ≥ 7 суток о 78 % отказов, но срабатывает и на 11 % здоровых дней — это статус-кво для A/B.""",
    "__CONCLUSIONS_02__": """- **Baseline:** логистическая регрессия с `class_weight='balanced'`, CV PR-AUC 0.477 ± 0.126. Большой разброс по фолдам: отказов мало (≈ 80 устройств с отказом в train), и состав фолда сильно влияет на результат.
- **OOF-порог 0.114 невыполним на худшем фолде:** Recall 0.80, FPR 0.18. На test (116 устройств) он случайно укладывается в цели (Recall 0.92, FPR 0.13). Правило выбора модели требует выполнимости на худшем фолде, поэтому baseline по умолчанию в финал не проходит — это работа для HPO (ноутбук 03).
- **Статус-кво хуже по обоим требованиям сразу.** Правило по счётчику аномалий, настроенное на Recall ≥ 0.85, требует k = 4 и даёт FPR 0.44. Компромисс k = 10 даёт Recall 0.84 при FPR 0.16. Одним порогом на число аномалий требования не выполнить: нужна модель, которая взвешивает, какие именно метрики отклонились.
- **Ошибки baseline.** Пойманы 18 из 19 отказов test, медианное опережение первой тревоги — 24.5 суток; пропущен один отказ оптики. Ложные тревоги в основном приходятся на здоровые устройства (89 %), только 5 % из них — ранние предупреждения за 8–30 суток.""",
    "__CONCLUSIONS_03__": """- **HPO** улучшил CV PR-AUC у всех моделей: LR 0.477 → 0.576, RF 0.583 → 0.667, LightGBM 0.647 → 0.654, MLP 0.537 → 0.549.
- **Выполнимы на худшем фолде OOF** (Recall ≥ 0.85 и FPR < 0.15) только LR + HPO и RF + HPO. LightGBM без весов классов сжимает вероятности к нулю (рабочий порог ≈ 1e-6) и не держит FPR (0.16 на худшем фолде). MLP не держит Recall (0.79).
- **Финальная модель — `random_forest_hpo`:** выполнима и имеет лучший CV PR-AUC. Test в выборе не участвовал. Справочно на test LR + HPO даже немного дешевле по стоимости ошибок (FPR 0.075 против 0.097), но разница в пределах шума 19 тестовых отказов.
- **H1 не подтверждена.** По фолдам CV инженерные признаки лучше (Mann-Whitney p = 0.048, CV PR-AUC 0.578 → 0.667). На test ΔPR-AUC = −0.056 с CI [−0.145; 0.038], то есть значимого прироста нет. В рабочей точке инженерные признаки всё же снижают FPR с 0.112 до 0.097 при том же Recall. Вывод: суточные метрики коммутатора сами по себе информативны, окна и индексы дают устойчивость, но не доказанный прирост ранжирования.
- **H2 отклонена в обратную сторону.** LightGBM значимо хуже LR: ΔPR-AUC −0.090, CI < 0; McNemar p < 0.001, у LR больше исправленных ошибок.
- **H3 подтверждена.** Порог 0.5 у RF даёт Recall всего 0.37. OOF-порог даёт Recall 0.954, ΔRecall CI [0.39; 0.78] > 0, при этом выполнены обе цели. Цена — рост стоимости ошибок на 73 на 1000 устройство-суток: при доле отказов 0.4 % требование Recall ≥ 0.85 дороже, чем «молчать».
- **H4 не подтверждена.** Модель без веб-признаков (даташиты, погода) имеет тот же CV PR-AUC (0.667), на test ΔPR-AUC −0.024 с CI, включающим 0. Жара и грозы уже видны в собственной телеметрии устройства: температура платы, флапы, CRC. Ценность веб-обогащения — в объяснимости: запас до предела из даташита превращает тревогу «перезагрузки» в диагноз «перегрев» (ноутбук 04).""",
    "__CONCLUSIONS_DRIFT__": """**Находка мониторинга.** PSI против годового профиля train поднимает alert в любом отдельном месяце: и в январе, и в июле 2025, на тех же данных, на которых модель обучалась. Причина — сезонные признаки: температура воздуха, грозовые дни, температура платы. Даже против профиля января 2025 январь 2026 даёт alert. По реальной погоде он был заметно холоднее: средний дневной максимум −7.3 °C против +1.2 °C. Детектор сработал верно, но качество модели в этом месяце не пострадало: пойманы 5 из 5 отказов, FPR 0.044.

**Решение для продакшена:**
- дрейф погодных признаков — контекст для NOC, а не повод к переобучению;
- дрейф телеметрии устройств сравнивается с профилем того же сезона;
- переобучение запускается, когда PSI > 0.25 по телеметрии **и** падает онлайн-Recall по подтверждённым заявкам.""",
    "__CONCLUSIONS_04__": """- **Финальная модель** `random_forest_hpo` (300 деревьев, глубина 16, порог 0.0011) на отложенных 116 устройствах:
  - Recall 0.954 (CI 0.88–1.00) при цели ≥ 0.85;
  - FPR 0.097 (CI 0.075–0.117) при цели < 0.15;
  - p95 модели 18 мс, API в Docker с Redis — 22 мс (цель < 50 мс).

  Все требования выполнены.
- **По событиям** пойманы все 19 отказов test, медианное опережение первой тревоги — 25 суток. Пропуски строк (6 из 131) приходятся на 4–7 сутки до отказа: тревога по этим устройствам поднимается чуть позже начала горизонта.
- **Out-of-time, январь 2026:** пойманы 5 из 5 отказов, построчно Recall 0.86, FPR 0.044. Модель переносится на следующий период, несмотря на погодный дрейф.
- **Объяснимость.** Самые важные признаки — флапы портов, доля успешных опросов и потери опроса, индексы здоровья питания и портов, флапы аплинка, запас до предела температуры из даташита. Подсказка `suspected_subsystem` в тревоге NOC верна для 100 % отказов БП и оптики, 93 % выгораний портов и 51 % перегревов. Без правила по запасу температуры из даташита для перегревов было бы 9 %.
- **A/B.** Против правила аномалий (k = 4, выбрано ради Recall) модель снижает FPR с 0.46 до 0.09 при Recall 1.00 против 0.95. По стоимости на устройство разница значима: p < 1e-18. Для онлайн-теста нужно около 63 отказов на группу (MDE Recall 0.05). При текущих ≈ 100 отказах в год на весь парк это ≈ 15 месяцев, поэтому тест имеет смысл проводить на парке крупнее или с MDE 0.10.
- **Ограничения.** Precision низкая (3.6 % по строкам): цена требования Recall ≥ 0.85 при 0.4 % положительных. В потоке 7-дневное подавление повторов оставляет около 8.5 тревог в сутки на 500 коммутаторов (январский прогон через Kafka). Данные синтетические.""",
}


def fill(cells: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out = []
    for kind, source in cells:
        for key, value in CONCLUSIONS.items():
            source = source.replace(key, value)
        out.append((kind, source))
    return out


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    write("01_data_preparation.ipynb", fill(DATA_PREPARATION))
    write("02_baseline_model.ipynb", fill(BASELINE))
    write("03_model_experiments.ipynb", fill(EXPERIMENTS))
    write("04_final_model.ipynb", fill(FINAL))


if __name__ == "__main__":
    main()
