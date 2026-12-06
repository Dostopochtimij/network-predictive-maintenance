"""Generate the project notebooks (01-04) as .ipynb files.

Execute them afterwards (PostgreSQL from docker compose must be running, ETL loaded):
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

**Задача:** предсказать отказ турбовентиляторного двигателя в ближайшие 7 циклов (NASA C-MAPSS FD001).

Ноутбук читает данные из PostgreSQL, куда их загрузил `python -m src.etl_pipeline`:

| Слой | Таблицы | Назначение |
|---|---|---|
| RAW | `raw.load_batches`, `raw.sensor_readings`, `raw.rul_ground_truth` | неизменяемые исходные данные + метаданные загрузки (md5, размер, строки) |
| Cleaned | `cleaned.sensor_readings`, `cleaned.cleaning_log`, `cleaned.quality_report` | очищенные данные, журнал шагов очистки, оценка качества |
| Features | `features.engine_features` | RUL, целевая переменная, оконные признаки |
| Enriched | `enriched.*` | индексы здоровья подсистем, справочник сенсоров, метаданные data.gov (web scraping) |
| Feature store / Mart | `feature_store.*`, `mart.*` | offline-хранилище признаков, витрина состояния парка |""",
    ),
    (
        "code",
        SETUP
        + r"""
from sqlalchemy import text
from src.utils.db import get_engine
from src.data.columns import SENSOR_COLUMNS_USEFUL, SENSORS_DROP, TARGET_COLUMN
from src.data.features import add_rul_and_target
from src.etl_pipeline import read_raw_batch

engine = get_engine()
""",
    ),
    ("markdown", "## 1. RAW-слой: партии загрузки и неизменяемость"),
    (
        "code",
        r"""
batches = pd.read_sql('SELECT batch_id, source_system, source_file, file_md5, file_size_bytes, row_count, loaded_at '
                      'FROM raw.load_batches ORDER BY batch_id', engine)
display(batches)
display(pd.read_sql('SELECT dataset, batch_id, COUNT(*) AS rows, COUNT(DISTINCT unit_id) AS units '
                    'FROM raw.sensor_readings GROUP BY dataset, batch_id ORDER BY batch_id', engine))
""",
    ),
    (
        "code",
        r"""
# Проверка триггера: изменение RAW должно отклоняться (транзакция в любом случае откатывается)
for stmt in ['UPDATE raw.sensor_readings SET sensor_2 = 0 WHERE id = (SELECT MIN(id) FROM raw.sensor_readings)',
             'DELETE FROM raw.sensor_readings WHERE id = (SELECT MIN(id) FROM raw.sensor_readings)']:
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
        "Повторный запуск ETL с тем же файлом не создаёт новую партию: файл узнаётся по md5 (`file_md5 UNIQUE`). Так загрузка идемпотентна и прослеживается до исходного файла.",
    ),
    ("markdown", "## 2. EDA исходных данных (train FD001)"),
    (
        "code",
        r"""
train_batch = int(batches.loc[batches['source_file'].str.contains('train_FD001'), 'batch_id'].iloc[-1])
raw = read_raw_batch(engine, train_batch)
print('Размер:', raw.shape, '| двигателей:', raw['unit_id'].nunique())
print('Пропуски:', int(raw.isna().sum().sum()), '| дубли (unit_id, cycle):', int(raw.duplicated(['unit_id', 'cycle']).sum()))
display(raw.head())
display(raw.describe().T[['mean', 'std', 'min', 'max']].round(4))
""",
    ),
    (
        "code",
        r"""
# Информативность сенсоров: константные каналы не несут сигнала о деградации
info = pd.DataFrame({'std': raw.drop(columns=['unit_id', 'cycle']).std(),
                     'n_unique': raw.drop(columns=['unit_id', 'cycle']).nunique()})
info['decision'] = np.where(info.index.isin(SENSORS_DROP), 'drop (constant)',
                            np.where(info.index.isin(SENSOR_COLUMNS_USEFUL), 'keep', 'op setting'))
display(info.sort_values('std').round(5))
""",
    ),
    (
        "code",
        r"""
life = raw.groupby('unit_id')['cycle'].max()
labelled = add_rul_and_target(raw.copy())
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
life.plot.hist(bins=20, ax=ax[0], color='steelblue')
ax[0].set(title='Ресурс двигателей до отказа', xlabel='циклов')
labelled[TARGET_COLUMN].value_counts().sort_index().plot.bar(ax=ax[1], color=['seagreen', 'crimson'])
ax[1].set(title=f'Класс will_fail_within_7 (доля 1 = {labelled[TARGET_COLUMN].mean():.3f})', xlabel='')
plt.tight_layout(); plt.savefig(FIG / 'eda_life_and_balance.png', dpi=120); plt.show()
print(life.describe().round(1).to_dict())
""",
    ),
    (
        "code",
        r"""
# Тренды деградации: среднее значение сенсора по всем двигателям в зависимости от остаточного ресурса
key = ['sensor_4', 'sensor_7', 'sensor_11', 'sensor_12', 'sensor_15', 'sensor_21']
window = labelled[labelled['rul'] <= 150]
fig, axes = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
for ax, col in zip(axes.flat, key):
    g = window.groupby('rul')[col].agg(['mean', 'std'])
    ax.plot(g.index, g['mean'], color='navy')
    ax.fill_between(g.index, g['mean'] - g['std'], g['mean'] + g['std'], alpha=0.2)
    ax.axvline(7, color='crimson', ls='--', lw=1)
    ax.set_title(col)
axes.flat[0].invert_xaxis()
fig.supxlabel('RUL (циклов до отказа), красная линия — горизонт 7 циклов')
plt.tight_layout(); plt.savefig(FIG / 'eda_degradation_trends.png', dpi=120); plt.show()
""",
    ),
    (
        "code",
        r"""
corr = labelled[SENSOR_COLUMNS_USEFUL + ['rul']].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap='coolwarm', center=0, annot=True, fmt='.2f', annot_kws={'size': 7})
plt.title('Корреляции информативных сенсоров и RUL')
plt.tight_layout(); plt.savefig(FIG / 'eda_correlations.png', dpi=120); plt.show()
print('Сильнейшая связь с RUL:', corr['rul'].drop('rul').abs().sort_values(ascending=False).head(5).round(3).to_dict())
""",
    ),
    (
        "markdown",
        "## 3. Выбросы: шум или сигнал?\nСтандартное правило 1.5·IQR отмечает выбросы. Посмотрим, где они находятся на жизненном цикле двигателя.",
    ),
    (
        "code",
        r"""
rows = []
for col in SENSOR_COLUMNS_USEFUL:
    q1, q3 = labelled[col].quantile([0.25, 0.75]); iqr = q3 - q1
    mask = (labelled[col] < q1 - 1.5 * iqr) | (labelled[col] > q3 + 1.5 * iqr)
    if mask.any():
        rows.append({'sensor': col, 'outliers': int(mask.sum()),
                     'positive_share': labelled.loc[mask, TARGET_COLUMN].mean(),
                     'median_rul': labelled.loc[mask, 'rul'].median()})
outliers = pd.DataFrame(rows).sort_values('positive_share', ascending=False)
display(outliers.round(3))
print(f"Доля класса 1 во всей выборке: {labelled[TARGET_COLUMN].mean():.3f}")
""",
    ),
    (
        "markdown",
        "**Вывод.** Среди IQR-выбросов доля класса 1 в несколько раз выше средней 3.9 %, а медианный RUL выброса мал. Выбросы здесь — хвост деградации перед отказом, то есть сам целевой сигнал. Поэтому очистка выбросы только **помечает** (`is_outlier`), а обрезает лишь значения за пределами физических диапазонов датчиков.",
    ),
    ("markdown", "## 4. Очистка и качество данных"),
    (
        "code",
        r"""
log = pd.read_sql('SELECT step_no, step, rule, rows_before, rows_after, rows_affected FROM cleaned.cleaning_log '
                  'WHERE run_id = (SELECT run_id FROM cleaned.cleaning_log ORDER BY run_at DESC LIMIT 1) ORDER BY step_no', engine)
display(log)
quality = pd.read_sql('SELECT layer, completeness, uniqueness, validity, consistency, timeliness, overall FROM cleaned.quality_report '
                      'WHERE run_id = (SELECT run_id FROM cleaned.quality_report ORDER BY measured_at DESC LIMIT 1)', engine)
display(quality)
""",
    ),
    ("markdown", "## 5. Слои Features / Enriched и обогащение"),
    (
        "code",
        r"""
layers = pd.read_sql('''
SELECT 'raw.sensor_readings' AS layer, COUNT(*) AS rows FROM raw.sensor_readings
UNION ALL SELECT 'cleaned.sensor_readings', COUNT(*) FROM cleaned.sensor_readings
UNION ALL SELECT 'features.engine_features', COUNT(*) FROM features.engine_features
UNION ALL SELECT 'enriched.engine_features', COUNT(*) FROM enriched.engine_features
UNION ALL SELECT 'feature_store.engine_features_offline', COUNT(*) FROM feature_store.engine_features_offline
''', engine)
display(layers)
display(pd.read_sql('SELECT * FROM enriched.dataset_reference ORDER BY dataset', engine))
display(pd.read_sql('SELECT sensor, symbol, description, unit, subsystem, selected, selection_note FROM enriched.sensor_dictionary', engine))
""",
    ),
    (
        "markdown",
        "Таблица `dataset_reference` получена **web scraping** каталога data.gov (requests + BeautifulSoup, повтор с экспоненциальной задержкой; при недоступности сайта берётся сохранённый снимок, это видно по `enrichment_source`). Справочник сенсоров привязывает каждый канал к подсистеме. На его основе в enriched-слое считаются 4 индекса здоровья (thermal, pressure, speed, flow): среднее |z-score| относительно «здоровых» первых 30 циклов.",
    ),
    ("markdown", "## 6. Offline Feature Store и витрина"),
    (
        "code",
        r"""
registry = pd.read_sql('SELECT feature_name, transformation, source_layer, version, description FROM feature_store.feature_registry ORDER BY feature_name', engine)
print('Признаков в реестре:', len(registry))
with pd.option_context('display.max_colwidth', 70):
    display(registry.sample(8, random_state=1))
history = pd.read_sql("SELECT * FROM feature_store.get_feature_history('FD001:1', 'sensor_11_roll_mean_5')", engine)
ax = history.plot(x='event_cycle', y='feature_value', figsize=(9, 3), legend=False, title='FD001:1 sensor_11_roll_mean_5 (SQL-функция get_feature_history)')
plt.tight_layout(); plt.show()
try:
    pd.read_sql("SELECT * FROM feature_store.get_feature_history('FD001:1', 'sensor_11; DROP TABLE x')", engine)
except Exception as exc:
    print('Неизвестный признак отклонён:', str(getattr(exc, 'orig', exc)).splitlines()[0])
""",
    ),
    (
        "code",
        r"""
display(pd.read_sql('SELECT * FROM mart.v_fleet_health_overview', engine))
snap = pd.read_sql('SELECT unit_id, total_cycles, health_status, warning_lead_cycles, critical_lead_cycles FROM mart.unit_health_snapshot', engine)
fig, ax = plt.subplots(figsize=(8, 3))
snap['warning_lead_cycles'].plot.hist(bins=20, ax=ax, color='darkorange')
ax.set(title='За сколько циклов до отказа витрина впервые видит warning', xlabel='циклов')
plt.tight_layout(); plt.savefig(FIG / 'mart_warning_lead.png', dpi=120); plt.show()
""",
    ),
    (
        "markdown",
        """## Выводы
1. **Данные:** 100 двигателей, 20 631 цикл, без пропусков и дублей. Ресурс от 128 до 362 циклов. Целевой класс занимает 3.9 % строк, поэтому дальше нужны class weights, PR-AUC и подбор порога вместо accuracy.
2. **Сенсоры:** 7 каналов константны в FD001 (один режим работы) и отброшены на этапе очистки. У остальных монотонный тренд к отказу, сильнее всего у sensor_11, sensor_4, sensor_12 и sensor_7. Отсюда скользящие средние, дельты и индексы здоровья в признаках.
3. **Выбросы — это сигнал:** IQR-выбросы сосредоточены в последних циклах жизни. Удалять их нельзя, иначе пропадёт сигнал, который модель должна поймать.
4. **Слои:** RAW неизменяем (триггер) и прослеживаем (md5, партия). Очистка журналируется, качество измеряется по 5 измерениям. Признаки зарегистрированы в offline feature store с историей по SQL-функции.
5. **Бизнес-смысл витрины:** даже простой индекс здоровья даёт предупреждение в среднем примерно за 50 циклов до отказа. ML-модель нужна, чтобы точно попасть в 7-цикловое окно при FPR < 0.15.""",
    ),
]

BASELINE = [
    (
        "markdown",
        """# 02. Baseline: логистическая регрессия

Разбиение по двигателям 80/20 (unit_id). Ни один двигатель не попадает одновременно в train и test, поэтому соседние циклы не утекают между выборками.
Порог подбирается на **out-of-fold** предсказаниях GroupKFold(5) внутри train: test для настройки не используется.
Критерий порога — минимум ожидаемой стоимости ошибок (пропуск отказа в 10 раз дороже ложной тревоги) при Recall ≥ 0.85 и FPR < 0.15 на **худшем** фолде.""",
    ),
    (
        "code",
        SETUP
        + r"""
from sklearn.metrics import ConfusionMatrixDisplay
from src.data.columns import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.features import train_test_unit_split
from src.models.metrics import classification_report_dict, expected_cost, false_positive_rate
from src.models.train import BASELINE, SEED, _xy, error_analysis, load_dataset, model_specs, oof_predictions, run_candidate

df = load_dataset()
train_df, test_df = train_test_unit_split(df, test_ratio=0.2, seed=SEED)
data = {'train': train_df.reset_index(drop=True), 'test': test_df.reset_index(drop=True)}
split = pd.DataFrame({part: {'units': d['unit_id'].nunique(), 'rows': len(d), 'positive_rate': round(d[TARGET_COLUMN].mean(), 4)}
                      for part, d in data.items()}).T
display(split)
print('Пересечение двигателей train/test:', set(data['train']['unit_id']) & set(data['test']['unit_id']))
print('Признаков:', len(FEATURE_COLUMNS))
""",
    ),
    (
        "code",
        r"""
spec = model_specs()[BASELINE]
print(spec.factory())
res = run_candidate(BASELINE, spec.factory(), data)
print('PR-AUC по фолдам:', np.round(res['cv_fold_pr_auc'], 4), '| среднее', round(res['cv_pr_auc_mean'], 4))
print('Порог (OOF):', res['threshold'])
display(pd.Series({k: v for k, v in res['oof_metrics'].items() if k != 'confusion_matrix'}).to_frame('OOF train'))
""",
    ),
    (
        "code",
        r"""
# Как порог влияет на Recall / FPR / стоимость (OOF-предсказания train)
X_tr, y_tr, g_tr = _xy(data['train'], FEATURE_COLUMNS)
oof, fold_id, _ = oof_predictions(spec.factory(), X_tr, y_tr, g_tr)
grid = np.linspace(0.01, 0.99, 99)
curve = pd.DataFrame([{'threshold': t,
                       'recall': classification_report_dict(y_tr, (oof >= t).astype(int))['recall'],
                       'fpr': false_positive_rate(y_tr, (oof >= t).astype(int)),
                       'cost_per_1000': expected_cost(y_tr, (oof >= t).astype(int))} for t in grid])
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
curve.plot(x='threshold', y=['recall', 'fpr'], ax=ax[0])
ax[0].axhline(0.85, color='green', ls=':'); ax[0].axhline(0.15, color='red', ls=':')
curve.plot(x='threshold', y='cost_per_1000', ax=ax[1], color='purple')
for a in ax:
    a.axvline(0.5, color='grey', ls='--', label='0.5'); a.axvline(res['threshold'], color='black', label='OOF threshold')
ax[0].set_title('Recall и FPR (зелёная — цель Recall, красная — лимит FPR)'); ax[1].set_title('Ожидаемая стоимость ошибок на 1000 циклов')
plt.tight_layout(); plt.savefig(FIG / 'baseline_threshold.png', dpi=120); plt.show()
""",
    ),
    (
        "code",
        r"""
X_te, y_te, _ = _xy(data['test'], FEATURE_COLUMNS)
proba = res['test_proba']
rows = {}
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (label, thr) in zip(ax, [('0.5', 0.5), ('OOF', res['threshold'])]):
    pred = (proba >= thr).astype(int)
    m = classification_report_dict(y_te, pred, proba)
    rows[f'threshold {label} = {thr:.3f}'] = {k: m[k] for k in ['recall', 'fpr', 'precision', 'f1', 'pr_auc', 'roc_auc', 'cost_per_1000']}
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=a, colorbar=False)
    a.set_title(f'Порог {thr:.3f}')
plt.tight_layout(); plt.show()
display(pd.DataFrame(rows).T.round(4))
""",
    ),
    ("markdown", "## Анализ ошибок baseline"),
    (
        "code",
        r"""
frame = data['test'][['unit_id', 'cycle', 'rul', TARGET_COLUMN]].copy()
frame['proba'], frame['pred'] = proba, (proba >= res['threshold']).astype(int)
err = error_analysis(frame)
print('FN по RUL:', err['fn_by_rul'])
print('FP по корзинам RUL:', err['fp_by_rul_bucket'])
print(f"Доля FP-ранних предупреждений (RUL ≤ 15): {err['fp_early_warning_share']:.2f}")
print(f"Двигателей с пойманным отказом: {err['units_detected_share']:.0%}, медианный RUL первой тревоги: {err['median_first_alert_rul']}")
coef = pd.Series(res['estimator'].named_steps['clf'].coef_[0], index=FEATURE_COLUMNS)
coef.reindex(coef.abs().sort_values().index).tail(12).plot.barh(figsize=(8, 4), title='Коэффициенты LR (стандартизованные признаки)')
plt.tight_layout(); plt.show()
""",
    ),
    (
        "markdown",
        """## Выводы
- Baseline уже сильный: PR-AUC около 0.92 на CV. Сигнал деградации почти линейно разделим, если признаки построены на скользящих окнах и индексах здоровья.
- С `class_weight='balanced'` вероятности смещены вверх, поэтому порог 0.5 уже даёт высокий Recall. Порог по стоимости, выбранный на OOF train (0.655), на test дал на 5 пропусков больше. Это разница в пределах шума 20 тестовых двигателей, но она показывает главное правило: порог выбирается на train, а test только проверяет. Для моделей без балансировки весов порог 0.5 уже не выполняет требование Recall ≥ 0.85, это гипотеза H3 в ноутбуке 03.
- Оба порога выполняют бизнес-цели с большим запасом по FPR (0.02–0.03 при лимите 0.15).
- Ошибки предсказуемы. FN — граничные циклы (RUL 6–7, отказ «на пороге» горизонта). FP в основном приходятся на RUL 8–15, то есть это ранние предупреждения о реальной деградации, а не ложные тревоги по здоровым двигателям.
- Дальше: HPO и три алгоритма (RF, LightGBM, MLP) в ноутбуке 03, затем статистическое сравнение с baseline.""",
    ),
]

EXPERIMENTS = [
    (
        "markdown",
        """# 03. Эксперименты: baseline + 3 алгоритма, HPO, проверка гипотез

Полный пайплайн `src.models.train.run_training`:
1. Для каждой модели: параметры по умолчанию, затем `RandomizedSearchCV` (10 итераций, GroupKFold(5) по unit_id, метрика PR-AUC).
2. Порог по OOF-предсказаниям (минимум стоимости при ограничениях Recall/FPR на худшем фолде).
3. Финальная модель выбирается **без test**: сначала выполнимость бизнес-ограничений на OOF, затем лучший CV PR-AUC.
4. Гипотезы H1–H4 проверяются статистически: bootstrap по двигателям, McNemar, Mann-Whitney.""",
    ),
    (
        "code",
        SETUP
        + r"""
import logging
logging.basicConfig(level=logging.WARNING, force=True)
from src.models.train import run_training, model_specs

summary = run_training(n_iter=10)
print('Финальная модель:', summary['model_name'], '| порог', summary['threshold'], '| бизнес-цели выполнены:', summary['meets_business_targets'])
""",
    ),
    (
        "code",
        r"""
exp = json.loads((ROOT / 'models' / 'experiment_results.json').read_text(encoding='utf-8'))
rows = []
for name, r in exp.items():
    t = r['test_metrics']
    rows.append({'model': name, 'cv_pr_auc': r['cv_pr_auc_mean'], 'cv_std': r['cv_pr_auc_std'], 'threshold': r['threshold'],
                 'oof_feasible': r['oof_feasible'], 'worst_fold_recall': r['oof_metrics']['worst_fold_recall'],
                 'worst_fold_fpr': r['oof_metrics']['worst_fold_fpr'], 'test_recall': t['recall'], 'test_fpr': t['fpr'],
                 'test_precision': t['precision'], 'test_f1': t['f1'], 'test_pr_auc': t['pr_auc'], 'cost_per_1000': t['cost_per_1000'],
                 'fit_s': r['fit_seconds'], 'hpo_s': r['hpo_seconds']})
cmp = pd.DataFrame(rows).set_index('model')
cmp.to_csv(ROOT / 'models' / 'experiments_comparison.csv')
display(cmp.round(4))
""",
    ),
    (
        "code",
        r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
base = [n for n in exp if not n.endswith('_hpo')]
pd.DataFrame({'default': [exp[n]['cv_pr_auc_mean'] for n in base], 'HPO': [exp[n + '_hpo']['cv_pr_auc_mean'] for n in base]},
             index=base).plot.bar(ax=ax[0], rot=0, ylim=(0.85, 0.95))
ax[0].set_title('CV PR-AUC: параметры по умолчанию vs HPO')
folds = pd.DataFrame({n: exp[n]['cv_fold_pr_auc'] for n in exp if n.endswith('_hpo')})
sns.boxplot(data=folds, ax=ax[1]); sns.stripplot(data=folds, ax=ax[1], color='black', size=4)
ax[1].set_title('PR-AUC по 5 фолдам GroupKFold (после HPO)'); ax[1].tick_params(axis='x', rotation=15)
plt.tight_layout(); plt.savefig(FIG / 'experiments_comparison.png', dpi=120); plt.show()
""",
    ),
    (
        "code",
        r"""
for name in [n for n in exp if n.endswith('_hpo')]:
    print(f"{name:26s} HPO {exp[name]['hpo_seconds']:5.1f}s  best_params = {exp[name]['best_params']}")
""",
    ),
    ("markdown", "## Проверка гипотез"),
    (
        "code",
        r"""
hyp = json.loads((ROOT / 'models' / 'hypotheses.json').read_text(encoding='utf-8'))
def evidence(key, h):
    if key == 'H1':
        d = h['delta_pr_auc']; return f"ΔPR-AUC={d['diff']:+.4f}, CI [{d['ci_low']:.4f}; {d['ci_high']:.4f}], folds MW p={h['fold_test']['p_value']:.3f}"
    if key == 'H2':
        d = h['delta_pr_auc']; return f"McNemar p={h['mcnemar']['p_value']:.3f}, ΔPR-AUC={d['diff']:+.4f}, CI [{d['ci_low']:.4f}; {d['ci_high']:.4f}]"
    if key == 'H3':
        d = h['delta_cost_per_1000']; return (f"Δcost={d['diff']:+.1f}, CI [{d['ci_low']:.1f}; {d['ci_high']:.1f}]; recall 0.5→tuned: "
                                              f"{h['threshold_default']['recall']:.3f}→{h['threshold_tuned']['recall']:.3f}")
    return f"Mann-Whitney p={h['mann_whitney']['p_value']:.3f}"
table = pd.DataFrame([{'H': k, 'гипотеза': h['statement'], 'критерий': h['criterion'], 'результат': evidence(k, h),
                       'статус': 'подтверждена' if h['confirmed'] else 'отклонена'} for k, h in hyp.items()]).set_index('H')
with pd.option_context('display.max_colwidth', 120):
    display(table)
""",
    ),
    (
        "markdown",
        """## Интерпретация и выбор модели
- **H1 подтверждена.** Инженерные признаки (окна, дельты, индексы здоровья) дают статистически значимый прирост PR-AUC: нижняя граница bootstrap-CI > 0, Mann-Whitney по фолдам p < 0.05. Основной выигрыш проекта дают данные и признаки, а не сложность модели.
- **H2 отклонена.** LightGBM после HPO не лучше baseline-логистической регрессии (McNemar p ≫ 0.05). Когда тренды сглажены окнами, зависимость близка к линейной.
- **H3 подтверждена.** Порог по стоимости ошибок значимо снижает ожидаемые потери относительно 0.5 и выводит Recall выше 0.85.
- **H4 отклонена.** MLP не превосходит бустинг на табличных данных (типичный результат для табличных задач).

**Финальная модель — `logistic_regression_hpo`.** Она выполнима по бизнес-ограничениям на OOF (худший фолд) и имеет лучший CV PR-AUC. Дополнительные плюсы: самая низкая задержка, интерпретируемые коэффициенты и наименьший риск переобучения на 80 двигателях. Метрики test приведены справочно и в выборе не участвуют.""",
    ),
]

FINAL = [
    (
        "markdown",
        """# 04. Финальная модель: глубокая оценка и подготовка к развёртыванию

Загружаем артефакт через `src.models.loader.load_model`: проверяются обязательные ключи, порог, уникальность признаков и пробный `predict_proba`. Затем оцениваем модель:
доверительные интервалы, важность признаков, ошибки по горизонту, калибровку, задержку, внешнюю проверку на эксплуатационном парке (`test_FD001` + `RUL_FD001`), план A/B и мониторинг дрейфа.""",
    ),
    (
        "code",
        SETUP
        + r"""
import time
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
from src.data.columns import TARGET_COLUMN
from src.data.features import clean_dataframe, compute_features, load_raw_txt, load_reference_stats
from src.models.loader import load_model, load_training_profile
from src.monitoring.drift import build_profile, drift_report

art = load_model()
metrics = json.loads((ROOT / 'models' / 'final_metrics.json').read_text(encoding='utf-8'))
preds = pd.read_csv(ROOT / 'data' / 'processed' / 'test_predictions.csv')
print({k: art[k] for k in ['model_name', 'model_version', 'threshold', 'failure_horizon', 'trained_at']})
print('Признаков:', len(art['feature_columns']), '| версии:', art['versions'])
""",
    ),
    (
        "code",
        r"""
y = preds[TARGET_COLUMN].to_numpy()
final_col = f"proba_{art['model_name']}"
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for col in [c for c in preds.columns if c.startswith('proba_')]:
    p, r, _ = precision_recall_curve(y, preds[col]); f, t, _ = roc_curve(y, preds[col])
    lw = 2.5 if col == final_col else 1
    ax[0].plot(r, p, lw=lw, label=col[6:]); ax[1].plot(f, t, lw=lw, label=col[6:])
ax[0].set(title='Precision-Recall (test)', xlabel='Recall', ylabel='Precision'); ax[0].axvline(0.85, color='green', ls=':')
ax[1].set(title='ROC (test)', xlabel='FPR', ylabel='TPR', xlim=(0, 0.3)); ax[1].axvline(0.15, color='red', ls=':')
ax[0].legend(fontsize=8)
ConfusionMatrixDisplay.from_predictions(y, (preds[final_col] >= art['threshold']).astype(int), ax=ax[2], colorbar=False)
ax[2].set_title(f"{art['model_name']} @ {art['threshold']:.3f}")
plt.tight_layout(); plt.savefig(FIG / 'final_curves.png', dpi=120); plt.show()
""",
    ),
    (
        "code",
        r"""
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
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
imp['importance'].iloc[::-1].plot.barh(xerr=imp['std'].iloc[::-1], ax=ax[0], color='teal')
ax[0].set_title('Permutation importance (падение PR-AUC), top-15')
# Траектории вероятности отказа для нескольких тестовых двигателей
for unit in preds['unit_id'].unique()[:6]:
    u = preds[preds['unit_id'] == unit]
    ax[1].plot(u['rul'], u[final_col], label=f'unit {unit}')
ax[1].axhline(art['threshold'], color='black', ls='--', label='порог'); ax[1].axvline(7, color='crimson', ls=':')
ax[1].set(xlim=(60, 0), title='Вероятность отказа по мере приближения к отказу', xlabel='RUL'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / 'final_importance_trajectories.png', dpi=120); plt.show()
""",
    ),
    ("markdown", "## Анализ ошибок и калибровка"),
    (
        "code",
        r"""
err = metrics['error_analysis']
print('FN:', err['false_negatives'], 'по RUL', err['fn_by_rul'])
print('FP:', err['false_positives'], 'по корзинам RUL', err['fp_by_rul_bucket'], f"| ранние предупреждения (RUL ≤ 15): {err['fp_early_warning_share']:.0%}")
print(f"Двигателей с пойманным отказом: {err['units_detected_share']:.0%} из {err['units_total']}, медианный RUL первой тревоги {err['median_first_alert_rul']}")
display(pd.DataFrame(metrics['reliability']).round(3))
""",
    ),
    ("markdown", "## Задержка инференса"),
    (
        "code",
        r"""
sample = pd.read_parquet(ROOT / 'data' / 'processed' / 'engine_features.parquet')[art['feature_columns']].sample(300, random_state=0)
timings = []
for i in range(len(sample)):
    t0 = time.perf_counter(); art['model'].predict_proba(sample.iloc[[i]]); timings.append((time.perf_counter() - t0) * 1000)
print(f"Локально сейчас: p50 {np.percentile(timings, 50):.2f} мс, p95 {np.percentile(timings, 95):.2f} мс")
print('При обучении:', {k: round(v, 2) for k, v in metrics['latency'].items()})
""",
    ),
    (
        "markdown",
        "## Внешняя проверка: эксплуатационный парк (test_FD001)\nДвигатели, наблюдение за которыми обрывается до отказа; истинный остаток известен из `RUL_FD001`. Признаки строятся так же, как в продакшене: очистка, затем `compute_features` с сохранённой эталонной статистикой.",
    ),
    (
        "code",
        r"""
ops = metrics['operating_fleet']
print('Строк:', ops['rows'], '| двигателей:', ops['units'], '| положительных строк:', ops['positive_rows'])
print('Построчно:', ops['row_level'])
print('По двигателям (последний цикл):', ops['unit_level_last_cycle'])
""",
    ),
    (
        "markdown",
        "Единственный двигатель с отказом в горизонте (RUL = 7) пойман. Остальные тревоги на последнем цикле приходятся на двигатели с истинным RUL 8–11, то есть это ранние предупреждения, а не ложные срабатывания по исправным машинам. По строкам FPR около 0.2 %.",
    ),
    ("markdown", "## A/B-тест: план и офлайн-прокси"),
    (
        "code",
        r"""
ab = metrics['ab_test']
display(pd.Series(ab['design']).to_frame('design'))
print('Контроль (правило по индексу здоровья) на test:', ab['control_rule_test_metrics'])
proxy = ab['offline_proxy']
display(pd.DataFrame({'A: правило': proxy['arm_a'], 'B: ML-модель': proxy['arm_b']}).round(4))
print('z-тест FPR:', {k: round(v, 5) for k, v in proxy['fpr_test'].items()})
print('z-тест Recall:', {k: round(v, 4) for k, v in proxy['recall_test'].items()})
print('Стоимость по двигателям (Mann-Whitney):', proxy['cost_test_by_unit'])
print('Размер выборки:', ab['sample_size'])
""",
    ),
    (
        "markdown",
        "Офлайн-прокси: test-двигатели случайно разделены на две группы по `unit_id % 2`. ML-модель при сопоставимом Recall вдвое снижает FPR, и разница значима (z-тест, p < 0.001). Различие по стоимости на 10 двигателях в группе статистически не доказано: мощности не хватает. Поэтому для онлайн-теста рассчитан размер выборки: около 55 отказов на группу для MDE по Recall 0.05.",
    ),
    ("markdown", "## Мониторинг дрейфа (PSI)"),
    (
        "code",
        r"""
profile = load_training_profile()
train_feats = pd.read_parquet(ROOT / 'data' / 'processed' / 'engine_features.parquet')
raw_ops = load_raw_txt(ROOT / 'data' / 'raw' / 'test_FD001.txt')
ops_feats = compute_features(clean_dataframe(raw_ops).drop(columns='is_outlier'), reference=load_reference_stats())
print('Средняя наблюдаемая длина: train', round(train_feats.groupby('unit_id')['cycle'].max().mean(), 1),
      '| test_FD001', round(ops_feats.groupby('unit_id')['cycle'].max().mean(), 1), 'циклов')
reports = {
    'test_FD001, весь поток': drift_report(profile, ops_feats),
    'test_FD001, последние циклы': drift_report(profile, ops_feats.loc[ops_feats.groupby('unit_id')['cycle'].idxmax()]),
    'train, только RUL > 30': drift_report(profile, train_feats[train_feats['rul'] > 30]),
}
healthy_profile = build_profile(train_feats[train_feats['cycle'] <= 30], art['feature_columns'])
reports['здоровый сегмент cycle ≤ 30: test vs train'] = drift_report(healthy_profile, ops_feats[ops_feats['cycle'] <= 30])
display(pd.DataFrame({k: {'max_psi': r['max_psi'], 'status': r['status'], 'drifted_features': len(r['drifted_features'])}
                      for k, r in reports.items()}).T)
psi = pd.DataFrame({k: {f: v['psi'] for f, v in r['features'].items()} for k, r in reports.items()})
psi.sort_values('test_FD001, весь поток').tail(10).plot.barh(figsize=(10, 5.5), title='PSI по признакам (пороги 0.1 / 0.25)')
plt.axvline(0.1, color='orange', ls='--'); plt.axvline(0.25, color='red', ls='--')
plt.tight_layout(); plt.savefig(FIG / 'drift_psi.png', dpi=120); plt.show()
""",
    ),
    (
        "markdown",
        """Профиль обучения (децили признаков на train) сохранён в `models/training_profile.json`, API считает PSI по последним 1000 запросам (`/monitoring/drift`).
**Находка мониторинга.** Наивный PSI против профиля всего train поднимает alert даже на эксплуатационном парке того же типа. Причина — возрастной состав, а не поломка датчиков. Train содержит полные жизненные циклы до отказа, а двигатели в эксплуатации наблюдаются в среднем меньше половины ресурса и в основном здоровы. Тот же эффект воспроизводится на самом train, если оставить только RUL > 30. Если сравнивать сопоставимые стадии жизни (первые 30 циклов против здорового профиля), PSI падает до 0.07 (ok): датчики эксплуатационного парка ведут себя так же, как в train.

**Решение для продакшена:** дрейф данных проверяется на здоровом сегменте каждого двигателя (сдвиг эталона датчиков), а общий PSI потока служит индикатором изменения состава парка. Решение о переобучении принимается по совокупности: PSI > 0.25 на сопоставимом сегменте **и** падение онлайн-Recall на подтверждённых отказах.""",
    ),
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
    (
        "markdown",
        """## Выводы
- Финальная модель `logistic_regression_hpo` (порог 0.135) на отложенных 20 двигателях: Recall ≈ 0.96 (CI 0.94–0.99) при цели ≥ 0.85, FPR ≈ 0.02 (CI 0.01–0.03) при лимите < 0.15. Задержка p95 около 2 мс при лимите 50 мс. Все бизнес-требования выполнены с запасом.
- Самые важные признаки — индексы здоровья подсистем и скользящие средние. Это подтверждает H1 и даёт инженерам понятное объяснение тревоги: какая подсистема деградирует.
- Пропуски встречаются только на границе горизонта (RUL = 7). Большинство ложных тревог — ранние предупреждения (RUL ≤ 15). Каждый тестовый двигатель получил тревогу до отказа.
- Модель переносится на эксплуатационный парк и сопровождается профилем дрейфа, проверяемым загрузчиком и файлом версий. Это готовность к развёртыванию в FastAPI/Docker (блок 5).""",
    ),
]


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    write("01_data_preparation.ipynb", DATA_PREPARATION)
    write("02_baseline_model.ipynb", BASELINE)
    write("03_model_experiments.ipynb", EXPERIMENTS)
    write("04_final_model.ipynb", FINAL)


if __name__ == "__main__":
    main()
