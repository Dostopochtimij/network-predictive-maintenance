"""Generate course notebooks as .ipynb files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def nb(cells: list[tuple[str, str]]) -> dict:
    out_cells = []
    for kind, source in cells:
        src = source.strip("\n") + "\n"
        lines = [l + "\n" for l in src.split("\n")]
        # fix last line double newline handling
        if lines and lines[-1] == "\n":
            lines = lines[:-1]
            if lines:
                lines[-1] = lines[-1].rstrip("\n") + "\n"
        cell = {
            "cell_type": kind,
            "metadata": {},
            "source": lines if lines else [""],
        }
        if kind == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        out_cells.append(cell)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": out_cells,
    }


def write(name: str, cells: list[tuple[str, str]]) -> None:
    path = NB_DIR / name
    path.write_text(json.dumps(nb(cells), indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", path)


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)

    write(
        "01_data_preparation.ipynb",
        [
            ("markdown", "# 01. Подготовка данных и EDA\nNASA C-MAPSS FD001 → очистка → признаки → баланс классов."),
            (
                "code",
                """
import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.download import ensure_cmapss_fd001
from src.data.features import load_raw_txt, clean_dataframe, engineer_features
from src.data.columns import SENSOR_COLUMNS_USEFUL, TARGET_COLUMN

pd.set_option('display.max_columns', 50)
""",
            ),
            (
                "code",
                """
path = ensure_cmapss_fd001()
raw = load_raw_txt(path)
print('File:', path)
print('Shape:', raw.shape)
print('Columns:', list(raw.columns))
raw.head()
""",
            ),
            (
                "code",
                """
print('Dtypes:\\n', raw.dtypes)
print('\\nNumeric describe:')
display(raw.describe().T)
print('\\nMissing:\\n', raw.isna().sum().sort_values(ascending=False).head(10))
print('Duplicates unit/cycle:', raw.duplicated(subset=['unit_id','cycle']).sum())
""",
            ),
            (
                "code",
                """
# Корреляции полезных сенсоров
cleaned = clean_dataframe(raw)
corr = cleaned[SENSOR_COLUMNS_USEFUL].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap='coolwarm', center=0)
plt.title('Sensor correlations (cleaned)')
plt.tight_layout()
plt.show()
""",
            ),
            (
                "code",
                """
# Выбросы (boxplots)
cols = ['sensor_2','sensor_4','sensor_11','sensor_15']
cleaned[cols].plot(kind='box', figsize=(10,4), title='Outlier check')
plt.tight_layout()
plt.show()
print('Outlier rows flagged:', int(cleaned['is_outlier'].sum()))
""",
            ),
            (
                "code",
                """
feats = engineer_features(cleaned.drop(columns=['is_outlier']))
print(feats[[TARGET_COLUMN]].value_counts(normalize=True))
feats[TARGET_COLUMN].value_counts().plot(kind='bar', title='Class balance: will_fail_within_7')
plt.show()

# Сохранение локального processed
out = ROOT / 'data' / 'processed' / 'engine_features.csv'
out.parent.mkdir(parents=True, exist_ok=True)
feats.to_csv(out, index=False)
print('Saved', out)
feats.head()
""",
            ),
            (
                "markdown",
                """## Выводы EDA
- Ряд сенсоров почти константен на FD001 и исключён на этапе очистки.
- Классы несбалансированы: доля `will_fail_within_7=1` мала → нужны class_weight / threshold tuning.
- Перед отказом заметны тренды на sensor_4/11/15 → rolling/delta признаки обоснованы.
""",
            ),
        ],
    )

    write(
        "02_baseline_model.ipynb",
        [
            ("markdown", "# 02. Baseline модель\nLogistic Regression / Decision Tree на unit-based split."),
            (
                "code",
                """
import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from src.data.columns import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.features import train_test_unit_split
from src.models.metrics import classification_report_dict
""",
            ),
            (
                "code",
                """
df = pd.read_csv(ROOT / 'data' / 'processed' / 'engine_features.csv')
cols = [c for c in FEATURE_COLUMNS if c in df.columns]
train_df, test_df = train_test_unit_split(df, test_ratio=0.2, seed=42)
X_train, y_train = train_df[cols].fillna(0), train_df[TARGET_COLUMN]
X_test, y_test = test_df[cols].fillna(0), test_df[TARGET_COLUMN]
print(train_df['unit_id'].nunique(), 'train units;', test_df['unit_id'].nunique(), 'test units')
""",
            ),
            (
                "code",
                """
baseline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)),
])
baseline.fit(X_train, y_train)
proba = baseline.predict_proba(X_test)[:,1]
pred = (proba >= 0.5).astype(int)
metrics = classification_report_dict(y_test, pred, proba)
print(metrics)
ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.title('Baseline Logistic Regression @0.5')
plt.show()
""",
            ),
            (
                "code",
                """
tree = DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=42)
tree.fit(X_train, y_train)
pred_t = tree.predict(X_test)
print(classification_report_dict(y_test, pred_t, tree.predict_proba(X_test)[:,1]))
""",
            ),
            (
                "markdown",
                """## Анализ ошибок baseline
- При пороге 0.5 Recall часто ниже бизнес-цели 0.85 из-за дисбаланса.
- FN (пропущенные отказы) критичны; FP допустимы ограниченно (FPR<0.15).
- Дальше: нелинейные модели + подбор порога (см. 03/04).
""",
            ),
        ],
    )

    write(
        "03_model_experiments.ipynb",
        [
            ("markdown", "# 03. Эксперименты с алгоритмами и HPO\nRF, GB/LightGBM, SVM + RandomizedSearchCV."),
            (
                "code",
                """
import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.models.train import train_all_experiments
bundle = train_all_experiments()
summary = bundle['summary']
import pandas as pd
rows = []
for name, payload in summary.items():
    m = payload['metrics']
    rows.append({'model': name, **{k:m[k] for k in ['recall','fpr','f1','precision','roc_auc','threshold'] if k in m}})
cmp = pd.DataFrame(rows).sort_values(['recall','f1'], ascending=False)
display(cmp)
cmp.to_csv(ROOT / 'models' / 'experiments_comparison.csv', index=False)
""",
            ),
            (
                "markdown",
                """## Гипотезы
- H1 rolling features → проверяется сравнением LR raw vs full feature set в отчёте.
- H2 бустинг лучше линейной модели на ограничениях Recall/FPR.
- H3 threshold tuning необходим.
- H4 SVM лучше RF — ожидаемо может быть опровергнута.
""",
            ),
        ],
    )

    write(
        "04_final_model.ipynb",
        [
            ("markdown", "# 04. Финальная модель\nВыбор, глубокая оценка, экспорт артефактов."),
            (
                "code",
                """
import sys, json, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.models.train import train_all_experiments, train_final_model, load_model
import numpy as np

bundle = train_all_experiments()
final = train_final_model(bundle)
print(json.dumps(final, indent=2, default=str))
""",
            ),
            (
                "code",
                """
art = load_model()
X_test = bundle['X_test']
y_test = bundle['y_test']
model = art['model']
proba = model.predict_proba(X_test)[:,1]
pred = (proba >= art['threshold']).astype(int)
from src.models.metrics import classification_report_dict
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
print(classification_report_dict(y_test, pred, proba))
ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.title(f"Final {art['model_name']}")
plt.show()

# Latency smoke test
t0 = time.perf_counter()
for _ in range(200):
    model.predict_proba(X_test.iloc[[0]])
elapsed = (time.perf_counter()-t0)/200*1000
print(f'Mean inference latency ~ {elapsed:.2f} ms')
""",
            ),
            (
                "markdown",
                """## Обоснование выбора
Финальная модель выбирается по feasibility (Recall≥0.85 и FPR≤0.15), затем по F1.
Артефакты: `models/final_model.joblib`, `models/requirements-model.txt`, `models/model_card.md`.
""",
            ),
        ],
    )


if __name__ == "__main__":
    main()
