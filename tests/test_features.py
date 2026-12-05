from __future__ import annotations

import pandas as pd

from src.data.columns import TARGET_COLUMN
from src.data.features import add_rul_and_target, clean_dataframe, engineer_features, train_test_unit_split
from src.data.download import ensure_cmapss_fd001
from src.data.features import load_raw_txt


def test_download_or_synthesize():
    path = ensure_cmapss_fd001()
    assert path.exists()
    assert path.stat().st_size > 100


def test_clean_and_engineer():
    df = load_raw_txt(ensure_cmapss_fd001())
    cleaned = clean_dataframe(df)
    assert "is_outlier" in cleaned.columns
    assert cleaned.duplicated(subset=["unit_id", "cycle"]).sum() == 0
    feats = engineer_features(cleaned.drop(columns=["is_outlier"]))
    assert TARGET_COLUMN in feats.columns
    assert "sensor_4_roll_mean_5" in feats.columns
    assert feats["rul"].min() == 0
    assert set(feats[TARGET_COLUMN].unique()).issubset({0, 1})


def test_unit_split_no_leakage():
    df = load_raw_txt(ensure_cmapss_fd001())
    df = add_rul_and_target(df)
    train, test = train_test_unit_split(df, test_ratio=0.25, seed=1)
    assert len(set(train["unit_id"]) & set(test["unit_id"])) == 0
    assert len(train) > 0 and len(test) > 0


def test_metrics_threshold():
    from src.models.metrics import false_positive_rate, select_threshold

    y_true = pd.Series([0, 0, 0, 1, 1, 1, 0, 1])
    y_proba = pd.Series([0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.3, 0.7])
    thr, metrics = select_threshold(y_true, y_proba, min_recall=0.5, max_fpr=0.5)
    assert 0 < thr < 1
    assert "recall" in metrics
    preds = (y_proba >= thr).astype(int)
    assert 0 <= false_positive_rate(y_true, preds) <= 1
