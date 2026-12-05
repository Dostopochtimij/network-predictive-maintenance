from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def features_df():
    from src.etl_pipeline import run_etl

    return run_etl(skip_db=True)


@pytest.fixture(scope="session")
def trained_artifact(features_df, tmp_path_factory):
    from src.models import train as train_mod
    from src.models.train import train_all_experiments, train_final_model
    from src.utils import config as config_mod

    # Keep production artifacts intact: redirect model paths into a temp dir.
    tmp = tmp_path_factory.mktemp("models")
    config_mod.settings.model_path = str(tmp / "final_model.joblib")
    config_mod.settings.preprocessor_path = str(tmp / "preprocessor.joblib")
    # Also point PROJECT_ROOT models writes used inside train_final_model for json/card
    # by monkeypatching only artifact dump paths via settings (already done).

    units = features_df["unit_id"].unique()[:12]
    sample = features_df[features_df["unit_id"].isin(units)].copy()
    bundle = train_all_experiments(sample)
    # Avoid rewriting repo models/* side files: stub PROJECT_ROOT/models temporarily
    original_root = train_mod.PROJECT_ROOT
    fake_root = tmp_path_factory.mktemp("proj")
    (fake_root / "models").mkdir()
    (fake_root / "data" / "processed").mkdir(parents=True)
    train_mod.PROJECT_ROOT = fake_root
    try:
        result = train_final_model(bundle)
    finally:
        train_mod.PROJECT_ROOT = original_root
    return result
