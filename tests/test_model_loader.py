from __future__ import annotations

import pytest

from src.models.train import load_model


def test_load_model_after_train(trained_artifact):
    art = load_model()
    assert "model" in art
    assert "feature_columns" in art
    assert "threshold" in art
    assert len(art["feature_columns"]) >= 10


def test_load_model_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
