"""Train baseline, experimental models, and final artifact."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data.columns import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.features import train_test_unit_split
from src.models.metrics import classification_report_dict, select_threshold
from src.utils.config import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _load_features_frame() -> pd.DataFrame:
    csv_path = PROJECT_ROOT / "data" / "processed" / "engine_features.csv"
    parquet_path = PROJECT_ROOT / "data" / "processed" / "engine_features.parquet"
    if parquet_path.exists():
        try:
            return pd.read_parquet(parquet_path)
        except Exception:  # noqa: BLE001
            pass
    if csv_path.exists():
        return pd.read_csv(csv_path)
    # Build locally without DB
    from src.etl_pipeline import run_etl

    return run_etl(skip_db=True)


def _xy(df: pd.DataFrame):
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[cols].fillna(0.0)
    y = df[TARGET_COLUMN].astype(int)
    groups = df["unit_id"]
    return X, y, groups, cols


def _try_lightgbm():
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=42,
            verbosity=-1,
        )
    except Exception:  # noqa: BLE001
        return None


def _try_xgboost():
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=2,
        )
    except Exception:  # noqa: BLE001
        return None


def evaluate_model(name: str, model, X_train, y_train, X_test, y_test) -> dict[str, Any]:
    model.fit(X_train, y_train)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
    else:
        # decision_function fallback
        scores = model.decision_function(X_test)
        proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    thr, thr_metrics = select_threshold(y_test, proba)
    pred = (proba >= thr).astype(int)
    metrics = classification_report_dict(y_test, pred, proba)
    metrics["threshold"] = thr
    metrics["model"] = name
    metrics["threshold_search"] = thr_metrics
    logger.info(
        "%s recall=%.3f fpr=%.3f f1=%.3f thr=%.2f",
        name,
        metrics["recall"],
        metrics["fpr"],
        metrics["f1"],
        thr,
    )
    return {"model_name": name, "estimator": model, "metrics": metrics, "proba": proba, "pred": pred}


def train_all_experiments(df: pd.DataFrame | None = None) -> dict[str, Any]:
    df = df if df is not None else _load_features_frame()
    train_df, test_df = train_test_unit_split(df, test_ratio=0.2, seed=42)
    X_train, y_train, groups, cols = _xy(train_df)
    X_test, y_test, _, _ = _xy(test_df)

    baseline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    tree = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=2
    )
    gb = GradientBoostingClassifier(random_state=42)
    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
        ]
    )

    models = {
        "logistic_regression": baseline,
        "decision_tree": tree,
        "random_forest": rf,
        "gradient_boosting": gb,
        "svm_rbf": svm,
    }
    lgbm = _try_lightgbm()
    if lgbm is not None:
        models["lightgbm"] = lgbm
    xgb = _try_xgboost()
    if xgb is not None:
        # scale_pos_weight for imbalance
        pos = max(1, int(y_train.sum()))
        neg = max(1, int(len(y_train) - pos))
        xgb.set_params(scale_pos_weight=neg / pos)
        models["xgboost"] = xgb

    results = {}
    for name, est in models.items():
        results[name] = evaluate_model(name, est, X_train, y_train, X_test, y_test)

    # Hyperparameter search on top candidates
    hpo_space = {
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=2),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [6, 10, 14, None],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=42),
            {
                "n_estimators": [100, 150, 200],
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [2, 3, 4],
            },
        ),
    }
    if "lightgbm" in models:
        from lightgbm import LGBMClassifier

        hpo_space["lightgbm"] = (
            LGBMClassifier(class_weight="balanced", random_state=42, verbosity=-1),
            {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.03, 0.05, 0.1],
                "num_leaves": [15, 31, 63],
                "min_child_samples": [10, 20, 40],
            },
        )

    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    hpo_results = {}
    for name, (est, space) in hpo_space.items():
        search = RandomizedSearchCV(
            est,
            space,
            n_iter=8,
            scoring="f1",
            cv=gkf.split(X_train, y_train, groups),
            random_state=42,
            n_jobs=1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        evaluated = evaluate_model(f"{name}_hpo", best, X_train, y_train, X_test, y_test)
        evaluated["best_params"] = search.best_params_
        hpo_results[name] = evaluated
        results[f"{name}_hpo"] = evaluated
        logger.info("%s best_params=%s", name, search.best_params_)

    summary = {
        name: {
            "metrics": {k: v for k, v in res["metrics"].items() if k != "threshold_search"},
            "best_params": res.get("best_params"),
        }
        for name, res in results.items()
    }
    out_path = PROJECT_ROOT / "models" / "experiment_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "results": results,
        "hpo_results": hpo_results,
        "feature_columns": cols,
        "train_df": train_df,
        "test_df": test_df,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "summary": summary,
    }


def train_final_model(experiment_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    bundle = experiment_bundle or train_all_experiments()
    # Prefer HPO lightgbm / gradient_boosting / random_forest by business constraints then F1
    preference = [
        "lightgbm_hpo",
        "gradient_boosting_hpo",
        "random_forest_hpo",
        "lightgbm",
        "gradient_boosting",
        "xgboost",
        "random_forest",
        "logistic_regression",
    ]

    def score(m: dict[str, Any]) -> tuple:
        met = m["metrics"]
        feasible = int(met["recall"] >= 0.85 and met["fpr"] <= 0.15)
        return (feasible, met["f1"], met["recall"], -met["fpr"])

    candidates = {k: bundle["results"][k] for k in preference if k in bundle["results"]}
    if not candidates:
        candidates = bundle["results"]
    best_name = max(candidates.keys(), key=lambda k: score(candidates[k]))
    best = candidates[best_name]
    logger.info("Selected final model: %s", best_name)

    # Refit on full train with stored estimator class/params by reusing fitted estimator
    final_est = best["estimator"]
    preprocessor = None
    # If pipeline, save whole pipeline as model
    model_path = settings.resolve_path(settings.model_path)
    pre_path = settings.resolve_path(settings.preprocessor_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": final_est,
        "feature_columns": bundle["feature_columns"],
        "threshold": best["metrics"]["threshold"],
        "model_name": best_name,
        "metrics": best["metrics"],
        "python_version": sys.version,
    }
    joblib.dump(artifact, model_path)
    # Separate preprocessor stub for loaders that expect it (identity columns order)
    joblib.dump({"feature_columns": bundle["feature_columns"]}, pre_path)

    versions = {
        "python": sys.version.split()[0],
        "packages": {},
    }
    for pkg in ("numpy", "pandas", "sklearn", "joblib", "xgboost", "lightgbm"):
        try:
            mod = __import__(pkg if pkg != "sklearn" else "sklearn")
            versions["packages"][pkg] = getattr(mod, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            versions["packages"][pkg] = "not_installed"

    versions_path = PROJECT_ROOT / "models" / "requirements-model.txt"
    lines = [f"python=={versions['python']}"]
    mapping = {
        "numpy": "numpy",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
        "joblib": "joblib",
        "xgboost": "xgboost",
        "lightgbm": "lightgbm",
    }
    for k, dist in mapping.items():
        ver = versions["packages"].get(k)
        if ver and ver != "not_installed":
            lines.append(f"{dist}=={ver}")
    versions_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    card = PROJECT_ROOT / "models" / "model_card.md"
    card.write_text(
        f"""# Model card: Predictive Maintenance

- **Model:** {best_name}
- **Threshold:** {best['metrics']['threshold']:.4f}
- **Recall:** {best['metrics']['recall']:.4f}
- **FPR:** {best['metrics']['fpr']:.4f}
- **F1:** {best['metrics']['f1']:.4f}
- **ROC-AUC:** {best['metrics'].get('roc_auc')}
- **Features:** {len(bundle['feature_columns'])}
- **Artifact:** `{model_path.name}`
""",
        encoding="utf-8",
    )

    meta_path = PROJECT_ROOT / "models" / "final_metrics.json"
    meta_path.write_text(
        json.dumps({"model_name": best_name, "metrics": best["metrics"], "versions": versions}, indent=2),
        encoding="utf-8",
    )
    return {"artifact_path": str(model_path), "model_name": best_name, "metrics": best["metrics"]}


def load_model(path: str | Path | None = None) -> dict[str, Any]:
    model_path = Path(path) if path else settings.resolve_path(settings.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    artifact = joblib.load(model_path)
    required = {"model", "feature_columns", "threshold"}
    missing = required - set(artifact)
    if missing:
        raise ValueError(f"Invalid model artifact, missing keys: {missing}")
    return artifact


if __name__ == "__main__":
    bundle = train_all_experiments()
    final = train_final_model(bundle)
    print(json.dumps(final, indent=2, default=str))
