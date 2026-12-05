"""Тесты для модуля Pipeline (src.pipeline)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.base import clone

from app.domain.pipeline import Pipeline, create_pipeline


@pytest.fixture
def synthetic_data() -> tuple[pd.DataFrame, np.ndarray]:
    np.random.seed(42)
    df = pd.DataFrame({
        "feature_num": np.random.randn(50),
        "feature_cat": np.random.choice(["A", "B", "C"], size=50),
        "feature_ord": np.random.choice(["low", "med", "high"], size=50),
    })
    y = np.random.choice([0, 1], size=50)
    return df, y


def test_pipeline_creation_and_fit(synthetic_data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = synthetic_data
    pipe = create_pipeline(model="logreg", preprocessor="scaled_onehot")
    pipe.fit(X, y)

    assert hasattr(pipe, "preprocessor_")
    assert hasattr(pipe, "model_")
    assert pipe.classes_.tolist() == [0, 1]

    preds = pipe.predict(X)
    probs = pipe.predict_proba(X)

    assert len(preds) == len(X)
    assert probs.shape == (len(X), 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_pipeline_auto_preprocessor(synthetic_data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = synthetic_data
    # catboost автоматически ассоциируется с booster
    pipe = create_pipeline(model="catboost")
    pipe.fit(X, y)

    assert pipe.preprocessor_.__class__.__name__ == "BoosterPreprocessor"
    preds = pipe.predict(X[:5])
    assert len(preds) == 5


def test_pipeline_has_no_evaluate_method(synthetic_data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = synthetic_data
    pipe = create_pipeline(model="random_forest")
    assert not hasattr(pipe, "evaluate")


def test_pipeline_evaluate_cv(synthetic_data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = synthetic_data
    pipe = create_pipeline(model="logreg")
    cv_res = pipe.evaluate_cv(X, y, validator=3, metrics=["accuracy", "f1_macro"], random_state=42)

    for prefix in ("val", "tr"):
        for metric in ("accuracy", "f1_macro"):
            assert f"{prefix}_{metric}_mean" in cv_res
            assert f"{prefix}_{metric}_std" in cv_res
            assert 0.0 <= cv_res[f"{prefix}_{metric}_mean"] <= 1.0
            assert cv_res[f"{prefix}_{metric}_std"] >= 0.0


def test_pipeline_evaluate_cv_random_state_and_validator(synthetic_data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = synthetic_data
    pipe = create_pipeline(model="logreg")

    res_a = pipe.evaluate_cv(X, y, validator="stratified_kfold", metrics=["accuracy", "roc_auc"], random_state=42)
    res_b = pipe.evaluate_cv(X, y, validator="stratified_kfold", metrics=["accuracy", "roc_auc"], random_state=42)
    res_c = pipe.evaluate_cv(X, y, validator="stratified_kfold", metrics=["accuracy", "roc_auc"], random_state=123)

    assert res_a == res_b
    assert res_a["val_roc_auc_mean"] != res_c["val_roc_auc_mean"]

    with pytest.raises(TypeError):
        pipe.evaluate_cv(X, y, cv=3)  # type: ignore[call-arg]

    with pytest.raises(KeyError):
        pipe.evaluate_cv(X, y, validator=3, metrics=["non_existent_metric"])


def test_pipeline_save_and_load(synthetic_data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = synthetic_data
    pipe = create_pipeline(model="logreg")
    pipe.fit(X, y)
    probs_orig = pipe.predict_proba(X)

    with tempfile.TemporaryDirectory() as tmpdir:
        joblib_path = Path(tmpdir) / "pipeline.joblib"
        saved_path = pipe.save(joblib_path)
        assert saved_path.exists()
        meta_path = Path(tmpdir) / "pipeline.meta.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta == pipe.get_meta()
        assert [f["name"] for f in meta["input"]["features"]] == ["feature_num", "feature_cat", "feature_ord"]
        assert meta["output"]["classes"] == [0, 1]
        assert meta["output"]["class_names"] == ["0", "1"]
        for key in ("model_id", "model_name", "preprocessor", "validator", "params", "metrics", "confusion_matrix", "created_at"):
            assert key in meta
        assert meta["model_name"] == "logreg"
        assert meta["preprocessor"] == "scaled_onehot"
        assert isinstance(meta["params"], dict) and "C" in meta["params"]

        loaded_pipe = Pipeline.load(saved_path)
        probs_loaded = loaded_pipe.predict_proba(X)

        np.testing.assert_allclose(probs_orig, probs_loaded, atol=1e-6)


def test_pipeline_sklearn_clone(synthetic_data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = synthetic_data
    pipe = create_pipeline(model="logreg", model_params={"C": 0.5})
    pipe_cloned = clone(pipe)

    assert pipe_cloned.model_params.get("C") == 0.5
    assert not hasattr(pipe_cloned, "model_")

    pipe_cloned.fit(X, y)
    assert hasattr(pipe_cloned, "model_")


def test_pipeline_models_config_path(synthetic_data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = synthetic_data
    with tempfile.TemporaryDirectory() as tmpdir:
        custom_yaml = Path(tmpdir) / "models.yaml"
        with open(custom_yaml, "w", encoding="utf-8") as f:
            yaml.safe_dump({"logreg": {"C": 0.042, "max_iter": 333}}, f)

        pipe = create_pipeline(model="logreg", models_config_path=custom_yaml)
        pipe.fit(X, y)
        assert pipe.model_.C == 0.042
        assert pipe.model_.max_iter == 333

        pipe_cloned = clone(pipe)
        assert pipe_cloned.models_config_path == custom_yaml
        pipe_cloned.fit(X, y)
        assert pipe_cloned.model_.C == 0.042
        assert pipe_cloned.model_.max_iter == 333

