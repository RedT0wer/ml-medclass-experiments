"""Тесты для модели KAN (Kolmogorov-Arnold Network)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import numpy as np
import pytest

from app.domain.models.kan import KANClassifier
from app.domain.models.registry import get_model, list_models
from app.domain.pipeline import create_pipeline


@pytest.fixture
def synthetic_binary_data() -> tuple[np.ndarray, np.ndarray]:
    np.random.seed(42)
    X = np.random.randn(40, 8).astype(np.float32)
    y = np.random.choice([0, 1], size=40)
    return X, y


def test_kan_registered() -> None:
    assert "kan" in list_models()
    model = get_model("kan", epochs=2)
    assert isinstance(model, KANClassifier)
    assert model.epochs == 2


def test_kan_fit_predict(synthetic_binary_data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = synthetic_binary_data
    clf = KANClassifier(grid=3, k=2, epochs=3, random_state=42)
    clf.fit(X, y)

    preds = clf.predict(X)
    probs = clf.predict_proba(X)

    assert len(preds) == len(X)
    assert probs.shape == (len(X), 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_kan_joblib_serialization(synthetic_binary_data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = synthetic_binary_data
    clf = KANClassifier(grid=3, k=2, epochs=3, random_state=42)
    clf.fit(X, y)

    orig_probs = clf.predict_proba(X)

    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / "kan_test.joblib"
        joblib.dump(clf, target)
        assert target.exists()

        loaded_clf = joblib.load(target)
        loaded_probs = loaded_clf.predict_proba(X)

        np.testing.assert_allclose(orig_probs, loaded_probs, atol=1e-5)


def test_kan_in_pipeline(synthetic_binary_data: tuple[np.ndarray, np.ndarray]) -> None:
    import pandas as pd
    X_arr, y = synthetic_binary_data
    df = pd.DataFrame(X_arr, columns=[f"col_{i}" for i in range(X_arr.shape[1])])

    pipe = create_pipeline(model="kan", preprocessor="scaled_onehot", model_params={"epochs": 2})
    metrics = pipe.evaluate_cv(df, y, validator=3, metrics=["accuracy", "mcc", "kappa"])
    assert "val_accuracy_mean" in metrics
    assert "val_mcc_mean" in metrics
    assert "val_kappa_mean" in metrics
