"""Тесты для модуля экспорта Pipeline в Joblib и ONNX с автовалидацией."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app.domain.export.exporter import (
    export_and_validate,
    export_joblib,
    export_onnx,
    validate_onnx,
    verify_onnx_file,
)
from app.domain.pipeline import Pipeline, create_pipeline


@pytest.fixture
def train_and_test_data() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    np.random.seed(42)
    n_samples = 60
    df = pd.DataFrame({
        "num_feature": np.random.randn(n_samples).astype(np.float32),
        "cat_feature": np.random.choice(["cat_A", "cat_B", "cat_C"], size=n_samples),
        "ord_feature": np.random.choice(["step_1", "step_2", "step_3"], size=n_samples),
        "num_feature_2": np.random.rand(n_samples).astype(np.float32),
    })
    y = np.random.choice([0, 1], size=n_samples)
    return df.iloc[:40], y[:40], df.iloc[40:], y[40:]


def test_joblib_export(train_and_test_data: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]) -> None:
    X_train, y_train, X_test, _ = train_and_test_data
    pipe = create_pipeline(model="logreg")
    pipe.fit(X_train, y_train)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "pipeline.joblib"
        res = pipe.save(out_path)
        assert res.exists()

        loaded_pipe = Pipeline.load(res)
        assert isinstance(loaded_pipe, Pipeline)
        np.testing.assert_allclose(pipe.predict_proba(X_test), loaded_pipe.predict_proba(X_test))


@pytest.mark.parametrize("model_name", ["logreg", "random_forest", "lightgbm", "xgboost", "catboost", "kan", "avo"])
def test_onnx_export_and_validation(
    model_name: str,
    train_and_test_data: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
) -> None:
    X_train, y_train, X_test, _ = train_and_test_data

    pipe = create_pipeline(model=model_name)
    pipe.fit(X_train, y_train)

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_file = Path(tmpdir) / f"{model_name}.onnx"
        joblib_file = Path(tmpdir) / f"{model_name}.joblib"

        artifacts = export_and_validate(
            pipeline=pipe,
            test_batch=X_test,
            onnx_path=onnx_file,
            joblib_path=joblib_file,
            atol=1e-5,
        )

        assert artifacts["onnx"].exists()
        assert artifacts["joblib"].exists()
        assert artifacts["meta_path"].exists()
        meta = artifacts["meta"]
        assert meta == json.loads(artifacts["meta_path"].read_text(encoding="utf-8"))
        assert "missing_value" not in meta["input"]
        assert all("onnx_name" not in f for f in meta["input"]["features"])
        assert [f["name"] for f in meta["input"]["features"]] == list(X_test.columns)
        assert meta["output"]["classes"] == [0, 1]
        assert meta["output"]["class_names"] == ["0", "1"]
        assert meta["output"]["probabilities_name"] == "probabilities"

        is_valid = validate_onnx(artifacts["onnx"], pipe, X_test, atol=1e-5)
        assert is_valid is True

        rep = verify_onnx_file(onnx_file, joblib_path=joblib_file)
        assert rep["status"] == "OK"
        if model_name != "avo":
            assert meta["output"]["label_name"] == "label"
            assert len(rep["inputs"]) == X_test.shape[1]
            assert [o["name"] for o in rep["outputs"]] == ["label", "probabilities"]
            assert [o["type"] for o in rep["outputs"]] == ["tensor(int64)", "tensor(float)"]
        else:
            assert "label_name" not in meta["output"]


def test_onnx_export_handles_missing_aliases() -> None:
    np.random.seed(12)
    X_train = pd.DataFrame({
        "cat": ["A", "B", "MISSING", "A", "B", "MISSING"] * 5,
        "ord": ["low", "high", "MISSING", "low", "high", "MISSING"] * 5,
        "num": np.linspace(0.0, 1.0, 30, dtype=np.float32),
    })
    y_train = np.tile([0, 1, 2], 10)
    X_test = pd.DataFrame({
        "cat": ["A", "MISSING", "", np.nan, "unknown"],
        "ord": ["low", "MISSING", "отсутствует", None, "high"],
        "num": np.array([0.2, 0.5, 0.8, 0.1, 0.9], dtype=np.float32),
    })
    schema = {
        "features": {
            "cat": {"type": "categorical", "categories": ["A", "B", "MISSING"]},
            "ord": {"type": "ordinal", "categories": ["low", "high", "MISSING"]},
            "num": {"type": "numeric"},
        }
    }
    for model_name in ("logreg", "catboost"):
        pipe = create_pipeline(model=model_name, schema=schema)
        pipe.fit(X_train, y_train)
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_file = Path(tmpdir) / f"{model_name}_missing.onnx"
            export_and_validate(pipe, X_test, onnx_path=onnx_file, atol=1e-5)


def test_kan_onnx_multilayer_multiclass_and_reload() -> None:
    np.random.seed(7)
    X = pd.DataFrame({
        "f1": np.random.randn(45).astype(np.float32),
        "f2": np.random.randn(45).astype(np.float32),
        "cat": np.random.choice(["x", "y", "z"], size=45),
    })
    y = np.random.choice([0, 1, 2], size=45)
    X_train, X_test = X.iloc[:30], X.iloc[30:]

    pipe = create_pipeline(
        model="kan",
        model_params={"layers": [5, 3], "k": 2, "epochs": 3, "random_state": 7},
    )
    pipe.fit(X_train, y[:30])

    with tempfile.TemporaryDirectory() as tmpdir:
        joblib_file = Path(tmpdir) / "kan_pipe.joblib"
        onnx_file = Path(tmpdir) / "kan_pipe.onnx"
        pipe.save(joblib_file)
        loaded_pipe = Pipeline.load(joblib_file)

        artifacts = export_and_validate(
            pipeline=loaded_pipe,
            test_batch=X_test,
            onnx_path=onnx_file,
            atol=1e-5,
        )
        assert validate_onnx(artifacts["onnx"], loaded_pipe, X_test.iloc[:1], atol=1e-5) is True


def test_avo_onnx_edge_cases() -> None:
    np.random.seed(11)
    # 1. Тест с booster, константным признаком (dint=0), NaN, выходом за пределы (sll=0) и 3 классами
    X_train = pd.DataFrame({
        "const_num": np.ones(30, dtype=np.float32),
        "var_num": np.linspace(0.0, 1.0, 30, dtype=np.float32),
        "cat": np.random.choice(["A", "B", "C"], size=30),
    })
    y_train = np.tile([0, 1, 2], 10)

    X_test = pd.DataFrame({
        "const_num": [1.0, 2.0, np.nan],
        "var_num": [0.5, 100.0, np.nan],
        "cat": ["A", "D", "B"],
    })

    for prep in ("booster", "scaled_onehot"):
        pipe = create_pipeline(model="avo", preprocessor=prep)
        pipe.fit(X_train, y_train)
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_file = Path(tmpdir) / f"avo_{prep}.onnx"
            artifacts = export_and_validate(
                pipeline=pipe,
                test_batch=X_test,
                onnx_path=onnx_file,
                atol=1e-5,
            )
            assert validate_onnx(artifacts["onnx"], pipe, X_test.iloc[:1], atol=1e-5) is True

    # 2. Тест с категориальным признаком внутри самого AVOClassifier (cat_specs_ не пуст)
    pipe_cat = create_pipeline(
        model="avo",
        preprocessor="booster",
        model_params={"feature_types": ["numeric", "numeric", "categorical"]},
    )
    pipe_cat.fit(X_train, y_train)
    assert len(pipe_cat.model_.cat_specs_) == 1
    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_file = Path(tmpdir) / "avo_cat_specs.onnx"
        export_and_validate(
            pipeline=pipe_cat,
            test_batch=X_test,
            onnx_path=onnx_file,
            atol=1e-5,
        )


def test_export_meta_returned_for_joblib_and_onnx_separately(
    train_and_test_data: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
) -> None:
    X_train, y_train, X_test, _ = train_and_test_data
    pipe = create_pipeline(
        model="logreg",
        class_names=["отёчный панкреатит", "панкреонекроз"],
    )
    pipe.fit(X_train, y_train)

    with tempfile.TemporaryDirectory() as tmpdir:
        j_res = export_joblib(pipe, Path(tmpdir) / "only_job.joblib")
        assert j_res["path"].exists()
        assert j_res["meta_path"].name == "meta.json"
        assert j_res["meta_path"].exists()
        assert j_res["meta"]["output"]["class_names"] == ["отёчный панкреатит", "панкреонекроз"]

        explicit_meta = Path(tmpdir) / "custom_meta.json"
        o_res = export_onnx(pipe, Path(tmpdir) / "only_onnx.onnx", sample_input=X_test, meta_path=explicit_meta)
        assert o_res["path"].exists()
        assert o_res["meta_path"] == explicit_meta
        assert explicit_meta.exists()
        assert o_res["meta"] == json.loads(explicit_meta.read_text(encoding="utf-8"))


def test_export_and_validate_optional_flags(
    train_and_test_data: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
) -> None:
    X_train, y_train, X_test, _ = train_and_test_data
    pipe = create_pipeline(model="logreg")
    pipe.fit(X_train, y_train)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "run_1"
        artifacts = export_and_validate(
            pipeline=pipe,
            test_batch=X_test,
            output_dir=out_dir,
            save_meta=False,
            save_joblib=False,
            save_onnx=True,
        )
        assert "joblib" not in artifacts
        assert "meta_path" not in artifacts
        assert not (out_dir / "meta.json").exists()
        assert not (out_dir / "logreg.joblib").exists()
        assert artifacts["onnx"] == out_dir / "logreg.onnx"
        assert artifacts["onnx"].exists()
        assert "output" in artifacts["meta"]


def test_export_rejects_non_pipeline() -> None:
    class FakeEstimator:
        pass

    with tempfile.TemporaryDirectory() as tmpdir:
        fake_path = Path(tmpdir) / "test.onnx"
        with pytest.raises(TypeError):
            export_joblib(FakeEstimator(), fake_path)  # type: ignore

        with pytest.raises(TypeError):
            export_onnx(FakeEstimator(), fake_path, sample_input=np.zeros((2, 2)))  # type: ignore
