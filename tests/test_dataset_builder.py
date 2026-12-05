"""Тесты для создания и сохранения датасетов через DataFrame (DatasetBuilder и save_dataset_from_df)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.domain.dataset.dataset_builder import (
    DEFAULT_MISSING_VALUE,
    DatasetBuilder,
    MissingValueConfig,
    save_dataset_from_df,
    save_dataset_from_dataframe,
)
from app.domain.dataset.loader import load_dataset, load_schema
from app.domain.pipeline import create_pipeline


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Тестовый датафрейм со смешанными признаками и целевой переменной."""
    return pd.DataFrame({
        "Age": ["21-30", "31-40", "41-50", "старше 60 лет", "21-30", "31-40", "41-50", "старше 60 лет"] * 4,
        "Sex": ["муж", "жен", "муж", "жен", "муж", "жен", "муж", "жен"] * 4,
        "Score": [10.5, 20.1, 15.3, 30.0, 12.0, 22.4, 18.2, 28.9] * 4,
        "diagnosis": [0, 1, 0, 1, 0, 1, 0, 1] * 4,
    })


def test_save_dataset_from_df_basic(sample_df: pd.DataFrame) -> None:
    """Базовое сохранение датасета через save_dataset_from_df в parquet и csv."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Parquet
        p_path = Path(tmpdir) / "test.parquet"
        save_dataset_from_df(sample_df, p_path, target_name="diagnosis")
        assert p_path.exists()
        schema_path = p_path.with_suffix(".schema.json")
        assert schema_path.exists()

        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        assert schema["target"] == "diagnosis"
        assert "Age" in schema["features"]
        assert "Sex" in schema["features"]
        assert "Score" in schema["features"]
        assert schema["features"]["Score"]["type"] == "numeric"
        assert schema["features"]["Sex"]["type"] == "categorical"
        assert "муж" in schema["features"]["Sex"]["categories"]
        assert "жен" in schema["features"]["Sex"]["categories"]

        # 2. CSV
        csv_path = Path(tmpdir) / "test.csv"
        save_dataset_from_dataframe(sample_df, csv_path, target_name="diagnosis")
        assert csv_path.exists()
        assert csv_path.with_suffix(".schema.json").exists()


def test_add_column_to_dataframe(sample_df: pd.DataFrame) -> None:
    """Добавление нового числового и категориального столбца в DataFrame."""
    df_modified = sample_df.copy()
    # Добавили новый числовой признак
    df_modified["BloodPressure"] = [120, 130, 115, 140, 125, 135, 110, 145] * 4
    # Добавили новый строковый/категориальный признак
    df_modified["City"] = ["Moscow", "SPb", "Novosibirsk", "Kazan", "Moscow", "SPb", "Novosibirsk", "Kazan"] * 4

    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir) / "added_cols.parquet"
        builder = DatasetBuilder.from_dataframe(df_modified, target_name="diagnosis")
        builder.save_dataset(out_p)

        schema = load_schema(out_p)
        assert schema is not None
        assert "BloodPressure" in schema["features"]
        assert schema["features"]["BloodPressure"]["type"] == "numeric"

        assert "City" in schema["features"]
        assert schema["features"]["City"]["type"] == "categorical"
        assert set(schema["features"]["City"]["categories"]) >= {"Moscow", "SPb", "Novosibirsk", "Kazan", DEFAULT_MISSING_VALUE}


def test_remove_category_from_column_via_dataframe(sample_df: pd.DataFrame) -> None:
    """Удаление значения из перечня возможных в столбце путем фильтрации/замены в DataFrame."""
    # Исходно в Sex есть 'муж' и 'жен'. Удаляем 'жен' из перечня возможных:
    df_male_only = sample_df[sample_df["Sex"] == "муж"].copy()

    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir) / "male_only.parquet"
        save_dataset_from_df(df_male_only, out_p, target_name="diagnosis")

        schema = load_schema(out_p)
        assert schema is not None
        sex_cats = schema["features"]["Sex"]["categories"]
        # 'жен' больше не должно быть в категориях схемы
        assert "жен" not in sex_cats
        assert "муж" in sex_cats
        assert DEFAULT_MISSING_VALUE in sex_cats


def test_remove_category_explicitly(sample_df: pd.DataFrame) -> None:
    """Явное удаление значения из перечня категорий через builder.remove_category."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir) / "removed_cat.parquet"
        builder = DatasetBuilder(df=sample_df, target_name="diagnosis")
        builder.remove_category("Sex", "жен")
        builder.save_dataset(out_p)

        schema = load_schema(out_p)
        assert schema is not None
        assert "жен" not in schema["features"]["Sex"]["categories"]
        assert "муж" in schema["features"]["Sex"]["categories"]


def test_set_feature_type_and_categories(sample_df: pd.DataFrame) -> None:
    """Явное задание типа и порядка категорий для признака."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir) / "custom_types.parquet"
        builder = DatasetBuilder(df=sample_df, target_name="diagnosis")
        builder.set_feature_type("Age", "ordinal")
        builder.set_categories("Age", ["21-30", "31-40", "41-50", "старше 60 лет", DEFAULT_MISSING_VALUE])
        builder.save_dataset(out_p)

        schema = load_schema(out_p)
        assert schema is not None
        assert schema["features"]["Age"]["type"] == "ordinal"
        assert schema["features"]["Age"]["categories"] == ["21-30", "31-40", "41-50", "старше 60 лет", DEFAULT_MISSING_VALUE]


def test_save_from_dataframe_with_base_schema(sample_df: pd.DataFrame) -> None:
    """Создание датасета с наследованием типов и базовых категорий из существующей схемы."""
    base_schema = {
        "target": "diagnosis",
        "features": {
            "Age": {
                "type": "ordinal",
                "categories": ["до 20 лет", "21-30", "31-40", "41-50", "старше 60 лет", DEFAULT_MISSING_VALUE],
            },
            "Sex": {
                "type": "categorical",
                "categories": ["муж", "жен", DEFAULT_MISSING_VALUE],
            },
        },
    }

    # В sample_df нет значения 'до 20 лет'. При sync_categories_with_data=True оно исключается
    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir) / "with_base.parquet"
        save_dataset_from_df(
            sample_df,
            out_p,
            base_schema=base_schema,
            target_name="diagnosis",
            sync_categories_with_data=True,
        )

        schema = load_schema(out_p)
        assert schema is not None
        # Сохранился ordinal тип
        assert schema["features"]["Age"]["type"] == "ordinal"
        # 'до 20 лет' не было в данных -> удалено из схемы
        assert "до 20 лет" not in schema["features"]["Age"]["categories"]
        # Остальные категории сохранили относительный порядок
        assert schema["features"]["Age"]["categories"] == ["21-30", "31-40", "41-50", "старше 60 лет", DEFAULT_MISSING_VALUE]


def test_builder_save_dataset_df_override() -> None:
    """Вызов builder.save_dataset с передачей модифицированного df."""
    builder = DatasetBuilder(
        features_file="data/raw/features.csv",
        value_features_file="data/raw/value_features.csv",
        data_file="data/raw/algorithm.txt",
        target_name="diagnosis",
    )
    df = builder.create_dataframe(excluded_features=["Ds", "Corse", "effect of treat"])
    # Добавили столбец
    df["CustomCol"] = 999.0
    # Удалили значение 'жен' из 'Sex'
    df_filtered = df[df["Sex"] == "муж"].copy()

    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir) / "df_override.parquet"
        builder.save_dataset(out_p, df=df_filtered)

        schema = load_schema(out_p)
        assert schema is not None
        assert "CustomCol" in schema["features"]
        assert schema["features"]["CustomCol"]["type"] == "numeric"
        assert "жен" not in schema["features"]["Sex"]["categories"]
        assert "муж" in schema["features"]["Sex"]["categories"]


def test_pipeline_integration_with_new_dataset(sample_df: pd.DataFrame) -> None:
    """Сквозной тест: сохранение нового датасета из df -> load_dataset -> create_pipeline -> evaluate_cv."""
    df = sample_df.copy()
    # Добавили признак
    df["CustomNumeric"] = [1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 4.5] * 4
    # Удалили категорию 'старше 60 лет'
    df = df[df["Age"] != "старше 60 лет"].copy()

    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir) / "e2e_dataset.parquet"
        save_dataset_from_df(df, out_p, target_name="diagnosis")

        # Загрузка
        X, y, le = load_dataset(out_p)
        schema = load_schema(out_p)
        assert "CustomNumeric" in X.columns
        assert len(X) == len(df)
        assert "старше 60 лет" not in schema["features"]["Age"]["categories"]

        # Кросс-валидация Pipeline (LogReg с OneHot)
        pipe_logreg = create_pipeline(model="logreg", schema=schema)
        eval_logreg = pipe_logreg.evaluate_cv(X, y, validator=3)
        assert "val_accuracy_mean" in eval_logreg
        assert eval_logreg["val_accuracy_mean"] >= 0.0

        # Кросс-валидация Pipeline (CatBoost с BoosterPreprocessor)
        pipe_cb = create_pipeline(model="catboost", schema=schema)
        eval_cb = pipe_cb.evaluate_cv(X, y, validator=3)
        assert "val_accuracy_mean" in eval_cb
        assert eval_cb["val_accuracy_mean"] >= 0.0
