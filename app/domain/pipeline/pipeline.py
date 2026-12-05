"""Единый пайплайн классификации: предобработка данных (preprocessor) + модель (model)."""

from __future__ import annotations

import copy
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_validate
from sklearn.utils.validation import check_is_fitted

from app.domain.metrics import calculate_metrics, get_metric, list_metrics
from app.domain.models import ClassifierProtocol, get_model, get_model_params
from app.domain.preprocessors import (
    BasePreprocessor,
    get_default_preprocessor_for_model,
    get_preprocessor,
)
from app.domain.validators import get_default_validator_name, get_validator

logger = logging.getLogger(__name__)


def _json_safe(value: Any) -> Any:
    """Приводит numpy/Path значения к JSON-совместимым типам."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


class Pipeline(BaseEstimator, ClassifierMixin):
    """
    Пайплайн машинного обучения, инкапсулирующий предобработчик признаков и модель классификации.

    Обеспечивает полный жизненный цикл:
      - fit(): раздельная настройка препроцессора и модели без утечки данных;
      - predict() / predict_proba(): сквозной инференс на сырых данных;
      - evaluate_cv(): кросс-валидация полного пайплайна;
      - save() / load(): сериализация и десериализация артефактов в Joblib;
    """

    def __init__(
        self,
        preprocessor: Union[BasePreprocessor, str] = "auto",
        model: Union[ClassifierProtocol, str] = "logreg",
        model_params: Optional[Dict[str, Any]] = None,
        preprocessor_params: Optional[Dict[str, Any]] = None,
        schema: Optional[Dict[str, Any]] = None,
        models_config_path: Optional[Union[str, Path]] = None,
        preprocessors_config_path: Optional[Union[str, Path]] = None,
        class_names: Optional[Sequence[str]] = None,
    ):
        self.preprocessor = preprocessor
        self.model = model
        self.model_params = copy.deepcopy(model_params) if model_params is not None else {}
        self.preprocessor_params = copy.deepcopy(preprocessor_params) if preprocessor_params is not None else {}
        self.schema = copy.deepcopy(schema) if schema is not None else None
        self.models_config_path = models_config_path
        self.preprocessors_config_path = preprocessors_config_path
        self.class_names = [str(c) for c in class_names] if class_names is not None else None

    def _init_components(self) -> tuple[BasePreprocessor, ClassifierProtocol]:
        """Инициализирует экземпляры препроцессора и модели из строковых имен или объектов."""
        # 1. Модель
        if isinstance(self.model, str):
            model_inst = get_model(self.model, config_path=self.models_config_path, **self.model_params)
            model_name = self.model.lower().strip()
        else:
            model_inst = copy.deepcopy(self.model)
            model_name = getattr(self.model, "__class__", type(self.model)).__name__.lower()

        # 2. Препроцессор
        if isinstance(self.preprocessor, str):
            prep_name = self.preprocessor.lower().strip()
            if prep_name == "auto":
                prep_name = get_default_preprocessor_for_model(model_name, config_path=self.preprocessors_config_path)
            prep_inst = get_preprocessor(prep_name, schema=self.schema, config_path=self.preprocessors_config_path, **self.preprocessor_params)
        elif self.preprocessor is None:
            prep_name = get_default_preprocessor_for_model(model_name, config_path=self.preprocessors_config_path)
            prep_inst = get_preprocessor(prep_name, schema=self.schema, config_path=self.preprocessors_config_path, **self.preprocessor_params)
        else:
            prep_inst = copy.deepcopy(self.preprocessor)

        return prep_inst, model_inst

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray, Sequence[Any]],
        **fit_params: Any,
    ) -> Pipeline:
        """
        Обучает препроцессор на X, преобразует X, и обучает модель на полученных признаках.
        """
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        if self.class_names is not None:
            self.class_names_ = [str(c) for c in self.class_names]
        elif isinstance(self.schema, dict) and self.schema.get("class_names"):
            self.class_names_ = [str(c) for c in self.schema["class_names"]]
        else:
            self.class_names_ = [str(c) for c in self.classes_]

        # Сохраняем исходные имена признаков
        if hasattr(X, "columns"):
            self.feature_names_in_ = list(X.columns)
            self.n_features_in_ = int(len(X.columns))
        elif isinstance(X, np.ndarray):
            self.feature_names_in_ = [f"f_{i}" for i in range(X.shape[1] if X.ndim > 1 else 1)]
            self.n_features_in_ = int(len(self.feature_names_in_))
        else:
            self.feature_names_in_ = None
            self.n_features_in_ = None

        prep_inst, model_inst = self._init_components()

        self.model_name_ = (
            self.model.lower().strip()
            if isinstance(self.model, str)
            else type(model_inst).__name__
        )
        if isinstance(self.preprocessor, str):
            p_name = self.preprocessor.lower().strip()
            self.preprocessor_name_ = (
                get_default_preprocessor_for_model(self.model_name_.lower(), config_path=self.preprocessors_config_path)
                if p_name == "auto"
                else p_name
            )
        elif self.preprocessor is None:
            self.preprocessor_name_ = get_default_preprocessor_for_model(
                self.model_name_.lower(), config_path=self.preprocessors_config_path
            )
        else:
            self.preprocessor_name_ = type(prep_inst).__name__

        if isinstance(self.model, str):
            eff_params = get_model_params(self.model, config_path=self.models_config_path)
            eff_params.update(self.model_params)
            self.effective_params_ = _json_safe(eff_params)
        else:
            self.effective_params_ = _json_safe(self.model_params)

        logger.debug("Обучение препроцессора %s...", type(prep_inst).__name__)
        X_proc = prep_inst.fit_transform(X, y_arr)

        self.preprocessor_ = prep_inst
        self.feature_names_out_ = getattr(prep_inst, "feature_names_out_", None)

        logger.debug("Обучение модели %s на данных формы %s...", type(model_inst).__name__, X_proc.shape)
        model_inst.fit(X_proc, y_arr, **fit_params)
        self.model_ = model_inst
        self.model_id_ = f"{self.model_name_}_{uuid.uuid4().hex[:8]}"
        self.created_at_ = datetime.now(timezone.utc).isoformat()

        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Применяет обученный препроцессор к входным данным X."""
        check_is_fitted(self, ["preprocessor_", "model_"])
        return self.preprocessor_.transform(X)

    def _prepare_for_prediction(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Подготавливает X для передачи в модель.
        Если X уже трансформирован в numpy массив с количеством признаков модели,
        передает его напрямую, иначе трансформирует через препроцессор.
        """
        check_is_fitted(self, ["preprocessor_", "model_"])

        n_model_in = getattr(self.model_, "n_features_in_", None)
        if (
            isinstance(X, np.ndarray)
            and n_model_in is not None
            and X.ndim == 2
            and X.shape[1] == n_model_in
            and self.n_features_in_ is not None
            and self.n_features_in_ != n_model_in
        ):
            return np.asarray(X, dtype=np.float32)

        try:
            return self.transform(X)
        except Exception:
            return np.asarray(X, dtype=np.float32)

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Вычисляет предсказания классов."""
        X_proc = self._prepare_for_prediction(X)
        return self.model_.predict(X_proc)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Вычисляет вероятности принадлежности к классам."""
        X_proc = self._prepare_for_prediction(X)
        if not hasattr(self.model_, "predict_proba"):
            raise AttributeError(f"Модель {type(self.model_).__name__} не имеет метода predict_proba.")
        return self.model_.predict_proba(X_proc)

    def score(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray, Sequence[Any]],
    ) -> float:
        """Возвращает точность (Accuracy) классификации."""
        y_arr = np.asarray(y)
        y_pred = self.predict(X)
        return float(np.mean(y_arr == y_pred))

    def evaluate_cv(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray, Sequence[Any]],
        validator: Optional[Union[int, str, Any]] = None,
        metrics: Optional[Sequence[str]] = None,
        random_state: Optional[int] = 42,
        validators_config_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Выполняет кросс-валидацию полного пайплайна без утечки данных
        через sklearn.model_selection.cross_validate.
        Возвращает средние значения и стандартные отклонения метрик по фолдам.
        """
        y_arr = np.asarray(y)
        requested_metrics = [m.lower().strip() for m in metrics] if metrics else list_metrics()
        for m in requested_metrics:
            get_metric(m)

        val_kwargs: Dict[str, Any] = {"random_state": random_state} if random_state is not None else {}
        cv_splitter = get_validator(validator, config_path=validators_config_path, **val_kwargs)
        if validator is None or isinstance(validator, int):
            try:
                resolved_val_name = get_default_validator_name(validators_config_path)
            except KeyError:
                resolved_val_name = type(cv_splitter).__name__
        elif isinstance(validator, str):
            resolved_val_name = validator.lower().strip()
        else:
            resolved_val_name = type(cv_splitter).__name__

        splits = list(cv_splitter.split(X, y_arr))

        def _cv_scorer(estimator: Pipeline, X_fold: Any, y_fold: Any) -> Dict[str, float]:
            y_pred = estimator.predict(X_fold)
            y_prob = (
                estimator.predict_proba(X_fold)
                if hasattr(estimator.model_, "predict_proba")
                else None
            )
            return calculate_metrics(
                y_true=y_fold,
                y_pred=y_pred,
                y_prob=y_prob,
                metric_names=requested_metrics,
            )

        cv_results = cross_validate(
            estimator=self,
            X=X,
            y=y_arr,
            cv=splits,
            scoring=_cv_scorer,
            return_train_score=True,
            return_estimator=True,
            error_score="raise",
        )

        y_val_all = []
        y_pred_all = []
        for est, (_, val_idx) in zip(cv_results["estimator"], splits):
            X_val = X.iloc[val_idx] if hasattr(X, "iloc") else X[val_idx]
            y_val_all.append(y_arr[val_idx])
            y_pred_all.append(np.asarray(est.predict(X_val)).ravel())

        cm_list: list[list[int]] = []
        if y_val_all:
            cm = confusion_matrix(
                np.concatenate(y_val_all),
                np.concatenate(y_pred_all),
                labels=np.unique(y_arr),
            )
            cm_list = cm.tolist()

        summary: Dict[str, Any] = {}
        for m in requested_metrics:
            val_scores = cv_results[f"test_{m}"]
            tr_scores = cv_results[f"train_{m}"]
            summary[f"val_{m}_mean"] = float(np.mean(val_scores))
            summary[f"val_{m}_std"] = float(np.std(val_scores))
            summary[f"tr_{m}_mean"] = float(np.mean(tr_scores))
            summary[f"tr_{m}_std"] = float(np.std(tr_scores))

        self.last_validator_ = resolved_val_name
        self.last_cv_metrics_ = {m: summary[f"val_{m}_mean"] for m in requested_metrics}
        self.last_confusion_matrix_ = cm_list

        return summary

    def get_meta(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Формирует минимальный meta.json словарь для обученного пайплайна."""
        check_is_fitted(self, ["preprocessor_", "model_"])
        prep = self.preprocessor_
        num_cols = set(
            getattr(prep, "active_num_", None)
            or getattr(prep, "numeric_cols_", None)
            or []
        )
        feature_names = list(
            getattr(self, "feature_names_in_", None)
            or getattr(prep, "feature_names_in_", None)
            or []
        )
        features_meta = [
            {"name": str(col), "dtype": "float" if col in num_cols else "string"}
            for col in feature_names
        ]

        classes_raw = getattr(self, "classes_", getattr(self.model_, "classes_", []))
        classes_list = [
            int(c) if isinstance(c, (np.integer, int))
            else (float(c) if isinstance(c, (np.floating, float)) else str(c))
            for c in classes_raw
        ]
        class_names_raw = getattr(self, "class_names_", None)
        if class_names_raw is not None and len(class_names_raw) == len(classes_list):
            class_names = [str(c) for c in class_names_raw]
        else:
            class_names = [str(c) for c in classes_list]

        is_avo = type(self.model_).__name__ == "AVOClassifier"
        output_meta: Dict[str, Any] = {
            "probabilities_name": "probabilities",
            "classes": classes_list,
            "class_names": class_names,
        }
        if not is_avo:
            output_meta["label_name"] = "label"

        model_name = getattr(
            self,
            "model_name_",
            self.model if isinstance(self.model, str) else type(self.model_).__name__,
        )
        prep_name = getattr(
            self,
            "preprocessor_name_",
            self.preprocessor if isinstance(self.preprocessor, str) else type(prep).__name__,
        )
        meta: Dict[str, Any] = {
            "model_id": getattr(self, "model_id_", f"{model_name}_{uuid.uuid4().hex[:8]}"),
            "model_name": model_name,
            "preprocessor": prep_name,
            "validator": getattr(self, "last_validator_", None),
            "params": _json_safe(getattr(self, "effective_params_", self.model_params)),
            "metrics": _json_safe(getattr(self, "last_cv_metrics_", {})),
            "confusion_matrix": _json_safe(getattr(self, "last_confusion_matrix_", [])),
            "created_at": getattr(self, "created_at_", datetime.now(timezone.utc).isoformat()),
            "input": {"features": features_meta},
            "output": output_meta,
        }
        if extra:
            meta.update(extra)
        return meta

    def save(
        self,
        filepath: Union[str, Path],
        meta_path: Optional[Union[str, Path]] = None,
        save_meta: bool = True,
    ) -> Path:
        """Сохраняет обученный пайплайн в Joblib-файл и (по умолчанию) сопутствующий meta.json."""
        check_is_fitted(self, ["preprocessor_", "model_"])
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        if save_meta:
            target_meta = Path(meta_path) if meta_path is not None else path.with_suffix(".meta.json")
            target_meta.parent.mkdir(parents=True, exist_ok=True)
            target_meta.write_text(
                json.dumps(self.get_meta(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        logger.info("Пайплайн сохранен: %s", path)
        return path

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> Pipeline:
        """Загружает сохраненный пайплайн из Joblib-файла."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Файл пайплайна не найден: {path}")
        pipe = joblib.load(path)
        if not isinstance(pipe, Pipeline):
            raise TypeError(f"Загруженный объект не является Pipeline: {type(pipe)}")
        logger.info("Пайплайн успешно загружен из: %s", path)
        return pipe

    # ------------------------------------------------------------------ Scikit-Learn API

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        params = {
            "preprocessor": self.preprocessor,
            "model": self.model,
            "model_params": copy.deepcopy(self.model_params),
            "preprocessor_params": copy.deepcopy(self.preprocessor_params),
            "schema": copy.deepcopy(self.schema),
            "models_config_path": self.models_config_path,
            "preprocessors_config_path": self.preprocessors_config_path,
            "class_names": copy.deepcopy(self.class_names),
        }
        if deep:
            # Предоставляем прямой доступ к гиперпараметрам модели и препроцессора
            for k, v in self.model_params.items():
                params[f"model__{k}"] = v
                params[k] = v
            for k, v in self.preprocessor_params.items():
                params[f"preprocessor__{k}"] = v
        return params

    def set_params(self, **params: Any) -> Pipeline:
        for key, value in params.items():
            if key in ("preprocessor", "model"):
                setattr(self, key, value)
            elif key == "schema":
                self.schema = copy.deepcopy(value)
            elif key == "model_params":
                self.model_params = copy.deepcopy(value)
            elif key == "preprocessor_params":
                self.preprocessor_params = copy.deepcopy(value)
            elif key == "models_config_path":
                self.models_config_path = value
            elif key == "preprocessors_config_path":
                self.preprocessors_config_path = value
            elif key == "class_names":
                self.class_names = [str(c) for c in value] if value is not None else None
            elif key.startswith("model__"):
                sub_key = key[len("model__") :]
                self.model_params[sub_key] = value
            elif key.startswith("preprocessor__"):
                sub_key = key[len("preprocessor__") :]
                self.preprocessor_params[sub_key] = value
            else:
                # Если параметр совпадает с параметром модели, обновляем model_params
                self.model_params[key] = value
        return self

    def __sklearn_clone__(self) -> Pipeline:
        return Pipeline(
            preprocessor=self.preprocessor,
            model=self.model,
            model_params=copy.deepcopy(self.model_params),
            preprocessor_params=copy.deepcopy(self.preprocessor_params),
            schema=copy.deepcopy(self.schema),
            models_config_path=self.models_config_path,
            preprocessors_config_path=self.preprocessors_config_path,
            class_names=copy.deepcopy(self.class_names),
        )


def create_pipeline(
    model: Union[str, ClassifierProtocol] = "logreg",
    preprocessor: Optional[Union[str, BasePreprocessor]] = None,
    model_params: Optional[Dict[str, Any]] = None,
    preprocessor_params: Optional[Dict[str, Any]] = None,
    schema: Optional[Dict[str, Any]] = None,
    models_config_path: Optional[Union[str, Path]] = None,
    preprocessors_config_path: Optional[Union[str, Path]] = None,
    class_names: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> Pipeline:
    """
    Фабрика для создания Pipeline.
    """
    m_params = copy.deepcopy(model_params or {})
    m_params.update(kwargs)

    prep = "auto" if preprocessor is None else preprocessor

    return Pipeline(
        preprocessor=prep,
        model=model,
        model_params=m_params,
        preprocessor_params=preprocessor_params,
        schema=schema,
        models_config_path=models_config_path,
        preprocessors_config_path=preprocessors_config_path,
        class_names=class_names,
    )
