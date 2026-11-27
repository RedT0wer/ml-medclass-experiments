"""Классификатор на основе алгоритма вычисления оценок (АВО), имитирующий Excel/VBA-прототип."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)

_TYPE_ALIASES: Dict[str, str] = {
    "кат.": "categorical",
    "кат": "categorical",
    "cat": "categorical",
    "categorical": "categorical",
    "ран.": "ordinal",
    "ран": "ordinal",
    "ord": "ordinal",
    "ordinal": "ordinal",
    "чис.": "numeric",
    "чис": "numeric",
    "num": "numeric",
    "numeric": "numeric",
}

_DEFAULT_MISSING_STRINGS = {"", "nan", "NaN", "None", "MISSING", "отсутствует"}


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val))
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def _normalize_cat_scalar(val: Any) -> Any:
    if _is_missing_scalar(val):
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)
    return str(val).strip()


def _read_csv_auto_sep(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    sep = ";" if ";" in first_line else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df.columns = df.columns.str.strip()
    return df


class AVOClassifier(BaseEstimator, ClassifierMixin):
    """
    Классификатор на основе алгоритма вычисления оценок (АВО) из Excel/VBA-прототипа.

    Для каждого тестового объекта вычисляет взвешенное сходство со всеми объектами
    обучающей выборки:
      - для категориальных признаков (``кат.``): ``W``, если значения совпадают, иначе ``0``;
      - для ранговых и числовых (``ран.``, ``чис.``): ``W * (Dint - |Val_T - Val_P|) / Dint``.

    Сумма сходств ``Ll`` по всем признакам усредняется по числу объектов каждого класса
    (``p_k = sum(Ll_i) / N_k``) и нормируется в вероятности классов (``sum(p_k) = 1``).
    Совместим со Scikit-Learn API (``fit``, ``predict``, ``predict_proba``).
    """

    def __init__(
        self,
        schema: Optional[Union[Dict[str, Any], str, Path]] = None,
        features_path: Optional[Union[str, Path]] = None,
        value_features_path: Optional[Union[str, Path]] = None,
        feature_types: Optional[Union[Dict[str, str], Sequence[str]]] = None,
        weights: Optional[Union[Dict[str, float], Sequence[float]]] = None,
        feature_ranges: Optional[Union[Dict[str, float], Sequence[float]]] = None,
        ordinal_categories: Optional[Dict[str, Sequence[str]]] = None,
        missing_value: Optional[str] = None,
        batch_size: int = 128,
    ) -> None:
        self.schema = schema
        self.features_path = features_path
        self.value_features_path = value_features_path
        self.feature_types = feature_types
        self.weights = weights
        self.feature_ranges = feature_ranges
        self.ordinal_categories = ordinal_categories
        self.missing_value = missing_value
        self.batch_size = batch_size

    @staticmethod
    def _normalize_type(raw_type: str, feature_name: str) -> str:
        key = str(raw_type).strip().lower()
        if key not in _TYPE_ALIASES:
            raise ValueError(f"Некорректный тип характеристики '{feature_name}': {raw_type}")
        return _TYPE_ALIASES[key]

    @staticmethod
    def _lookup_param(
        param: Optional[Union[Dict[str, Any], Sequence[Any]]],
        col_name: str,
        col_idx: int,
        n_features: int,
        param_name: str,
    ) -> Any:
        if param is None:
            return None
        if isinstance(param, dict):
            return param.get(col_name)
        if len(param) != n_features:
            raise ValueError(
                f"Длина '{param_name}' ({len(param)}) не совпадает с числом признаков ({n_features})."
            )
        return param[col_idx]

    def _load_metadata(
        self,
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, List[str]], str]:
        schema_dict: Dict[str, Any] = {}
        if self.schema is not None:
            if isinstance(self.schema, dict):
                schema_dict = self.schema
            else:
                schema_path = Path(self.schema)
                if not schema_path.exists():
                    raise FileNotFoundError(f"Файл схемы не найден: {schema_path}")
                schema_dict = json.loads(schema_path.read_text(encoding="utf-8"))

        missing_token = (
            str(self.missing_value)
            if self.missing_value is not None
            else str(schema_dict.get("missing_value", "MISSING"))
        )

        features_meta: Dict[str, Dict[str, Any]] = {}
        id_to_name: Dict[int, str] = {}
        if self.features_path is not None:
            fpath = Path(self.features_path)
            if not fpath.exists():
                raise FileNotFoundError(f"Файл характеристик не найден: {fpath}")
            fdf = _read_csv_auto_sep(fpath)
            for _, row in fdf.iterrows():
                name = str(row["Name"]).strip()
                dmin = pd.to_numeric(row.get("От"), errors="coerce")
                dmax = pd.to_numeric(row.get("До"), errors="coerce")
                dint = float(dmax - dmin) if pd.notna(dmin) and pd.notna(dmax) else None
                weight = pd.to_numeric(row.get("Вес"), errors="coerce")
                features_meta[name] = {
                    "type": str(row["Type"]).strip(),
                    "weight": float(weight) if pd.notna(weight) else 1.0,
                    "dint": dint,
                }
                if "ID_Char" in fdf.columns and pd.notna(row["ID_Char"]):
                    id_to_name[int(row["ID_Char"])] = name

        vf_categories: Dict[str, List[str]] = {}
        vf_path: Optional[Path] = None
        if self.value_features_path is not None:
            vf_path = Path(self.value_features_path)
            if not vf_path.exists():
                raise FileNotFoundError(f"Файл значений характеристик не найден: {vf_path}")
        elif self.features_path is not None:
            candidate = Path(self.features_path).parent / "value_features.csv"
            if candidate.exists():
                vf_path = candidate

        if vf_path is not None and id_to_name:
            vf_df = _read_csv_auto_sep(vf_path)
            grouped: Dict[int, List[Tuple[int, str]]] = {}
            for _, row in vf_df.iterrows():
                pid = int(row["paramID"])
                vid = int(row["valID"])
                grouped.setdefault(pid, []).append((vid, str(row["Name"]).strip()))
            for pid, pairs in grouped.items():
                if pid in id_to_name:
                    vf_categories[id_to_name[pid]] = [label for _, label in sorted(pairs)]

        return schema_dict, features_meta, vf_categories, missing_token

    @staticmethod
    def _to_dataframe(
        X: Union[pd.DataFrame, np.ndarray, Sequence[Any]],
        expected_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            if expected_cols is not None:
                missing_cols = [c for c in expected_cols if c not in X.columns]
                if missing_cols:
                    raise ValueError(f"Во входном DataFrame отсутствуют признаки: {missing_cols}")
                return X[expected_cols].copy()
            df = X.copy()
            df.columns = [str(c) for c in df.columns]
            return df

        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"Ожидается 2D массив признаков, получена размерность {arr.ndim}.")

        if expected_cols is not None:
            if arr.shape[1] != len(expected_cols):
                raise ValueError(
                    f"Ожидалось {len(expected_cols)} признаков, получено {arr.shape[1]}."
                )
            cols = expected_cols
        else:
            cols = [f"f_{i}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, columns=cols)

    @staticmethod
    def _encode_numeric_series(
        series: pd.Series,
        ordered_cats: Optional[Sequence[str]],
        missing_tokens: set[str],
    ) -> Tuple[np.ndarray, Optional[Dict[str, float]]]:
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64), None

        if ordered_cats is not None:
            clean_cats = [str(c).strip() for c in ordered_cats if str(c).strip() not in missing_tokens]
            cat_map = {cat: float(idx + 1) for idx, cat in enumerate(clean_cats)}
        else:
            parsed = pd.to_numeric(series, errors="coerce")
            non_missing_mask = ~series.isna() & ~series.astype(str).str.strip().isin(missing_tokens)
            if non_missing_mask.any() and not parsed[non_missing_mask].isna().any():
                vals = parsed.to_numpy(dtype=np.float64)
                vals[~non_missing_mask.to_numpy()] = np.nan
                return vals, None

            unique_vals = sorted(
                {
                    str(v).strip()
                    for v in series.dropna()
                    if str(v).strip() not in missing_tokens
                }
            )
            cat_map = {cat: float(idx + 1) for idx, cat in enumerate(unique_vals)}

        encoded = np.full(len(series), np.nan, dtype=np.float64)
        for idx, val in enumerate(series):
            if _is_missing_scalar(val):
                continue
            key = str(val).strip()
            if key not in missing_tokens and key in cat_map:
                encoded[idx] = cat_map[key]
        return encoded, cat_map

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray, Sequence[Any]],
        y: Union[pd.Series, np.ndarray, Sequence[Any]],
    ) -> AVOClassifier:
        """
        Сохраняет обучающую выборку и метаданные признаков (типы, веса, диапазоны).
        """
        df = self._to_dataframe(X)
        y_arr = np.asarray(y)
        if len(df) == 0:
            raise ValueError("Обучающая выборка не может быть пустой.")
        if len(df) != len(y_arr):
            raise ValueError(
                f"Длина X ({len(df)}) не совпадает с длиной y ({len(y_arr)})."
            )

        self.feature_names_in_ = list(df.columns)
        self.n_features_in_ = int(len(self.feature_names_in_))
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)

        n_classes = len(self.classes_)
        self.class_counts_ = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        class_indicator = np.zeros((len(df), n_classes), dtype=np.float64)
        class_indicator[np.arange(len(df)), y_idx] = 1.0
        self.class_indicator_norm_ = class_indicator / self.class_counts_[None, :]

        schema_dict, features_meta, vf_categories, missing_token = self._load_metadata()
        schema_features = schema_dict.get("features", {})
        missing_tokens = _DEFAULT_MISSING_STRINGS | {missing_token}
        self.missing_tokens_ = missing_tokens

        cat_specs: List[Dict[str, Any]] = []
        num_specs: List[Dict[str, Any]] = []
        num_train_cols: List[np.ndarray] = []

        for j, col in enumerate(self.feature_names_in_):
            raw_type = self._lookup_param(
                self.feature_types, col, j, self.n_features_in_, "feature_types"
            )
            if raw_type is None:
                raw_type = features_meta.get(col, {}).get("type")
            if raw_type is None:
                raw_type = schema_features.get(col, {}).get("type")
            if raw_type is not None:
                ftype = self._normalize_type(raw_type, col)
            else:
                col_series = df[col]
                is_num = pd.api.types.is_numeric_dtype(col_series) and not pd.api.types.is_bool_dtype(col_series)
                ftype = "numeric" if is_num else "categorical"

            raw_weight = self._lookup_param(self.weights, col, j, self.n_features_in_, "weights")
            if raw_weight is None:
                raw_weight = features_meta.get(col, {}).get("weight", 1.0)
            weight = float(raw_weight)

            if ftype == "categorical":
                norm_vals = [_normalize_cat_scalar(v) for v in df[col]]
                val_map: Dict[Any, int] = {}
                encoded_ids = np.full(len(df), -1, dtype=np.int32)
                for idx, nv in enumerate(norm_vals):
                    if nv is None:
                        continue
                    vid = val_map.get(nv)
                    if vid is None:
                        vid = len(val_map)
                        val_map[nv] = vid
                    encoded_ids[idx] = vid

                cat_probs = np.zeros((len(val_map), n_classes), dtype=np.float64)
                valid_mask = encoded_ids >= 0
                if np.any(valid_mask) and len(val_map) > 0:
                    np.add.at(
                        cat_probs,
                        (encoded_ids[valid_mask], y_idx[valid_mask]),
                        weight,
                    )
                    cat_probs /= self.class_counts_[None, :]

                cat_specs.append({
                    "col_idx": j,
                    "col_name": col,
                    "weight": weight,
                    "val_map": val_map,
                    "cat_probs": cat_probs,
                })
                continue

            ordered_cats: Optional[Sequence[str]] = None
            if ftype == "ordinal":
                if self.ordinal_categories and col in self.ordinal_categories:
                    ordered_cats = self.ordinal_categories[col]
                elif col in schema_features and schema_features[col].get("categories"):
                    ordered_cats = schema_features[col]["categories"]
                elif col in vf_categories:
                    ordered_cats = vf_categories[col]

            num_vals, cat_map = self._encode_numeric_series(df[col], ordered_cats, missing_tokens)
            raw_dint = self._lookup_param(
                self.feature_ranges, col, j, self.n_features_in_, "feature_ranges"
            )
            if raw_dint is None:
                raw_dint = features_meta.get(col, {}).get("dint")
            if raw_dint is None and cat_map is not None and len(cat_map) >= 2:
                raw_dint = float(len(cat_map) - 1)
            if raw_dint is None:
                valid = num_vals[~np.isnan(num_vals)]
                raw_dint = float(valid.max() - valid.min()) if len(valid) > 0 else 0.0

            dint = float(raw_dint)
            num_train_cols.append(num_vals)
            num_specs.append({
                "col_idx": j,
                "col_name": col,
                "weight": weight,
                "dint": dint,
                "cat_map": cat_map,
            })

        self.cat_specs_ = cat_specs
        self.num_specs_ = num_specs
        if num_train_cols:
            self.num_train_ = np.column_stack(num_train_cols)
            self.num_weights_ = np.array([s["weight"] for s in num_specs], dtype=np.float64)
            self.num_dints_ = np.array([s["dint"] for s in num_specs], dtype=np.float64)
        else:
            self.num_train_ = np.empty((len(df), 0), dtype=np.float64)
            self.num_weights_ = np.empty(0, dtype=np.float64)
            self.num_dints_ = np.empty(0, dtype=np.float64)

        return self

    def _encode_test_numeric(self, df: pd.DataFrame) -> np.ndarray:
        if not self.num_specs_:
            return np.empty((len(df), 0), dtype=np.float64)

        cols: List[np.ndarray] = []
        for spec in self.num_specs_:
            series = df.iloc[:, spec["col_idx"]]
            cat_map = spec["cat_map"]
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                cols.append(pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64))
            elif cat_map is not None:
                arr = np.full(len(df), np.nan, dtype=np.float64)
                for idx, val in enumerate(series):
                    if _is_missing_scalar(val):
                        continue
                    key = str(val).strip()
                    if key not in self.missing_tokens_ and key in cat_map:
                        arr[idx] = cat_map[key]
                cols.append(arr)
            else:
                arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
                cols.append(arr)
        return np.column_stack(cols)

    def predict_proba(
        self,
        X: Union[pd.DataFrame, np.ndarray, Sequence[Any]],
    ) -> np.ndarray:
        """
        Возвращает нормированные вероятности принадлежности к классам.
        """
        check_is_fitted(self, ["classes_", "class_counts_", "class_indicator_norm_"])
        df = self._to_dataframe(X, expected_cols=self.feature_names_in_)
        n_samples = len(df)
        n_classes = len(self.classes_)
        if n_samples == 0:
            return np.empty((0, n_classes), dtype=np.float64)

        class_scores = np.zeros((n_samples, n_classes), dtype=np.float64)

        for spec in self.cat_specs_:
            val_map = spec["val_map"]
            if not val_map:
                continue
            col_vals = df.iloc[:, spec["col_idx"]]
            ids = np.array(
                [val_map.get(_normalize_cat_scalar(v), -1) for v in col_vals],
                dtype=np.int32,
            )
            valid = ids >= 0
            if np.any(valid):
                class_scores[valid] += spec["cat_probs"][ids[valid]]

        if self.num_specs_:
            X_num = self._encode_test_numeric(df)
            step = max(1, int(self.batch_size))
            for start in range(0, n_samples, step):
                end = min(start + step, n_samples)
                P_batch = X_num[start:end]
                for m in range(len(self.num_specs_)):
                    p_col = P_batch[:, m][:, None]
                    t_col = self.num_train_[:, m][None, :]
                    w = self.num_weights_[m]
                    dint = self.num_dints_[m]

                    if dint > 0.0:
                        sim = w * (dint - np.abs(p_col - t_col)) / dint
                    else:
                        sim = np.where(p_col == t_col, w, 0.0)

                    nan_mask = np.isnan(p_col) | np.isnan(t_col)
                    if np.any(nan_mask):
                        sim = np.where(nan_mask, 0.0, sim)

                    class_scores[start:end] += sim @ self.class_indicator_norm_

        pos_scores = np.maximum(class_scores, 0.0)
        sll = pos_scores.sum(axis=1, keepdims=True)
        probs = np.empty_like(pos_scores)
        nonzero = (sll > 0.0).ravel()
        probs[nonzero] = pos_scores[nonzero] / sll[nonzero]
        if not np.all(nonzero):
            probs[~nonzero] = 1.0 / n_classes
        return probs

    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray, Sequence[Any]],
    ) -> np.ndarray:
        """
        Возвращает метки классов с максимальной вероятностью (вердикт).
        """
        probs = self.predict_proba(X)
        if len(probs) == 0:
            return np.empty(0, dtype=self.classes_.dtype)
        return self.classes_[np.argmax(probs, axis=1)]
