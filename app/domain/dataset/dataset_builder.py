"""Модуль сборки датасетов и схем данных из сырых файлов или пользовательских DataFrame."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_MISSING_VALUE = "MISSING"


@dataclass(frozen=True)
class MissingValueConfig:
    """Единая правда о представлении пропусков в CSV и в JSON-схеме."""

    value: str = DEFAULT_MISSING_VALUE
    include_in_categories: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or not self.value:
            raise ValueError("MissingValueConfig.value должен быть непустой строкой")

    def cell_value(self) -> Optional[str]:
        """Что записывать в ячейку CSV при пропуске (None -> NaN/пусто)."""
        return self.value if self.include_in_categories else None

    def categories_suffix(self) -> List[str]:
        """Хвост, добавляемый к categories в схеме."""
        return [self.value] if self.include_in_categories else []


class DatasetBuilder:

    def __init__(
            self,
            features_file: Optional[Union[str, Path]] = None,
            value_features_file: Optional[Union[str, Path]] = None,
            data_file: Optional[Union[str, Path]] = None,
            target_name: str = 'target',
            missing_config: Optional[MissingValueConfig] = None,
            df: Optional[pd.DataFrame] = None,
            base_schema: Optional[Union[Dict[str, Any], str, Path]] = None,
    ):
        self.features_file = Path(features_file) if features_file is not None else None
        self.value_features_file = Path(value_features_file) if value_features_file is not None else None
        self.data_file = Path(data_file) if data_file is not None else None
        self.target_name = target_name

        # единая правда о пропусках
        self.missing_config = missing_config or MissingValueConfig()
        self.df = df.copy() if df is not None else None

        self.base_schema: Optional[Dict[str, Any]] = None
        if base_schema is not None:
            if isinstance(base_schema, (str, Path)):
                self.base_schema = json.loads(Path(base_schema).read_text(encoding='utf-8'))
            elif isinstance(base_schema, dict):
                self.base_schema = copy.deepcopy(base_schema)
            if self.base_schema and "target" in self.base_schema and target_name == 'target':
                self.target_name = self.base_schema["target"]

        self.features_df: Optional[pd.DataFrame] = None
        self.value_features_df: Optional[pd.DataFrame] = None
        self.raw_data: Optional[List[List[int]]] = None
        self.feature_ids: Optional[List[int]] = None

        self._value_mapping: Optional[Dict[int, Dict[int, str]]] = None
        self._feature_names: Optional[Dict[int, str]] = None
        self._feature_types: Optional[Dict[int, str]] = None

        # Пользовательские настройки для схемы
        self._custom_feature_types: Dict[str, str] = {}
        self._custom_feature_categories: Dict[str, List[str]] = {}
        self._excluded_categories_per_feature: Dict[str, set[str]] = {}

    def set_feature_type(self, feature_name: str, feature_type: str) -> DatasetBuilder:
        """Задать тип признака ('categorical', 'ordinal', 'numeric')."""
        self._custom_feature_types[feature_name] = feature_type
        return self

    def set_categories(self, feature_name: str, categories: Sequence[str]) -> DatasetBuilder:
        """Явно задать перечень возможных значений (категорий) в столбце."""
        self._custom_feature_categories[feature_name] = [str(c) for c in categories]
        return self

    def remove_category(self, feature_name: str, category_value: str) -> DatasetBuilder:
        """Удалить значение из перечня возможных значений признака."""
        cats = self.get_categories(feature_name)
        if cats is not None:
            self._custom_feature_categories[feature_name] = [c for c in cats if str(c) != str(category_value)]
        self._excluded_categories_per_feature.setdefault(feature_name, set()).add(str(category_value))
        return self

    def add_category(self, feature_name: str, category_value: str) -> DatasetBuilder:
        """Добавить значение в перечень возможных значений признака."""
        cats = self.get_categories(feature_name)
        val_str = str(category_value)
        if cats is not None:
            if val_str not in cats:
                if self.missing_config.include_in_categories and self.missing_config.value in cats:
                    idx = cats.index(self.missing_config.value)
                    cats.insert(idx, val_str)
                else:
                    cats.append(val_str)
            self._custom_feature_categories[feature_name] = cats
        else:
            self._custom_feature_categories[feature_name] = [val_str]
        return self

    def get_categories(self, feature_name: str) -> Optional[List[str]]:
        """Получить текущий перечень категорий для признака."""
        if feature_name in self._custom_feature_categories:
            return list(self._custom_feature_categories[feature_name])
        if self.base_schema and "features" in self.base_schema:
            meta = self.base_schema["features"].get(feature_name)
            if meta and "categories" in meta:
                return list(meta["categories"])
        if self.features_file is not None and self.value_features_file is not None:
            try:
                mapping = self._create_value_mapping()
                names = self._get_feature_names()
                id_by_name = {v: k for k, v in names.items()}
                if feature_name in id_by_name:
                    fid = id_by_name[feature_name]
                    if fid in mapping:
                        cats = [name for _, name in sorted(mapping[fid].items())]
                        cats.extend(self.missing_config.categories_suffix())
                        return cats
            except Exception:
                pass
        return None

    def load_features(self) -> pd.DataFrame:
        if self.features_df is None:
            if self.features_file is None:
                raise ValueError("features_file не задан")
            self.features_df = pd.read_csv(self.features_file, sep=';', encoding='utf-8')
            self.features_df.columns = self.features_df.columns.str.strip()
        return self.features_df

    def load_value_features(self) -> pd.DataFrame:
        if self.value_features_df is None:
            if self.value_features_file is None:
                raise ValueError("value_features_file не задан")
            self.value_features_df = pd.read_csv(self.value_features_file, sep=';', encoding='utf-8')
            self.value_features_df = self.value_features_df.loc[
                :, ~self.value_features_df.columns.str.contains('^Unnamed')
            ]
            self.value_features_df.columns = self.value_features_df.columns.str.strip()
            self.value_features_df['Name'] = self.value_features_df['Name'].str.strip()
        return self.value_features_df

    def load_data(self) -> Tuple[List[int], List[List[int]]]:
        if self.raw_data is None:
            if self.data_file is None:
                raise ValueError("data_file не задан")
            with open(self.data_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            first_line = lines[0].strip().split()
            self.feature_ids = [int(x) for x in first_line[1:-1]]

            data_rows = []
            for line in lines[1:]:
                values = line.strip().split()
                if len(values) > 2:
                    data_rows.append([int(x) for x in values])

            self.raw_data = data_rows
        return self.feature_ids, self.raw_data

    def _create_value_mapping(self) -> Dict[int, Dict[int, str]]:
        if self._value_mapping is None:
            self.load_value_features()
            mapping: Dict[int, Dict[int, str]] = {}
            for _, row in self.value_features_df.iterrows():
                param_id = int(row['paramID'])
                val_id = int(row['valID'])
                mapping.setdefault(param_id, {})[val_id] = row['Name']
            self._value_mapping = mapping
        return self._value_mapping

    def _get_feature_names(self) -> Dict[int, str]:
        if self._feature_names is None:
            self.load_features()
            self._feature_names = {
                int(row['ID_Char']): row['Name']
                for _, row in self.features_df.iterrows()
            }
        return self._feature_names

    def _get_feature_types(self) -> Dict[int, str]:
        if self._feature_types is None:
            self.load_features()
            self._feature_types = {
                int(row['ID_Char']): row['Type']
                for _, row in self.features_df.iterrows()
            }
        return self._feature_types

    def create_dataframe(
            self,
            excluded_features: Optional[List[str]] = None,
            use_value_labels: bool = True
    ) -> pd.DataFrame:
        if self.df is not None:
            df = self.df.copy()
            if excluded_features:
                excluded = set(excluded_features)
                df = df.drop(columns=[c for c in excluded if c in df.columns])
            return df

        if self.features_file is None or self.value_features_file is None or self.data_file is None:
            raise ValueError(
                "Для сборки датафрейма из сырых файлов необходимо передать "
                "features_file, value_features_file и data_file, либо инициализировать DatasetBuilder с df."
            )

        self.load_features()
        self.load_value_features()
        self.load_data()

        feature_names = self._get_feature_names()
        value_mapping = self._create_value_mapping()
        excluded_features = set(excluded_features or [])

        missing_cell = self.missing_config.cell_value()

        rows = []
        for data_row in self.raw_data:
            target = data_row[-1]
            feature_values = data_row[1:-1]

            row_dict = {}
            for i, feature_id in enumerate(self.feature_ids):
                feature_name = feature_names.get(feature_id, f'feature_{feature_id}')
                if feature_name in excluded_features:
                    continue
                if i >= len(feature_values):
                    continue

                raw_value = feature_values[i]
                is_valid = (
                        raw_value != -1
                        and feature_id in value_mapping
                        and raw_value in value_mapping[feature_id]
                )
                if not is_valid:
                    row_dict[feature_name] = missing_cell
                elif use_value_labels:
                    row_dict[feature_name] = value_mapping[feature_id][raw_value]
                else:
                    row_dict[feature_name] = raw_value

            row_dict[self.target_name] = target
            rows.append(row_dict)

        return pd.DataFrame(rows)

    def _build_schema(
            self,
            df: pd.DataFrame,
            excluded_features: Optional[List[str]] = None,
            feature_types: Optional[Dict[str, str]] = None,
            feature_categories: Optional[Dict[str, List[str]]] = None,
            sync_categories_with_data: bool = False,
    ) -> Dict[str, Any]:
        excluded = set(excluded_features or [])
        target_name = self.target_name
        if target_name not in df.columns:
            if "diagnosis" in df.columns:
                target_name = "diagnosis"
            elif "target" in df.columns:
                target_name = "target"
            elif len(df.columns) > 0:
                target_name = str(df.columns[-1])

        cols_to_process = [c for c in df.columns if c != target_name and c not in excluded]

        raw_types_by_name: Dict[str, str] = {}
        raw_cats_by_name: Dict[str, List[str]] = {}
        if self.features_file is not None and self.value_features_file is not None:
            try:
                feature_names = self._get_feature_names()
                feature_types_map = self._get_feature_types()
                value_mapping = self._create_value_mapping()
                for fid, ftype in feature_types_map.items():
                    fname = feature_names.get(fid, f"feature_{fid}")
                    raw_types_by_name[fname] = "ordinal" if ftype == "ран." else ("categorical" if ftype == "кат." else "numeric")
                    raw_cats_by_name[fname] = [name for _, name in sorted(value_mapping.get(fid, {}).items())]
            except Exception:
                pass

        types_override = {**self._custom_feature_types, **(feature_types or {})}
        cats_override = {**self._custom_feature_categories, **(feature_categories or {})}
        excluded_cats_map = getattr(self, "_excluded_categories_per_feature", {})

        missing_val = self.missing_config.value

        features: Dict[str, Dict[str, Any]] = {}

        for col in cols_to_process:
            # 1. Определение типа признака
            if col in types_override:
                col_type = types_override[col]
            elif self.base_schema and "features" in self.base_schema and col in self.base_schema["features"]:
                col_type = self.base_schema["features"][col].get("type", "categorical")
            elif col in raw_types_by_name:
                col_type = raw_types_by_name[col]
            else:
                col_type = "numeric" if pd.api.types.is_numeric_dtype(df[col]) else "categorical"

            # 2. Если признак числовой
            if col_type == "numeric":
                features[col] = {"type": "numeric"}
                continue

            # 3. Категориальный или порядковый признак
            if col in cats_override:
                cats = list(cats_override[col])
            else:
                base_cats: Optional[List[str]] = None
                if self.base_schema and "features" in self.base_schema and col in self.base_schema["features"]:
                    schema_cats = self.base_schema["features"][col].get("categories", [])
                    base_cats = [c for c in schema_cats if c != missing_val]
                elif col in raw_cats_by_name:
                    base_cats = list(raw_cats_by_name[col])

                # Значения, фактически присутствующие в DataFrame
                data_values_set = set()
                for v in df[col].dropna().unique():
                    s_val = str(v)
                    if s_val not in (missing_val, "nan", "NaN", "None", ""):
                        data_values_set.add(s_val)

                if base_cats is not None:
                    if sync_categories_with_data:
                        # Фильтруем категории базового перечня, исключая те, которых больше нет в df
                        cats = [c for c in base_cats if str(c) in data_values_set]
                        # Если появились новые значения, не входившие в базовый перечень
                        for v in df[col].dropna().unique():
                            s_val = str(v)
                            if s_val in data_values_set and s_val not in cats:
                                cats.append(s_val)
                    else:
                        cats = list(base_cats)
                else:
                    # Новый признак: категории строятся по уникальным значениям df
                    cats = [str(v) for v in df[col].dropna().unique() if str(v) not in (missing_val, "nan", "NaN", "None", "")]
                    try:
                        cats.sort()
                    except Exception:
                        pass

            # Применяем ручные удаления, если были зарегистрированы
            if col in excluded_cats_map:
                cats = [c for c in cats if str(c) not in excluded_cats_map[col]]

            # Добавляем MISSING суффикс при необходимости
            if self.missing_config.include_in_categories:
                if missing_val not in cats:
                    cats.append(missing_val)
            else:
                cats = [c for c in cats if c != missing_val]

            features[col] = {
                "type": col_type,
                "categories": cats,
            }

        return {
            'target': target_name,
            'features': features,
            'missing_value': self.missing_config.value,
            'missing_value_in_categories': self.missing_config.include_in_categories,
        }

    def save_dataset(
            self,
            filepath: Union[str, Path] = "dataset.csv",
            schema_path: Optional[Union[str, Path]] = None,
            excluded_features: Optional[List[str]] = None,
            use_value_labels: bool = True,
            df: Optional[pd.DataFrame] = None,
            feature_types: Optional[Dict[str, str]] = None,
            feature_categories: Optional[Dict[str, List[str]]] = None,
            sync_categories_with_data: Optional[bool] = None,
            **kwargs: Any,
    ) -> None:
        if df is None:
            if not use_value_labels:
                raise ValueError(
                    "Схему можно строить только для CSV с текстовыми метками "
                    "(use_value_labels=True)."
                )
            df_to_save = self.create_dataframe(
                excluded_features=excluded_features,
                use_value_labels=use_value_labels,
            )
            if sync_categories_with_data is None:
                sync_categories = False
            else:
                sync_categories = bool(sync_categories_with_data)
        else:
            df_to_save = df.copy()
            if excluded_features:
                excluded = set(excluded_features)
                df_to_save = df_to_save.drop(columns=[c for c in excluded if c in df_to_save.columns])
            if sync_categories_with_data is None:
                sync_categories = True
            else:
                sync_categories = bool(sync_categories_with_data)

        if schema_path is None:
            schema_path = str(Path(filepath).with_suffix('.schema.json'))

        out_p = Path(filepath)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == '.parquet':
            df_to_save.to_parquet(out_p, index=False)
        else:
            sep = kwargs.pop('sep', ';')
            df_to_save.to_csv(out_p, index=False, sep=sep, **kwargs)

        schema = self._build_schema(
            df=df_to_save,
            excluded_features=excluded_features,
            feature_types=feature_types,
            feature_categories=feature_categories,
            sync_categories_with_data=sync_categories,
        )
        Path(schema_path).write_text(
            json.dumps(schema, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )

    @classmethod
    def from_dataframe(
            cls,
            df: pd.DataFrame,
            target_name: str = 'target',
            base_schema: Optional[Union[Dict[str, Any], str, Path]] = None,
            missing_config: Optional[MissingValueConfig] = None,
    ) -> DatasetBuilder:
        """Создает экземпляр DatasetBuilder на основе готового DataFrame."""
        return cls(
            target_name=target_name,
            missing_config=missing_config,
            df=df,
            base_schema=base_schema,
        )

    @classmethod
    def save_from_dataframe(
            cls,
            df: pd.DataFrame,
            filepath: Union[str, Path],
            schema_path: Optional[Union[str, Path]] = None,
            target_name: str = 'target',
            base_schema: Optional[Union[Dict[str, Any], str, Path]] = None,
            feature_types: Optional[Dict[str, str]] = None,
            feature_categories: Optional[Dict[str, List[str]]] = None,
            missing_config: Optional[MissingValueConfig] = None,
            excluded_features: Optional[List[str]] = None,
            sync_categories_with_data: bool = True,
            **kwargs: Any,
    ) -> None:
        """Сохраняет DataFrame как новый датасет со схемой."""
        save_dataset_from_df(
            df=df,
            filepath=filepath,
            schema_path=schema_path,
            target_name=target_name,
            base_schema=base_schema,
            feature_types=feature_types,
            feature_categories=feature_categories,
            missing_config=missing_config,
            excluded_features=excluded_features,
            sync_categories_with_data=sync_categories_with_data,
            **kwargs,
        )


def save_dataset_from_df(
    df: pd.DataFrame,
    filepath: Union[str, Path],
    schema_path: Optional[Union[str, Path]] = None,
    target_name: str = 'target',
    base_schema: Optional[Union[Dict[str, Any], str, Path]] = None,
    feature_types: Optional[Dict[str, str]] = None,
    feature_categories: Optional[Dict[str, List[str]]] = None,
    missing_config: Optional[MissingValueConfig] = None,
    excluded_features: Optional[List[str]] = None,
    sync_categories_with_data: bool = True,
    **kwargs: Any,
) -> None:
    """
    Сохраняет DataFrame как новый датасет (.parquet или .csv) с сопутствующей схемой (.schema.json).
    """
    builder = DatasetBuilder(
        target_name=target_name,
        missing_config=missing_config,
        df=df,
        base_schema=base_schema,
    )
    builder.save_dataset(
        filepath=filepath,
        schema_path=schema_path,
        excluded_features=excluded_features,
        df=df,
        feature_types=feature_types,
        feature_categories=feature_categories,
        sync_categories_with_data=sync_categories_with_data,
        **kwargs,
    )


# Псевдоним для обратной совместимости с тестами
save_dataset_from_dataframe = save_dataset_from_df
