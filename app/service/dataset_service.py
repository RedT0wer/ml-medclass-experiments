"""Сборка очищенного датасета из сырых данных."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.domain.dataset.dataset_builder import DatasetBuilder

from .base import get_logger

_DEFAULT_EXCLUDED_FEATURES = ["Ds", "Corse", "effect of treat"]


class DatasetService:
    """Data-engineering операция: строит очищенный датасет и схему."""

    def __init__(self) -> None:
        self.logger = get_logger("dataset")

    def prepare_data(
        self,
        input_path: str,
        features_path: str,
        value_features_path: str,
        output_path: str,
        target: str,
        excluded_features: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.logger.info("Сборка датасета из: %s", input_path)

        builder = DatasetBuilder(
            features_file=features_path,
            value_features_file=value_features_path,
            data_file=input_path,
            target_name=target,
        )
        builder.save_dataset(
            filepath=output_path,
            excluded_features=excluded_features or _DEFAULT_EXCLUDED_FEATURES,
            use_value_labels=True,
            sep=";",
        )

        elapsed = time.perf_counter() - t0
        schema_path = Path(output_path).with_suffix(".schema.json")
        self.logger.info("[OK] Датасет сохранен: %s (%.2fs)", output_path, elapsed)
        self.logger.info("[OK] Схема сохранена: %s", schema_path)

        return {
            "output": output_path,
            "schema": str(schema_path),
            "elapsed": elapsed,
        }