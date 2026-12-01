"""Подбор гиперпараметров Pipeline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

from app.domain.tuning.tuner import HyperparameterTuner

from .base import get_logger, load_xy_schema


class TuningService:
    """Запускает HyperparameterTuner и сохраняет параметры + Pipeline."""

    def __init__(self) -> None:
        self.logger = get_logger("tuning")

    def tune(
        self,
        model: str,
        dataset_path: str,
        preprocessor: Optional[str],
        config_path: str,
        scoring: str,
        validator: Optional[str],
        search_type: str,
        n_iter: int,
        output_dir: str,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.logger.info(
            "Подбор гиперпараметров Pipeline для модели '%s' "
            "(валидатор: %s, датасет: %s)",
            model, validator or "default", dataset_path,
        )

        X, y_arr, schema = load_xy_schema(dataset_path)

        tuner = HyperparameterTuner(
            model=model,
            preprocessor=preprocessor,
            config_path=config_path,
            search_type=search_type,
            n_iter=n_iter,
            scoring=scoring,
            validator=validator,
            schema=schema,
        )
        result = tuner.tune(X, y_arr)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"best_params_{model}.json"
        result.save(out_file, save_pipeline=True)

        total_time = time.perf_counter() - t0
        return {
            "model": model,
            "scoring": scoring,
            "best_score": result.best_score,
            "best_params": result.best_params,
            "json_path": str(out_file),
            "joblib_path": str(out_file.with_suffix(".joblib")),
            "total_time": total_time,
        }