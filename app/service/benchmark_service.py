"""Кросс-валидация набора моделей и запись лидерборда."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.domain.pipeline.pipeline import create_pipeline
from app.domain.preprocessors.registry import get_default_preprocessor_for_model
from app.domain.validators.registry import load_validators_config

from .base import get_logger, load_xy_schema


class BenchmarkService:
    """Прокатывает CV на нескольких моделях, сортирует, пишет CSV."""

    def __init__(self) -> None:
        self.logger = get_logger("benchmark")

    def benchmark(
        self,
        dataset_path: str,
        models: List[str],
        preprocessor: Optional[str],
        metrics: List[str],
        validator: Optional[str],
        model_params_path: Optional[str],
        random_state: int,
        output_path: str,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        val_cfg = load_validators_config()
        val_display = validator or val_cfg.get("default", "default")
        self.logger.info(
            "Запуск бенчмарка Pipeline на датасете: %s (валидатор=%s)",
            dataset_path, val_display,
        )

        X, y_arr, schema = load_xy_schema(dataset_path)
        requested_metrics = [m.lower().strip() for m in metrics]

        models_config_path: Optional[str] = None
        if model_params_path is not None:
            p_path = Path(model_params_path)
            if p_path.exists():
                models_config_path = str(p_path)
                self.logger.info(
                    "Используется конфигурация моделей из YAML: %s", p_path
                )
            else:
                self.logger.warning(
                    "Файл параметров моделей не найден: %s", model_params_path
                )

        rows: List[Dict[str, Any]] = []
        for idx, model_name in enumerate(models, 1):
            t_model_start = time.perf_counter()
            prep_name = preprocessor or get_default_preprocessor_for_model(model_name)
            self.logger.info(
                "[%d/%d] Тестирование Pipeline: модель=%s, препроцессор=%s",
                idx, len(models), model_name, prep_name,
            )

            pipe = create_pipeline(
                model=model_name,
                preprocessor=preprocessor,
                schema=schema,
                models_config_path=models_config_path,
            )
            cv_res = pipe.evaluate_cv(
                X=X,
                y=y_arr,
                validator=validator,
                metrics=requested_metrics,
                random_state=random_state,
            )
            t_model = time.perf_counter() - t_model_start

            row: Dict[str, Any] = {"Модель": model_name, "Препроцессор": prep_name}
            for m in requested_metrics:
                val_mean = cv_res[f"val_{m}_mean"]
                val_std = cv_res[f"val_{m}_std"]
                row[f"{m} (mean±std)"] = f"{val_mean:.4f} ± {val_std:.4f}"
                row[f"_{m}_mean"] = val_mean
            row["Время (с)"] = f"{t_model:.2f}s"
            rows.append(row)

        sort_key = f"_{requested_metrics[0]}_mean"
        rows.sort(key=lambda r: r.get(sort_key, 0.0), reverse=True)

        display_rows = [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in rows
        ]

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(display_rows).to_csv(out_path, index=False)

        total_time = time.perf_counter() - t0
        self.logger.info(
            "[OK] Лидерборд сохранен: %s (%.2fs)", out_path, total_time
        )

        return {
            "rows": display_rows,
            "validator_display": val_display,
            "dataset_name": Path(dataset_path).name,
            "output_path": str(out_path),
            "total_time": total_time,
        }