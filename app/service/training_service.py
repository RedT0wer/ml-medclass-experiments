"""Обучение Pipeline и экспорт в Joblib / ONNX."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from app.domain.export.exporter import export_and_validate
from app.domain.metrics.registry import list_metrics
from app.domain.pipeline.pipeline import create_pipeline

from .base import get_logger, load_xy_schema, resolve_model_params


class TrainingService:
    """Обучает один Pipeline, оценивает CV, экспортирует артефакты."""

    def __init__(self) -> None:
        self.logger = get_logger("training")

    def train(
        self,
        model: str,
        dataset_path: str,
        preprocessor: Optional[str] = None,
        output_dir: Optional[str] = None,
        save_meta: bool = True,
        save_joblib: bool = True,
        save_onnx: bool = False,
        model_params_path: Optional[str] = None,
        validator: Optional[str] = None,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.logger.info(
            "Обучение Pipeline для модели '%s' на датасете: %s", model, dataset_path
        )

        X, y_arr, schema = load_xy_schema(dataset_path)
        extra_params, models_config_path = resolve_model_params(
            model, model_params_path, logger=self.logger
        )

        pipeline = create_pipeline(
            model=model,
            preprocessor=preprocessor,
            model_params=extra_params,
            models_config_path=models_config_path,
            schema=schema,
        )

        cv_res = pipeline.evaluate_cv(
            X=X, y=y_arr, validator=validator, random_state=random_state
        )

        t_train_start = time.perf_counter()
        pipeline.fit(X, y_arr)
        t_train = time.perf_counter() - t_train_start

        cv_metrics: List[Dict[str, Any]] = []
        for m in list_metrics():
            cv_metrics.append({
                "metric": m,
                "train_mean": cv_res[f"tr_{m}_mean"],
                "train_std": cv_res[f"tr_{m}_std"],
                "val_mean": cv_res[f"val_{m}_mean"],
                "val_std": cv_res[f"val_{m}_std"],
            })

        target_dir = output_dir or f"_results/{pipeline.model_id_}"

        self.logger.info("Сохранение артефактов Pipeline в %s...", target_dir)
        artifacts = export_and_validate(
            pipeline=pipeline,
            test_batch=X,
            output_dir=target_dir,
            save_meta=save_meta,
            save_joblib=save_joblib,
            save_onnx=save_onnx,
            atol=1e-5,
        )

        total_time = time.perf_counter() - t0
        return {
            "model": model,
            "n_samples": len(X),
            "train_time": t_train,
            "total_time": total_time,
            "cv_metrics": cv_metrics,
            "artifacts": artifacts,
        }