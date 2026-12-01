"""Проверка ONNX-модели и сверка с сохранённым Pipeline."""

from __future__ import annotations

from typing import Any, Dict, Optional

from app.domain.export.exporter import verify_onnx_file

from .base import get_logger


class OnnxVerificationService:
    """Обёртка над verify_onnx_file с единым логированием."""

    def __init__(self) -> None:
        self.logger = get_logger("onnx")

    def verify(
        self,
        onnx_path: str,
        dataset_path: str,
        joblib_path: Optional[str],
        atol: float,
    ) -> Dict[str, Any]:
        self.logger.info("Проверка ONNX модели: %s", onnx_path)
        return verify_onnx_file(
            onnx_path=onnx_path,
            dataset_path=dataset_path,
            joblib_path=joblib_path,
            atol=atol,
        )