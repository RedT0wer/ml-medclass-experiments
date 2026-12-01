"""Сервисный слой: инкапсулирует операции над Pipeline.

CLI вызывает сервисы напрямую (без facade).
"""

from .base import get_logger, load_xy_schema, resolve_model_params
from .catalog_service import CatalogService
from .dataset_service import DatasetService
from .training_service import TrainingService
from .benchmark_service import BenchmarkService
from .tuning_service import TuningService
from .onnx_service import OnnxVerificationService

__all__ = [
    "get_logger",
    "load_xy_schema",
    "resolve_model_params",
    "CatalogService",
    "DatasetService",
    "TrainingService",
    "BenchmarkService",
    "TuningService",
    "OnnxVerificationService",
]