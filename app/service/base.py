"""Общие утилиты сервисного слоя: логгер, загрузка (X, y, schema),
резолвинг параметров моделей из YAML/JSON.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml

from app.domain.dataset.loader import load_dataset, load_schema


def get_logger(name: str) -> logging.Logger:
    """Единая точка получения логгеров сервисного слоя."""
    return logging.getLogger(f"services.{name}")


def load_xy_schema(dataset_path: str) -> Tuple[Any, np.ndarray, Any]:
    """Загружает X, y (как ndarray) и schema (включая class_names из целевой колонки) одним вызовом."""
    X, y, label_encoder = load_dataset(dataset_path)
    schema = load_schema(dataset_path)
    schema_with_classes = copy.deepcopy(schema) if isinstance(schema, dict) else {}
    schema_with_classes.setdefault("class_names", [str(c) for c in label_encoder.classes_])
    return X, np.asarray(y), schema_with_classes


def resolve_model_params(
    model: str,
    model_params_path: Optional[str],
    logger: Optional[logging.Logger] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Резолвит параметры модели из файла.

    Возвращает (extra_params, models_config_path):

    - ``.yaml/.yml`` → используется как models_config_path (pipeline сам
      достанет параметры модели по имени);
    - ``.json`` → ``extra_params = data["best_params"]`` или сам ``data``;
    - неизвестное расширение → пробуем распарсить как YAML; если внутри есть
      секция по имени модели — передаём как models_config_path, иначе — как
      extra_params.
    """
    log = logger or get_logger("base")
    extra_params: Dict[str, Any] = {}
    models_config_path: Optional[str] = None

    if model_params_path is None:
        return extra_params, models_config_path

    p_path = Path(model_params_path)
    if not p_path.exists():
        log.warning("Файл параметров моделей не найден: %s", model_params_path)
        return extra_params, models_config_path

    if p_path.suffix.lower() in (".yaml", ".yml"):
        models_config_path = str(p_path)
        log.info("Используется конфигурация моделей из YAML: %s", p_path)
    elif p_path.suffix.lower() == ".json":
        data = json.loads(p_path.read_text(encoding="utf-8"))
        extra_params = data.get("best_params", data)
        log.info("Загружены параметры из JSON %s: %s", p_path, extra_params)
    else:
        try:
            with open(p_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if isinstance(data, dict):
                if model in data and isinstance(data[model], dict):
                    models_config_path = str(p_path)
                else:
                    extra_params = data.get("best_params", data)
        except Exception:
            models_config_path = str(p_path)

    return extra_params, models_config_path