"""Интроспекция реестров моделей / препроцессоров / метрик / валидаторов."""

from __future__ import annotations

from typing import Any, Dict, List

from app.domain.metrics.registry import list_metrics
from app.domain.models.registry import MODELS_REGISTRY, list_models, load_models_config
from app.domain.preprocessors.registry import (
    PREPROCESSORS_REGISTRY,
    get_default_preprocessor_for_model,
    list_preprocessors,
    load_preprocessors_config,
)
from app.domain.validators.registry import (
    VALIDATORS_REGISTRY,
    list_validators,
    load_validators_config,
)

from .base import get_logger

_PROB_METRICS = {"roc_auc", "pr_auc"}


class CatalogService:
    """Возвращает структурированные описания зарегистрированных компонентов."""

    def __init__(self) -> None:
        self.logger = get_logger("catalog")

    def list_registries(self) -> Dict[str, List[Dict[str, Any]]]:
        return {
            "models": self._models(),
            "preprocessors": self._preprocessors(),
            "metrics": self._metrics(),
            "validators": self._validators(),
        }

    def _models(self) -> List[Dict[str, Any]]:
        models_cfg = load_models_config()
        result: List[Dict[str, Any]] = []
        for name in list_models():
            reg = MODELS_REGISTRY[name]
            default_prep = get_default_preprocessor_for_model(name)
            model_params = models_cfg.get(name, {})
            params_str = ", ".join(f"{k}={v}" for k, v in list(model_params.items())[:3])
            if len(model_params) > 3:
                params_str += ", ..."
            result.append({
                "Модель": name,
                "Класс": reg.model_class.__name__,
                "Препроцессор по умолчанию": default_prep,
                "Параметры (.yaml)": params_str or "-",
            })
        return result

    def _preprocessors(self) -> List[Dict[str, Any]]:
        prep_cfg = load_preprocessors_config().get("preprocessors", {})
        result: List[Dict[str, Any]] = []
        for name in list_preprocessors():
            reg = PREPROCESSORS_REGISTRY[name]
            effective_params = prep_cfg.get(name, {})
            result.append({
                "Препроцессор": name,
                "Класс": reg.preprocessor_class.__name__,
                "Параметры (.yaml)": str(effective_params) if effective_params else "-",
            })
        return result

    def _metrics(self) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        for name in list_metrics():
            result.append({
                "Метрика": name,
                "Входные данные": (
                    "Вероятности (y_prob)" if name in _PROB_METRICS
                    else "Классы (y_pred)"
                ),
                "Многоклассовый режим": (
                    "OVR Macro" if name in _PROB_METRICS or "macro" in name else "Да"
                ),
            })
        return result

    def _validators(self) -> List[Dict[str, Any]]:
        val_cfg = load_validators_config()
        default_val = val_cfg.get("default", None)
        result: List[Dict[str, Any]] = []
        for name in list_validators():
            reg = VALIDATORS_REGISTRY[name]
            is_default = " (по умолчанию)" if name == default_val else ""
            cfg_params = val_cfg.get(name, {})
            effective_params = cfg_params if isinstance(cfg_params, dict) else {}
            result.append({
                "Валидатор": f"{name}{is_default}",
                "Класс": reg.validator_class.__name__,
                "Параметры (.yaml)": str(effective_params) if effective_params else "-",
            })
        return result