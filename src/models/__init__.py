"""Модуль моделей проекта."""

from .avo import AVOClassifier
from .kan import KANClassifier
from .registry import (
    MODELS_REGISTRY,
    ClassifierProtocol,
    ModelRegistration,
    get_default_params,
    get_model,
    get_model_class,
    get_model_params,
    get_model_registration,
    list_models,
    load_models_config,
    register_model,
)

__all__ = [
    "AVOClassifier",
    "KANClassifier",
    "MODELS_REGISTRY",
    "ClassifierProtocol",
    "ModelRegistration",
    "get_default_params",
    "get_model",
    "get_model_class",
    "get_model_params",
    "get_model_registration",
    "list_models",
    "load_models_config",
    "register_model",
]
