"""Классификатор на базе сети Колмогорова-Арнольда (Kolmogorov-Arnold Network, KAN)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

logger = logging.getLogger(__name__)


class KANClassifier(BaseEstimator, ClassifierMixin):
    """
    Классификатор на основе архитектуры Kolmogorov-Arnold Network (KAN) с B-сплайнами.
    Совместим со Scikit-Learn API (fit, predict, predict_proba).

    Parameters
    ----------
    layers : Optional[Sequence[int]], default=None
        Список размеров промежуточных скрытых слоев. Если None, используется однослойная
        архитектура [n_features, n_classes].
    grid : int, default=3
        Количество интервалов сетки B-сплайнов (grid size).
    k : int, default=2
        Степень B-сплайнов (spline order).
    lr : float, default=0.01
        Скорость обучения (learning rate) для оптимизатора AdamW.
    weight_decay : float, default=1e-4
        Коэффициент регуляризации весов (L2 penalty).
    epochs : int, default=100
        Количество эпох обучения.
    random_state : Optional[int], default=42
        Зерно генератора случайных чисел для воспроизводимости.
    device : str, default="cpu"
        Вычислительное устройство ('cpu' или 'cuda').
    """

    def __init__(
        self,
        layers: Optional[Sequence[int]] = None,
        grid: int = 3,
        k: int = 2,
        lr: float = 0.01,
        weight_decay: float = 1e-4,
        epochs: int = 100,
        random_state: Optional[int] = 42,
        device: str = "cpu",
    ) -> None:
        self.layers = layers
        self.grid = grid
        self.k = k
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.random_state = random_state
        self.device = device

    def _build_kan_model(self, width: List[int]) -> Any:
        import kan

        seed = self.random_state if self.random_state is not None else 1
        return kan.KAN(
            width=width,
            grid=self.grid,
            k=self.k,
            seed=seed,
            symbolic_enabled=False,
            auto_save=False,
            device=self.device,
        )

    def fit(
        self,
        X: Union[np.ndarray, Any],
        y: Union[np.ndarray, Sequence[Any]],
    ) -> KANClassifier:
        """
        Обучает KAN классификатор на матрице признаков X и векторе меток y.
        """
        import torch
        import torch.nn as nn
        import torch.optim as optim

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y)

        self.classes_ = np.unique(y_arr)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[val] for val in y_arr], dtype=np.int64)

        n_features = int(X_arr.shape[1])
        n_classes = int(len(self.classes_))

        if self.layers is None:
            self.width_ = [n_features, n_classes]
        else:
            self.width_ = [n_features] + list(self.layers) + [n_classes]

        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)

        self.model_ = self._build_kan_model(self.width_)

        X_tensor = torch.tensor(X_arr, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y_idx, dtype=torch.long, device=self.device)

        optimizer = optim.AdamW(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        self.model_.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            logits = self.model_(X_tensor)
            loss = criterion(logits, y_tensor)
            loss.backward()
            optimizer.step()

        return self

    def predict_proba(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """
        Возвращает вероятности принадлежности к классам.
        """
        import torch

        if not hasattr(self, "model_") or self.model_ is None:
            raise RuntimeError("Модель KANClassifier еще не обучена. Вызовите fit().")

        X_arr = np.asarray(X, dtype=np.float32)
        X_tensor = torch.tensor(X_arr, dtype=torch.float32, device=self.device)

        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(X_tensor)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        return np.asarray(probs, dtype=np.float64)

    def predict(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """
        Возвращает метки классов для входных данных.
        """
        probs = self.predict_proba(X)
        pred_idx = np.argmax(probs, axis=1)
        return self.classes_[pred_idx]

    def __getstate__(self) -> Dict[str, Any]:
        """Сериализация параметров и весов PyTorch модели для joblib/pickle."""
        state = self.__dict__.copy()
        if "model_" in state and state["model_"] is not None:
            state["model_state_dict_"] = {
                k: v.cpu() for k, v in state["model_"].state_dict().items()
            }
            del state["model_"]
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Десериализация и восстановление PyTorch модели."""
        model_state_dict = state.pop("model_state_dict_", None)
        self.__dict__.update(state)
        if model_state_dict is not None:
            self.model_ = self._build_kan_model(self.width_)
            self.model_.load_state_dict(model_state_dict)
