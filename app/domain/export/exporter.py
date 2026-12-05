"""Модуль экспорта пайплайнов в Joblib и ONNX с автовалидацией через ONNX Runtime."""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import skl2onnx
from sklearn.utils.validation import check_is_fitted

from app.domain.models.avo import AVOClassifier
from app.domain.models.kan import KANClassifier
from app.domain.pipeline import Pipeline

logger = logging.getLogger(__name__)


def _to_numpy_float32(data: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
    """Приводит данные к 2D np.ndarray float32."""
    if isinstance(data, pd.DataFrame):
        return data.to_numpy(dtype=np.float32)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def export_joblib(pipeline: Pipeline, filepath: Union[str, Path]) -> Path:
    """
    Экспортирует пайплайн в формат Joblib.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"export_joblib ожидает Pipeline, получен {type(pipeline).__name__}")
    return pipeline.save(filepath)


def _export_kan_onnx(
    inner_model: KANClassifier,
    path: Path,
    n_features: int,
    target_opset: Optional[int] = None,
) -> Path:
    """Конвертирует обученную модель KANClassifier в ONNX с выходом вероятностей."""
    import torch
    import torch.nn as nn

    if not hasattr(inner_model, "model_") or inner_model.model_ is None:
        raise RuntimeError("Модель KANClassifier должна быть обучена (fit) перед экспортом в ONNX.")

    kan_mod = inner_model.model_
    was_training = kan_mod.training
    orig_save_act = getattr(kan_mod, "save_act", True)
    param = next(kan_mod.parameters(), None)
    device = param.device if param is not None else torch.device("cpu")

    class _KANProbWrapper(nn.Module):
        def __init__(self, kan_module: Any) -> None:
            super().__init__()
            self.kan_module = kan_module

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.softmax(self.kan_module(x), dim=-1)

    opset = target_opset if target_opset is not None else 17
    kan_mod.eval()
    kan_mod.save_act = False
    try:
        wrapper = _KANProbWrapper(kan_mod)
        wrapper.eval()
        dummy_input = torch.zeros((2, n_features), dtype=torch.float32, device=device)
        buffer = io.BytesIO()
        torch.onnx.export(
            wrapper,
            dummy_input,
            buffer,
            input_names=["input"],
            output_names=["probabilities"],
            dynamic_axes={"input": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
            opset_version=opset,
            dynamo=False,
        )
    finally:
        kan_mod.save_act = orig_save_act
        kan_mod.train(was_training)

    onnx_bytes = buffer.getvalue()
    onnx.checker.check_model(onnx.load_model_from_string(onnx_bytes))
    path.write_bytes(onnx_bytes)
    logger.info("KAN модель экспортирована в ONNX: %s", path)
    return path


def _export_avo_onnx(
    inner_model: AVOClassifier,
    path: Path,
    n_features: int,
    target_opset: Optional[int] = None,
) -> Path:
    """Строит ONNX-граф для обученной модели AVOClassifier с выходом вероятностей."""
    from onnx import TensorProto, helper, numpy_helper

    check_is_fitted(inner_model, ["classes_", "class_counts_", "class_indicator_norm_"])

    opset = target_opset if target_opset is not None else 17
    if opset < 13:
        raise ValueError(f"Экспорт AVOClassifier в ONNX требует target_opset >= 13, получено {opset}.")

    n_classes = int(len(inner_model.classes_))
    nodes: List[Any] = []
    initializers: List[Any] = []

    def add_const(name: str, arr: Any) -> str:
        initializers.append(numpy_helper.from_array(np.asarray(arr), name=name))
        return name

    nodes.append(helper.make_node("Cast", ["input"], ["x_f64"], to=TensorProto.DOUBLE))
    score_terms: List[str] = []

    for idx, spec in enumerate(inner_model.cat_specs_):
        val_map = spec["val_map"]
        if not val_map:
            continue
        non_numeric = [k for k in val_map.keys() if not isinstance(k, (int, float, np.integer, np.floating))]
        if non_numeric:
            raise TypeError(
                f"ONNX экспорт AVOClassifier требует числовые признаки после препроцессора, "
                f"найдены строковые ключи в '{spec['col_name']}': {non_numeric[:3]}"
            )
        ordered_keys = [float(k) for k, _ in sorted(val_map.items(), key=lambda kv: kv[1])]
        col_idx_name = add_const(f"cat_col_{idx}", np.array([spec["col_idx"]], dtype=np.int64))
        keys_name = add_const(f"cat_keys_{idx}", np.array(ordered_keys, dtype=np.float64)[None, :])
        probs_name = add_const(f"cat_probs_{idx}", np.asarray(spec["cat_probs"], dtype=np.float64))

        col_out = f"cat_x_{idx}"
        eq_out = f"cat_eq_{idx}"
        mask_out = f"cat_mask_{idx}"
        score_out = f"cat_score_{idx}"
        nodes.append(helper.make_node("Gather", ["x_f64", col_idx_name], [col_out], axis=1))
        nodes.append(helper.make_node("Equal", [col_out, keys_name], [eq_out]))
        nodes.append(helper.make_node("Cast", [eq_out], [mask_out], to=TensorProto.DOUBLE))
        nodes.append(helper.make_node("MatMul", [mask_out, probs_name], [score_out]))
        score_terms.append(score_out)

    if inner_model.num_specs_:
        num_indices = np.array([s["col_idx"] for s in inner_model.num_specs_], dtype=np.int64)
        idx_name = add_const("num_indices", num_indices)
        axes_2 = add_const("axes_2", np.array([2], dtype=np.int64))
        nodes.append(helper.make_node("Gather", ["x_f64", idx_name], ["x_num"], axis=1))
        nodes.append(helper.make_node("Unsqueeze", ["x_num", axes_2], ["p_exp"]))

        t_mat = np.asarray(inner_model.num_train_.T, dtype=np.float64)[None, :, :]
        w_arr = np.asarray(inner_model.num_weights_, dtype=np.float64)[None, :, None]
        dints = np.asarray(inner_model.num_dints_, dtype=np.float64)[None, :, None]
        dint_pos_mask = dints > 0.0
        safe_dints = np.where(dint_pos_mask, dints, 1.0)

        t_name = add_const("num_train_t", t_mat)
        w_name = add_const("num_weights", w_arr)
        safe_dint_name = add_const("num_safe_dints", safe_dints)
        zero_num_name = add_const("zero_num_f64", np.array(0.0, dtype=np.float64))

        has_pos = bool(np.any(dint_pos_mask))
        has_zero = bool(np.any(~dint_pos_mask))
        if has_pos:
            nodes.append(helper.make_node("Sub", ["p_exp", t_name], ["diff_raw"]))
            nodes.append(helper.make_node("Abs", ["diff_raw"], ["diff_abs"]))
            nodes.append(helper.make_node("Sub", [safe_dint_name, "diff_abs"], ["dint_minus_diff"]))
            nodes.append(helper.make_node("Div", ["dint_minus_diff", safe_dint_name], ["sim_ratio"]))
            nodes.append(helper.make_node("Mul", [w_name, "sim_ratio"], ["sim_pos"]))
        if has_zero:
            nodes.append(helper.make_node("Equal", ["p_exp", t_name], ["p_eq_t"]))
            nodes.append(helper.make_node("Where", ["p_eq_t", w_name, zero_num_name], ["sim_zero"]))

        if has_pos and has_zero:
            dint_mask_name = add_const("dint_pos_mask", dint_pos_mask)
            nodes.append(helper.make_node("Where", [dint_mask_name, "sim_pos", "sim_zero"], ["sim_raw"]))
            sim_var = "sim_raw"
        elif has_pos:
            sim_var = "sim_pos"
        else:
            sim_var = "sim_zero"

        nodes.append(helper.make_node("IsNaN", ["p_exp"], ["p_isnan"]))
        t_isnan_arr = np.isnan(t_mat)
        if np.any(t_isnan_arr):
            t_isnan_name = add_const("t_isnan", t_isnan_arr)
            nodes.append(helper.make_node("Or", ["p_isnan", t_isnan_name], ["nan_mask"]))
            nan_mask_var = "nan_mask"
        else:
            nan_mask_var = "p_isnan"
        nodes.append(helper.make_node("Where", [nan_mask_var, zero_num_name, sim_var], ["sim_clean"]))

        axes_1 = add_const("axes_1", np.array([1], dtype=np.int64))
        cind_name = add_const("class_indicator_norm", np.asarray(inner_model.class_indicator_norm_, dtype=np.float64))
        nodes.append(helper.make_node("ReduceSum", ["sim_clean", axes_1], ["sim_sum"], keepdims=0))
        nodes.append(helper.make_node("MatMul", ["sim_sum", cind_name], ["num_scores"]))
        score_terms.append("num_scores")

    if not score_terms:
        zero_idx = add_const("zero_idx", np.array([0], dtype=np.int64))
        n_classes_dim = add_const("n_classes_dim", np.array([n_classes], dtype=np.int64))
        nodes.append(helper.make_node("Shape", ["x_f64"], ["x_shape"]))
        nodes.append(helper.make_node("Gather", ["x_shape", zero_idx], ["batch_dim"], axis=0))
        nodes.append(helper.make_node("Concat", ["batch_dim", n_classes_dim], ["scores_shape"], axis=0))
        nodes.append(
            helper.make_node(
                "ConstantOfShape",
                ["scores_shape"],
                ["zero_scores_mat"],
                value=numpy_helper.from_array(np.array([0.0], dtype=np.float64)),
            )
        )
        total_scores = "zero_scores_mat"
    elif len(score_terms) == 1:
        total_scores = score_terms[0]
    else:
        total_scores = score_terms[0]
        for idx, term in enumerate(score_terms[1:], 1):
            acc_out = f"scores_acc_{idx}"
            nodes.append(helper.make_node("Add", [total_scores, term], [acc_out]))
            total_scores = acc_out

    zero_scores = add_const("zero_scores", np.array(0.0, dtype=np.float64))
    one_f64 = add_const("one_f64", np.array(1.0, dtype=np.float64))
    uniform_f64 = add_const("uniform_f64", np.array(1.0 / n_classes, dtype=np.float64))
    axes_sum = add_const("axes_sum", np.array([1], dtype=np.int64))

    nodes.append(helper.make_node("Max", [total_scores, zero_scores], ["pos_scores"]))
    nodes.append(helper.make_node("ReduceSum", ["pos_scores", axes_sum], ["sll"], keepdims=1))
    nodes.append(helper.make_node("Greater", ["sll", zero_scores], ["nonzero"]))
    nodes.append(helper.make_node("Where", ["nonzero", "sll", one_f64], ["safe_sll"]))
    nodes.append(helper.make_node("Div", ["pos_scores", "safe_sll"], ["norm_probs"]))
    nodes.append(helper.make_node("Where", ["nonzero", "norm_probs", uniform_f64], ["probs_f64"]))
    nodes.append(helper.make_node("Cast", ["probs_f64"], ["probabilities"], to=TensorProto.FLOAT))

    graph = helper.make_graph(
        nodes,
        "AVOClassifier",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_features])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, n_classes])],
        initializer=initializers,
    )
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    onnx_model.ir_version = min(onnx_model.ir_version, 10)
    onnx.checker.check_model(onnx_model)
    path.write_bytes(onnx_model.SerializeToString())
    logger.info("AVO модель экспортирована в ONNX: %s", path)
    return path


def export_onnx(
    pipeline: Pipeline,
    filepath: Union[str, Path],
    sample_input: Union[np.ndarray, pd.DataFrame],
    target_opset: Optional[int] = None,
) -> Path:
    """
    Конвертирует модель из Pipeline в формат ONNX с использованием трансформированного образца данных.
    Поддерживает: CatBoost, LightGBM, XGBoost, KAN, AVO, Scikit-learn модели.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Экспорт ONNX поддерживает только Pipeline, получен {type(pipeline).__name__}")

    if not hasattr(pipeline, "model_") or not hasattr(pipeline, "preprocessor_"):
        raise RuntimeError("Пайплайн должен быть обучен (fit) перед экспортом в ONNX.")

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Трансформируем тестовый образец через препроцессор пайплайна
    X_sample = np.asarray(pipeline.transform(sample_input), dtype=np.float32)
    n_features = X_sample.shape[1]
    inner_model = pipeline.model_
    model_type_name = type(inner_model).__name__.lower()

    logger.info("Конвертация модели '%s' из пайплайна в ONNX (n_features=%d, opset=%s)", model_type_name, n_features, target_opset)

    if isinstance(inner_model, KANClassifier):
        return _export_kan_onnx(inner_model, path, n_features=n_features, target_opset=target_opset)

    if isinstance(inner_model, AVOClassifier):
        return _export_avo_onnx(inner_model, path, n_features=n_features, target_opset=target_opset)

    if "catboost" in model_type_name:
        if hasattr(inner_model, "save_model"):
            inner_model.save_model(str(path), format="onnx")
            logger.info("CatBoost модель экспортирована в ONNX: %s", path)
            return path

    if "lgbm" in model_type_name or "lightgbm" in model_type_name:
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType as OnnxMLFloatTensorType

        initial_types = [("input", OnnxMLFloatTensorType([None, n_features]))]
        kwargs: Dict[str, Any] = {"initial_types": initial_types, "zipmap": False}
        if target_opset is not None:
            kwargs["target_opset"] = target_opset
        onnx_model = onnxmltools.convert_lightgbm(inner_model, **kwargs)
        path.write_bytes(onnx_model.SerializeToString())
        logger.info("LightGBM модель экспортирована в ONNX: %s", path)
        return path

    if "xgb" in model_type_name or "xgboost" in model_type_name:
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType as OnnxMLFloatTensorType

        initial_types = [("input", OnnxMLFloatTensorType([None, n_features]))]
        kwargs = {"initial_types": initial_types}
        if target_opset is not None:
            kwargs["target_opset"] = target_opset
        onnx_model = onnxmltools.convert_xgboost(inner_model, **kwargs)
        path.write_bytes(onnx_model.SerializeToString())
        logger.info("XGBoost модель экспортирована в ONNX: %s", path)
        return path

    skl2onnx_kwargs: Dict[str, Any] = {"options": {"zipmap": False}}
    if target_opset is not None:
        skl2onnx_kwargs["target_opset"] = target_opset
    onnx_model = skl2onnx.to_onnx(
        inner_model,
        X_sample[:1],
        **skl2onnx_kwargs,
    )
    path.write_bytes(onnx_model.SerializeToString())
    logger.info("Scikit-learn модель экспортирована в ONNX: %s", path)
    return path


def validate_onnx(
    onnx_path: Union[str, Path],
    pipeline: Pipeline,
    test_batch: Union[np.ndarray, pd.DataFrame],
    atol: float = 1e-5,
) -> bool:
    """
    Проверяет валидность экспортированной ONNX-модели.
    Сравнивает выходы Python пайплайна и ONNX Runtime: np.testing.assert_allclose(py_probs, onnx_probs, atol=1e-5).
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Валидация ONNX ожидает Pipeline, получен {type(pipeline).__name__}")

    path = Path(onnx_path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX файл для валидации не найден: {path}")

    # Трансформируем тестовый батч для ONNX инференса
    X_onnx_input = np.asarray(pipeline.transform(test_batch), dtype=np.float32)

    # Предсказания через Python-пайплайн
    py_probs = np.asarray(pipeline.predict_proba(test_batch), dtype=np.float32)

    # Инференс в ONNX Runtime
    session = ort.InferenceSession(str(path))
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: X_onnx_input})

    onnx_probs: Optional[np.ndarray] = None
    if len(outputs) == 1:
        onnx_probs = np.asarray(outputs[0], dtype=np.float32)
    elif len(outputs) >= 2:
        second_out = outputs[1]
        if isinstance(second_out, list) and len(second_out) > 0 and isinstance(second_out[0], dict):
            classes = sorted(list(second_out[0].keys()))
            onnx_probs = np.array(
                [[row_dict[c] for c in classes] for row_dict in second_out],
                dtype=np.float32,
            )
        else:
            onnx_probs = np.asarray(second_out, dtype=np.float32)

    if onnx_probs is None:
        raise RuntimeError("Не удалось извлечь массив вероятностей из выходов ONNX Runtime.")

    if onnx_probs.ndim == 1 and py_probs.ndim == 2 and py_probs.shape[1] == 2:
        onnx_probs = np.column_stack([1.0 - onnx_probs, onnx_probs])

    max_diff = float(np.max(np.abs(py_probs - onnx_probs)))
    try:
        np.testing.assert_allclose(py_probs, onnx_probs, atol=atol)
    except AssertionError as err:
        logger.error("Валидация ONNX провалена! Максимальное расхождение: %.6f > atol=%.6f", max_diff, atol)
        raise err

    logger.info(
        "[OK] Валидация ONNX Runtime пройдена (батч=%d, max_diff=%.2e, atol=%.1e)",
        len(test_batch),
        max_diff,
        atol,
    )
    return True


def export_and_validate(
    pipeline: Pipeline,
    test_batch: Union[np.ndarray, pd.DataFrame],
    onnx_path: Optional[Union[str, Path]] = None,
    joblib_path: Optional[Union[str, Path]] = None,
    atol: float = 1e-5,
) -> Dict[str, Path]:
    """
    Экспортирует пайплайн в Joblib и/или ONNX с обязательной валидацией через ONNX Runtime.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"export_and_validate ожидает Pipeline, получен {type(pipeline).__name__}")

    artifacts: Dict[str, Path] = {}

    if joblib_path is not None:
        artifacts["joblib"] = pipeline.save(joblib_path)

    if onnx_path is not None:
        out_onnx = export_onnx(pipeline, onnx_path, sample_input=test_batch)
        validate_onnx(out_onnx, pipeline, test_batch, atol=atol)
        artifacts["onnx"] = out_onnx

    return artifacts


def verify_onnx_file(
    onnx_path: Union[str, Path],
    dataset_path: Optional[Union[str, Path]] = None,
    joblib_path: Optional[Union[str, Path]] = None,
    atol: float = 1e-5,
) -> Dict[str, Any]:
    """
    Автономная проверка работоспособности ONNX-файла и сверка с сохраненным Pipeline в Joblib.
    """
    path = Path(onnx_path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX файл не найден: {path}")

    file_size_kb = path.stat().st_size / 1024.0

    model_proto = onnx.load(str(path))
    onnx.checker.check_model(model_proto)

    session = ort.InferenceSession(str(path))
    inputs_info = [
        {"name": inp.name, "shape": list(inp.shape), "type": inp.type}
        for inp in session.get_inputs()
    ]
    outputs_info = [
        {"name": out.name, "shape": list(out.shape), "type": out.type}
        for out in session.get_outputs()
    ]

    primary_input = session.get_inputs()[0]

    matched_joblib: Optional[Path] = None
    if joblib_path is not None:
        p_j = Path(joblib_path)
        if p_j.exists():
            matched_joblib = p_j
    else:
        candidate_joblib = path.with_suffix(".joblib")
        if candidate_joblib.exists():
            matched_joblib = candidate_joblib

    loaded_pipe: Optional[Pipeline] = None
    if matched_joblib is not None:
        try:
            loaded_pipe = Pipeline.load(matched_joblib)
        except Exception as e:
            logger.warning("Не удалось загрузить Pipeline из %s: %s", matched_joblib, e)

    # Загружаем тестовые данные
    df_raw: Optional[pd.DataFrame] = None
    if dataset_path is not None and Path(dataset_path).exists():
        from app.domain.dataset.loader import load_dataset
        df_raw, _, _ = load_dataset(dataset_path)
    else:
        for cand in [Path("data/processed/dataset.parquet"), Path("data/processed/dataset.csv")]:
            if cand.exists():
                from app.domain.dataset.loader import load_dataset
                df_raw, _, _ = load_dataset(cand)
                break

    batch_raw: Optional[pd.DataFrame] = None
    if df_raw is not None and loaded_pipe is not None:
        pipe_features = getattr(loaded_pipe, "feature_names_in_", None)
        if pipe_features is not None and all(f in df_raw.columns for f in pipe_features):
            batch_raw = df_raw[pipe_features].iloc[:10]
            X_test_onnx = np.asarray(loaded_pipe.transform(batch_raw), dtype=np.float32)
            batch_size = len(batch_raw)
        else:
            expected_dim = primary_input.shape[1] if len(primary_input.shape) > 1 and isinstance(primary_input.shape[1], int) else 10
            X_test_onnx = np.random.randn(5, expected_dim).astype(np.float32)
            batch_size = len(X_test_onnx)
    else:
        expected_dim = primary_input.shape[1] if len(primary_input.shape) > 1 and isinstance(primary_input.shape[1], int) else 10
        X_test_onnx = np.random.randn(5, expected_dim).astype(np.float32)
        batch_size = len(X_test_onnx)

    t0 = time.perf_counter()
    outputs = session.run(None, {primary_input.name: X_test_onnx})
    latency_ms = (time.perf_counter() - t0) * 1000.0

    diff: Optional[float] = None
    is_equivalent: Optional[bool] = None

    if loaded_pipe is not None and batch_raw is not None:
        py_probs = np.asarray(loaded_pipe.predict_proba(batch_raw), dtype=np.float32)

        onnx_probs: Optional[np.ndarray] = None
        if len(outputs) == 1:
            onnx_probs = np.asarray(outputs[0], dtype=np.float32)
        elif len(outputs) >= 2:
            sec = outputs[1]
            if isinstance(sec, list) and len(sec) > 0 and isinstance(sec[0], dict):
                classes = sorted(list(sec[0].keys()))
                onnx_probs = np.array([[d[c] for c in classes] for d in sec], dtype=np.float32)
            else:
                onnx_probs = np.asarray(sec, dtype=np.float32)

        if onnx_probs is not None:
            if onnx_probs.ndim == 1 and py_probs.ndim == 2 and py_probs.shape[1] == 2:
                onnx_probs = np.column_stack([1.0 - onnx_probs, onnx_probs])
            diff = float(np.max(np.abs(py_probs - onnx_probs)))
            is_equivalent = bool(diff <= atol)

    return {
        "path": str(path),
        "file_size_kb": file_size_kb,
        "inputs": inputs_info,
        "outputs": outputs_info,
        "batch_size": batch_size,
        "latency_ms": latency_ms,
        "matched_joblib": str(matched_joblib) if matched_joblib else None,
        "max_diff": diff,
        "is_equivalent": is_equivalent,
        "status": "OK",
    }
