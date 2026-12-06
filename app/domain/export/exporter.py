"""Модуль экспорта пайплайнов в Joblib и ONNX с автовалидацией через ONNX Runtime."""

from __future__ import annotations

import io
import json
import logging
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import skl2onnx
from onnx import TensorProto, helper
from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType
from skl2onnx.common.data_types import StringTensorType as SklStringTensorType
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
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


def _save_meta_file(
    pipeline: Pipeline,
    artifact_path: Path,
    meta_path: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Формирует и сохраняет meta.json рядом с артефактом или по явному meta_path."""
    meta = pipeline.get_meta()
    target_meta = Path(meta_path) if meta_path is not None else artifact_path.with_name("meta.json")
    target_meta.parent.mkdir(parents=True, exist_ok=True)
    target_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return target_meta, meta


def export_joblib(
    pipeline: Pipeline,
    filepath: Union[str, Path],
    meta_path: Optional[Union[str, Path]] = None,
    save_meta: bool = True,
) -> Dict[str, Any]:
    """
    Экспортирует пайплайн в формат Joblib и возвращает словарь с путями и meta.json.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"export_joblib ожидает Pipeline, получен {type(pipeline).__name__}")
    path = pipeline.save(filepath, meta_path=meta_path, save_meta=save_meta)
    target_meta = (
        (Path(meta_path) if meta_path is not None else path.with_name("meta.json"))
        if save_meta
        else None
    )
    return {"path": path, "meta_path": target_meta, "meta": pipeline.get_meta()}


_MISSING_STR_ALIASES = ("", "NaN", "nan", "None", "MISSING")


def _export_kan_onnx(
    inner_model: KANClassifier,
    n_features: int,
    target_opset: int = 17,
) -> onnx.ModelProto:
    """Конвертирует обученную модель KANClassifier в ONNX-граф с выходами label и probabilities."""
    import torch
    import torch.nn as nn

    if not hasattr(inner_model, "model_") or inner_model.model_ is None:
        raise RuntimeError("Модель KANClassifier должна быть обучена (fit) перед экспортом в ONNX.")

    kan_mod = inner_model.model_
    was_training = kan_mod.training
    orig_save_act = getattr(kan_mod, "save_act", True)
    param = next(kan_mod.parameters(), None)
    device = param.device if param is not None else torch.device("cpu")

    classes_arr = np.asarray(inner_model.classes_)
    is_int_classes = bool(np.issubdtype(classes_arr.dtype, np.integer))

    class _KANProbWrapper(nn.Module):
        def __init__(self, kan_module: Any) -> None:
            super().__init__()
            self.kan_module = kan_module
            if is_int_classes:
                self.register_buffer(
                    "classes_t",
                    torch.tensor(classes_arr.astype(np.int64), dtype=torch.int64, device=device),
                )
            else:
                self.classes_t = None

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            probs = torch.softmax(self.kan_module(x), dim=-1)
            idx = torch.argmax(probs, dim=-1)
            label = self.classes_t[idx] if self.classes_t is not None else idx
            return label, probs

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
            output_names=["label", "probabilities"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "label": {0: "batch_size"},
                "probabilities": {0: "batch_size"},
            },
            opset_version=target_opset,
            dynamo=False,
        )
    finally:
        kan_mod.save_act = orig_save_act
        kan_mod.train(was_training)

    onnx_model = onnx.load_model_from_string(buffer.getvalue())
    onnx.checker.check_model(onnx_model)
    return onnx_model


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


def _build_preprocessor_ct(pipeline: Pipeline) -> Tuple[ColumnTransformer, set[str]]:
    """Возвращает обученный ColumnTransformer и множество числовых колонок препроцессора."""
    prep = pipeline.preprocessor_
    if hasattr(prep, "transformer_"):
        return prep.transformer_, set(getattr(prep, "active_num_", []))

    feature_names = list(getattr(prep, "feature_names_in_", None) or pipeline.feature_names_in_ or [])
    num_cols = set(getattr(prep, "numeric_cols_", []))
    cat_cols = list(getattr(prep, "categorical_cols_", []))
    encoder = getattr(prep, "encoder_", None)
    unknown_val = int(getattr(prep, "unknown_value", -1))
    missing_val = str(getattr(prep, "missing_value", "отсутствует"))

    transformers = []
    dummy_row: Dict[str, Any] = {}
    for idx, col in enumerate(feature_names):
        if col in cat_cols and encoder is not None:
            cat_idx = cat_cols.index(col)
            cats = [encoder.categories_[cat_idx].tolist()]
            enc = OrdinalEncoder(
                categories=cats,
                handle_unknown="use_encoded_value",
                unknown_value=unknown_val,
                dtype=np.float32,
            )
            transformers.append((f"c_{idx}", enc, [col]))
            dummy_row[col] = cats[0][0] if cats[0] else missing_val
        else:
            imp = SimpleImputer(strategy="constant", fill_value=0.0)
            transformers.append((f"c_{idx}", imp, [col]))
            dummy_row[col] = 0.0

    ct = ColumnTransformer(
        transformers=transformers or [("empty", "passthrough", [])],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    if feature_names:
        ct.fit(pd.DataFrame([dummy_row], columns=feature_names))
    return ct, num_cols


def _patch_missing_aliases_in_onnx(model_proto: onnx.ModelProto, missing_value: str) -> None:
    """Нормализует алиасы пропусков (MISSING, '', nan, None) в LabelEncoder/OneHotEncoder ONNX-графа."""
    missing_bytes = missing_value.encode("utf-8")
    alias_bytes = [a.encode("utf-8") for a in _MISSING_STR_ALIASES if a != missing_value]
    alias_set = set(alias_bytes)
    new_nodes = []

    for node in model_proto.graph.node:
        if node.domain == "ai.onnx.ml" and node.op_type == "LabelEncoder":
            keys_attr = next((a for a in node.attribute if a.name == "keys_strings"), None)
            vals_attr = next((a for a in node.attribute if a.name == "values_int64s"), None)
            default_attr = next((a for a in node.attribute if a.name == "default_int64"), None)
            if keys_attr is not None and vals_attr is not None:
                keys_list = list(keys_attr.strings)
                vals_list = list(vals_attr.ints)
                if missing_bytes in keys_list:
                    m_val = vals_list[keys_list.index(missing_bytes)]
                    existing = set(keys_list)
                    for ab in alias_bytes:
                        if ab not in existing:
                            keys_list.append(ab)
                            vals_list.append(m_val)
                else:
                    # В Python _fill_missing заменяет алиасы на missing_value (который отсутствует в keys -> default_int64)
                    filtered = [(k, v) for k, v in zip(keys_list, vals_list) if k not in alias_set]
                    keys_list = [k for k, _ in filtered]
                    vals_list = [v for _, v in filtered]
                    if default_attr is not None and len(keys_list) < len(list(keys_attr.strings)):
                        pass  # удаление алиаса из keys_strings переводит его в default_int64
                del keys_attr.strings[:]
                keys_attr.strings.extend(keys_list)
                del vals_attr.ints[:]
                vals_attr.ints.extend(vals_list)
            new_nodes.append(node)
        elif node.domain == "ai.onnx.ml" and node.op_type == "OneHotEncoder":
            cats_attr = next((a for a in node.attribute if a.name == "cats_strings"), None)
            if cats_attr is not None and missing_bytes in cats_attr.strings:
                cats = list(cats_attr.strings)
                m_idx = cats.index(missing_bytes)
                keys = list(cats)
                vals = list(range(len(cats)))
                existing = set(keys)
                for ab in alias_bytes:
                    if ab not in existing:
                        keys.append(ab)
                        vals.append(m_idx)
                le_out = f"{node.output[0]}_le_idx"
                le_node = helper.make_node(
                    "LabelEncoder",
                    [node.input[0]],
                    [le_out],
                    domain="ai.onnx.ml",
                    keys_strings=keys,
                    values_int64s=vals,
                    default_int64=-1,
                )
                ohe_node = helper.make_node(
                    "OneHotEncoder",
                    [le_out],
                    list(node.output),
                    domain="ai.onnx.ml",
                    cats_int64s=list(range(len(cats))),
                    zeros=1,
                )
                new_nodes.extend([le_node, ohe_node])
            else:
                new_nodes.append(node)
        else:
            new_nodes.append(node)

    del model_proto.graph.node[:]
    model_proto.graph.node.extend(new_nodes)


def _build_preprocessor_onnx(pipeline: Pipeline, opset: int) -> onnx.ModelProto:
    """Конвертирует препроцессор Pipeline в ONNX-граф с именованными сырыми входами."""
    feature_names = list(getattr(pipeline, "feature_names_in_", None) or getattr(pipeline.preprocessor_, "feature_names_in_", []))
    if not feature_names:
        raise RuntimeError("У пайплайна отсутствуют feature_names_in_, невозможно экспортировать препроцессор в ONNX.")

    ct, num_cols = _build_preprocessor_ct(pipeline)
    initial_types = [
        (col, SklFloatTensorType([None, 1]) if col in num_cols else SklStringTensorType([None, 1]))
        for col in feature_names
    ]
    prep_onnx = skl2onnx.to_onnx(
        ct,
        initial_types=initial_types,
        target_opset={"": opset, "ai.onnx.ml": 3},
    )
    missing_val = str(getattr(pipeline.preprocessor_, "missing_value", "отсутствует"))
    _patch_missing_aliases_in_onnx(prep_onnx, missing_val)
    return prep_onnx


def _unify_classifier_outputs(
    model_proto: onnx.ModelProto,
    classes: Sequence[Any],
    derive_label_from_probs: bool = False,
) -> onnx.ModelProto:
    """Убирает ZipMap (при наличии) и приводит выходы к единым [label, probabilities]."""
    n_classes = int(len(classes))
    for node in list(model_proto.graph.node):
        if node.op_type == "ZipMap":
            prob_tensor_in = node.input[0]
            prob_out = node.output[0]
            model_proto.graph.node.remove(node)
            for src_node in model_proto.graph.node:
                for idx, out_name in enumerate(src_node.output):
                    if out_name == prob_tensor_in:
                        src_node.output[idx] = prob_out

    if len(model_proto.graph.output) >= 2:
        label_name = model_proto.graph.output[0].name
        prob_name = model_proto.graph.output[1].name
        if label_name != "label" or prob_name != "probabilities":
            rename_map = {label_name: "label", prob_name: "probabilities"}
            for node in model_proto.graph.node:
                for idx, inp in enumerate(node.input):
                    if inp in rename_map:
                        node.input[idx] = rename_map[inp]
                for idx, out in enumerate(node.output):
                    if out in rename_map:
                        node.output[idx] = rename_map[out]

        if derive_label_from_probs:
            for node in model_proto.graph.node:
                for idx, out in enumerate(node.output):
                    if out == "label":
                        node.output[idx] = "_orig_label_unused"
            argmax_node = helper.make_node(
                "ArgMax", ["probabilities"], ["_prob_argmax"], axis=1, keepdims=0
            )
            classes_arr = np.asarray(classes)
            if np.issubdtype(classes_arr.dtype, np.integer):
                from onnx import numpy_helper

                cls_name = "_unified_classes_i64"
                model_proto.graph.initializer.append(
                    numpy_helper.from_array(classes_arr.astype(np.int64), name=cls_name)
                )
                gather_node = helper.make_node("Gather", [cls_name, "_prob_argmax"], ["label"], axis=0)
                model_proto.graph.node.extend([argmax_node, gather_node])
            else:
                argmax_node.output[0] = "label"
                model_proto.graph.node.append(argmax_node)

        model_proto.graph.output[0].CopyFrom(
            helper.make_tensor_value_info("label", TensorProto.INT64, [None])
        )
        model_proto.graph.output[1].CopyFrom(
            helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, n_classes])
        )
    return model_proto


def _merge_preprocessor_and_model(prep_onnx: onnx.ModelProto, model_onnx: onnx.ModelProto) -> onnx.ModelProto:
    """Склеивает ONNX-препроцессор и ONNX-модель в единый граф."""
    prefixed_prep = onnx.compose.add_prefix(prep_onnx, prefix="prep_", rename_inputs=False)

    opsets: Dict[str, int] = {}
    for m in (prefixed_prep, model_onnx):
        for op in m.opset_import:
            opsets[op.domain] = max(opsets.get(op.domain, 0), op.version)
    for m in (prefixed_prep, model_onnx):
        del m.opset_import[:]
        for domain, version in opsets.items():
            m.opset_import.append(helper.make_opsetid(domain, version))
        m.ir_version = min(max(prefixed_prep.ir_version, model_onnx.ir_version), 10)

    merged = onnx.compose.merge_models(
        prefixed_prep,
        model_onnx,
        io_map=[(prefixed_prep.graph.output[0].name, model_onnx.graph.input[0].name)],
    )
    merged.ir_version = min(merged.ir_version, 10)
    onnx.checker.check_model(merged)
    return merged


def export_onnx(
    pipeline: Pipeline,
    filepath: Union[str, Path],
    sample_input: Union[np.ndarray, pd.DataFrame],
    target_opset: Optional[int] = None,
    meta_path: Optional[Union[str, Path]] = None,
    save_meta: bool = True,
) -> Dict[str, Any]:
    """
    Конвертирует полный Pipeline (препроцессор + модель) в формат ONNX и опционально сохраняет meta.json.
    Для AVOClassifier сохраняется отдельный путь экспорта по трансформированным признакам.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Экспорт ONNX поддерживает только Pipeline, получен {type(pipeline).__name__}")

    if not hasattr(pipeline, "model_") or not hasattr(pipeline, "preprocessor_"):
        raise RuntimeError("Пайплайн должен быть обучен (fit) перед экспортом в ONNX.")

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    X_sample = np.asarray(pipeline.transform(sample_input), dtype=np.float32)
    n_features = X_sample.shape[1]
    inner_model = pipeline.model_
    model_type_name = type(inner_model).__name__.lower()

    logger.info("Конвертация модели '%s' из пайплайна в ONNX (n_features=%d, opset=%s)", model_type_name, n_features, target_opset)

    if isinstance(inner_model, AVOClassifier):
        _export_avo_onnx(inner_model, path, n_features=n_features, target_opset=target_opset)
        if save_meta:
            target_meta, meta = _save_meta_file(pipeline, path, meta_path=meta_path)
        else:
            target_meta, meta = None, pipeline.get_meta()
        return {"path": path, "meta_path": target_meta, "meta": meta}

    classes = list(getattr(pipeline, "classes_", getattr(inner_model, "classes_", [])))
    opset = target_opset if target_opset is not None else (17 if isinstance(inner_model, KANClassifier) else 15)
    is_lgbm = "lgbm" in model_type_name or "lightgbm" in model_type_name

    if isinstance(inner_model, KANClassifier):
        model_onnx = _export_kan_onnx(inner_model, n_features=n_features, target_opset=opset)
    elif "catboost" in model_type_name and hasattr(inner_model, "save_model"):
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            inner_model.save_model(str(tmp_path), format="onnx")
            model_onnx = onnx.load(str(tmp_path))
        finally:
            tmp_path.unlink(missing_ok=True)
    elif is_lgbm:
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType as OnnxMLFloatTensorType

        initial_types = [("input", OnnxMLFloatTensorType([None, n_features]))]
        model_onnx = onnxmltools.convert_lightgbm(
            inner_model,
            initial_types=initial_types,
            zipmap=False,
            target_opset=opset,
        )
    elif "xgb" in model_type_name or "xgboost" in model_type_name:
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType as OnnxMLFloatTensorType

        initial_types = [("input", OnnxMLFloatTensorType([None, n_features]))]
        model_onnx = onnxmltools.convert_xgboost(
            inner_model,
            initial_types=initial_types,
            target_opset=opset,
        )
    else:
        model_onnx = skl2onnx.to_onnx(
            inner_model,
            X_sample[:1],
            options={"zipmap": False},
            target_opset={"": opset, "ai.onnx.ml": 3},
        )

    model_onnx = _unify_classifier_outputs(model_onnx, classes=classes, derive_label_from_probs=is_lgbm)
    prep_onnx = _build_preprocessor_onnx(pipeline, opset=opset)
    full_onnx = _merge_preprocessor_and_model(prep_onnx, model_onnx)
    path.write_bytes(full_onnx.SerializeToString())
    logger.info("Pipeline (препроцессор + модель '%s') экспортирован в ONNX: %s", model_type_name, path)
    if save_meta:
        target_meta, meta = _save_meta_file(pipeline, path, meta_path=meta_path)
    else:
        target_meta, meta = None, pipeline.get_meta()
    return {"path": path, "meta_path": target_meta, "meta": meta}


def _prepare_onnx_feed(
    session: ort.InferenceSession,
    pipeline: Pipeline,
    batch_data: Union[np.ndarray, pd.DataFrame],
) -> Dict[str, np.ndarray]:
    """Формирует словарь входов ONNX Runtime для полного пайплайна (сырые входы) или AVO (трансформированный тензор)."""
    inputs = session.get_inputs()
    pipe_features = list(getattr(pipeline, "feature_names_in_", None) or [])

    if isinstance(pipeline.model_, AVOClassifier) or (
        len(inputs) == 1 and len(pipe_features) != 1
    ):
        X_trans = np.asarray(pipeline.transform(batch_data), dtype=np.float32)
        return {inputs[0].name: X_trans}

    df = pipeline.preprocessor_._prepare_input_df(batch_data)
    missing_val = str(getattr(pipeline.preprocessor_, "missing_value", "отсутствует"))
    if len(inputs) == len(pipe_features) and pipe_features:
        pairs = list(zip(pipe_features, inputs))
    else:
        sanitized = {re.sub(r"[^A-Za-z0-9_]", "_", f): f for f in pipe_features}
        pairs = [(sanitized.get(inp.name, inp.name), inp) for inp in inputs]

    feed: Dict[str, np.ndarray] = {}
    for feat_name, inp in pairs:
        col_series = df[feat_name] if feat_name in df.columns else pd.Series([missing_val] * len(df))
        if inp.type == "tensor(string)":
            arr = col_series.where(col_series.notna(), "").astype(str).to_numpy(dtype=object).reshape(-1, 1)
            feed[inp.name] = arr
        else:
            arr = pd.to_numeric(col_series, errors="coerce").to_numpy(dtype=np.float32).reshape(-1, 1)
            feed[inp.name] = arr
    return feed


def _extract_onnx_outputs(outputs: List[Any], n_classes: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Извлекает (labels, probabilities) из выходов ONNX Runtime."""
    if len(outputs) == 1:
        probs = np.asarray(outputs[0], dtype=np.float32)
        if probs.ndim == 1 and n_classes == 2:
            probs = np.column_stack([1.0 - probs, probs])
        return None, probs

    labels = np.asarray(outputs[0])
    second_out = outputs[1]
    if isinstance(second_out, list) and len(second_out) > 0 and isinstance(second_out[0], dict):
        classes = sorted(list(second_out[0].keys()))
        probs = np.array([[row_dict[c] for c in classes] for row_dict in second_out], dtype=np.float32)
    else:
        probs = np.asarray(second_out, dtype=np.float32)
    if probs.ndim == 1 and n_classes == 2:
        probs = np.column_stack([1.0 - probs, probs])
    return labels, probs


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

    py_probs = np.asarray(pipeline.predict_proba(test_batch), dtype=np.float32)

    session = ort.InferenceSession(str(path))
    feed = _prepare_onnx_feed(session, pipeline, test_batch)
    outputs = session.run(None, feed)

    onnx_labels, onnx_probs = _extract_onnx_outputs(outputs, n_classes=py_probs.shape[1])
    if onnx_probs is None:
        raise RuntimeError("Не удалось извлечь массив вероятностей из выходов ONNX Runtime.")

    if not isinstance(pipeline.model_, AVOClassifier) and onnx_labels is not None:
        py_labels = np.asarray(pipeline.predict(test_batch)).ravel()
        np.testing.assert_array_equal(py_labels, onnx_labels)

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
    meta_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_meta: bool = True,
    save_joblib: Optional[bool] = None,
    save_onnx: Optional[bool] = None,
    atol: float = 1e-5,
) -> Dict[str, Any]:
    """
    Экспортирует пайплайн в Joblib и/или ONNX, опционально сохраняет meta.json и валидирует ONNX Runtime.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"export_and_validate ожидает Pipeline, получен {type(pipeline).__name__}")

    model_name = getattr(
        pipeline,
        "model_name_",
        pipeline.model if isinstance(pipeline.model, str) else type(pipeline.model_).__name__.lower(),
    )
    model_id = getattr(pipeline, "model_id_", model_name)
    base_dir = Path(output_dir) if output_dir is not None else Path("_results") / model_id

    do_joblib = (joblib_path is not None) if save_joblib is None else save_joblib
    do_onnx = (onnx_path is not None) if save_onnx is None else save_onnx

    resolved_joblib = Path(joblib_path) if joblib_path is not None else (base_dir / f"{model_name}.joblib")
    resolved_onnx = Path(onnx_path) if onnx_path is not None else (base_dir / f"{model_name}.onnx")

    artifacts: Dict[str, Any] = {"meta": pipeline.get_meta()}

    if do_joblib:
        j_res = export_joblib(pipeline, resolved_joblib, save_meta=False)
        artifacts["joblib"] = j_res["path"]

    if do_onnx:
        o_res = export_onnx(pipeline, resolved_onnx, sample_input=test_batch, save_meta=False)
        validate_onnx(o_res["path"], pipeline, test_batch, atol=atol)
        artifacts["onnx"] = o_res["path"]

    if save_meta:
        if meta_path is not None:
            target_meta = Path(meta_path)
        elif do_onnx:
            target_meta = resolved_onnx.with_name("meta.json")
        elif do_joblib:
            target_meta = resolved_joblib.with_name("meta.json")
        else:
            target_meta = base_dir / "meta.json"
        saved_meta_path, meta = _save_meta_file(pipeline, target_meta, meta_path=target_meta)
        artifacts["meta_path"] = saved_meta_path
        artifacts["meta"] = meta

    return artifacts


def _build_dummy_onnx_feed(session: ort.InferenceSession, batch_size: int = 5) -> Dict[str, np.ndarray]:
    """Строит фиктивный входной словарь для автономной проверки ONNX-сессии."""
    feed: Dict[str, np.ndarray] = {}
    for inp in session.get_inputs():
        if inp.type == "tensor(string)":
            feed[inp.name] = np.full((batch_size, 1), "", dtype=object)
        else:
            dim = inp.shape[1] if len(inp.shape) > 1 and isinstance(inp.shape[1], int) else 10
            feed[inp.name] = np.random.randn(batch_size, dim).astype(np.float32)
    return feed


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
            feed = _prepare_onnx_feed(session, loaded_pipe, batch_raw)
            batch_size = len(batch_raw)
        else:
            feed = _build_dummy_onnx_feed(session)
            batch_size = 5
    else:
        feed = _build_dummy_onnx_feed(session)
        batch_size = 5

    t0 = time.perf_counter()
    outputs = session.run(None, feed)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    diff: Optional[float] = None
    is_equivalent: Optional[bool] = None

    if loaded_pipe is not None and batch_raw is not None:
        py_probs = np.asarray(loaded_pipe.predict_proba(batch_raw), dtype=np.float32)
        _, onnx_probs = _extract_onnx_outputs(outputs, n_classes=py_probs.shape[1])
        if onnx_probs is not None:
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
