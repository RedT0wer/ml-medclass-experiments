"""Интерфейс командной строки. Тонкий слой над сервисами:
только разбор аргументов и форматирование вывода.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from tabulate import tabulate

from app.domain.models.registry import list_models
from app.domain.preprocessors.registry import list_preprocessors
from app.service import (
    BenchmarkService,
    CatalogService,
    DatasetService,
    OnnxVerificationService,
    TrainingService,
    TuningService,
)

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("cli")


def _get_default_dataset_path() -> str:
    candidates = [
        "data/processed/dataset.parquet",
        "data/processed/dataset.csv",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    return "data/processed/dataset.parquet"


def _format_table(data: List[Dict[str, Any]], tablefmt: str = "github") -> str:
    if not data:
        return ""
    headers = list(data[0].keys())
    rows = [[row.get(h, "") for h in headers] for row in data]
    return tabulate(rows, headers=headers, tablefmt=tablefmt)


CHEATSHEET = """
Примеры использования:
  python cli.py list
  python cli.py prep-data --output data/processed/dataset.parquet
  python cli.py train --model catboost --onnx
  python cli.py benchmark --models catboost xgboost logreg --validator stratified_kfold
  python cli.py tune --model catboost --validator stratified_kfold
  python cli.py verify-onnx --onnx _results/<model_id>/catboost.onnx --joblib _results/<model_id>/catboost.joblib
"""


def setup_cli_parser() -> argparse.ArgumentParser:
    default_dataset = _get_default_dataset_path()

    parser = argparse.ArgumentParser(
        description="Классификация клинических медицинских данных на базе Pipeline.",
        epilog=CHEATSHEET,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Команда")

    # 1. list
    subparsers.add_parser(
        "list",
        help="Список доступных моделей, препроцессоров и метрик",
    )

    # 2. prep-data
    prep_parser = subparsers.add_parser(
        "prep-data",
        help="Сборка очищенного датасета из сырых данных",
    )
    prep_parser.add_argument("--input", type=str, default="data/raw/algorithm.txt",
                             help="Путь к файлу наблюдений")
    prep_parser.add_argument("--features", type=str, default="data/raw/features.csv",
                             help="Путь к описанию признаков")
    prep_parser.add_argument("--value-features", type=str, default="data/raw/value_features.csv",
                             help="Путь к описанию значений признаков")
    prep_parser.add_argument("--output", type=str, default="data/processed/dataset.parquet",
                             help="Путь для сохранения датасета (.parquet или .csv)")
    prep_parser.add_argument("--target", type=str, default="diagnosis",
                             help="Целевая переменная")

    # 3. train
    train_parser = subparsers.add_parser(
        "train",
        help="Обучение Pipeline с сохранением meta.json, Joblib и ONNX",
    )
    train_parser.add_argument("--model", type=str, default="catboost",
                              choices=list_models(), help="Имя модели")
    train_parser.add_argument("--preprocessor", type=str, default=None,
                              choices=list_preprocessors(),
                              help="Имя препроцессора (по умолчанию из configs/preprocessors.yaml)")
    train_parser.add_argument("--dataset", type=str, default=default_dataset,
                              help="Путь к датасету")
    train_parser.add_argument("--output", "--output-dir", dest="output_dir", type=str, default=None,
                              help="Каталог сохранения результатов (по умолчанию: _results/<model_id>/)")
    train_parser.add_argument("--meta", "--save-meta", dest="save_meta",
                              action=argparse.BooleanOptionalAction, default=True,
                              help="Сохранять meta.json (по умолчанию: True)")
    train_parser.add_argument("--joblib", "--save-joblib", dest="save_joblib",
                              action=argparse.BooleanOptionalAction, default=True,
                              help="Сохранять <model_name>.joblib (по умолчанию: True)")
    train_parser.add_argument("--onnx", "--save-onnx", dest="save_onnx",
                              action=argparse.BooleanOptionalAction, default=False,
                              help="Сохранять <model_name>.onnx (по умолчанию: False)")
    train_parser.add_argument("--model-params", "--model_params", "--params-file",
                              dest="model_params", type=str, default="configs/models.yaml",
                              help="Путь к YAML/JSON файлу параметров моделей")
    train_parser.add_argument("--validator", dest="validator", type=str, default=None,
                              help="Имя зарегистрированного валидатора из configs/validators.yaml")
    train_parser.add_argument("--random-state", type=int, default=42, help="Random seed")

    # 4. benchmark
    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Кросс-валидация пайплайнов моделей и построение сводного отчета",
    )
    bench_parser.add_argument("--dataset", type=str, default=default_dataset,
                              help="Путь к датасету")
    bench_parser.add_argument("--models", type=str, nargs="+", default=list_models(),
                              help="Список моделей для сравнения")
    bench_parser.add_argument("--preprocessor", type=str, default=None,
                              help="Принудительный препроцессор для всех моделей (по умолчанию свой для каждой)")
    bench_parser.add_argument("--metrics", type=str, nargs="+",
                              default=["roc_auc", "f1_macro", "accuracy", "recall", "precision"],
                              help="Список рассчитываемых метрик")
    bench_parser.add_argument("--validator", "--cv", dest="validator", type=str, default=None,
                              help="Имя зарегистрированного валидатора из configs/validators.yaml")
    bench_parser.add_argument("--model-params", "--model_params", dest="model_params",
                              type=str, default="configs/models.yaml",
                              help="Путь к YAML-файлу параметров моделей")
    bench_parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    bench_parser.add_argument("--output", type=str, default="_results/leaderboard.csv",
                              help="Путь для сохранения лидерборда в CSV")

    # 5. tune
    tune_parser = subparsers.add_parser(
        "tune",
        help="Подбор гиперпараметров пайплайна с сохранением параметров и модели",
    )
    tune_parser.add_argument("--model", type=str, default="catboost",
                             choices=list_models(), help="Имя модели")
    tune_parser.add_argument("--preprocessor", type=str, default=None,
                             help="Имя препроцессора")
    tune_parser.add_argument("--dataset", type=str, default=default_dataset,
                             help="Путь к датасету")
    tune_parser.add_argument("--config", type=str, default="configs/tuning.yaml",
                             help="Путь к YAML-файлу с сетками параметров")
    tune_parser.add_argument("--scoring", type=str, default="f1_macro",
                             help="Метрика оптимизации")
    tune_parser.add_argument("--validator", "--cv", dest="validator", type=str, default=None,
                             help="Имя зарегистрированного валидатора из configs/validators.yaml")
    tune_parser.add_argument("--search-type", type=str, choices=["grid", "random"],
                             default="grid", help="Тип поиска")
    tune_parser.add_argument("--n-iter", type=int, default=10,
                             help="Число итераций для random search")
    tune_parser.add_argument("--output", type=str, default="_results",
                             help="Каталог сохранения результатов")

    # 6. verify-onnx
    verify_parser = subparsers.add_parser(
        "verify-onnx",
        help="Автономная проверка инференса ONNX-файла и сверка с сохраненным Pipeline",
    )
    verify_parser.add_argument("--onnx", type=str, required=True,
                               help="Путь к файлу .onnx")
    verify_parser.add_argument("--dataset", type=str, default=default_dataset,
                               help="Путь к датасету для тестового батча")
    verify_parser.add_argument("--joblib", type=str, default=None,
                               help="Путь к Joblib-файлу сохраненного Pipeline")
    verify_parser.add_argument("--atol", type=float, default=1e-5,
                               help="Порог абсолютной разности вероятностей (atol)")

    return parser


# --------------------------------------------------------------------- handlers
def handle_list(service: CatalogService) -> None:
    data = service.list_registries()

    print("\nЗарегистрированные модели:")
    print(_format_table(data["models"]))
    print("\nЗарегистрированные препроцессоры:")
    print(_format_table(data["preprocessors"]))
    print("\nЗарегистрированные метрики:")
    print(_format_table(data["metrics"]))
    print("\nЗарегистрированные валидаторы:")
    print(_format_table(data["validators"]))
    print()


def handle_prep_data(service: DatasetService, args: argparse.Namespace) -> None:
    result = service.prepare_data(
        input_path=args.input,
        features_path=args.features,
        value_features_path=args.value_features,
        output_path=args.output,
        target=args.target,
    )
    logger.info(
        "[OK] Датасет: %s | схема: %s | время: %.2fs",
        result["output"], result["schema"], result["elapsed"],
    )


def handle_train(service: TrainingService, args: argparse.Namespace) -> None:
    result = service.train(
        model=args.model,
        dataset_path=args.dataset,
        preprocessor=args.preprocessor,
        output_dir=args.output_dir,
        save_meta=args.save_meta,
        save_joblib=args.save_joblib,
        save_onnx=args.save_onnx,
        model_params_path=args.model_params,
        validator=args.validator,
        random_state=args.random_state,
    )

    print(
        f"\nРезультаты кросс-валидации "
        f"(финальное обучение на {result['n_samples']} объектах: "
        f"{result['train_time']:.2f}s):"
    )
    rows = [
        {
            "Метрика": m["metric"],
            "train (mean ± std)": f"{m['train_mean']:.4f} ± {m['train_std']:.4f}",
            "val   (mean ± std)": f"{m['val_mean']:.4f} ± {m['val_std']:.4f}",
        }
        for m in result["cv_metrics"]
    ]
    print(_format_table(rows))

    artifacts = result["artifacts"]
    print(f"\n[OK] Экспорт завершен ({result['total_time']:.2f}s):")
    if "joblib" in artifacts:
        print(f"  Joblib: {artifacts['joblib']}")
    if "onnx" in artifacts:
        print(f"  ONNX:   {artifacts['onnx']} [ONNX Runtime: OK]")
    if artifacts.get("meta_path"):
        print(f"  Meta:   {artifacts['meta_path']}")
    print()


def handle_benchmark(service: BenchmarkService, args: argparse.Namespace) -> None:
    result = service.benchmark(
        dataset_path=args.dataset,
        models=args.models,
        preprocessor=args.preprocessor,
        metrics=args.metrics,
        validator=args.validator,
        model_params_path=args.model_params,
        random_state=args.random_state,
        output_path=args.output,
    )

    print(
        f"\nСравнение моделей через Pipeline "
        f"(датасет: {result['dataset_name']}, validator={result['validator_display']}):"
    )
    print(_format_table(result["rows"]))
    logger.info(
        "[OK] Лидерборд сохранен: %s (%.2fs)\n",
        result["output_path"], result["total_time"],
    )


def handle_tune(service: TuningService, args: argparse.Namespace) -> None:
    result = service.tune(
        model=args.model,
        dataset_path=args.dataset,
        preprocessor=args.preprocessor,
        config_path=args.config,
        scoring=args.scoring,
        validator=args.validator,
        search_type=args.search_type,
        n_iter=args.n_iter,
        output_dir=args.output,
    )

    print(f"\nРезультаты подбора гиперпараметров: {result['model']} ({result['total_time']:.2f}s)")
    print(f"  Метрика:          {result['scoring']}")
    print(f"  Лучший результат: {result['best_score']:.4f}")
    print("  Параметры:")
    for k, v in result["best_params"].items():
        print(f"    {k}: {v}")
    print(f"  Артефакт JSON:    {result['json_path']}")
    print(f"  Артефакт Pipeline:{result['joblib_path']}\n")


def handle_verify_onnx(service: OnnxVerificationService, args: argparse.Namespace) -> None:
    rep = service.verify(
        onnx_path=args.onnx,
        dataset_path=args.dataset,
        joblib_path=args.joblib,
        atol=args.atol,
    )

    print("\nРезультаты проверки ONNX Runtime:")
    print(f"  Файл модели:        {rep['path']}")
    print(f"  Размер файла:       {rep['file_size_kb']:.1f} KB")
    print(f"  Время инференса:    {rep['latency_ms']:.2f} ms (батч: {rep['batch_size']} объектов)")

    print("\n  Входы:")
    for inp in rep["inputs"]:
        print(f"    - {inp['name']}: форма {inp['shape']}, тип {inp['type']}")

    print("  Выходы:")
    for out in rep["outputs"]:
        print(f"    - {out['name']}: форма {out['shape']}, тип {out['type']}")

    if rep["matched_joblib"]:
        print(f"\n  Сверка с Pipeline:  {rep['matched_joblib']}")
        print(f"  Макс. расхождение:  {rep['max_diff']:.2e} (порог atol={args.atol:.1e})")
        equiv_badge = "[OK]" if rep["is_equivalent"] else "[ERROR]"
        print(f"  Эквивалентность:    {equiv_badge}")

    status_badge = "[OK]" if rep["status"] in ("OK", "PASS") else "[ERROR]"
    print(f"\n  Статус проверки:    {status_badge}\n")


# ------------------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = setup_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        handle_list(CatalogService())
    elif args.command == "prep-data":
        handle_prep_data(DatasetService(), args)
    elif args.command == "train":
        handle_train(TrainingService(), args)
    elif args.command == "benchmark":
        handle_benchmark(BenchmarkService(), args)
    elif args.command == "tune":
        handle_tune(TuningService(), args)
    elif args.command == "verify-onnx":
        handle_verify_onnx(OnnxVerificationService(), args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()