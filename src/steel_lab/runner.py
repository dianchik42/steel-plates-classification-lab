"""Точка входа лабораторной. Команды (из корня проекта, Python 3.12):

    python -m pip install -e .
    python -m steel_lab --quick --output results/smoke
    python -m steel_lab --output results/full
    tensorboard --logdir results/full/tensorboard
    python -m unittest discover -s tests -v

Без --quick выполняются 5-fold CV, все сетки, исследования одного параметра
и 14 конфигураций нейросети. --quick — только проверка запуска (не финальные
результаты). Выходная папка должна быть новой, чтобы не смешать старые результаты.
Можно запускать только --stage classical или --stage neural в разные папки.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import random
from time import perf_counter

import numpy as np
import pandas as pd

from .data import load_data, make_split, save_split, CLASSES, FEATURES
from .plots import plot_eda, plot_comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["all", "classical", "neural"], default="all")
    parser.add_argument("--output", type=Path, default=Path("results/full"))
    parser.add_argument("--data-cache", type=Path, default=Path("data/raw"))
    parser.add_argument("--config", type=Path, default=Path("configs/neural_experiments.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="Smoke run; not final experiments")
    args = parser.parse_args(argv)
    if args.jobs == 0:
        parser.error("--jobs cannot be 0")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output folder is not empty. Choose a new --output folder.")
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    X, y, audit = load_data(args.data_cache)
    split = make_split(X, y, args.seed)
    save_split(split, args.output, args.seed)
    (args.output / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (args.output / "schema.json").write_text(json.dumps({
        "features": FEATURES, "classes": CLASSES}, indent=2), encoding="utf-8")
    # Данные для примера предсказания: только признаки, без столбцов с ответами.
    split.X_test.head().to_csv(args.output / "example_input.csv", index=False)
    split.X_train.describe().T.to_csv(args.output / "training_feature_statistics.csv")
    plot_eda(split.X_train, split.y_train, args.output)
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "tensorflow", "keras", "tensorboard", "setuptools", "joblib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    manifest = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": versions, "seed": args.seed, "quick": args.quick,
        "stage": args.stage, "jobs": args.jobs,
        "sizes": {part: len(getattr(split, "y_" + part)) for part in ("train", "validation", "test")},
        "selection_metric": "macro F1", "test_used_for_hyperparameter_selection": False,
        "protocol": "Classical: CV on train; NN: validation; final refit on train+validation; final evaluation on test.",
    }
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    print(f"Data: {len(X)} rows, {len(FEATURES)} features, {len(CLASSES)} classes", flush=True)
    print(f"Split: {manifest['sizes']}; seed={args.seed}; quick={args.quick}", flush=True)
    if args.stage in ("all", "classical"):
        from .classical import run_classical
        classical, _ = run_classical(split, args.output, args.seed, args.quick, args.jobs)
        rows.extend(classical)
    if args.stage in ("all", "neural"):
        from .neural import run_neural
        rows.append(run_neural(split, args.output, args.config, args.seed, args.quick))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(args.output / "comparison.csv", index=False)
    plot_comparison(comparison, args.output)
    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["elapsed_seconds"] = perf_counter() - started
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(comparison[["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro"]].to_string(index=False), flush=True)
    print(f"Saved to {args.output.resolve()}", flush=True)
    print(f"TensorBoard: tensorboard --logdir {args.output / 'tensorboard'}", flush=True)


if __name__ == "__main__":
    main()
