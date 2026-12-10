"""Базовые модели, CV-поиск и контролируемые эксперименты с параметрами."""
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from .evaluation import evaluate, metrics
from .models import model_spaces, dummy_model
from .plots import plot_search

SCORING = {
    "accuracy": "accuracy",
    "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
    "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "roc_auc_ovr_macro": "roc_auc_ovr",
}


def controlled_sensitivity(estimator, grids, X, y, folds, jobs):
    """Меняем один параметр около выбранной CV-конфигурации.

    Выбор соседних параметров зависит от той же CV, поэтому это исследовательская
    оценка, а не независимая оценка качества. Независимым остается только test.
    Нельзя совмещать shrinkage с solver=svd; недопустимые пары пропускаются явно.
    """
    values = {}
    for grid in grids if isinstance(grids, list) else [grids]:
        for parameter, candidates in grid.items():
            for candidate in candidates:
                if candidate not in values.setdefault(parameter, []):
                    values[parameter].append(candidate)
    rows = []
    for parameter, candidates in values.items():
        for value in candidates:
            candidate = clone(estimator).set_params(**{parameter: value})
            model = candidate.named_steps["model"]
            if (candidate.named_steps["model"].__class__.__name__ == "LinearDiscriminantAnalysis"
                    and model.solver == "svd" and model.shrinkage is not None):
                continue
            scores = cross_validate(candidate, X, y, cv=folds, scoring=SCORING,
                                    n_jobs=jobs, error_score="raise")
            row = {"parameter": parameter, "value": json.dumps(value),
                   "fixed_parameters": json.dumps(estimator.get_params(deep=False), default=str)}
            for metric in SCORING:
                row["mean_cv_" + metric] = np.mean(scores["test_" + metric])
                row["std_cv_" + metric] = np.std(scores["test_" + metric])
            rows.append(row)
    return pd.DataFrame(rows)


def run_classical(split, output: Path, seed=42, quick=False, jobs=2):
    cv = StratifiedKFold(n_splits=2 if quick else 5, shuffle=True, random_state=seed)
    # Материализуем разбиения: каждая модель получает те же тренировочные фолды.
    folds = list(cv.split(split.X_train, split.y_train))
    (output / "cv_folds.json").write_text(json.dumps([
        {"train_source_rows": split.X_train.index[train].tolist(),
         "validation_source_rows": split.X_train.index[val].tolist()}
        for train, val in folds], indent=2), encoding="utf-8")
    summary, selection = [], []
    X_dev, y_dev = split.development()
    models_dir = output / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    baseline = dummy_model(seed).fit(X_dev, y_dev)
    summary.append(evaluate("Dummy", baseline, split.X_test, split.y_test, output))
    for name, (pipeline, grid) in model_spaces(seed, quick).items():
        started = perf_counter()
        print(f"[sklearn] {name}: baseline + CV search", flush=True)
        experiment = output / "classical" / name
        experiment.mkdir(parents=True, exist_ok=True)
        (experiment / "search_space.json").write_text(
            json.dumps(grid, indent=2), encoding="utf-8")
        base_scores = cross_validate(clone(pipeline), split.X_train, split.y_train,
            scoring=SCORING, cv=folds, n_jobs=jobs, error_score="raise")
        search = GridSearchCV(pipeline, grid, scoring=SCORING, refit="f1_macro",
            cv=folds, n_jobs=jobs, return_train_score=True, error_score="raise", verbose=1)
        search.fit(split.X_train, split.y_train)
        results = pd.DataFrame(search.cv_results_)
        results.to_csv(experiment / "cv_results.csv", index=False)
        plot_search(name, results, experiment)
        baseline_results = {
            metric: {"mean": float(np.mean(base_scores["test_" + metric])),
                     "std": float(np.std(base_scores["test_" + metric]))}
            for metric in SCORING}
        (experiment / "baseline_cv.json").write_text(
            json.dumps(baseline_results, indent=2), encoding="utf-8")
        (experiment / "best_parameters.json").write_text(
            json.dumps(search.best_params_, indent=2), encoding="utf-8")
        if not quick:
            print(f"[sklearn] {name}: one-parameter experiments", flush=True)
            sensitivity = controlled_sensitivity(search.best_estimator_, grid,
                split.X_train, split.y_train, folds, jobs)
            sensitivity.to_csv(experiment / "sensitivity.csv", index=False)
            sensitivity_plot = sensitivity.rename(columns={
                "mean_cv_f1_macro": "mean_test_f1_macro"}).copy()
            # Каждый параметр на отдельном графике, прочие параметры фиксированы.
            for parameter, rows in sensitivity_plot.groupby("parameter", sort=False):
                graph_data = rows[["value", "mean_test_f1_macro"]].rename(
                    columns={"value": "param_" + parameter})
                folder = experiment / "sensitivity" / parameter.replace("__", "_")
                folder.mkdir(parents=True, exist_ok=True)
                plot_search(name + " (other parameters fixed)", graph_data, folder)
        val_pred = search.best_estimator_.predict(split.X_validation)
        val_prob = search.best_estimator_.predict_proba(split.X_validation)
        val_scores = metrics(split.y_validation, val_pred, val_prob)
        best_index = search.best_index_
        selected = {"model": name,
            "baseline_cv_f1_macro": baseline_results["f1_macro"]["mean"],
            "best_cv_f1_macro": float(search.best_score_),
            "std_cv_f1_macro": float(results.loc[best_index, "std_test_f1_macro"]),
            "validation_f1_macro": val_scores["f1_macro"],
            "best_parameters": json.dumps(search.best_params_),
            "selection_basis": "5-fold train CV macro F1" if not quick else "2-fold smoke CV"}
        selection.append(selected)
        # Итоговая модель обучается с нуля на 80%, сохраняя выбранные параметры.
        fitted = clone(search.best_estimator_).fit(X_dev, y_dev)
        joblib.dump(fitted, models_dir / f"{name}.joblib")
        row = evaluate(name, fitted, split.X_test, split.y_test, output)
        row["training_search_seconds"] = perf_counter() - started
        summary.append(row)
        print(f"[sklearn] {name}: test macro F1={row['f1_macro']:.4f}", flush=True)
    pd.DataFrame(selection).to_csv(output / "classical_selection.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "classical_metrics.csv", index=False)
    return summary, selection
