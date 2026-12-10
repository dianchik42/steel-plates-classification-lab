"""Графики сохраняются в PNG; GUI не требуется для запуска на сервере."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize

from .data import CLASSES

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150, "font.size": 10})


def plot_eda(X, y, output: Path):
    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 4))
    axis.bar(CLASSES, np.bincount(y, minlength=7), color="#277da8")
    axis.set(title="Defect class distribution", ylabel="Objects")
    axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(folder / "class_distribution.png")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(12, 10))
    matrix = axis.imshow(X.corr(), vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(range(len(X.columns)), X.columns, rotation=90, fontsize=7)
    axis.set_yticks(range(len(X.columns)), X.columns, fontsize=7)
    axis.set_title("Feature correlations — training set only")
    fig.colorbar(matrix, ax=axis, shrink=0.7)
    fig.tight_layout()
    fig.savefig(folder / "correlations.png")
    plt.close(fig)


def plot_predictions(name, y, predictions, probabilities, output: Path):
    fig, axis = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay.from_predictions(y, predictions, labels=range(7),
        display_labels=CLASSES, ax=axis, cmap="Blues", colorbar=False,
        xticks_rotation=40)
    axis.set_title(name + " — test confusion matrix")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png")
    plt.close(fig)
    binary = label_binarize(y, classes=range(7))
    fig, axis = plt.subplots(figsize=(8, 6))
    for index, label in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(binary[:, index], probabilities[:, index])
        axis.plot(fpr, tpr, label=f"{label}: AUC={auc(fpr, tpr):.3f}")
    axis.plot([0, 1], [0, 1], "k--", alpha=0.4)
    axis.set(xlabel="False positive rate", ylabel="True positive rate",
             title=name + " — test ROC (one-vs-rest)")
    axis.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "roc.png")
    plt.close(fig)


def plot_search(name, cv_results, output: Path):
    """Профиль поиска: лучший CV F1 при каждом значении параметра.

    Остальные параметры могут отличаться; это НЕ причинный эффект изолированного
    изменения. Для интерпретации рядом сохраняется полный cv_results.csv.
    """
    parameters = [column for column in cv_results if column.startswith("param_")]
    fig, axes = plt.subplots(len(parameters), 1, figsize=(9, 3 * len(parameters)), squeeze=False)
    for axis, parameter in zip(axes.flat, parameters):
        table = cv_results.copy()
        table[parameter] = table[parameter].map(str)
        best = table.groupby(parameter, sort=False)["mean_test_f1_macro"].max()
        axis.plot(range(len(best)), best.values, "o-", color="#277da8")
        axis.set_xticks(range(len(best)), best.index, rotation=15)
        axis.set(xlabel=parameter.removeprefix("param_"), ylabel="Best CV macro F1")
        axis.grid(alpha=0.2)
    fig.suptitle(name + " — hyperparameter search profiles")
    fig.tight_layout()
    fig.savefig(output / "hyperparameters.png")
    plt.close(fig)


def plot_history(history, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric in zip(axes, ("loss", "accuracy")):
        epochs = np.arange(1, len(history[metric]) + 1)
        axis.plot(epochs, history[metric], label="Train")
        axis.plot(epochs, history["val_" + metric], label="Validation")
        axis.set(xlabel="Epoch", ylabel=metric, title=metric.capitalize())
        axis.legend()
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png")
    plt.close(fig)


def plot_comparison(table, output: Path):
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro"]
    # Фиксированный порядок запуска, а не ранжирование по тесту.
    axis = table.set_index("model")[metrics].plot.bar(figsize=(15, 6), width=0.8)
    axis.set(ylim=(0, 1.05), ylabel="Test score", title="Final test comparison")
    axis.tick_params(axis="x", rotation=35)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    axis.figure.tight_layout()
    axis.figure.savefig(output / "figures" / "model_comparison.png")
    plt.close(axis.figure)
