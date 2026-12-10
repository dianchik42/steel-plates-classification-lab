"""Единые метрики и сохранение предсказаний для всех семи классов.

Macro усредняет классы с одинаковым весом и не скрывает плохую работу на редких
дефектах. Weighted приведен дополнительно. ROC-AUC вычисляется one-vs-rest по
вероятностям, а не по дискретным предсказанным меткам.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score,
)

from .data import CLASSES


def metrics(y_true, y_pred, probabilities):
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(y_true), len(CLASSES)):
        raise ValueError("Ожидается матрица вероятностей n_objects × 7")
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Некорректные вероятности классов")
    result = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for average in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=range(7), average=average, zero_division=0)
        result.update({f"precision_{average}": float(p), f"recall_{average}": float(r),
                       f"f1_{average}": float(f)})
    result["roc_auc_ovr_macro"] = float(roc_auc_score(
        y_true, probabilities, multi_class="ovr", average="macro", labels=range(7)))
    return result


def evaluate(name, estimator, X, y, output: Path, probabilities=None, predictions=None):
    if probabilities is None:
        probabilities = estimator.predict_proba(X)
        if not np.array_equal(estimator.classes_, np.arange(7)):
            raise ValueError("Порядок классов модели отличается от схемы")
    # SVC.predict и argmax(SVC.predict_proba) могут различаться: используем
    # собственное правило predict модели для метрик классификации.
    if predictions is None:
        predictions = estimator.predict(X)
    scores = metrics(y, predictions, probabilities)
    model_dir = output / "evaluation" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(y, predictions, labels=range(7),
        target_names=CLASSES, output_dict=True, zero_division=0)
    # accuracy — скаляр, а не строка с precision/recall/support. Она уже есть
    # в общей таблице; в этот CSV включаем только классы и усреднения.
    pd.DataFrame({key: value for key, value in report.items()
                  if isinstance(value, dict)}).T.to_csv(model_dir / "classification_report.csv")
    pd.DataFrame(confusion_matrix(y, predictions, labels=range(7)),
        index=CLASSES, columns=CLASSES).to_csv(model_dir / "confusion_matrix.csv")
    table = pd.DataFrame({"source_row": y.index, "true_class": np.asarray(y),
                          "predicted_class": predictions})
    for index, label in enumerate(CLASSES):
        table["probability_" + label] = probabilities[:, index]
    table.to_csv(model_dir / "predictions.csv", index=False)
    from .plots import plot_predictions
    plot_predictions(name, y, predictions, probabilities, model_dir)
    return {"model": name, **scores}
