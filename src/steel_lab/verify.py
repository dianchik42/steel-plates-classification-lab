"""Проверка сохраненных результатов, моделей и логов TensorBoard.

    python -m steel_lab.verify --results results/full

Пересчитывает метрики по сохраненным предсказаниям; проверяет отсутствие общих
строк между частями выборки; загружает модели заново и сравнивает предсказания
на example_input.csv с сохраненными результатами. Проверяет, что TensorBoard
содержит потери, accuracy и macro F1 валидации для каждого эксперимента сети.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import CLASSES
from .evaluation import metrics


def verify(folder: Path):
    split = pd.read_csv(folder / "split.csv")
    if split.source_row.duplicated().any():
        raise ValueError("Общие строки между частями выборки")
    comparison = pd.read_csv(folder / "comparison.csv")
    X_example = pd.read_csv(folder / "example_input.csv")
    test_ids = split.loc[split.split == "test", "source_row"].to_numpy()
    columns = ["probability_" + name for name in CLASSES]
    verified_models = []
    for row in comparison.to_dict("records"):
        name = row["model"]
        prediction = pd.read_csv(folder / "evaluation" / name / "predictions.csv")
        np.testing.assert_array_equal(prediction.source_row, test_ids)
        class_report = pd.read_csv(folder / "evaluation" / name / "classification_report.csv", index_col=0)
        np.testing.assert_array_equal(class_report.loc[CLASSES, "support"],
                                      np.bincount(prediction.true_class, minlength=len(CLASSES)))
        recalculated = metrics(prediction.true_class, prediction.predicted_class, prediction[columns].to_numpy())
        for key, value in recalculated.items():
            np.testing.assert_allclose(value, row[key], rtol=1e-8, atol=1e-8)
        if name == "Dummy":
            continue
        if name == "TensorFlow":
            from . import neural
            import tensorflow as tf
            model = tf.keras.models.load_model(folder / "models" / "TensorFlow.keras")
            scaler = joblib.load(folder / "models" / "TensorFlow_scaler.joblib")
            probabilities = model(scaler.transform(X_example).astype("float32"), training=False).numpy()
            labels = probabilities.argmax(axis=1)
        else:
            model = joblib.load(folder / "models" / (name + ".joblib"))
            labels = model.predict(X_example)
            probabilities = model.predict_proba(X_example)
        np.testing.assert_array_equal(labels, prediction.predicted_class.head(len(X_example)))
        np.testing.assert_allclose(probabilities, prediction[columns].head(len(X_example)), rtol=1e-5, atol=1e-6)
        verified_models.append(name)
    logs = []
    if "TensorFlow" in verified_models:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        experiments = pd.read_csv(folder / "neural_experiments.csv")
        for name in experiments.experiment:
            path = folder / "tensorboard" / name / "validation"
            accumulator = EventAccumulator(str(path)).Reload()
            tags = accumulator.Tags()["tensors"]
            required = {"epoch_loss", "epoch_accuracy", "epoch_f1_macro"}
            if not required.issubset(tags):
                raise ValueError(f"Missing TensorBoard metrics for {name}: {required - set(tags)}")
            logs.append(name)
    result = {"split_disjoint": True, "metrics_recalculated": True,
              "reloaded_models_verified": verified_models,
              "tensorboard_experiments_verified": logs}
    (folder / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/full"))
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.results), indent=2))


if __name__ == "__main__":
    main()
