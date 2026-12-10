"""Предсказание для новых объектов с сохраненными преобразованиями.

Пример:
    python -m steel_lab.predict --model results/full/models/SVM.joblib \
        --input results/full/example_input.csv --output predictions.csv

Для TensorFlow: --model results/full/models/TensorFlow.keras.
Scaler берется из того же каталога. CSV должен содержать ровно 27 признаков
с исходными именами; порядок столбцов будет восстановлен автоматически.
Модели joblib загружайте только из доверенных источников.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import FEATURES, CLASSES


def validate_input(frame):
    missing = set(FEATURES) - set(frame.columns)
    extra = set(frame.columns) - set(FEATURES)
    if missing or extra or len(frame.columns) != len(FEATURES):
        raise ValueError(f"Invalid columns: missing={sorted(missing)}, extra={sorted(extra)}")
    frame = frame.loc[:, FEATURES].astype(float)
    if len(frame) == 0 or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Input is empty or contains missing/infinite values")
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output file exists; choose a different --output")
    X = validate_input(pd.read_csv(args.input))
    if args.model.suffix == ".keras":
        from .neural import build_model  # Конфигурация TF до импорта библиотеки.
        import tensorflow as tf
        model = tf.keras.models.load_model(args.model)
        scaler = joblib.load(args.model.parent / "TensorFlow_scaler.joblib")
        probabilities = model(scaler.transform(X).astype("float32"), training=False).numpy()
        predictions = probabilities.argmax(axis=1)
    else:
        model = joblib.load(args.model)
        probabilities = model.predict_proba(X)
        predictions = model.predict(X)
    result = pd.DataFrame({"predicted_class_id": predictions,
                           "predicted_class": [CLASSES[int(i)] for i in predictions]})
    for index, name in enumerate(CLASSES):
        result["probability_" + name] = probabilities[:, index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
