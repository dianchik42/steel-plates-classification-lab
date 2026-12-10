"""TensorFlow: управляемые эксперименты, TensorBoard и итоговое переобучение.

Архитектура: 27 входов -> Dense-слои -> Dense(7, softmax).
Скрытые слои по умолчанию: 64 и 32 нейрона с ReLU. Softmax дает вероятности
семи взаимоисключающих классов. Потери sparse_categorical_crossentropy принимают
целочисленные метки 0..6. Оптимизатор Adam обновляет веса по градиентам.

Меняем по одному параметру относительно baseline, seed и разбиение одинаковые.
Каждый эксперимент обучается ровно указанное число эпох; ранняя остановка не
маскирует исследование количества эпох. По validation macro F1 выбираем одну
конфигурацию, затем обучаем ее с нуля на train+validation на то же число эпох.
На test оценивается только эта сеть. Гарантий ее превосходства над sklearn нет.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from .data import CLASSES
from .evaluation import metrics, evaluate
from .plots import plot_history


def experiment_configs(path: Path, quick=False):
    settings = json.loads(path.read_text(encoding="utf-8"))
    baseline = settings["baseline"]
    configurations = [("baseline", "baseline", "baseline", baseline.copy())]
    for parameter, values in settings["variations"].items():
        for index, value in enumerate(values):
            config = {**baseline, parameter: value}
            configurations.append((f"{parameter}_{index + 1}", parameter, value, config))
    if quick:
        configurations = configurations[:2]
        configurations = [(name, parameter, value, {**config, "epochs": 2})
                          for name, parameter, value, config in configurations]
    return configurations


def build_model(config, seed, feature_count=27):
    import tensorflow as tf
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(feature_count,))])
    for units in config["hidden_layers"]:
        model.add(tf.keras.layers.Dense(units, activation=config["activation"]))
        if config["dropout"] > 0:
            model.add(tf.keras.layers.Dropout(config["dropout"]))
    model.add(tf.keras.layers.Dense(len(CLASSES), activation="softmax"))
    model.compile(optimizer=tf.keras.optimizers.Adam(config["learning_rate"]),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def make_dataset(X, y, batch_size, seed, training):
    import tensorflow as tf
    data = tf.data.Dataset.from_tensor_slices((
        np.asarray(X, dtype="float32"), np.asarray(y, dtype="int32")))
    if training:
        data = data.shuffle(len(y), seed=seed, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    options.experimental_deterministic = True
    return data.batch(batch_size).with_options(options).prefetch(1)


def class_weights(y, enabled):
    if not enabled:
        return None
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=np.asarray(y))
    return dict(enumerate(weights))


def run_neural(split, output: Path, config_path: Path, seed=42, quick=False):
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass  # Повторный запуск в уже инициализированном notebook kernel.
    tf.config.experimental.enable_op_determinism()
    scaler = StandardScaler().fit(split.X_train)
    X_train = scaler.transform(split.X_train).astype("float32")
    X_val = scaler.transform(split.X_validation).astype("float32")
    rows, histories = [], {}
    configs = experiment_configs(config_path, quick)
    configs_by_name = {name: config for name, _, _, config in configs}
    log_root = output / "tensorboard"
    log_root.mkdir(parents=True, exist_ok=True)
    from tensorboard.plugins.hparams import api as hp
    experiment_writer = tf.summary.create_file_writer(str(log_root))
    hparam_domains = {}
    for key in configs[0][3]:
        values = [json.dumps(config[key]) if isinstance(config[key], list) else config[key]
                  for _, _, _, config in configs]
        hparam_domains[key] = hp.HParam(key, hp.Discrete(sorted(set(values), key=str)))
    with experiment_writer.as_default():
        hp.hparams_config(hparams=list(hparam_domains.values()), metrics=[
            hp.Metric("validation/accuracy", display_name="Validation accuracy"),
            hp.Metric("validation/f1_macro", display_name="Validation macro F1"),
            hp.Metric("validation/roc_auc_ovr_macro", display_name="Validation ROC-AUC"),
        ])
    experiment_writer.flush()
    experiment_writer.close()
    for name, changed, value, config in configs:
        started = perf_counter()
        print(f"[TensorFlow] {name}: {config}", flush=True)
        folder = output / "neural" / name
        folder.mkdir(parents=True, exist_ok=True)
        model = build_model(config, seed)
        (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        with (folder / "architecture.txt").open("w", encoding="utf-8") as file:
            model.summary(print_fn=lambda line, **kwargs: file.write(line + "\n"))

        class ValidationMetrics(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                probabilities = self.model(X_val, training=False).numpy()
                logs["val_f1_macro"] = f1_score(split.y_validation,
                    probabilities.argmax(axis=1), average="macro", zero_division=0)
                logs["val_roc_auc_ovr_macro"] = roc_auc_score(split.y_validation,
                    probabilities, multi_class="ovr", average="macro")
                if epoch == 0 or (epoch + 1) % 20 == 0:
                    print(f"  {name}: epoch {epoch + 1}/{config['epochs']}, "
                          f"val macro F1={logs['val_f1_macro']:.4f}", flush=True)

        history = model.fit(
            make_dataset(X_train, split.y_train, config["batch_size"], seed, True),
            validation_data=make_dataset(X_val, split.y_validation,
                config["batch_size"], seed, False),
            epochs=config["epochs"], verbose=0, shuffle=False,
            class_weight=class_weights(split.y_train, config["balanced_classes"]),
            callbacks=[ValidationMetrics(), tf.keras.callbacks.TensorBoard(
                log_dir=str(log_root / name), histogram_freq=1,
                write_graph=True, profile_batch=0),
                tf.keras.callbacks.CSVLogger(str(folder / "history.csv"))])
        histories[name] = history.history
        plot_history(history.history, folder)
        probabilities = model(X_val, training=False).numpy()
        row = {"experiment": name, "changed_parameter": changed,
               "changed_value": json.dumps(value), **config,
               **metrics(split.y_validation, probabilities.argmax(axis=1), probabilities),
               "validation_loss": float(history.history["val_loss"][-1]),
               "training_seconds": perf_counter() - started}
        # Отдельная вкладка HParams позволяет сравнивать конфигурации в TensorBoard.
        hparams_writer = tf.summary.create_file_writer(str(log_root / name / "hparams"))
        with hparams_writer.as_default():
            hp.hparams({key: json.dumps(val) if isinstance(val, list) else val
                        for key, val in config.items()})
            for metric in ("accuracy", "f1_macro", "roc_auc_ovr_macro"):
                tf.summary.scalar("validation/" + metric, row[metric], step=config["epochs"])
        hparams_writer.flush()
        hparams_writer.close()
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / "neural_experiments.csv", index=False)
    # Детерминированное разрешение равенств: macro F1, затем loss, затем имя.
    best = sorted(rows, key=lambda row: (-row["f1_macro"], row["validation_loss"], row["experiment"]))[0]
    best_config = configs_by_name[best["experiment"]]
    selection = {"experiment": best["experiment"], "config": best_config,
                 "validation_f1_macro": best["f1_macro"],
                 "selection_basis": "validation macro F1, then validation loss",
                 "test_used_for_selection": False}
    (output / "neural_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    _plot_experiments(pd.DataFrame(rows), output)
    X_dev, y_dev = split.development()
    final_scaler = StandardScaler().fit(X_dev)
    X_dev_scaled = final_scaler.transform(X_dev).astype("float32")
    print(f"[TensorFlow] Final refit: {best['experiment']}", flush=True)
    final_model = build_model(best_config, seed)
    final_history = final_model.fit(make_dataset(X_dev_scaled, y_dev,
        best_config["batch_size"], seed, True), epochs=best_config["epochs"], verbose=0, shuffle=False,
        class_weight=class_weights(y_dev, best_config["balanced_classes"]),
        callbacks=[tf.keras.callbacks.TensorBoard(log_dir=str(log_root / "final_refit"),
            histogram_freq=1, profile_batch=0)])
    models = output / "models"
    models.mkdir(exist_ok=True)
    final_model.save(models / "TensorFlow.keras")
    joblib.dump(final_scaler, models / "TensorFlow_scaler.joblib")
    pd.DataFrame(final_history.history).to_csv(output / "neural_final_history.csv", index=False)
    probabilities = final_model(final_scaler.transform(split.X_test).astype("float32"),
                                training=False).numpy()
    result = evaluate("TensorFlow", None, split.X_test, split.y_test, output,
                      probabilities=probabilities, predictions=probabilities.argmax(axis=1))
    pd.DataFrame([result]).to_csv(output / "neural_metrics.csv", index=False)
    return result


def _plot_experiments(table, output):
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.bar(table["experiment"], table["f1_macro"], color="#277da8")
    axis.set(ylabel="Validation macro F1", ylim=(0, 1),
             title="Neural network experiments — one parameter changed from baseline")
    axis.tick_params(axis="x", rotation=50)
    fig.tight_layout()
    fig.savefig(output / "figures" / "neural_experiments.png")
    plt.close(fig)
