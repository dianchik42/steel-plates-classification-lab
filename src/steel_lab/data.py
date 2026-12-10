"""Загрузка UCI, проверка меток и воспроизводимое разбиение без утечки данных.

Источник: Buscema, Terzi, Tastle (2010), Steel Plates Faults, UCI.
DOI: https://doi.org/10.24432/C5J88N. Данные распространяются под CC BY 4.0.
Каждая строка описывает дефект, а не исправную/неисправную пластину:
задача состоит именно в определении ТИПА уже обнаруженного дефекта.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/198/steel+plates+faults"
EXPECTED_SHA256 = "08994f5b0185a8e6cc22afe9910fd36834990fb1ca30852ed79012a832fbff55"
FEATURES = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Pixels_Areas",
    "X_Perimeter", "Y_Perimeter", "Sum_of_Luminosity", "Minimum_of_Luminosity",
    "Maximum_of_Luminosity", "Length_of_Conveyer", "TypeOfSteel_A300",
    "TypeOfSteel_A400", "Steel_Plate_Thickness", "Edges_Index", "Empty_Index",
    "Square_Index", "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index",
    "Outside_Global_Index", "LogOfAreas", "Log_X_Index", "Log_Y_Index",
    "Orientation_Index", "Luminosity_Index", "SigmoidOfAreas",
]
# K_Scatch — написание в оригинальном наборе UCI, сохранено для совместимости.
CLASSES = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]


@dataclass
class Split:
    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series

    def development(self):
        """Train + validation для итогового переобучения после выбора параметров."""
        return (pd.concat([self.X_train, self.X_validation]),
                pd.concat([self.y_train, self.y_validation]))


def load_data(cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = cache_dir / "Faults.NNA"
    names = cache_dir / "Faults27x7_var"
    if not raw.exists() or not names.exists():
        with urlopen(DATA_URL, timeout=60) as response:
            archive = response.read()
        # Читаем только два конкретных файла; не распаковываем произвольные пути ZIP.
        with ZipFile(BytesIO(archive)) as zipped:
            raw.write_bytes(zipped.read("Faults.NNA"))
            names.write_bytes(zipped.read("Faults27x7_var"))
    raw_hash = sha256(raw.read_bytes()).hexdigest()
    if raw_hash != EXPECTED_SHA256:
        raise ValueError("Контрольная сумма Faults.NNA изменилась: проверьте источник данных")
    columns = names.read_text(encoding="utf-8-sig").split()
    if columns != FEATURES + CLASSES:
        raise ValueError("Схема UCI отличается от ожидаемых 27 признаков и 7 меток")
    frame = pd.read_csv(raw, sep=r"\s+", header=None)
    if frame.shape[1] != 34 or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Некорректная размерность, пропуски или бесконечные значения")
    frame.columns = columns
    target_columns = frame[CLASSES]
    if not target_columns.isin([0, 1]).all().all() or not target_columns.sum(axis=1).eq(1).all():
        raise ValueError("У каждой строки должен быть ровно один из семи дефектов")
    original_rows = len(frame)
    exact_duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().copy()
    # Одинаковые X с разными ответами нельзя молча распределять между train и test.
    if frame.duplicated(subset=FEATURES).any():
        raise ValueError("Обнаружены одинаковые признаки с противоречивыми метками")
    X = frame[FEATURES].astype(float)
    y = pd.Series(frame[CLASSES].to_numpy().argmax(axis=1), index=frame.index, name="class")
    audit = {
        "source": SOURCE_URL, "doi": "10.24432/C5J88N", "license": "CC BY 4.0",
        "raw_sha256": raw_hash,
        "original_rows": original_rows, "rows_after_deduplication": len(X),
        "exact_duplicates_removed": exact_duplicates, "missing_values": 0,
        "features": FEATURES, "classes": CLASSES,
        "class_counts": {name: int((y == i).sum()) for i, name in enumerate(CLASSES)},
        "limitation": "No plate/coil/group identifiers are supplied; independence by plate cannot be verified.",
    }
    return X, y, audit


def make_split(X, y, seed: int = 42) -> Split:
    """60% train, 20% validation, 20% test, с сохранением долей классов.

    CV для sklearn использует только train. Validation выбирает конфигурацию сети.
    Затем выбранные модели переобучаются на train+validation. Test используется
    только для финальной таблицы; по нему не выбираются параметры или победитель.
    """
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=seed)
    return Split(X_train, X_val, X_test, y_train, y_val, y_test)


def save_split(split: Split, output: Path, seed: int):
    rows = []
    for part in ("train", "validation", "test"):
        y = getattr(split, "y_" + part)
        rows.extend({"source_row": int(index), "split": part,
                     "class_id": int(label), "class_name": CLASSES[int(label)]}
                    for index, label in y.items())
    pd.DataFrame(rows).to_csv(output / "split.csv", index=False)
    (output / "split_config.json").write_text(json.dumps({
        "seed": seed, "train_fraction": 0.6, "validation_fraction": 0.2,
        "test_fraction": 0.2, "stratified": True}, indent=2), encoding="utf-8")
