"""Проверки протокола оценки: утечки, метрики, допустимость преобразований."""
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from steel_lab.data import make_split, FEATURES
from steel_lab.evaluation import metrics
from steel_lab.models import model_spaces
from steel_lab.predict import validate_input


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        generator = np.random.default_rng(42)
        self.X = pd.DataFrame(generator.normal(size=(350, 27)), columns=FEATURES)
        self.y = pd.Series(np.repeat(np.arange(7), 50), name="class")

    def test_stratified_disjoint_reproducible_split(self):
        first = make_split(self.X, self.y)
        second = make_split(self.X, self.y)
        parts = [set(getattr(first, "X_" + p).index) for p in ("train", "validation", "test")]
        self.assertFalse(parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
        self.assertEqual(set.union(*parts), set(self.X.index))
        self.assertEqual(first.X_test.index.tolist(), second.X_test.index.tolist())
        self.assertEqual(first.y_test.value_counts().tolist(), [10] * 7)

    def test_perfect_and_invalid_probabilities(self):
        y = pd.Series(np.tile(np.arange(7), 3))
        self.assertTrue(all(value == 1 for value in metrics(y, y, np.eye(7)[y]).values()))
        with self.assertRaises(ValueError):
            metrics(y, y, np.ones((len(y), 7)))

    def test_naive_bayes_representation_is_valid_outside_training_range(self):
        for name in ("MultinomialNB", "ComplementNB"):
            model, _ = model_spaces()[name]
            model.fit(self.X, self.y)
            extreme = self.X.iloc[:2].copy()
            extreme.iloc[0, :] = -1e9
            extreme.iloc[1, :] = 1e9
            transformed = model.named_steps["scale"].transform(extreme)
            self.assertTrue((transformed >= 0).all() and (transformed <= 1).all())
            self.assertTrue(np.isfinite(model.predict_proba(extreme)).all())

    def test_preprocessing_fits_training_rows_only(self):
        model, _ = model_spaces()["GaussianNB"]
        split = make_split(self.X, self.y)
        model.fit(split.X_train, split.y_train)
        np.testing.assert_allclose(model.named_steps["scale"].mean_, split.X_train.mean())
        before = model.named_steps["scale"].mean_.copy()
        model.predict(split.X_test * 1000)
        np.testing.assert_array_equal(before, model.named_steps["scale"].mean_)

    def test_input_order_restored_and_target_rejected(self):
        reordered = validate_input(self.X.loc[:, FEATURES[::-1]])
        self.assertEqual(reordered.columns.tolist(), FEATURES)
        with self.assertRaises(ValueError):
            validate_input(self.X.assign(Pastry=0))


if __name__ == "__main__":
    unittest.main()
