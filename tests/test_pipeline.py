import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.config import PipelineConfig
from src.data import data_hash, generate_dataset, validate_dataset
from src.model import LogisticRegression, auc
from src.pipeline import build_features, run_pipeline
from src.registry import ModelRegistry

# Same gates as production config; enough samples that gate outcomes are
# not decided by small-sample noise (600 samples gave accuracy 0.7467 < 0.75).
SMALL = PipelineConfig(n_samples=1600, epochs=300)


class TestPipeline(unittest.TestCase):
    def test_validation_rejects_nan_and_bad_labels(self):
        X, y = generate_dataset(100, 8, seed=1)
        X[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_dataset(X, y, 8)
        X, y = generate_dataset(100, 8, seed=1)
        with self.assertRaises(ValueError):
            validate_dataset(X, np.full(100, 3), 8)

    def test_data_hash_is_deterministic_and_sensitive(self):
        X, y = generate_dataset(50, 8, seed=2)
        X2, y2 = generate_dataset(50, 8, seed=2)
        self.assertEqual(data_hash(X, y), data_hash(X2, y2))
        X2[0, 0] += 1
        self.assertNotEqual(data_hash(X, y), data_hash(X2, y2))

    def test_features_use_train_statistics_only(self):
        X_train = np.zeros((10, 8))
        X_test = np.full((5, 8), 100.0)
        F_train, F_test, mean, _ = build_features(X_train, X_test)
        self.assertTrue(np.allclose(mean, 0))
        self.assertGreater(F_test[0, 0], 10)  # test not re-centred on itself

    def test_auc_known_values(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)

    def test_model_learns(self):
        X, y = generate_dataset(800, 8, seed=3)
        model = LogisticRegression(epochs=200).fit(X, y)
        self.assertLess(model.loss_history[-1], model.loss_history[0])
        self.assertGreater((model.predict(X) == y).mean(), 0.7)

    def test_pipeline_registers_and_versions_increment(self):
        with tempfile.TemporaryDirectory() as tmp:
            r1 = run_pipeline(SMALL, tmp)
            r2 = run_pipeline(SMALL, tmp)
            self.assertEqual(r1["status"], "registered")
            self.assertEqual(r1["run_id"], r2["run_id"])  # same data+config
            registry = ModelRegistry(Path(tmp) / "registry.json")
            versions = [e["version"] for e in registry.list("churn-logistic")]
            self.assertEqual(versions, [1, 2])
            self.assertTrue(Path(registry.latest("churn-logistic")["artifact"]).exists())

    def test_quality_gates_block_registration(self):
        impossible = replace(SMALL, min_accuracy=0.999)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(impossible, tmp)
            self.assertEqual(result["status"], "rejected_by_gates")
            self.assertFalse(result["stages"]["register"]["registered"])
            self.assertEqual(ModelRegistry(Path(tmp) / "registry.json").list(), [])

    def test_config_rejects_unknown_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text('{"nope": 1}')
            with self.assertRaises(ValueError):
                PipelineConfig.from_json(bad)


if __name__ == "__main__":
    unittest.main()
