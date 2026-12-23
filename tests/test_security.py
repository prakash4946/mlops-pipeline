import json
import tempfile
import unittest
from pathlib import Path

from src.config import PipelineConfig


class TestConfigSecurity(unittest.TestCase):
    def test_rejects_path_traversal_model_names(self):
        for bad in ("../evil", "..\\evil", "a/b", "/abs", ".hidden",
                    "-flag", "a..b", "a b", "", "x" * 129):
            with self.subTest(model_name=bad):
                with self.assertRaises(ValueError):
                    PipelineConfig(model_name=bad)

    def test_accepts_normal_model_names(self):
        for good in ("churn-logistic", "model_v2.1", "A1"):
            self.assertEqual(PipelineConfig(model_name=good).model_name, good)

    def test_rejects_oversized_and_out_of_bounds_values(self):
        bad_kwargs = [
            {"n_samples": 10**9}, {"n_samples": 0}, {"n_samples": "2000"},
            {"n_samples": True}, {"n_features": 100000}, {"n_features": 1},
            {"epochs": 10**9}, {"epochs": 0}, {"seed": -1},
            {"test_fraction": 0}, {"test_fraction": 1.0},
            {"test_fraction": float("nan")},
            {"learning_rate": 0}, {"learning_rate": float("inf")},
            {"l2": -1}, {"min_accuracy": 1.5}, {"min_auc": -0.1},
            {"max_log_loss": -1},
            {"n_samples": 200_000, "n_features": 256},  # cell cap
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    PipelineConfig(**kwargs)

    def test_from_json_rejects_traversal_and_non_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            for payload in ('{"model_name": "../evil"}', '["x"]'):
                p = Path(tmp) / "c.json"
                p.write_text(payload)
                with self.assertRaises(ValueError):
                    PipelineConfig.from_json(p)

    def test_default_config_still_valid(self):
        cfg = PipelineConfig()
        self.assertEqual(json.loads(json.dumps(cfg.to_dict()))["model_name"],
                         "churn-logistic")


if __name__ == "__main__":
    unittest.main()
