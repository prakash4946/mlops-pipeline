"""Run the full pipeline: python3 train.py [--config config.json]

Writes artifacts/registry.json + model artifact, and results.json.
Exit code is non-zero if quality gates reject the model (CI-friendly).
"""
import argparse
import json
import sys
from pathlib import Path

from src.config import PipelineConfig
from src.pipeline import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--artifacts", default="artifacts")
    args = parser.parse_args()

    config = PipelineConfig.from_json(args.config)
    result = run_pipeline(config, args.artifacts)
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")

    for stage, report in result["stages"].items():
        print(f"[{stage}] {json.dumps(report)[:220]}")
    print(f"run_id={result['run_id']} status={result['status']} metrics={result['metrics']}")
    return 0 if result["status"] == "registered" else 1


if __name__ == "__main__":
    sys.exit(main())
