"""Batch entry point for reading S3 data, training, and publishing a model."""

import json
import os
from pathlib import Path

from airbnb_mlops.artifacts import save_pipeline
from airbnb_mlops.data import load_snapshots
from airbnb_mlops.model import build_pipeline, regression_metrics, split_dataset


def main() -> None:
    train_data, test_data = load_snapshots()
    X_train, X_test, y_train, y_test = split_dataset(train_data, test_data)
    pipeline = build_pipeline().fit(X_train, y_train)
    report = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        **regression_metrics(y_test, pipeline.predict(X_test)),
    }

    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    save_pipeline(pipeline, model_path)
    report_json = json.dumps(report, indent=2)
    model_path.with_name("metrics.json").write_text(report_json + "\n", encoding="utf-8")
    print(report_json)
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()
