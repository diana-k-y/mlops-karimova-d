import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from airbnb_mlops.api import Listing, app
from airbnb_mlops.artifacts import save_pipeline
from airbnb_mlops.features import prepare_features


def test_predict_json_contract(monkeypatch, tmp_path, fitted_pipeline):
    model_path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    request_path = Path(__file__).resolve().parents[1] / "request.json"
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    predictions = fitted_pipeline.predict(
        prepare_features(pd.DataFrame([Listing.model_validate(payload).model_dump()]))
    )

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        rejected = client.post("/predict", json={**payload, "accommodates": "2"})

    assert response.status_code == 200
    assert response.json() == {"predicted_price": round(float(predictions[0]), 2)}
    assert rejected.status_code == 422
