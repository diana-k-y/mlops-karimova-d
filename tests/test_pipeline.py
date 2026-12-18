import numpy as np

from airbnb_mlops.artifacts import load_pipeline, save_pipeline
from airbnb_mlops.features import NUMERIC_FEATURES


def test_pipeline_transforms_missing_and_unknown_features(fitted_pipeline, sample_features):
    sample = sample_features.iloc[:3].copy()
    sample["bedrooms"] = [np.nan, 100.0, np.nan]
    sample["room_type"] = "New room type"
    preprocess = fitted_pipeline.named_steps["preprocess"]
    transformed = preprocess.transform(sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    bedroom_index = NUMERIC_FEATURES.index("bedrooms")
    median = sample_features["bedrooms"].median()
    np.testing.assert_array_equal(transformed[:, bedroom_index], [median, 100.0, median])
    predictions = fitted_pipeline.predict(sample)
    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()


def test_pickle_round_trip(tmp_path, fitted_pipeline, sample_features):
    path = tmp_path / "model" / "model.pkl"
    save_pipeline(fitted_pipeline, path)
    restored = load_pipeline(path)
    np.testing.assert_array_equal(
        restored.predict(sample_features),
        fitted_pipeline.predict(sample_features),
    )
