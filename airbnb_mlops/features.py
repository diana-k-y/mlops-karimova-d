"""Shared schema for training data and prediction requests."""

import numpy as np
import pandas as pd

TARGET = "price"
NUMERIC_FEATURES = [
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
    "latitude",
    "longitude",
]
CATEGORICAL_FEATURES = ["room_type", "property_type", "neighbourhood_cleansed"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise ValueError(f"В таблице отсутствуют признаки: {', '.join(missing)}.")

    features = data.loc[:, FEATURES].copy()
    for column in NUMERIC_FEATURES:
        numeric = pd.to_numeric(features[column], errors="coerce")
        features[column] = numeric.replace([np.inf, -np.inf], np.nan)
    for column in CATEGORICAL_FEATURES:
        text = features[column].astype("string").str.strip().replace("", pd.NA)
        features[column] = text.astype(object).where(text.notna(), np.nan)
    return features


def prepare_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET not in data.columns:
        raise ValueError(f"В таблице отсутствует целевая колонка {TARGET}.")

    price_text = data[TARGET].astype("string").str.replace(r"[£$€,\s]", "", regex=True)
    prices = pd.to_numeric(price_text, errors="coerce").astype(float)
    valid = np.isfinite(prices) & prices.gt(0)
    return prepare_features(data.loc[valid]), prices.loc[valid].rename(TARGET)
