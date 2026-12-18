import pandas as pd
import pytest

from airbnb_mlops.features import prepare_dataset
from airbnb_mlops.model import build_pipeline


@pytest.fixture
def listings():
    records = []
    for index in range(24):
        guests = 1 + index % 4
        records.append({
            "listing_id": f"{index:03d}",
            "accommodates": guests,
            "bathrooms": 1.0,
            "bedrooms": None if index % 5 == 0 else guests,
            "beds": guests,
            "minimum_nights": 2,
            "latitude": 51.50 + index / 1000,
            "longitude": -0.13,
            "room_type": "Entire home/apt" if guests > 1 else "Private room",
            "property_type": "Entire rental unit",
            "neighbourhood_cleansed": "Westminster",
            "price": f"£{60 + 30 * guests + index}.00",
        })
    return pd.DataFrame(records)


@pytest.fixture
def sample_features(listings):
    return prepare_dataset(listings)[0]


@pytest.fixture
def fitted_pipeline(listings):
    features, targets = prepare_dataset(listings)
    pipeline = build_pipeline().set_params(model__n_estimators=5, model__n_jobs=1)
    return pipeline.fit(features, targets)
