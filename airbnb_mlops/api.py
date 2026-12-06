"""Serve price predictions from a fitted pipeline."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from airbnb_mlops.artifacts import load_pipeline
from airbnb_mlops.features import FEATURES, prepare_features


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    accommodates: int = Field(ge=1)
    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: int | None = Field(default=None, ge=0)
    beds: int | None = Field(default=None, ge=0)
    minimum_nights: int | None = Field(default=None, ge=1)
    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    room_type: str = Field(min_length=1)
    property_type: str | None = None
    neighbourhood_cleansed: str | None = None


class Prediction(BaseModel):
    predicted_price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    pipeline = load_pipeline(path)
    if list(pipeline.feature_names_in_) != FEATURES:
        raise ValueError("Признаки модели не совпадают со схемой API.")
    app.state.pipeline = pipeline
    yield


app = FastAPI(title="Inside Airbnb London", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing, request: Request) -> Prediction:
    features = prepare_features(pd.DataFrame([listing.model_dump()]))
    value = request.app.state.pipeline.predict(features)[0]
    return Prediction(predicted_price=round(float(value), 2))
