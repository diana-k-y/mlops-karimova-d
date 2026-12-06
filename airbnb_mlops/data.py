"""Read a prepared Inside Airbnb snapshot from S3."""

import os
from pathlib import Path

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_s3_csv(bucket: str, key: str) -> pd.DataFrame:
    """Read the S3 response stream directly, including gzip CSV objects."""
    config = Config(
        connect_timeout=10,
        read_timeout=60,
        retries={"total_max_attempts": 3},
    )
    if os.getenv("S3_UNSIGNED", "").lower() == "true":
        config = config.merge(Config(signature_version=UNSIGNED))

    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
        region_name=os.getenv("AWS_DEFAULT_REGION") or None,
        config=config,
    )
    response = client.get_object(Bucket=bucket, Key=key)
    compression = "gzip" if key.lower().endswith(".gz") else None
    with response["Body"] as body:
        return pd.read_csv(
            body,
            compression=compression,
            dtype={"listing_id": "string", "id": "string"},
            low_memory=False,
        )


def load_snapshots() -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load the configured training snapshot and optional separate test snapshot."""
    load_dotenv(PROJECT_ROOT / ".env")
    bucket = os.getenv("S3_BUCKET")
    key = os.getenv("S3_KEY")
    if not bucket or not key:
        raise ValueError("Укажите S3_BUCKET и S3_KEY в окружении или в .env.")

    train = read_s3_csv(bucket, key)
    test_key = os.getenv("S3_TEST_KEY")
    if test_key == key:
        raise ValueError("S3_TEST_KEY должен отличаться от S3_KEY.")
    test = read_s3_csv(bucket, test_key) if test_key else None
    return train, test
