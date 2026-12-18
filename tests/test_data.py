import gzip
from io import BytesIO

import boto3
import pandas as pd
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber

from airbnb_mlops import data
from airbnb_mlops.features import FEATURES, prepare_dataset


@pytest.mark.parametrize("key", ["data.csv", "data.csv.gz"])
def test_read_s3_and_prepare_dataset(monkeypatch, listings, key):
    sample = listings.head(3).copy()
    sample.loc[0, "price"] = "£1,250.50"
    sample.loc[0, "room_type"] = " Private room "
    sample.loc[1, "price"] = "invalid"
    sample["minimum_nights"] = sample["minimum_nights"].astype(str)
    content = sample.to_csv(index=False).encode("utf-8")
    if key.endswith(".gz"):
        content = gzip.compress(content)
    client = boto3.client(
        "s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test"
    )
    monkeypatch.setattr(data.boto3, "client", lambda *args, **kwargs: client)

    with Stubber(client) as stub:
        stub.add_response(
            "get_object",
            {"Body": StreamingBody(BytesIO(content), len(content))},
            {"Bucket": "test-bucket", "Key": key},
        )
        loaded = data.read_s3_csv("test-bucket", key)
        stub.assert_no_pending_responses()

    assert loaded["listing_id"].tolist() == ["000", "001", "002"]
    features, targets = prepare_dataset(loaded)
    assert features.columns.tolist() == FEATURES
    assert targets.index.tolist() == [0, 2]
    assert targets.iloc[0] == 1250.50
    assert features.loc[0, "room_type"] == "Private room"
    assert pd.isna(features.loc[0, "bedrooms"])
    assert features.loc[2, "minimum_nights"] == 2
