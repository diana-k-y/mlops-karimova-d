"""Fit the price pipeline and evaluate it on held-out data."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from airbnb_mlops.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_dataset

SEED = 42


def split_dataset(
    train_data: pd.DataFrame, test_data: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X, y = prepare_dataset(train_data)
    if len(X) < 10:
        raise ValueError("Для обучения нужно минимум 10 строк с корректной ценой.")

    id_column = next(
        (name for name in ("listing_id", "id") if name in train_data.columns), None
    )
    if test_data is not None:
        X_test, y_test = prepare_dataset(test_data)
        if len(X_test) < 2:
            raise ValueError("Тестовая выгрузка должна содержать минимум две корректные цены.")
        if id_column and id_column in test_data.columns:
            train_ids = train_data.loc[X.index, id_column].dropna()
            test_ids = test_data.loc[X_test.index, id_column].dropna()
            if not set(train_ids.astype(str)).isdisjoint(test_ids.astype(str)):
                raise ValueError("Идентификаторы объявлений в train и test пересекаются.")
        return X, X_test, y, y_test

    if id_column:
        ids = train_data.loc[X.index, id_column]
        if ids.dropna().duplicated().any():
            groups, unique_ids = pd.factorize(ids)
            missing = groups == -1
            groups[missing] = range(len(unique_ids), len(unique_ids) + missing.sum())
            if len(unique_ids) + missing.sum() < 2:
                raise ValueError("Для группового разбиения нужно минимум два объявления.")
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
            train_idx, test_idx = next(splitter.split(X, y, groups=groups))
            if min(len(train_idx), len(test_idx)) < 2:
                raise ValueError("Групповое разбиение оставило слишком мало строк.")
            return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

    return train_test_split(X, y, test_size=0.2, random_state=SEED)


def build_pipeline() -> Pipeline:
    categories = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numbers", SimpleImputer(strategy="median", keep_empty_features=True), NUMERIC_FEATURES),
            ("categories", categories, CATEGORICAL_FEATURES),
        ]
    )
    model = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, random_state=SEED, n_jobs=2
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def regression_metrics(y_true: pd.Series, predictions) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(root_mean_squared_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
    }
