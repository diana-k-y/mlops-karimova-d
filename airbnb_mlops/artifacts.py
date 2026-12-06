"""Store and load the complete fitted price pipeline."""

import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    check_is_fitted(pipeline)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp_path = Path(temp_dir) / path.name
        with temp_path.open("wb") as file:
            pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(path)


def load_pipeline(path: Path) -> Pipeline:
    """Load a trusted artifact created by this project's training code."""
    with path.open("rb") as file:
        pipeline = pickle.load(file)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("В артефакте должен храниться sklearn Pipeline.")
    check_is_fitted(pipeline)
    return pipeline
