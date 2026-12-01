"""Character 3-gram features + MLP regressor mapping a name to (lat, lng)."""

import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "dreamcity.joblib"
EARTH_RADIUS_KM = 6371.0


def normalize(name: str) -> str:
    """Lowercase and drop brackets/hyphens, as in the original 2017 preprocessing."""
    return re.sub(r"[()\-]", "", name.lower())


def build_pipeline(
    hidden: int = 100, max_iter: int = 5000, seed: int = 42, verbose: bool = False
) -> Pipeline:
    """Deliberately overfitting setup: the net should memorise every real place,
    so that a made-up name lands where similar-sounding real names are."""
    # char_wb pads every word with spaces, i.e. the old '$' word-boundary marker.
    vectorizer = CountVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 3),
        binary=True,
        preprocessor=normalize,
    )
    mlp = MLPRegressor(
        hidden_layer_sizes=(hidden,),
        activation="logistic",
        solver="adam",
        alpha=0.0,  # no regularisation, overfitting is the point
        max_iter=max_iter,
        tol=1e-7,
        n_iter_no_change=100,
        early_stopping=False,
        random_state=seed,
        verbose=verbose,
    )
    # Standardising lat/lng makes the regression target well-conditioned.
    regressor = TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
    return Pipeline([("ngrams", vectorizer), ("mlp", regressor)])


def haversine_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Great-circle distance between rows of (lat, lng) arrays, in km."""
    lat1, lng1 = np.radians(a[:, 0]), np.radians(a[:, 1])
    lat2, lng2 = np.radians(b[:, 0]), np.radians(b[:, 1])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h))


def save(model: Pipeline, path: Path = DEFAULT_MODEL) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load(path: Path = DEFAULT_MODEL) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `dreamcity train` first.")
    return joblib.load(path)
