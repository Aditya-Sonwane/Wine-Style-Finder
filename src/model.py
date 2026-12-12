from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "wine_chemistry.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
MODEL_VERSION = 1   # bump when training changes, so old saved models are rebuilt

FEATURES = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
            "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol"]
K_RANGE = range(3, 7)   # K=2 only separates red from white, which is already known


def load_data(path=DATA_PATH):
    """5,320 distinct red and white Vinho Verde wines. Quality and type are not used for clustering."""
    return pd.read_csv(path).drop_duplicates().reset_index(drop=True)


def build_model(k):
    """Standardise, then K-Means. K-Means uses distances, so every measurement needs the same scale."""
    return Pipeline([("scale", StandardScaler()),
                     ("kmeans", KMeans(k, init="k-means++", n_init=10, random_state=42))])


def transform(model, X):
    """Scaled measurements and the distance from each to every group centre."""
    Z = model.named_steps["scale"].transform(X[FEATURES])
    return Z, model.named_steps["kmeans"].transform(Z)


def assign(model, values):
    """Returns (group, distances to every group centre) for one wine."""
    _, d = transform(model, pd.DataFrame([values]))
    return int(d[0].argmin()), d[0]
