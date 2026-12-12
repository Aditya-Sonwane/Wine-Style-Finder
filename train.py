import json
import warnings

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split

from src.model import (FEATURES, K_RANGE, METRICS_PATH, MODEL_PATH, MODEL_VERSION, build_model,
                       load_data, transform)

SEED = 42
MIN_STABILITY = 0.95   # a K whose groups change when 20% of wines are dropped is not trusted
PHRASE = {"fixed acidity": "fixed acidity", "volatile acidity": "volatile acidity",
          "citric acid": "citric acid", "residual sugar": "residual sugar", "chlorides": "chlorides",
          "free sulfur dioxide": "free sulfur dioxide", "total sulfur dioxide": "total sulfur dioxide",
          "density": "density", "pH": "pH", "sulphates": "sulphates", "alcohol": "alcohol"}


def stability(Z, labels, k, runs=10):
    """Re-cluster random 80% subsamples and compare with the full clustering (ARI, 1 = identical)."""
    rng = np.random.RandomState(0)
    out = []
    for _ in range(runs):
        i = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
        km = KMeans(k, n_init=5, random_state=int(rng.randint(1_000_000))).fit(Z[i])
        out.append(adjusted_rand_score(labels, km.predict(Z)))
    return float(np.mean(out))


def describe(centres, df, labels, feature_stats):
    """Name and profile each group from its own data: what sets it apart, and who is in it."""
    groups = []
    for g in range(len(centres)):
        m = labels == g
        z = centres[g]
        order = np.argsort(-np.abs(z))
        traits = [{"feature": FEATURES[j], "direction": "high" if z[j] > 0 else "low", "z": float(z[j])}
                  for j in order[:4] if abs(z[j]) >= 0.5]
        white = float((df.loc[m, "type"] == "white").mean())
        lead = traits[0] if traits else {"direction": "average", "feature": "all measurements"}
        name = (f"{'White' if white >= 0.5 else 'Red'}-style, {lead['direction']} {PHRASE.get(lead['feature'], lead['feature'])}"
                if traits else f"{'White' if white >= 0.5 else 'Red'}-style, near average")
        groups.append({"name": name, "size": int(m.sum()), "share": float(m.mean()),
                       "white_share": white, "mean_quality": float(df.loc[m, "quality"].mean()),
                       "traits": traits})
    return groups


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X = df[FEATURES]
    X_tr, X_te = train_test_split(X, test_size=0.2, random_state=SEED, stratify=df["type"])

    sweep = []
    for k in K_RANGE:
        m = build_model(k).fit(X_tr)
        Z_tr, _ = transform(m, X_tr)
        Z_te, _ = transform(m, X_te)
        lab = m.named_steps["kmeans"].labels_
        sweep.append({"k": k, "silhouette_train": float(silhouette_score(Z_tr, lab)),
                      "silhouette_heldout": float(silhouette_score(Z_te, m.named_steps["kmeans"].predict(Z_te))),
                      "stability": stability(Z_tr, lab, k)})
        print(sweep[-1])

    ok = [r for r in sweep if r["stability"] >= MIN_STABILITY] or sweep
    best = max(ok, key=lambda r: r["silhouette_heldout"])
    k = best["k"]
    print("selected K =", k)

    final = build_model(k).fit(X)
    Z, D = transform(final, X)
    labels = final.named_steps["kmeans"].labels_
    centres = final.named_steps["kmeans"].cluster_centers_
    groups = describe(centres, df, labels, None)
    for g, info in enumerate(groups):
        info["distance_quantiles"] = np.quantile(D[labels == g, g], np.linspace(0, 1, 101)).tolist()
        print(info["name"], info["size"], round(info["white_share"], 2), round(info["mean_quality"], 2))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "version": MODEL_VERSION, "k": k, "sweep": sweep, "selected": best, "rows": len(df),
        "groups": groups,
        "feature_stats": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                              "median": float(X[c].median()), "p01": float(X[c].quantile(.01)),
                              "p99": float(X[c].quantile(.99))} for c in FEATURES}}, indent=2))


if __name__ == "__main__":
    main()
