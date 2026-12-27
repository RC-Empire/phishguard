"""Step 3: Train and compare two URL phishing classifiers.

Models compared on the exact same domain-grouped split:
  1. Logistic Regression (simple linear baseline)
  2. Random Forest (captures combinations of clues)
"""

from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import extract_features

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "urls.csv"
MODEL_PATH = ROOT / "models" / "url_model.joblib"


def get_domain_group(url: str) -> str:
    """Return the last 2 labels of the hostname so related links stay together."""
    raw = url if "://" in url else "http://" + url
    host = (urlparse(raw).hostname or url).lower()
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def evaluate_model(name: str, model, X_test, y_test) -> dict[str, float]:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, probs),
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} URLs from {DATA_PATH}")

    # Convert every URL into our 18 numeric clues
    X = pd.DataFrame([extract_features(u) for u in df["url"]])
    y = df["label"].to_numpy()
    groups = df["url"].map(get_domain_group).to_numpy()

    # Split 80% train / 20% test grouped by domain (prevents domain leakage!)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"Train: {len(X_train)} | Test: {len(X_test)} (grouped by domain)")

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    best_name, best_model, best_f1 = "", None, -1.0

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(name, model, X_test, y_test)
        results.append(metrics)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_name = name
            best_model = model

    print("\nHeld-Out Test Results:")
    results_df = pd.DataFrame(results).set_index("model").round(4)
    print(results_df.to_string())

    # Show which clues the Random Forest relied on most
    rf = models["Random Forest"]
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nFeature importances:")
    print(importances.round(4).to_string())

    # Save the winning model for Step 4 (our web app / API)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "feature_names": list(X.columns)}, MODEL_PATH)
    print(f"\nSaved best model ({best_name}) to {MODEL_PATH}")

    # Extended sanity check: real safe URLs WITH paths/subdomains vs real phishing URLs
    print("\nSanity check (5 safe vs 5 phishing):")
    checks = [
        ("SAFE", "https://github.com/login"),
        ("SAFE", "https://www.google.com/search?q=georgia+tech"),
        ("SAFE", "https://docs.python.org/3/library/"),
        ("SAFE", "https://en.wikipedia.org/wiki/Linear_algebra"),
        ("SAFE", "https://canvas.gatech.edu/courses"),
        ("PHISH", "https://login.38.47.116.64.sslip.io/v3/signin/identifier?continue=https://accounts.google.com/"),
        ("PHISH", "http://jmks4cdrun-ylpxtpli-7r4p8g-jmk80c.pages.dev/"),
        ("PHISH", "https://cb-apple-pay-hackathon-uniswap.vercel.app/portfolio/nfts"),
        ("PHISH", "http://2bl4o9lfpk3ii1.dynv6.net"),
        ("PHISH", "http://paypal-secure-verify-account.com/login"),
    ]
    for expected, u in checks:
        row = pd.DataFrame([extract_features(u)])
        prob = best_model.predict_proba(row)[0, 1]
        verdict = "PHISHING" if prob >= 0.5 else "SAFE"
        mark = "OK" if (verdict == "SAFE") == (expected == "SAFE") else "MISS"
        print(f"  [{mark:4s} | {verdict:8s} | risk={prob*100:5.1f}%] {u}")


if __name__ == "__main__":
    main()
