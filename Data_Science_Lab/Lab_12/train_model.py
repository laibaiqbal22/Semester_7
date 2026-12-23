"""Train and compare models for hourly bike-rental planning. Run: python train_model.py"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (confusion_matrix, fbeta_score, mean_absolute_error,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
CUTOFF = 100          # scenario assumption: 100 bicycles available per hour
SEED = 42
CATEGORICAL = ["hour", "weekday", "month", "weather"]
NUMERIC = ["temp_c", "humidity_pct"]
BINARY = ["holiday"]
FEATURES = CATEGORICAL + NUMERIC + BINARY


def load_data():
    df = pd.read_csv(ROOT / "data" / "hour.csv")
    df.info()
    print("\nMissing values:\n", df.isna().sum())
    print("\nDuplicated rows:", df.duplicated().sum())
    content = [c for c in df.columns if c != "instant"]
    print("Duplicated rows ignoring the ID:", df.duplicated(subset=content).sum())
    print("Humidity == 0 rows:", (df["hum"] == 0).sum())
    print("casual + registered == cnt:", (df.casual + df.registered == df.cnt).all())
    before = len(df)
    df = df.drop_duplicates(subset=content)
    # Cleaning decision: 0% humidity is physically implausible, so treat it as
    # missing. The row is kept; the pipeline imputes it from training rows only.
    df["hum"] = df["hum"].mask(df["hum"] == 0)
    print(f"Rows before cleaning: {before}, after: {len(df)}")

    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
    df["hour"], df["month"], df["weather"] = df["hr"], df["mnth"], df["weathersit"]
    df["temp_c"] = df["temp"] * 47 - 8      # undo UCI min-max scaling
    df["humidity_pct"] = df["hum"] * 100
    return df


def make_pipeline(model):
    preprocess = ColumnTransformer([
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("binary", SimpleImputer(strategy="most_frequent"), BINARY),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def main():
    df = load_data()
    X, y = df[FEATURES], df["cnt"]
    label = (y >= CUTOFF).astype(int)

    # Time-ordered 60 / 20 / 20 split: the website forecasts the future.
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    parts = {"train": slice(0, a), "validation": slice(a, b), "test": slice(b, len(df))}
    for name, s in parts.items():
        d = df.iloc[s]
        print(f"{name:10} rows={len(d):5} {d.dteday.iloc[0]} to {d.dteday.iloc[-1]} "
              f"classes={label.iloc[s].value_counts().sort_index().to_dict()}")
        assert label.iloc[s].nunique() == 2
    tr, va, te = parts.values()

    print("\nTraining rows, rentals by hour:")
    print(df.iloc[tr].groupby("hour")["cnt"].agg(["mean", "median"]).round(1).to_string())
    print(df.iloc[tr].assign(alert=label.iloc[tr]).groupby("holiday")["alert"].mean())

    regressor = make_pipeline(LinearRegression()).fit(X.iloc[tr], y.iloc[tr])
    median = y.iloc[tr].median()
    print(f"\nValidation MAE: linear={mean_absolute_error(y.iloc[va], regressor.predict(X.iloc[va])):.1f}"
          f"  median baseline ({median:.0f})={mean_absolute_error(y.iloc[va], [median] * (b - a)):.1f}")

    # Primary metric, fixed before comparing: F2 (recall weighted above precision).
    classifiers = {
        "Logistic Regression": LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=20,
                                                class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                class_weight="balanced", random_state=SEED),
        "Support Vector Machine": SVC(C=1.0, kernel="rbf", class_weight="balanced"),
    }
    fitted, scores = {}, {}
    print("\nValidation comparison")
    for name, model in classifiers.items():
        fitted[name] = make_pipeline(model).fit(X.iloc[tr], label.iloc[tr])
        pred = fitted[name].predict(X.iloc[va])
        truth = label.iloc[va]
        scores[name] = fbeta_score(truth, pred, beta=2)
        tn, fp, fn, tp = confusion_matrix(truth, pred).ravel()
        print(f"{name:24} F2={scores[name]:.3f} recall={recall_score(truth, pred):.3f} "
              f"precision={precision_score(truth, pred):.3f} missed={fn} false_alerts={fp}")
    best = max(scores, key=scores.get)

    # Test rows are used once, only for the two final pipelines.
    pred = fitted[best].predict(X.iloc[te])
    truth = label.iloc[te]
    print(f"\nSelected: {best}")
    print(f"Test MAE: linear={mean_absolute_error(y.iloc[te], regressor.predict(X.iloc[te])):.1f}"
          f"  baseline={mean_absolute_error(y.iloc[te], [median] * len(truth)):.1f}")
    print(f"Test F2={fbeta_score(truth, pred, beta=2):.3f} recall={recall_score(truth, pred):.3f} "
          f"precision={precision_score(truth, pred):.3f}")
    print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(truth, pred))

    (ROOT / "model").mkdir(exist_ok=True)
    joblib.dump({
        "regressor": regressor, "classifier": fitted[best],
        "regressor_name": "Linear Regression", "classifier_name": best,
        "features": FEATURES, "cutoff": CUTOFF,
        "units": {"temp_c": "°C", "humidity_pct": "%", "target": "rentals per hour"},
        "class_labels": {0: "Below capacity: no alert",
                         1: "Alert: demand may reach capacity"},
    }, ROOT / "model" / "models.joblib")
    print("Saved model/models.joblib")


if __name__ == "__main__":
    main()
