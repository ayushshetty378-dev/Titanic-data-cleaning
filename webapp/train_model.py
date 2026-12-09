from pathlib import Path
import json
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "train.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "Survived"
NUMERIC = ["Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Pclass", "Sex", "Embarked"]
FEATURES = NUMERIC + CATEGORICAL

def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL)
    ])

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Put the Kaggle Titanic train.csv file in the data folder. "
            "See README.md for the download link."
        )

    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df[required].copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_split=4,
            random_state=42, class_weight="balanced"
        )
    }

    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessing", build_preprocessor()),
            ("classifier", estimator)
        ])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist()
        }
        fitted[name] = pipeline
        print(f"{name}: accuracy={results[name]['accuracy']:.3f}, "
              f"precision={results[name]['precision']:.3f}, "
              f"recall={results[name]['recall']:.3f}, f1={results[name]['f1']:.3f}")

    best_name = max(results, key=lambda name: results[name]["f1"])
    joblib.dump(fitted[best_name], MODEL_DIR / "best_model.joblib")

    best = results[best_name]
    output = {
        "best_model": best_name,
        "accuracy": best["accuracy"],
        "precision": best["precision"],
        "recall": best["recall"],
        "f1": best["f1"],
        "confusion_matrix": best["confusion_matrix"],
        "all_models": results
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {MODEL_DIR / 'best_model.joblib'}")

if __name__ == "__main__":
    main()
