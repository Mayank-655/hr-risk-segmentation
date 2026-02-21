"""
Load risk model artifact and score future employees (leave probability + risk segment).
"""
import os
from pathlib import Path

import pandas as pd
import pickle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "output" / "risk_model_artifact.pkl"
_artifact = None


def get_artifact():
    global _artifact
    if _artifact is None:
        path = os.environ.get("RISK_MODEL_PATH", str(DEFAULT_ARTIFACT_PATH))
        if not Path(path).exists():
            raise FileNotFoundError(f"Model not found: {path}. Run risk_segmentation.py first.")
        with open(path, "rb") as f:
            _artifact = pickle.load(f)
    return _artifact


def _apply_encoders(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Apply saved encoders to categorical columns; unknown -> -1."""
    X = df.copy()
    for col in X.columns:
        if col not in encoders:
            continue
        le = encoders[col]
        X[col] = X[col].astype(str).map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
    return X


def predict_one(employee: dict) -> dict:
    """
    Score one employee. employee: dict with keys matching training columns
    (e.g. Age, AgeGroup, Department, JobRole, SalarySlab, BusinessTravel, ...).
    Returns leave_probability, risk_segment (High/Medium/Low).
    """
    art = get_artifact()
    model = art["model"]
    feature_columns = art["feature_columns"]
    encoders = art["encoders"]
    high_th = art["high_th"]
    low_th = art["low_th"]

    row = pd.DataFrame([employee])
    # Only keep columns we need; fill missing with 0 or first valid
    for c in feature_columns:
        if c not in row.columns:
            row[c] = 0
    row = row[feature_columns]

    X = _apply_encoders(row, encoders).astype(float)
    proba = model.predict_proba(X)[0, 1]
    segment = "High" if proba >= high_th else ("Low" if proba <= low_th else "Medium")

    return {
        "leave_probability": round(float(proba), 4),
        "risk_segment": segment,
    }
