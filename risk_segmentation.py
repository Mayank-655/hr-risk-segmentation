"""
HR Risk Segmentation (Python).
Loads HR_Analytics.csv, trains a model for attrition probability, segments employees
into High/Medium/Low risk, and builds segment-level risk by AgeGroup, SalarySlab, Department.
Saves model + encoders + thresholds for API inference on future employees.
"""
from pathlib import Path
import pickle

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "HR_Analytics.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Columns to drop (IDs, constants, target)
DROP_COLS = ["EmpID", "EmployeeNumber", "EmployeeCount", "Over18", "Attrition", "StandardHours"]
TARGET = "Attrition"


def load_and_prepare():
    df = pd.read_csv(DATA_PATH)
    df["Attrition"] = (df["Attrition"].astype(str).str.lower() == "yes").astype(int)
    return df


def get_feature_matrix(df: pd.DataFrame, encoders: dict = None):
    """
    Build numeric feature matrix. If encoders is None, fit new encoders and return (X, encoders).
    If encoders is provided, use them to transform (for API inference).
    """
    exclude = [c for c in DROP_COLS if c in df.columns]
    X = df.drop(columns=exclude, errors="ignore").copy()
    fitted = {}

    for col in X.columns:
        if X[col].dtype == "object" or X[col].dtype.name == "category":
            vals = X[col].astype(str)
            if encoders is not None and col in encoders:
                le = encoders[col]
                # Map known classes; unknown -> -1
                X[col] = vals.map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
            else:
                le = LabelEncoder()
                X[col] = le.fit_transform(vals)
                fitted[col] = le
        elif X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())

    if encoders is not None:
        return X.astype(float)
    return X.astype(float), fitted


def assign_risk_segment(proba: np.ndarray, high_quantile: float = 0.75, low_quantile: float = 0.25):
    """Segment by probability quantiles: High (top), Medium, Low (bottom)."""
    high_th = np.quantile(proba, high_quantile)
    low_th = np.quantile(proba, low_quantile)
    segments = np.where(proba >= high_th, "High", np.where(proba <= low_th, "Low", "Medium"))
    return segments


def segment_level_risk(df: pd.DataFrame, proba: np.ndarray, group_cols: list):
    """Attrition rate and mean probability by segment (e.g. AgeGroup, SalarySlab, Department)."""
    out = df[group_cols].copy()
    out["attrition"] = df["Attrition"].values
    out["leave_probability"] = proba
    out["n"] = 1
    summary = out.groupby(group_cols, as_index=False).agg(
        n=("n", "sum"),
        attrition_count=("attrition", "sum"),
        mean_leave_probability=("leave_probability", "mean"),
    )
    summary["attrition_rate_pct"] = (summary["attrition_count"] / summary["n"] * 100).round(2)
    return summary


def plot_risk_by_segment(summary_df: pd.DataFrame, x: str, path: Path):
    """Bar chart: attrition rate % by segment."""
    fig, ax = plt.subplots(figsize=(8, 4))
    summary_df = summary_df.sort_values("attrition_rate_pct", ascending=False)
    bars = ax.bar(summary_df[x].astype(str), summary_df["attrition_rate_pct"], color=sns.color_palette("RdYlGn_r", len(summary_df)))
    ax.set_xlabel(x)
    ax.set_ylabel("Attrition rate %")
    ax.set_title(f"Risk by {x}")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    print("Loading data...")
    df = load_and_prepare()
    print(f"  Rows: {len(df)}, Target 'Attrition' distribution: {df[TARGET].value_counts().to_dict()}")

    X, encoders = get_feature_matrix(df)
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf_full = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    clf_full.fit(X, y)
    leave_proba = clf_full.predict_proba(X)[:, 1]

    high_th = float(np.quantile(leave_proba, 0.75))
    low_th = float(np.quantile(leave_proba, 0.25))

    # Save model + encoders + thresholds for API (score future employees)
    artifact = {
        "model": clf_full,
        "feature_columns": list(X.columns),
        "encoders": encoders,
        "high_th": high_th,
        "low_th": low_th,
    }
    with open(OUTPUT_DIR / "risk_model_artifact.pkl", "wb") as f:
        pickle.dump(artifact, f)
    print(f"  Saved model artifact for API: {OUTPUT_DIR / 'risk_model_artifact.pkl'}")

    # Individual risk segments
    risk_segments = assign_risk_segment(leave_proba)
    result = df[["EmpID", "Age", "AgeGroup", "Department", "JobRole", "SalarySlab", "Attrition"]].copy()
    result["leave_probability"] = leave_proba
    result["risk_segment"] = risk_segments

    out_path = OUTPUT_DIR / "employee_risk_segments.csv"
    result.to_csv(out_path, index=False)
    print(f"  Saved employee-level risk segments: {out_path}")
    print(f"  Risk segment counts: {pd.Series(risk_segments).value_counts().to_dict()}")

    # Segment-level risk (by AgeGroup, SalarySlab, Department)
    for col in ["AgeGroup", "SalarySlab", "Department"]:
        if col not in df.columns:
            continue
        summary = segment_level_risk(df, leave_proba, [col])
        summary_path = OUTPUT_DIR / f"risk_by_{col.lower()}.csv"
        summary.to_csv(summary_path, index=False)
        print(f"  Saved risk by {col}: {summary_path}")
        plot_risk_by_segment(summary, col, OUTPUT_DIR / f"risk_by_{col.lower()}.png")

    # Combined segment: AgeGroup x SalarySlab (top risk combinations)
    if "AgeGroup" in df.columns and "SalarySlab" in df.columns:
        summary2 = segment_level_risk(df, leave_proba, ["AgeGroup", "SalarySlab"])
        summary2 = summary2.sort_values("attrition_rate_pct", ascending=False).head(15)
        summary2.to_csv(OUTPUT_DIR / "risk_by_age_salary.csv", index=False)
        print(f"  Saved risk by AgeGroup x SalarySlab (top 15): {OUTPUT_DIR / 'risk_by_age_salary.csv'}")

    print("\nDone. Check the output/ folder for CSVs and charts.")


if __name__ == "__main__":
    main()
