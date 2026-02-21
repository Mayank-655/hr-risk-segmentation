"""
HR Risk Segmentation API.
- POST /predict: score a future employee (leave probability + risk segment).
- GET /segment-stats: return analysis by AgeGroup, SalarySlab, Department.
- GET /risk-combinations: return top risk combinations (AgeGroup x SalarySlab).
Run: uvicorn api.main:app --reload
"""
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from api.predict import get_artifact, predict_one

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"

app = FastAPI(
    title="HR Risk Segmentation API",
    description="Score future employees and inspect segment-level risk analysis.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "service": "hr-risk-segmentation-api"}


@app.post("/predict")
def predict(employee: dict):
    """
    Score one future employee. Send a JSON body with the same attributes as in HR_Analytics.csv
    (e.g. Age, AgeGroup, Department, JobRole, SalarySlab, BusinessTravel, Education, JobSatisfaction,
    MonthlyIncome, YearsAtCompany, OverTime, ...). Missing fields are filled with 0.
    Returns leave_probability and risk_segment (High / Medium / Low).
    """
    try:
        result = predict_one(employee)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/segment-stats")
def segment_stats():
    """
    Return the segment-level analysis: risk by AgeGroup, SalarySlab, and Department
    (attrition rate %, mean leave probability, count). Use this to check our analysis
    and compare with predictions for future employees.
    """
    out = {}
    for name, filename in [
        ("by_agegroup", "risk_by_agegroup.csv"),
        ("by_salaryslab", "risk_by_salaryslab.csv"),
        ("by_department", "risk_by_department.csv"),
    ]:
        path = OUTPUT_DIR / filename
        if path.exists():
            out[name] = pd.read_csv(path).to_dict(orient="records")
        else:
            out[name] = []
    return out


@app.get("/risk-combinations")
def risk_combinations():
    """
    Return the top risk combinations (AgeGroup x SalarySlab) from our analysis.
    Use this to see which segments have the highest attrition and validate
    predictions for future employees in those segments.
    """
    path = OUTPUT_DIR / "risk_by_age_salary.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run risk_segmentation.py first to generate risk_by_age_salary.csv")
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


@app.on_event("startup")
def startup():
    try:
        get_artifact()
    except FileNotFoundError:
        pass
