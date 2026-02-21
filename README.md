# HR Recruitment Project — Risk Segmentation

Python-based risk segmentation on HR analytics data: individual attrition risk (High/Medium/Low) and segment-level risk by AgeGroup, SalarySlab, and Department.

---

## What we tried to achieve

1. **Identify who is at risk of leaving** — Get a list of employees with a risk score (probability of leaving) and a segment (High / Medium / Low) so HR and managers know who to prioritize for retention (conversations, pay, career moves).
2. **Pinpoint where risk is highest** — See which groups (by age, salary band, department) have the highest attrition rates so the company can focus budget and policy where it matters most.
3. **Find the riskiest combinations** — Identify which AgeGroup × SalarySlab (or similar) combinations drive the most turnover so we can target interventions (e.g. “young + low salary” → pay and career path).

---

## What we achieved

| Goal | Achieved | How |
|------|----------|-----|
| **Who is at risk** | Yes | `output/employee_risk_segments.csv` — one row per employee with EmpID, leave_probability, risk_segment (High/Medium/Low), plus AgeGroup, Department, JobRole, SalarySlab. Use this list to target retention actions. |
| **Where risk is highest** | Yes | `output/risk_by_agegroup.csv`, `risk_by_salaryslab.csv`, `risk_by_department.csv` (and PNGs) — attrition rate % and mean leave probability by segment. Tells you which age bands, salary bands, and departments to fix first. |
| **Riskiest combinations** | Yes | `output/risk_by_age_salary.csv` — top 15 AgeGroup × SalarySlab combinations by attrition rate. Use for targeted policy (e.g. career path + pay for “18–25 + Upto 5k”). |

**In short:** We set out to get (1) a list of high-risk employees, (2) segment-level risk by age/salary/department, and (3) the riskiest age–salary combinations. All three are produced by `risk_segmentation.py` and written to the `output/` folder as CSVs and charts.

---

## Folder structure

```
hr_recruitment_project/
├── data/
│   └── HR_Analytics.csv    ← Dataset (EmpID, AgeGroup, SalarySlab, Attrition, ...)
├── output/                  ← Results after running risk_segmentation.py
│   ├── employee_risk_segments.csv
│   ├── risk_model_artifact.pkl  ← Model + encoders + thresholds (for API)
│   ├── risk_by_agegroup.csv / risk_by_salaryslab.csv / risk_by_department.csv
│   ├── risk_by_age_salary.csv
│   └── risk_by_*.png            ← Charts
├── api/                     ← API to score future employees and check analysis
│   ├── main.py
│   └── predict.py
├── docs/                     ← Screenshots (e.g. api-docs-screenshot.png)
├── risk_segmentation.py     ← Main script (run this first)
├── requirements.txt
└── README.md
```

---

## API: score future employees and check analysis

After running `risk_segmentation.py`, you can start the API to (1) score **future employees** with the same model and (2) **check our analysis** (segment stats and risk combinations) via endpoints.

```powershell
cd "C:\Users\msk24\Data Science Projects\hr_recruitment_project"
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000/docs** for the interactive API.

### API documentation (screenshot)

Save your screenshot of the API docs as **`docs/api-docs-screenshot.png`** in this repo so it appears below and on GitHub.

![HR Risk Segmentation API - Swagger docs](docs/api-docs-screenshot.png)

| Endpoint | Purpose |
|----------|--------|
| **POST /predict** | Send one future employee (JSON with Age, AgeGroup, Department, JobRole, SalarySlab, JobSatisfaction, YearsAtCompany, OverTime, etc.). Returns **leave_probability** and **risk_segment** (High/Medium/Low). Use this to check new hires or candidates against our model. |
| **GET /segment-stats** | Returns the segment-level analysis: risk by AgeGroup, SalarySlab, and Department (attrition rate %, mean leave probability, count). Use this to **check our analysis** and compare with predictions. |
| **GET /risk-combinations** | Returns the top risk combinations (AgeGroup × SalarySlab). Use this to see which segments are riskiest and validate predictions for future employees in those segments. |

**Example: score a future employee**

```json
POST /predict
{
  "Age": 28,
  "AgeGroup": "26-35",
  "Department": "Sales",
  "JobRole": "Sales Representative",
  "SalarySlab": "Upto 5k",
  "BusinessTravel": "Travel_Rarely",
  "JobSatisfaction": 2,
  "YearsAtCompany": 2,
  "OverTime": "Yes",
  "MonthlyIncome": 3500,
  "Education": 3,
  "EnvironmentSatisfaction": 2,
  "DistanceFromHome": 10,
  "NumCompaniesWorked": 2,
  "YearsInCurrentRole": 1,
  "YearsSinceLastPromotion": 0,
  "YearsWithCurrManager": 1
}
```

Response: `{"leave_probability": 0.42, "risk_segment": "Medium"}` (example).

---

## Run risk segmentation (Python)

```powershell
cd "C:\Users\msk24\Data Science Projects\hr_recruitment_project"
pip install -r requirements.txt
python risk_segmentation.py
```

**What it does:**
1. Loads `data/HR_Analytics.csv`, encodes Attrition (Yes=1, No=0).
2. Trains a Random Forest to predict attrition; uses predicted probability of leaving for each employee.
3. **Individual risk:** assigns each employee to High / Medium / Low risk by probability quantiles; saves `output/employee_risk_segments.csv` (EmpID, leave_probability, risk_segment, …).
4. **Segment-level risk:** computes attrition rate and mean leave-probability by AgeGroup, SalarySlab, and Department; saves CSVs and bar charts in `output/`.
5. **AgeGroup × SalarySlab:** top 15 risk combinations saved to `risk_by_age_salary.csv`.

All logic is in Python (pandas, scikit-learn, matplotlib/seaborn).
