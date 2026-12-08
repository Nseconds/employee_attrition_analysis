"""Retrain the attrition model. Run: python train.py  (writes employee_attrition_model.joblib)

Why logistic regression with class_weight='balanced'?
Only 16% of employees leave. The old Random Forest scored 87% accuracy but caught only ~1 in 6 leavers,
about the same as always predicting "stays". Balancing the classes catches ~2 in 3 leavers on the test set.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
FEATURES = ["Age", "BusinessTravel", "Department", "DistanceFromHome", "Education", "EducationField", "EnvironmentSatisfaction",
            "Gender", "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction", "MaritalStatus", "MonthlyIncome",
            "NumCompaniesWorked", "OverTime", "RelationshipSatisfaction", "WorkLifeBalance", "YearsSinceLastPromotion",
            "YearsAtCompany", "PercentSalaryHike", "TrainingTimesLastYear", "TotalWorkingYears", "StockOptionLevel",
            "YearsInCurrentRole", "YearsWithCurrManager", "PerformanceRating", "HourlyRate", "DailyRate"]

df = pd.read_csv(HERE / "data/IBM_HR_Analytics_Employee_Attrition.csv")
feats = [f for f in FEATURES if f in df.columns]
X, y = df[feats], (df["Attrition"] == "Yes").astype(int)
cat = [c for c in feats if not pd.api.types.is_numeric_dtype(X[c])]
num = [c for c in feats if c not in cat]
model = Pipeline([
    ("pre", ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5)),
])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model.fit(Xtr, ytr)
proba = model.predict_proba(Xte)[:, 1]
print(classification_report(yte, (proba >= 0.5).astype(int), target_names=["Stays", "Leaves"]))
print(f"ROC-AUC: {roc_auc_score(yte, proba):.3f}   (baseline 'always stays' accuracy: {1 - yte.mean():.3f})")
model.fit(X, y)  # final model on all data
joblib.dump(model, HERE / "employee_attrition_model.joblib")
print("saved employee_attrition_model.joblib")
