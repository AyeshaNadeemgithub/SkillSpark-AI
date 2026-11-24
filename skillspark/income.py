"""Module 4 - Income Estimation (Linear Regression).

Target  : monthly_income_pkr (net of material costs)
Features: hours_per_week, experience_years, tasks_per_month, monthly_cost_pkr, avg_price_pkr,
          revenue_est = tasks_per_month * avg_price_pkr   (engineered feature)

The model is trained on data/earnings.csv (synthetic sample data - see scripts/generate_earnings.py).
Estimates are approximate ranges, NOT guaranteed earnings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, ORDER_UTILISATION, PREDICTION_Z, WEEKS_PER_MONTH
from .schema import IncomeEstimate, UserProfile

FEATURES = ["hours_per_week", "experience_years", "tasks_per_month", "monthly_cost_pkr",
            "avg_price_pkr", "revenue_est"]
TARGET = "monthly_income_pkr"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["revenue_est"] = df["tasks_per_month"] * df["avg_price_pkr"]
    return df


class IncomeModel:
    def __init__(self, csv_path=None, seed: int = 42, test_size: float = 0.2):
        df = add_features(pd.read_csv(csv_path or DATA_DIR / "earnings.csv"))
        X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=test_size, random_state=seed)
        self.model = LinearRegression().fit(X_train, y_train)
        pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        self.metrics = {"MAE": mean_absolute_error(y_test, pred), "MSE": mse, "RMSE": float(np.sqrt(mse)),
                        "R2": r2_score(y_test, pred), "n_train": len(X_train), "n_test": len(X_test)}

    def coefficients(self) -> pd.DataFrame:
        rows = [{"feature": f, "coefficient": c} for f, c in zip(FEATURES, self.model.coef_)]
        rows.append({"feature": "intercept", "coefficient": float(self.model.intercept_)})
        return pd.DataFrame(rows)

    def predict(self, hours, experience, tasks, cost, price) -> float:
        row = pd.DataFrame([{"hours_per_week": hours, "experience_years": experience, "tasks_per_month": tasks,
                             "monthly_cost_pkr": cost, "avg_price_pkr": price}])
        return float(self.model.predict(add_features(row)[FEATURES])[0])

    def estimate(self, profile: UserProfile, opp: pd.Series) -> IncomeEstimate:
        hours = min(profile.hours_per_week, 60)
        capacity = hours * WEEKS_PER_MONTH / opp.hours_per_task
        tasks = float(max(1.0, capacity * ORDER_UTILISATION))
        income = max(0.0, self.predict(hours, profile.experience_years, tasks, opp.monthly_cost_pkr, opp.avg_price_pkr))
        spread = PREDICTION_Z * self.metrics["RMSE"]
        return IncomeEstimate(
            monthly_income=round(income, -2), low=round(max(0.0, income - spread), -2), high=round(income + spread, -2),
            tasks_per_month=round(tasks, 1), avg_price=float(opp.avg_price_pkr), monthly_cost=float(opp.monthly_cost_pkr),
            assumptions=[
                f"{hours:g} working hours/week and about {opp.hours_per_task:g} h per task.",
                f"Only {ORDER_UTILISATION:.0%} of your capacity is assumed to be filled with paid orders.",
                "Assumes you already have every required skill (see the learning path if not).",
                "Trained on sample data - an approximate range, not guaranteed earnings.",
            ])
