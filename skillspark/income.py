from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_predict, train_test_split

from .config import DATA_DIR, MODELS_DIR, ORDER_UTILISATION, RANGE_QUANTILE, WEEKS_PER_MONTH
from .data_loader import load_opportunities
from .schema import IncomeEstimate, UserProfile

INPUTS = ["hours_per_week", "experience_years", "tasks_per_month", "monthly_cost_pkr", "avg_price_pkr"]
FEATURES = ["revenue_est", "rev_x_exp", "monthly_cost_pkr"]
TARGET = "monthly_income_pkr"
CURRENCY, PERIOD = "PKR", "month"

LIMITS = {"hours_per_week": 84, "experience_years": 60, "tasks_per_month": 2000,
          "monthly_cost_pkr": 1_000_000, "avg_price_pkr": 1_000_000}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["revenue_est"] = df["tasks_per_month"] * df["avg_price_pkr"]
    df["rev_x_exp"] = df["revenue_est"] * df["experience_years"]
    return df


def prepare_data(df: pd.DataFrame, verbose: bool = False) -> tuple[pd.DataFrame, dict]:
    report = {"rows_in": len(df)}
    df = df.copy()

    report["missing_target_dropped"] = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET])
    report["missing_inputs_filled"] = int(df[INPUTS].isna().sum().sum())
    df[INPUTS] = df[INPUTS].fillna(df[INPUTS].median())

    invalid = (df[INPUTS] < 0).any(axis=1)
    for col, hi in LIMITS.items():
        invalid |= df[col] > hi
    report["invalid_dropped"] = int(invalid.sum())
    df = df[~invalid]

    report["duplicates_dropped"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    report["outliers_flagged"] = int(((df[TARGET] < q1 - 3 * iqr) | (df[TARGET] > q3 + 3 * iqr)).sum())

    if "opportunity_id" in df.columns:
        cats = load_opportunities().set_index("opportunity_id")["category"]
        df["category"] = df["opportunity_id"].map(cats).fillna("unknown")
        df = pd.concat([df, pd.get_dummies(df["category"], prefix="cat", dtype=int)], axis=1)

    df = add_features(df).reset_index(drop=True)
    report["rows_out"] = len(df)
    if verbose:
        for k, v in report.items():
            print(f"  {k:<24}{v}")
    return df, report


def validate_inputs(hours, experience, tasks, cost, price) -> None:
    values = {"hours_per_week": hours, "experience_years": experience, "tasks_per_month": tasks,
              "monthly_cost_pkr": cost, "avg_price_pkr": price}
    for name, v in values.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            raise ValueError(f"'{name}' is missing.")
        if not isinstance(v, (int, float, np.integer, np.floating)) or isinstance(v, bool):
            raise ValueError(f"'{name}' must be a number, got {v!r}.")
        if v < 0:
            raise ValueError(f"'{name}' cannot be negative (got {v}).")
        if v > LIMITS[name]:
            raise ValueError(f"'{name}' = {v} is unrealistically high (max {LIMITS[name]}).")


RANGE_FLOOR_PKR = 2000


def _file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class IncomeModel:
    def __init__(self, csv_path=None, seed: int = 42, test_size: float = 0.2):
        csv_path = Path(csv_path or DATA_DIR / "earnings.csv")
        self.data_hash = _file_hash(csv_path)
        df, self.cleaning_report = prepare_data(pd.read_csv(csv_path))
        X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=test_size, random_state=seed)
        self.model = LinearRegression().fit(X_train, y_train)
        pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        oof = cross_val_predict(LinearRegression(), X_train, y_train, cv=5)
        rel_train = (y_train.to_numpy() - oof) / np.maximum(oof, RANGE_FLOOR_PKR)
        range_pct = float(np.quantile(np.abs(rel_train), RANGE_QUANTILE))
        fixed_half = float(np.quantile(np.abs(y_train.to_numpy() - oof), RANGE_QUANTILE))
        rel = (y_test.to_numpy() - pred) / np.maximum(pred, RANGE_FLOOR_PKR)
        half = range_pct * np.maximum(pred, RANGE_FLOOR_PKR)
        err = np.abs(y_test.to_numpy() - pred)
        self.metrics = {"MAE": mean_absolute_error(y_test, pred), "MSE": mse, "RMSE": float(np.sqrt(mse)),
                        "R2": r2_score(y_test, pred), "REL_RMSE": float(np.sqrt(np.mean(rel ** 2))),
                        "RANGE_PCT": range_pct,
                        "range_coverage": float(np.mean(err <= half)),
                        "fixed_range_coverage": float(np.mean(err <= fixed_half)),
                        "n_train": len(X_train), "n_test": len(X_test)}

    def range_for(self, income: float) -> tuple[float, float]:
        if income <= 0:
            return 0.0, 0.0
        half = self.metrics["RANGE_PCT"] * max(income, RANGE_FLOOR_PKR)
        return max(0.0, income - half), income + half

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "IncomeModel":
        with open(Path(path), "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, IncomeModel):
            raise TypeError(f"{path} does not contain an IncomeModel.")
        return obj

    @classmethod
    def load_or_train(cls, path=None, csv_path=None) -> "IncomeModel":
        path = Path(path or MODELS_DIR / "income_model.pkl")
        csv_path = Path(csv_path or DATA_DIR / "earnings.csv")
        if path.exists():
            try:
                model = cls.load(path)
                if getattr(model, "data_hash", None) == _file_hash(csv_path) and "RANGE_PCT" in model.metrics:
                    return model
            except Exception:
                pass
        model = cls(csv_path)
        model.save(path)
        return model

    def coefficients(self) -> pd.DataFrame:
        rows = [{"feature": f, "coefficient": c} for f, c in zip(FEATURES, self.model.coef_)]
        rows.append({"feature": "intercept", "coefficient": float(self.model.intercept_)})
        return pd.DataFrame(rows)

    def predict(self, hours, experience, tasks, cost, price) -> float:
        validate_inputs(hours, experience, tasks, cost, price)
        if hours == 0 or tasks == 0:
            return 0.0
        row = pd.DataFrame([{"hours_per_week": hours, "experience_years": experience, "tasks_per_month": tasks,
                             "monthly_cost_pkr": cost, "avg_price_pkr": price}])
        return float(self.model.predict(add_features(row)[FEATURES])[0])

    def predict_income(self, user_features: dict) -> dict:
        missing = [k for k in INPUTS if k not in user_features]
        if missing:
            raise ValueError(f"Missing input(s): {', '.join(missing)}")
        f = user_features
        amount = max(0.0, self.predict(f["hours_per_week"], f["experience_years"], f["tasks_per_month"],
                                       f["monthly_cost_pkr"], f["avg_price_pkr"]))
        low, high = self.range_for(amount)
        return {"amount": round(amount, -2), "low": round(low, -2), "high": round(high, -2),
                "currency": CURRENCY, "period": PERIOD}

    def estimate(self, profile: UserProfile, opp: pd.Series, tasks_per_month: float | None = None,
                 avg_price: float | None = None, monthly_cost: float | None = None) -> IncomeEstimate:
        hours = min(max(profile.hours_per_week, 0), 60)
        experience = min(max(profile.experience_years, 0), LIMITS["experience_years"])
        price = float(opp.avg_price_pkr if avg_price is None else avg_price)
        cost = float(opp.monthly_cost_pkr if monthly_cost is None else monthly_cost)
        assumptions = []
        if tasks_per_month is None:
            capacity = hours * WEEKS_PER_MONTH / opp.hours_per_task
            tasks = max(1.0, capacity * ORDER_UTILISATION) if hours > 0 else 0.0
            assumptions += [f"{hours:g} working hours/week and about {opp.hours_per_task:g} h per task.",
                            f"Only {ORDER_UTILISATION:.0%} of your capacity is assumed to be filled with paid orders."]
        else:
            tasks = float(tasks_per_month)
            assumptions.append(f"{tasks:g} orders per month, as you entered.")
        assumptions.append(f"Price per order Rs {price:,.0f} and monthly costs Rs {cost:,.0f}"
                           + (" (your own numbers)." if avg_price is not None or monthly_cost is not None
                              else " (typical values for this work)."))
        assumptions += ["Assumes you already have every required skill (see the learning path if not).",
                        "Trained on sample data - an approximate range, not guaranteed earnings."]
        income = max(0.0, self.predict(hours, experience, tasks, cost, price)) if hours > 0 else 0.0
        low, high = self.range_for(income)
        return IncomeEstimate(
            monthly_income=round(income, -2), low=round(low, -2), high=round(high, -2),
            tasks_per_month=round(tasks, 1), avg_price=price, monthly_cost=cost, assumptions=assumptions)


_default_model: IncomeModel | None = None


def predict_income(user_features: dict) -> dict:
    global _default_model
    if _default_model is None:
        _default_model = IncomeModel.load_or_train()
    return _default_model.predict_income(user_features)
