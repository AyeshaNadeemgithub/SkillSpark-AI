"""Evaluate Module 4: MAE, MSE, RMSE, R^2 on a held-out test split + 5-fold cross-validation.

Run:  python -m evaluation.eval_income
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

from skillspark.config import DATA_DIR
from skillspark.income import FEATURES, TARGET, IncomeModel, add_features


def evaluate(verbose: bool = True) -> dict:
    m = IncomeModel()
    df = add_features(pd.read_csv(DATA_DIR / "earnings.csv"))
    cv_r2 = cross_val_score(LinearRegression(), df[FEATURES], df[TARGET], cv=5, scoring="r2")
    if verbose:
        print("Hold-out test metrics:")
        for k, v in m.metrics.items():
            print(f"  {k:<8}{v:,.3f}" if isinstance(v, float) else f"  {k:<8}{v}")
        print(f"5-fold CV R2: mean={cv_r2.mean():.3f}  std={cv_r2.std():.3f}")
        print("\nCoefficients:\n", m.coefficients().round(2).to_string(index=False))
        base = np.mean(np.abs(df[TARGET] - df[TARGET].mean()))
        print(f"\nBaseline (always predict the mean) MAE = {base:,.0f} PKR  vs model MAE = {m.metrics['MAE']:,.0f} PKR")
        print(f"80% range: +/-{m.metrics['RANGE_PCT']:.1%} of the estimate (80th percentile of out-of-fold relative "
              f"errors on the training rows); contains the true value in {m.metrics['range_coverage']:.1%} of test "
              f"rows (a fixed +/-Rs range built the same way: {m.metrics['fixed_range_coverage']:.1%}, too wide for "
              f"small incomes and too narrow for large ones).")
    return {**m.metrics, "cv_r2_mean": float(cv_r2.mean())}


if __name__ == "__main__":
    evaluate()
