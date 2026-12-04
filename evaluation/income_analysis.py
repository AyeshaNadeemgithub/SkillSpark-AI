"""Module 4 analysis for the report: model comparison, correlation matrix, residuals, error by opportunity,
sensitivity analysis. Every number and figure is written to evaluation/results/.

Run:  python -m evaluation.income_analysis
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from skillspark.config import DATA_DIR, ORDER_UTILISATION, ROOT
from skillspark.data_loader import load_opportunities
from skillspark.income import FEATURES, INPUTS, TARGET, IncomeModel, prepare_data
from skillspark.schema import UserProfile

OUT = ROOT / "evaluation" / "results"

FEATURE_SETS = {
    "A. 5 raw inputs": INPUTS,
    "B. raw + revenue_est (old model)": INPUTS + ["revenue_est"],
    "C. revenue_est + cost": ["revenue_est", "monthly_cost_pkr"],
    "D. revenue_est + cost + experience": ["revenue_est", "monthly_cost_pkr", "experience_years"],
    "E. raw + revenue_est + rev_x_exp": INPUTS + ["revenue_est", "rev_x_exp"],
    "F. revenue_est + rev_x_exp + cost (chosen)": ["revenue_est", "rev_x_exp", "monthly_cost_pkr"],
    "G. F + one-hot category": ["revenue_est", "rev_x_exp", "monthly_cost_pkr"],   # cat_* added below
}
MODELS = {
    "LinearRegression": lambda: LinearRegression(),
    "Ridge (alpha=1)": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Lasso (alpha=10)": lambda: make_pipeline(StandardScaler(), Lasso(alpha=10.0, max_iter=50_000)),
}


def compare_models(df: pd.DataFrame) -> pd.DataFrame:
    cat_cols = [c for c in df.columns if c.startswith("cat_")]
    rows = []
    for set_name, feats in FEATURE_SETS.items():
        feats = feats + cat_cols if set_name.startswith("G.") else feats
        for model_name, make in MODELS.items():
            scoring = ["r2", "neg_mean_absolute_error", "neg_mean_squared_error"]
            r = cross_validate(make(), df[feats], df[TARGET], cv=KFold(5, shuffle=True, random_state=42), scoring=scoring)
            g = cross_validate(make(), df[feats], df[TARGET], cv=GroupKFold(5), groups=df["opportunity_id"], scoring=["r2"])
            rows.append({"features": set_name, "n_features": len(feats), "model": model_name,
                         "CV_MAE": -r["test_neg_mean_absolute_error"].mean(),
                         "CV_MSE": -r["test_neg_mean_squared_error"].mean(),
                         "CV_R2": r["test_r2"].mean(), "CV_R2_std": r["test_r2"].std(),
                         "GroupCV_R2 (unseen opportunities)": g["test_r2"].mean()})
    return pd.DataFrame(rows)


def correlation(df: pd.DataFrame) -> pd.DataFrame:
    cols = INPUTS + ["revenue_est", TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation matrix - earnings.csv (synthetic)")
    fig.tight_layout()
    fig.savefig(OUT / "correlation_matrix.png", dpi=150)
    plt.close(fig)
    return corr


def old_model_coefficients(df: pd.DataFrame) -> pd.DataFrame:
    """Refit the previous feature set (B) to show the negative hours_per_week coefficient."""
    feats = FEATURE_SETS["B. raw + revenue_est (old model)"]
    m = LinearRegression().fit(df[feats], df[TARGET])
    out = pd.DataFrame({"feature": feats, "coefficient": m.coef_})
    # Variance inflation factor: how well each feature is explained by the others (VIF > 5 = strong multicollinearity)
    vifs = []
    for f in feats:
        others = [o for o in feats if o != f]
        r2 = LinearRegression().fit(df[others], df[f]).score(df[others], df[f])
        vifs.append(1 / (1 - r2) if r2 < 1 else np.inf)
    out["VIF"] = vifs
    return out


def residuals(model: IncomeModel, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["predicted"] = model.model.predict(df[FEATURES])
    df["residual"] = df[TARGET] - df["predicted"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].scatter(df["predicted"], df["residual"], s=8, alpha=0.5)
    ax[0].axhline(0, color="black", lw=1)
    ax[0].set(xlabel="Predicted monthly income (PKR)", ylabel="Residual = actual - predicted (PKR)", title="Residuals vs predicted")
    ax[1].hist(df["residual"], bins=40)
    ax[1].set(xlabel="Residual (PKR)", ylabel="Count", title="Residual distribution")
    fig.tight_layout()
    fig.savefig(OUT / "residuals.png", dpi=150)
    plt.close(fig)

    titles = load_opportunities().set_index("opportunity_id")["title"]
    by_opp = (df.assign(abs_err=df["residual"].abs())
                .groupby("opportunity_id")
                .agg(rows=("abs_err", "size"), mean_income=(TARGET, "mean"), MAE=("abs_err", "mean"), bias=("residual", "mean"))
                .assign(MAE_pct_of_income=lambda t: 100 * t["MAE"] / t["mean_income"]))
    by_opp.insert(0, "title", titles.reindex(by_opp.index))
    return by_opp.sort_values("MAE", ascending=False)


def sensitivity(model: IncomeModel) -> pd.DataFrame:
    opps = load_opportunities().set_index("opportunity_id")
    examples = ["O01", "O02", "O03", "O08"]
    hours = np.arange(5, 61, 5)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    rows = []
    for oid in examples:
        o = opps.loc[oid]
        ax[0].plot(hours, [model.estimate(UserProfile(experience_years=3, hours_per_week=h), o).monthly_income for h in hours],
                   marker="o", label=o.title)
        exps = np.arange(0, 13)
        ax[1].plot(exps, [model.estimate(UserProfile(experience_years=e, hours_per_week=20), o).monthly_income for e in exps],
                   marker="o", label=o.title)
        for h in [10, 20, 30, 40]:
            for e in [0, 3, 8]:
                rows.append({"opportunity": oid, "hours_per_week": h, "experience_years": e,
                             "estimate_pkr": model.estimate(UserProfile(experience_years=e, hours_per_week=h), o).monthly_income})
    ax[0].set(xlabel="Working hours per week (experience = 3 years)", ylabel="Estimated monthly income (PKR)", title="Sensitivity to hours")
    ax[1].set(xlabel="Experience in years (20 hours/week)", ylabel="Estimated monthly income (PKR)", title="Sensitivity to experience")

    # ORDER_UTILISATION: share of capacity filled with paid orders (assumed 0.65 in config.py)
    utils = np.linspace(0.3, 1.0, 15)
    o = opps.loc["O01"]
    est = []
    for u in utils:
        tasks = 20 * 4.3 / o.hours_per_task * u
        est.append(max(0.0, model.predict(20, 3, tasks, o.monthly_cost_pkr, o.avg_price_pkr)))
    ax[2].plot(utils, est, marker="o")
    ax[2].axvline(ORDER_UTILISATION, color="red", ls="--", label=f"ORDER_UTILISATION = {ORDER_UTILISATION}")
    ax[2].set(xlabel="Share of capacity filled with orders", ylabel="Estimated monthly income (PKR)",
              title="O01 suit tailoring, 20 h/week, 3 yrs")
    for a in ax:
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity.png", dpi=150)
    plt.close(fig)
    return pd.DataFrame(rows).pivot_table(index=["opportunity", "experience_years"], columns="hours_per_week", values="estimate_pkr")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("1. Data preparation")
    df, report = prepare_data(pd.read_csv(DATA_DIR / "earnings.csv"), verbose=True)

    print("\n2. Model comparison (5-fold CV) ...")
    comp = compare_models(df)
    comp.to_csv(OUT / "model_comparison.csv", index=False)
    print(comp.round(3).to_string(index=False))

    print("\n3. Correlation matrix -> correlation_matrix.png")
    corr = correlation(df)
    print(corr.round(2).to_string())

    print("\n4. Old model (set B) coefficients and VIF")
    old = old_model_coefficients(df)
    print(old.round(2).to_string(index=False))

    model = IncomeModel()
    print("\n5. Final model hold-out metrics:", {k: round(v, 3) for k, v in model.metrics.items()})
    print(model.coefficients().round(4).to_string(index=False))

    print("\n6. Residuals -> residuals.png ; error by opportunity:")
    by_opp = residuals(model, df)
    by_opp.round(1).to_csv(OUT / "error_by_opportunity.csv")
    print(by_opp.round(1).to_string())

    print("\n7. Sensitivity -> sensitivity.png")
    sens = sensitivity(model)
    print(sens.round(-2).to_string())

    with open(OUT / "model_comparison.md", "w", encoding="utf-8") as f:
        f.write("# Module 4 - income model results\n\n")
        f.write("Generated by `python -m evaluation.income_analysis`. **All data is synthetic** (scripts/generate_earnings.py).\n\n")
        f.write("## Data preparation\n\n" + pd.Series(report).to_frame("value").to_markdown() + "\n\n")
        f.write("## Model comparison (5-fold cross-validation)\n\n"
                "GroupCV_R2 holds out whole opportunity types, so it tests opportunities the model never saw.\n\n")
        f.write(comp.round(3).to_markdown(index=False) + "\n\n")
        f.write("## Final model\n\n" + pd.Series(model.metrics).round(3).to_frame("hold-out (20%)").to_markdown() + "\n\n")
        f.write(model.coefficients().round(4).to_markdown(index=False) + "\n\n")
        f.write("## Old model (set B): coefficients and VIF\n\n" + old.round(2).to_markdown(index=False) + "\n\n")
        f.write("## Correlation matrix\n\n" + corr.round(2).to_markdown() + "\n\n")
        f.write("## Error by opportunity\n\n" + by_opp.round(1).to_markdown() + "\n\n")
        f.write("## Sensitivity (estimate in PKR; rows = opportunity, experience; columns = hours/week)\n\n"
                + sens.round(-2).to_markdown() + "\n")
    print(f"\nWrote results to {OUT}")


if __name__ == "__main__":
    main()
