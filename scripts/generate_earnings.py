"""Generate data/earnings.csv - a SYNTHETIC training set for the income model.

IMPORTANT: this is illustrative sample data (see the proposal's assumptions), NOT real market data.
Replace/extend it with a real survey of home-based workers when possible, and say so in the report.

Usage:  python -m scripts.generate_earnings            (from the project root)
"""
import numpy as np
import pandas as pd

from skillspark.config import DATA_DIR, WEEKS_PER_MONTH
from skillspark.data_loader import load_opportunities


def generate(n_rows: int = 1440, seed: int = 42) -> pd.DataFrame:
    """Rows are spread at random over all opportunities (1440 = about 48 per opportunity for 30)."""
    rng = np.random.default_rng(seed)
    opps = load_opportunities()
    rows = []
    for _ in range(n_rows):
        o = opps.iloc[rng.integers(len(opps))]
        experience = int(rng.integers(0, 13))
        hours = int(rng.integers(5, 46))
        capacity = hours * WEEKS_PER_MONTH / o.hours_per_task          # tasks the worker could finish
        utilisation = rng.uniform(0.40, 0.90)                          # how much of it is actually ordered
        tasks = max(1, round(capacity * utilisation))
        price = o.avg_price_pkr * (1 + 0.03 * experience) * rng.normal(1.0, 0.10)
        cost = o.monthly_cost_pkr * (0.6 + 0.4 * utilisation / 0.65) * rng.uniform(0.8, 1.2)
        revenue = tasks * price
        income = revenue - cost + rng.normal(0, 0.05 * revenue)
        rows.append({
            "opportunity_id": o.opportunity_id, "experience_years": experience, "hours_per_week": hours,
            "tasks_per_month": tasks, "monthly_cost_pkr": round(cost, -1),
            "avg_price_pkr": o.avg_price_pkr, "monthly_income_pkr": round(income, -1)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate()
    df.to_csv(DATA_DIR / "earnings.csv", index=False, lineterminator="\n")
    print(f"Wrote {len(df)} rows to {DATA_DIR / 'earnings.csv'}")
    print(df.describe().round(1))
