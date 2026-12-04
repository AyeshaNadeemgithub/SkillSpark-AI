"""Module 4 tests. LR-01 .. LR-10 are the test cases from the Software Testing Document (section 4.4)."""
import numpy as np
import pandas as pd
import pytest

from skillspark.config import DATA_DIR
from skillspark.data_loader import load_opportunities
from skillspark.income import FEATURES, INPUTS, TARGET, IncomeModel, predict_income, prepare_data
from skillspark.schema import UserProfile

model = IncomeModel()
opp = load_opportunities().set_index("opportunity_id").loc["O01"]
VALID = {"hours_per_week": 20, "experience_years": 2, "tasks_per_month": 12,
         "monthly_cost_pkr": 1500, "avg_price_pkr": 1800}


def _predict(**changes):
    f = {**VALID, **changes}
    return model.predict(f["hours_per_week"], f["experience_years"], f["tasks_per_month"],
                         f["monthly_cost_pkr"], f["avg_price_pkr"])


# ------------------------------------------------------------------ LR-01 .. LR-10
def test_LR01_valid_inputs_give_a_number():
    value = _predict()
    assert isinstance(value, float) and np.isfinite(value) and value > 0


def test_LR02_zero_working_hours_means_zero_income():
    assert _predict(hours_per_week=0) == 0.0
    assert model.estimate(UserProfile(experience_years=3, hours_per_week=0), opp).monthly_income == 0


def test_LR03_more_experience_gives_higher_estimate():
    assert _predict(experience_years=8) > _predict(experience_years=2) > _predict(experience_years=0)


def test_LR04_more_completed_tasks_gives_higher_estimate():
    assert _predict(tasks_per_month=30) > _predict(tasks_per_month=12)


def test_LR05_higher_costs_lower_the_estimate():
    coef = dict(zip(FEATURES, model.model.coef_))
    assert coef["monthly_cost_pkr"] < 0
    assert _predict(monthly_cost_pkr=5000) < _predict(monthly_cost_pkr=1500)


def test_LR06_missing_input_is_rejected():
    with pytest.raises(ValueError, match="Missing"):
        predict_income({k: v for k, v in VALID.items() if k != "tasks_per_month"})
    with pytest.raises(ValueError, match="missing"):
        _predict(experience_years=None)


@pytest.mark.parametrize("field", INPUTS)
def test_LR07_negative_inputs_are_rejected(field):
    with pytest.raises(ValueError, match="negative"):
        _predict(**{field: -1})


def test_LR07_text_and_absurd_values_are_rejected():
    with pytest.raises(ValueError):
        _predict(hours_per_week="twenty")
    with pytest.raises(ValueError, match="unrealistically high"):
        _predict(hours_per_week=500)


def test_LR08_saved_model_loads_and_predicts_the_same(tmp_path):
    path = tmp_path / "income_model.pkl"
    model.save(path)
    loaded = IncomeModel.load(path)
    assert loaded.predict(20, 2, 12, 1500, 1800) == pytest.approx(_predict())
    assert loaded.metrics == model.metrics


def test_LR09_result_has_pkr_currency_and_monthly_period():
    out = predict_income(VALID)
    assert out["currency"] == "PKR" and out["period"] == "month"
    assert 0 <= out["low"] <= out["amount"] <= out["high"]


def test_LR10_unseen_feature_combination_still_predicts():
    # 55 h/week, 25 years, 300 tasks at Rs 90 - far outside anything in earnings.csv
    out = predict_income({"hours_per_week": 55, "experience_years": 25, "tasks_per_month": 300,
                          "monthly_cost_pkr": 0, "avg_price_pkr": 90})
    assert np.isfinite(out["amount"]) and out["amount"] > 0


# ------------------------------------------------------------------ model quality and data preparation
def test_model_quality_on_sample_data():
    assert model.metrics["R2"] > 0.85 and model.metrics["MAE"] < 5000


def test_estimate_is_a_sane_range():
    est = model.estimate(UserProfile(experience_years=3, hours_per_week=20), opp)
    assert 0 <= est.low <= est.monthly_income <= est.high and est.assumptions


def test_more_hours_means_more_income():
    low = model.estimate(UserProfile(experience_years=3, hours_per_week=10), opp).monthly_income
    high = model.estimate(UserProfile(experience_years=3, hours_per_week=30), opp).monthly_income
    assert high > low


def test_prepare_data_cleans_dirty_rows():
    good = {"opportunity_id": "O01", **VALID, TARGET: 20000.0}
    dirty = pd.DataFrame([
        good,
        good,                                              # duplicate
        {**good, TARGET: np.nan},                          # missing target
        {**good, "hours_per_week": np.nan, TARGET: 21000}, # missing input -> median
        {**good, "tasks_per_month": -3, TARGET: 22000},    # impossible value
        {**good, "opportunity_id": "O03", TARGET: 9000},
    ])
    clean, report = prepare_data(dirty)
    assert report == {"rows_in": 6, "missing_target_dropped": 1, "missing_inputs_filled": 1, "invalid_dropped": 1,
                      "duplicates_dropped": 1, "outliers_flagged": 0, "rows_out": 3}
    assert clean[INPUTS + FEATURES].notna().all().all()
    assert {"cat_tailoring", "cat_embroidery"} <= set(clean.columns)


def test_training_data_needs_no_cleaning():
    assert model.cleaning_report["rows_in"] == model.cleaning_report["rows_out"]


# ------------------------------------------------------------------ range, user inputs, saved model
def test_range_is_proportional_and_covers_about_80_percent():
    lo_s, hi_s = model.range_for(5000)
    lo_b, hi_b = model.range_for(50000)
    assert (hi_b - lo_b) > 5 * (hi_s - lo_s)                    # wider for bigger estimates (BUG-05)
    assert 0.70 <= model.metrics["range_coverage"] <= 0.90


def test_user_entered_numbers_are_used():
    prof = UserProfile(experience_years=3, hours_per_week=20)
    base = model.estimate(prof, opp)
    own = model.estimate(prof, opp, tasks_per_month=10, avg_price=3000, monthly_cost=2000)
    assert (own.tasks_per_month, own.avg_price, own.monthly_cost) == (10, 3000, 2000)
    assert own.monthly_income != base.monthly_income
    assert any("as you entered" in a for a in own.assumptions)
    with pytest.raises(ValueError, match="negative"):
        model.estimate(prof, opp, avg_price=-5)


def test_load_or_train_reuses_and_retrains(tmp_path):
    csv = tmp_path / "earnings.csv"
    csv.write_bytes((DATA_DIR / "earnings.csv").read_bytes())
    pkl = tmp_path / "m.pkl"
    first = IncomeModel.load_or_train(pkl, csv)
    assert pkl.exists() and IncomeModel.load_or_train(pkl, csv).data_hash == first.data_hash
    pd.read_csv(csv).iloc[:600].to_csv(csv, index=False)        # data changed -> must retrain
    assert IncomeModel.load_or_train(pkl, csv).metrics["n_train"] == 480
