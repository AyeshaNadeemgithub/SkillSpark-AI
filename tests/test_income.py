import pytest

from skillspark.data_loader import load_opportunities
from skillspark.income import IncomeModel
from skillspark.schema import UserProfile

model = IncomeModel()
opp = load_opportunities().set_index("opportunity_id").loc["O01"]


def test_model_quality_on_sample_data():
    assert model.metrics["R2"] > 0.85 and model.metrics["MAE"] < 5000


def test_estimate_is_a_sane_range():
    est = model.estimate(UserProfile(experience_years=3, hours_per_week=20), opp)
    assert 0 <= est.low <= est.monthly_income <= est.high and est.assumptions


def test_more_hours_means_more_income():
    low = model.estimate(UserProfile(experience_years=3, hours_per_week=10), opp).monthly_income
    high = model.estimate(UserProfile(experience_years=3, hours_per_week=30), opp).monthly_income
    assert high > low
