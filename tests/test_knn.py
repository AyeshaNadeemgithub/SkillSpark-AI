import pytest

from skillspark.recommender import OpportunityRecommender
from skillspark.schema import UserProfile

rec = OpportunityRecommender()


def profile(**kw):
    base = dict(skills=[], experience_years=0, hours_per_week=40, has_sewing_machine=True, has_smartphone=True)
    base.update(kw)
    return UserProfile(**base)


def test_perfect_match_ranks_first_with_high_score():
    o = rec.opps[rec.opps.opportunity_id == "O07"].iloc[0]
    top = rec.recommend(profile(skills=list(o.required_skills)), k=3)[0]
    assert top.opportunity_id == "O07" and top.score > 95 and not top.missing_skills


def test_scores_sorted_and_in_range():
    recs = rec.recommend(profile(skills=["basic_stitching"]), k=10)
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True) and all(0 <= s <= 100 for s in scores)


def test_missing_machine_is_flagged_and_lowers_score():
    skills = ["basic_stitching", "machine_stitching", "measurements", "clothing_alterations"]
    with_m = next(r for r in rec.recommend(profile(skills=skills), len(rec.opps)) if r.opportunity_id == "O02")
    without = next(r for r in rec.recommend(profile(skills=skills, has_sewing_machine=False), len(rec.opps)) if r.opportunity_id == "O02")
    assert "Needs a sewing machine" in without.blockers and without.score < with_m.score


def test_extra_experience_is_not_penalised():
    skills = ["pattern_cutting", "measurements", "fabric_knowledge"]
    a = rec.recommend(profile(skills=skills, experience_years=1), len(rec.opps))
    b = rec.recommend(profile(skills=skills, experience_years=20), len(rec.opps))
    sa = {r.opportunity_id: r.score for r in a}
    sb = {r.opportunity_id: r.score for r in b}
    assert all(sb[k] >= sa[k] for k in sa)


def test_weights_must_sum_to_one():
    with pytest.raises(AssertionError):
        OpportunityRecommender(weights={"skills": 0.5, "experience": 0.1, "hours": 0.1, "machine": 0.1, "smartphone": 0.1})
