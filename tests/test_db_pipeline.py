from skillspark import db
from skillspark.pipeline import SkillSparkPipeline
from skillspark.schema import UserProfile


def test_db_roundtrip(tmp_path):
    path = tmp_path / "t.db"
    pid = db.save_profile(UserProfile(name="Ayesha", skills=["basic_stitching"], experience_years=2), path)
    assert db.load_profile(pid, path).skills == ["basic_stitching"]
    assert db.list_profiles(path)[0][1] == "Ayesha" and db.load_profile(999, path) is None


def test_pipeline_end_to_end():
    p = SkillSparkPipeline()
    ex = p.analyse_text("Main ghar par ladies suit ki silai karti hoon, 6 saal ka tajurba hai.")
    profile, _ = p.build_profile("T", "", ex.skill_ids, ex.experience_years or 0, 20, True, True)
    top = p.recommend(profile, 3)
    assert len(top) == 3
    plan = p.plan_learning(profile, top[0].opportunity_id)
    est = p.estimate_income(profile, top[0].opportunity_id)
    assert plan.total_hours >= 0 and est.monthly_income >= 0
