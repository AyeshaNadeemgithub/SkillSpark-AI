import sqlite3

from skillspark import db
from skillspark.pipeline import SkillSparkPipeline
from skillspark.schema import UserProfile


def test_db_roundtrip(tmp_path):
    path = tmp_path / "t.db"
    pid = db.save_profile(UserProfile(name="Ayesha", skills=["basic_stitching"], experience_years=2), path)
    assert db.load_profile(pid, path).skills == ["basic_stitching"]
    assert db.list_profiles(path)[0][1] == "Ayesha" and db.load_profile(999, path) is None


def test_db_has_the_five_trd_tables_with_reference_data(tmp_path):
    path = tmp_path / "t.db"
    db.list_profiles(path)
    conn = sqlite3.connect(path)
    tables = {t for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"users", "user_skills", "opportunities", "learning_activities", "predictions"} <= tables
    assert conn.execute("SELECT COUNT(*) FROM opportunities").fetchone()[0] >= 15
    assert conn.execute("SELECT COUNT(*) FROM learning_activities").fetchone()[0] >= 24


def test_prediction_is_saved_and_linked_to_user(tmp_path):
    path = tmp_path / "t.db"
    p = SkillSparkPipeline()
    profile = UserProfile(name="T", skills=["basic_stitching", "machine_stitching"], experience_years=3, hours_per_week=20,
                          has_sewing_machine=True)
    uid = db.save_profile(profile, path)
    db.save_prediction(uid, "O02", p.estimate_income(profile, "O02"), path)
    rows = db.list_predictions(uid, path)
    assert len(rows) == 1 and rows[0][1].startswith("Clothing alterations") and rows[0][5:7] == ("PKR", "month")


def test_old_profiles_table_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE profiles (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, profile_json TEXT, created_at TEXT)")
    conn.execute("INSERT INTO profiles (name, profile_json, created_at) VALUES (?, ?, ?)",
                 ("Old", '{"name": "Old", "skills": ["beadwork"], "experience_years": 1}', "2026-01-01T00:00:00"))
    conn.commit()
    conn.close()
    (uid, name, _), = db.list_profiles(path)
    assert name == "Old" and db.load_profile(uid, path).skills == ["beadwork"]


def test_pipeline_end_to_end():
    p = SkillSparkPipeline()
    ex = p.analyse_text("Main ghar par ladies suit ki silai karti hoon, 6 saal ka tajurba hai.")
    profile, _ = p.build_profile("T", "", ex.skill_ids, ex.experience_years or 0, 20, True, True)
    top = p.recommend(profile, 3)
    assert len(top) == 3
    plan = p.plan_learning(profile, top[0].opportunity_id)
    est = p.estimate_income(profile, top[0].opportunity_id)
    assert plan.total_hours >= 0 and est.monthly_income >= 0
