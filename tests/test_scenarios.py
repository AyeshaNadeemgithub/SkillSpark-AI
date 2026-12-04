"""10 end-to-end scenarios (3 Urdu, 3 Roman Urdu, 3 English, 1 invalid) through the whole pipeline:
text -> NLP skills -> profile -> KNN top 3 -> A* learning plan -> income estimate.

Known problems are marked `xfail(strict=True)` and listed in docs/BUG_LIST.md. When a teammate fixes one,
that test starts passing, pytest reports XPASS as a failure, and the xfail marker should be removed.
"""
import pytest

from skillspark.pipeline import SkillSparkPipeline

pipe = SkillSparkPipeline()

# id, text, skills that must be found, opportunity that must be in the top 3, expected experience / hours
SCENARIOS = [
    ("UR1", "میں گھر پر لیڈیز سوٹ کی سلائی کرتی ہوں اور ناپ بھی خود لیتی ہوں۔ ۵ سال کا تجربہ ہے۔ روزانہ 4 گھنٹے کام کرتی ہوں۔",
     {"dress_stitching", "measurements", "basic_stitching"}, "O01", 5, 24),
    ("UR2", "مجھے ہاتھ کی کڑھائی آتی ہے اور میں موتیوں کا کام بھی کرتی ہوں۔",
     {"hand_embroidery", "beadwork"}, "O03", None, None),
    ("UR3", "میں کروشیا سے سویٹر بناتی ہوں اور واٹس ایپ پر بیچتی ہوں۔",
     {"crochet_knitting"}, "O12", None, None),
    ("RU1", "Main ghar par ladies suit ki silai karti hoon aur kadhai bhi aati hai. 6 saal ka tajurba hai, roz 4 ghante kaam karti hoon.",
     {"dress_stitching", "basic_stitching", "hand_embroidery"}, "O01", 6, 24),
    ("RU2", "Mujhe kapron ki alteration aur fall pico ka kaam aata hai, machine bhi hai.",
     {"clothing_alterations", "fall_pico"}, "O02", None, None),
    ("RU3", "Main bachon ke kapre silti hoon, 2 saal se, hafte mein 20 ghante.",
     {"kids_wear", "dress_stitching"}, "O06", 2, 20),
    ("EN1", "I stitch bridal dresses and do hand embroidery at home. I also take orders on WhatsApp. 8 years of experience.",
     {"bridal_wear", "hand_embroidery", "dress_stitching"}, "O05", 8, None),
    ("EN2", "I make crochet baby sets and sell them on Instagram.",
     {"crochet_knitting"}, "O29", None, None),        # was O12; O29 "Crochet baby items sold online" added 2026-12-04
    ("EN3", "I take measurements and cut patterns for tailors in my area. 3 years experience, 15 hours a week.",
     {"measurements", "pattern_cutting"}, "O13", 3, 15),
]


def run(text, machine=True, phone=True):
    ex = pipe.analyse_text(text)
    profile, _ = pipe.build_profile("test", text, ex.skill_ids, ex.experience_years or 0,
                                    ex.hours_per_week or 15, machine, phone)
    top = pipe.recommend(profile, 3)
    plan = pipe.plan_learning(profile, top[0].opportunity_id)
    income = pipe.estimate_income(profile, top[0].opportunity_id)
    return ex, top, plan, income


@pytest.mark.parametrize("sid,text,skills,opp,exp,hours", SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_scenario(sid, text, skills, opp, exp, hours):
    ex, top, plan, income = run(text)
    assert skills <= set(ex.skill_ids), f"missing skills: {skills - set(ex.skill_ids)}"
    assert opp in [r.opportunity_id for r in top]
    if exp is not None:
        assert ex.experience_years == exp
    if hours is not None:
        assert ex.hours_per_week == hours
    assert [r.score for r in top] == sorted((r.score for r in top), reverse=True)
    assert plan.total_hours >= 0
    assert 0 <= income.low <= income.monthly_income <= income.high


@pytest.mark.parametrize("text", ["", "   ", "I can operate a spaceship."], ids=["empty", "spaces", "unsupported"])
def test_invalid_input_finds_no_skills_and_does_not_crash(text):
    ex = pipe.analyse_text(text)
    assert ex.skill_ids == []


# ------------------------------------------------------------------ regression tests for fixed bugs (docs/BUG_LIST.md)
@pytest.mark.xfail(strict=True, reason="BUG-12: after O18 school uniforms was added, O18 ranks 1st and O05 2nd")
def test_bug01_bridal_user_gets_bridal_opportunity_first():
    _, top, _, _ = run(SCENARIOS[6][1])
    assert top[0].opportunity_id == "O05"


def test_bug02_beaded_jewellery_is_beadwork():
    assert "beadwork" in pipe.analyse_text("I make beaded jewellery at home.").skill_ids


@pytest.mark.parametrize("text", ["I make crochet baby sets and sell them on Instagram.",
                                  "میں کروشیا سے سویٹر بناتی ہوں اور واٹس ایپ پر بیچتی ہوں۔"], ids=["en", "ur"])
def test_bug03_selling_online_is_detected(text):
    assert "online_selling" in pipe.analyse_text(text).skill_ids


def test_bug04_customer_word_tailors_is_not_a_skill():
    assert "dress_stitching" not in pipe.analyse_text("I cut patterns for tailors in my area.").skill_ids


def test_bug07_negation_three_words_back():
    """BUG-07: 'never used a sewing machine' must not give machine_stitching."""
    skills = pipe.analyse_text("I have never used a sewing machine but I can do hand stitching.").skill_ids
    assert "machine_stitching" not in skills and "basic_stitching" in skills


# ------------------------------------------------------------------ cooking skill (added 2026-12-03, BUG-11)
@pytest.mark.parametrize("text", ["Main cooking karti hon", "I cook at home and make lunch boxes.",
                                  "Main ghar par khana banati hoon", "میں گھر پر کھانا پکاتی ہوں۔"],
                         ids=["user-profile", "en", "roman", "ur"])
def test_bug11_cooking_is_recognised(text):
    assert pipe.analyse_text(text).skill_ids == ["cooking"]


@pytest.mark.parametrize("text", ["I do not cook.", "Main cooking nahi karti."], ids=["en", "roman"])
def test_bug11_cooking_negation(text):
    assert "cooking" not in pipe.analyse_text(text).skill_ids


def test_bug11_cook_gets_food_opportunities_with_income_and_path():
    profile, top, plan, income = run("Main cooking karti hon. 5 saal ka tajurba, roz 4 ghante.", machine=False, phone=False)
    # Since 2026-12-04 there are 5 food opportunities; the top two must be food, with the tiffin service among them.
    assert {top[0].category, top[1].category} == {"food"}
    assert "O16" in {top[0].opportunity_id, top[1].opportunity_id}
    assert plan.missing_skills and income.monthly_income > 0
