import pytest

from skillspark.nlp_skills import SkillExtractor, apply_resource_rules, detect_language, normalize_text

ex = SkillExtractor()


def ids(text):
    return set(ex.extract(text).skill_ids)


def test_normalisation_unifies_urdu_variants_and_digits():
    assert normalize_text("كڑھائی") == normalize_text("کڑہائی")          # Arabic ك / ھ variants
    assert "5" in normalize_text("۵ سال").split()                          # Urdu digit -> ASCII


def test_roman_urdu_spelling_variants():
    assert "hand_embroidery" in ids("kadhai") and "hand_embroidery" in ids("karhai")


def test_three_languages():
    assert "dress_stitching" in ids("I stitch ladies suits")
    assert "dress_stitching" in ids("main ladies suit ki silai karti hoon")
    assert "dress_stitching" in ids("میں لیڈیز سوٹ کی سلائی کرتی ہوں")


def test_longest_phrase_wins():
    assert ids("machine embroidery") == {"machine_embroidery", "machine_stitching", "basic_stitching"}  # not plain embroidery


def test_negation_english_and_urdu():
    r = ex.extract("I can sew but I cannot do embroidery.")
    assert "hand_embroidery" not in r.skill_ids and [m.skill_id for m in r.negated] == ["hand_embroidery"]
    r = ex.extract("mujhe silai aati hai lekin kadhai nahi aati")
    assert "basic_stitching" in r.skill_ids and "hand_embroidery" not in r.skill_ids


def test_rule_inference_marks_method():
    r = ex.extract("bridal dress")
    methods = {m.skill_id: m.method for m in r.matches}
    assert methods["bridal_wear"] == "exact" and methods["dress_stitching"] == "rule" and methods["basic_stitching"] == "rule"


def test_fuzzy_typos_and_ablation():
    assert "hand_embroidery" in ids("I do embrodery")
    assert "hand_embroidery" not in SkillExtractor(fuzzy=False).extract("I do embrodery").skill_ids


def test_short_words_are_not_fuzzy_matched():
    assert "machine_stitching" not in ids("main silai karti hoon")


@pytest.mark.parametrize("text,years,hours", [
    ("6 saal ka tajurba", 6, None), ("۵ سال کا تجربہ", 5, None), ("3 years experience", 3, None),
    ("6 months", 0.5, None), ("20 hours a week", None, 20), ("roz 4 ghante", None, 24)])
def test_numbers(text, years, hours):
    r = ex.extract(text)
    assert r.experience_years == years and r.hours_per_week == hours


def test_language_detection():
    assert detect_language("میں سلائی کرتی ہوں") == "urdu"
    assert detect_language("main silai karti hoon aur kadhai bhi") == "roman_urdu"
    assert detect_language("I stitch clothes at home") == "english"


def test_resource_rule():
    skills, notes = apply_resource_rules(["basic_stitching"], True)
    assert "machine_stitching" in skills and notes
    assert apply_resource_rules(["basic_stitching"], False)[0] == ["basic_stitching"]
