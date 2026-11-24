import pytest

from skillspark.learning_path import SkillGraph, is_valid_plan

g = SkillGraph()


@pytest.mark.parametrize("known,required", [
    (set(), ["bridal_wear"]),
    ({"basic_stitching"}, ["hand_embroidery", "machine_embroidery", "beadwork", "machine_stitching"]),
    (set(), ["online_selling", "social_media_marketing", "product_photography"]),
])
def test_valid_and_optimal(known, required):
    path, astar = g.search(known, required, "astar")
    _, ucs = g.search(known, required, "ucs")
    assert is_valid_plan(g, known, required, path)
    assert astar.cost_hours == pytest.approx(ucs.cost_hours)       # A* is optimal
    assert astar.expanded <= ucs.expanded                           # and never does more work than h=0


def test_nothing_to_learn_gives_empty_plan():
    plan = g.plan({"measurements", "fabric_knowledge", "pattern_cutting"}, "O13", ["pattern_cutting", "measurements", "fabric_knowledge"])
    assert plan.steps == [] and plan.total_hours == 0 and plan.missing_skills == []


def test_prerequisites_are_added_and_ordered():
    plan = g.plan(set(), "O05", ["bridal_wear"])
    order = [s.skill_id for s in plan.steps]
    assert "dress_stitching" in order and order.index("basic_stitching") < order.index("machine_stitching") < order.index("dress_stitching")
    assert order[-1] == "bridal_wear"


def test_related_skill_discount_applies():
    a = g.plan({"basic_stitching"}, "x", ["beadwork"]).total_hours
    b = g.plan({"basic_stitching", "handicrafts"}, "x", ["beadwork"]).total_hours
    assert b == pytest.approx(a * 0.8)
