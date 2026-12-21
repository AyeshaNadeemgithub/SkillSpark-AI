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
    assert astar.cost_hours == pytest.approx(ucs.cost_hours)
    assert astar.expanded <= ucs.expanded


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


from skillspark.data_loader import load_activities, load_graph_spec
from skillspark.learning_path import activities_for, fit_deadline


@pytest.mark.parametrize("known,required", [
    (set(), ["bridal_wear"]),
    ({"basic_stitching"}, ["hand_embroidery", "machine_embroidery", "beadwork", "machine_stitching"]),
    (set(), ["online_selling", "social_media_marketing", "product_photography", "teaching_training"]),
])
def test_count_heuristic_is_also_optimal_but_less_informed(known, required):
    _, ucs = g.search(known, required, "ucs")
    _, count = g.search(known, required, "astar_count")
    _, ours = g.search(known, required, "astar")
    assert count.cost_hours == pytest.approx(ucs.cost_hours)
    assert ours.expanded <= count.expanded <= ucs.expanded


def test_synthetic_graph_is_acyclic_and_astar_is_optimal():
    from evaluation.eval_heuristics import synthetic_cases
    for graph, known, targets in synthetic_cases(60, count=5):
        path, a = graph.search(known, targets, "astar")
        _, u = graph.search(known, targets, "ucs")
        assert is_valid_plan(graph, known, targets, path) and a.cost_hours == pytest.approx(u.cost_hours)
        assert a.expanded <= u.expanded


def test_deadline_feasible_and_impossible():
    assert fit_deadline(40, 8, None) == {"weeks": 5.0, "feasible": True, "needed_pace": 8.0}
    ok = fit_deadline(40, 8, 6)
    assert ok["feasible"] and ok["weeks"] == 5.0
    late = fit_deadline(40, 8, 4)
    assert not late["feasible"] and late["needed_pace"] == 10.0


def test_study_pace_changes_weeks_not_hours():
    slow = g.plan(set(), "O05", ["bridal_wear"], study_hours_per_week=4)
    fast = g.plan(set(), "O05", ["bridal_wear"], study_hours_per_week=16)
    assert slow.total_hours == fast.total_hours and slow.weeks == pytest.approx(4 * fast.weeks, rel=0.02)


def test_every_skill_has_learning_activities():
    acts = load_activities()
    assert set(acts) == set(load_graph_spec()["skills"])
    for skill, items in acts.items():
        assert len(items) >= 2 and sum(a["share"] for a in items) == pytest.approx(1.0), skill
        assert all(a["en"] and a["ur"] and a["type"] in {"watch", "practise", "project"} for a in items), skill


def test_activity_hours_add_up_to_step_hours():
    acts = activities_for("pattern_cutting", 25)
    assert sum(a["hours"] for a in acts) == pytest.approx(25, abs=0.5)
