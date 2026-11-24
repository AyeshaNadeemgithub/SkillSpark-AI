"""Evaluate Module 3: path validity, path cost and A* vs. baseline searches.

Run:  python -m evaluation.eval_astar
For every (sample user, opportunity) pair that has missing skills we run A*, uniform-cost search and BFS.
"""
import numpy as np
import pandas as pd

from evaluation.eval_knn import load_users, to_profile
from skillspark.data_loader import load_opportunities
from skillspark.learning_path import SkillGraph, is_valid_plan


def evaluate(verbose: bool = True) -> pd.DataFrame:
    graph, opps, rows = SkillGraph(), load_opportunities(), []
    for u in load_users().itertuples():
        known = set(to_profile(u).skills)
        for o in opps.itertuples():
            if all(s in known for s in o.required_skills):
                continue
            res = {}
            for alg in ("astar", "ucs", "bfs"):
                path, stats = graph.search(known, o.required_skills, alg)
                res[alg] = (stats, is_valid_plan(graph, known, o.required_skills, path))
            rows.append({"user": u.user_id, "opportunity": o.opportunity_id,
                         "valid_all": all(v for _, v in res.values()),
                         "cost_astar": res["astar"][0].cost_hours, "cost_ucs": res["ucs"][0].cost_hours,
                         "cost_bfs": res["bfs"][0].cost_hours,
                         "expanded_astar": res["astar"][0].expanded, "expanded_ucs": res["ucs"][0].expanded,
                         "expanded_bfs": res["bfs"][0].expanded})
    df = pd.DataFrame(rows)
    if verbose:
        print(f"Cases evaluated: {len(df)}")
        print(f"Valid paths (all algorithms): {df.valid_all.mean():.1%}")
        print(f"A* cost == optimal (UCS) in {np.mean(np.isclose(df.cost_astar, df.cost_ucs)):.1%} of cases")
        print(f"BFS cost > optimal in {np.mean(df.cost_bfs > df.cost_ucs + 1e-9):.1%} of cases "
              f"(mean excess {np.mean(df.cost_bfs - df.cost_ucs):.2f} h)")
        print(f"Mean nodes expanded: A*={df.expanded_astar.mean():.1f}  UCS={df.expanded_ucs.mean():.1f}  BFS={df.expanded_bfs.mean():.1f}")
        print(f"Mean plan cost: {df.cost_astar.mean():.1f} hours")
    return df


if __name__ == "__main__":
    evaluate()
