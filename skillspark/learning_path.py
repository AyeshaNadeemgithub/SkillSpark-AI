from __future__ import annotations

import heapq
import itertools
from collections import deque

import networkx as nx

from .config import STUDY_HOURS_PER_WEEK
from .data_loader import load_activities, load_graph_spec
from .schema import LearningPlan, PathStep, SearchStats


class SkillGraph:
    def __init__(self, spec: dict | None = None):
        spec = spec or load_graph_spec()
        self.discount = spec["related_discount"]
        self.graph = nx.DiGraph()
        self.related: dict[str, set[str]] = {s: set() for s in spec["skills"]}
        for skill, d in spec["skills"].items():
            self.graph.add_node(skill, hours=d["hours"])
        for skill, d in spec["skills"].items():
            for pre in d["prereqs"]:
                self.graph.add_edge(pre, skill)
            for rel in d["related"]:
                self.related[skill].add(rel)
                self.related[rel].add(skill)
        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError("Skill prerequisite graph must be acyclic")

    def hours(self, skill: str) -> float:
        return self.graph.nodes[skill]["hours"]

    def prereqs(self, skill: str) -> list[str]:
        return list(self.graph.predecessors(skill))

    def cost(self, skill: str, have: frozenset[str] | set[str]) -> float:
        base = self.hours(skill)
        return base * (1 - self.discount) if self.related[skill] & set(have) else base

    def min_cost(self, skill: str, reachable: set[str]) -> float:
        base = self.hours(skill)
        return base * (1 - self.discount) if self.related[skill] & reachable else base

    def needed_skills(self, targets: list[str], known: set[str]) -> set[str]:
        needed: set[str] = set()
        stack = [t for t in targets if t not in known]
        while stack:
            s = stack.pop()
            if s in needed or s in known:
                continue
            needed.add(s)
            stack.extend(self.prereqs(s))
        return needed

    def search(self, known: set[str], targets: list[str], algorithm: str = "astar") -> tuple[list[str], SearchStats]:
        known = {k for k in known if k in self.graph}
        needed = frozenset(self.needed_skills([t for t in targets if t in self.graph], known))
        counter = itertools.count()
        reachable = known | needed
        floor = {s: self.min_cost(s, reachable) for s in needed}

        cheapest = min(floor.values(), default=0.0)

        def h(learned: frozenset) -> float:
            if algorithm == "astar":
                return sum(floor[s] for s in needed - learned)
            if algorithm == "astar_count":
                return len(needed - learned) * cheapest
            return 0.0

        def successors(learned: frozenset):
            have = known | learned
            for s in sorted(needed - learned):
                if all(p in have for p in self.prereqs(s)):
                    yield s, learned | {s}, self.cost(s, have)

        start = frozenset()
        expanded = generated = 0
        if algorithm == "bfs":
            queue = deque([(start, [], 0.0)])
            seen = {start}
            while queue:
                state, path, cost = queue.popleft()
                expanded += 1
                if state == needed:
                    return path, SearchStats("BFS (ignores cost)", round(cost, 2), expanded, generated, path)
                for s, nxt, c in successors(state):
                    if nxt not in seen:
                        seen.add(nxt)
                        generated += 1
                        queue.append((nxt, path + [s], cost + c))
            return [], SearchStats("BFS (ignores cost)", 0.0, expanded, generated, [])

        frontier = [(h(start), h(start), next(counter), 0.0, start, [])]
        best_g = {start: 0.0}
        name = {"astar": "A*", "astar_count": "A* (count heuristic)"}.get(algorithm, "Uniform-cost (h=0)")
        while frontier:
            f, _, _, g, state, path = heapq.heappop(frontier)
            if g > best_g.get(state, float("inf")):
                continue
            expanded += 1
            if state == needed:
                return path, SearchStats(name, round(g, 2), expanded, generated, path)
            for s, nxt, c in successors(state):
                ng = g + c
                if ng < best_g.get(nxt, float("inf")):
                    best_g[nxt] = ng
                    generated += 1
                    hn = h(nxt)
                    heapq.heappush(frontier, (round(ng + hn, 6), round(hn, 6), next(counter), ng, nxt, path + [s]))
        return [], SearchStats(name, 0.0, expanded, generated, [])

    def plan(self, known: set[str], opportunity_id: str, required: list[str],
             study_hours_per_week: float = STUDY_HOURS_PER_WEEK) -> LearningPlan:
        missing = [s for s in required if s not in known]
        path, astar = self.search(known, required, "astar")
        baselines = [self.search(known, required, "ucs")[1], self.search(known, required, "bfs")[1]]
        steps, have, total = [], set(known), 0.0
        for i, s in enumerate(path, 1):
            c = self.cost(s, have)
            total += c
            discounted = c < self.hours(s)
            steps.append(PathStep(
                order=i, skill_id=s, hours=round(c, 1), cumulative_hours=round(total, 1),
                prerequisites=self.prereqs(s),
                note="20% faster because you know a related skill" if discounted else ""))
            have.add(s)
        return LearningPlan(opportunity_id=opportunity_id, missing_skills=missing, steps=steps,
                            total_hours=round(total, 1), weeks=round(total / max(study_hours_per_week, 0.1), 1),
                            astar=astar, baselines=baselines)


def activities_for(skill_id: str, hours: float) -> list[dict]:
    out = []
    for a in load_activities().get(skill_id, []):
        out.append({"type": a["type"], "en": a["en"], "ur": a["ur"], "hours": round(hours * a["share"] * 2) / 2})
    return out


def fit_deadline(total_hours: float, study_hours_per_week: float, deadline_weeks: float | None) -> dict:
    pace = max(float(study_hours_per_week), 0.1)
    weeks_needed = round(total_hours / pace, 1)
    if not deadline_weeks:
        return {"weeks": weeks_needed, "feasible": True, "needed_pace": pace}
    needed_pace = round(total_hours / float(deadline_weeks), 1)
    return {"weeks": weeks_needed, "feasible": weeks_needed <= deadline_weeks + 1e-9, "needed_pace": needed_pace}


def is_valid_plan(graph: SkillGraph, known: set[str], required: list[str], path: list[str]) -> bool:
    have = set(known)
    for s in path:
        if any(p not in have for p in graph.prereqs(s)):
            return False
        have.add(s)
    return all(r in have for r in required)
