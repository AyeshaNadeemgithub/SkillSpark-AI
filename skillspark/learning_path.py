"""Module 3 - Personalised Learning Pathway (A* search over a skill-prerequisite graph).

Problem formulation
    * Graph (NetworkX DiGraph): node = skill, edge A -> B means "A is a prerequisite of B".
      Node attribute `hours` = estimated learning effort.
    * State  = set of skills learned so far on this plan (on top of what the user already knows).
    * Action = learn one skill whose prerequisites are all known.
    * Cost   = hours to learn it. Learning a skill is `related_discount` (20%) cheaper if the user already
               knows a RELATED skill (e.g. machine embroidery is easier after hand embroidery),
               so the ORDER of learning matters and search is meaningful.
    * Goal   = every skill the opportunity needs (plus its missing prerequisites) has been learned.
    * Heuristic h(state) = sum of the cheapest POSSIBLE cost of each skill still to learn. A skill only gets the
               discount in h if one of its related skills is already known or must be learned anyway.
               -> admissible (never overestimates) and consistent, so A* returns an optimal plan.

Baselines for evaluation: uniform-cost search (A* with h = 0) and breadth-first search (ignores cost).
"""
from __future__ import annotations

import heapq
import itertools
from collections import deque

import networkx as nx

from .config import STUDY_HOURS_PER_WEEK
from .data_loader import load_graph_spec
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
            for rel in d["related"]:                      # treat "related" as symmetric
                self.related[skill].add(rel)
                self.related[rel].add(skill)
        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError("Skill prerequisite graph must be acyclic")

    # -- helpers -------------------------------------------------------------
    def hours(self, skill: str) -> float:
        return self.graph.nodes[skill]["hours"]

    def prereqs(self, skill: str) -> list[str]:
        return list(self.graph.predecessors(skill))

    def cost(self, skill: str, have: frozenset[str] | set[str]) -> float:
        base = self.hours(skill)
        return base * (1 - self.discount) if self.related[skill] & set(have) else base

    def min_cost(self, skill: str, reachable: set[str]) -> float:
        """Cheapest this skill can possibly cost: discounted only if a related skill can be known by then."""
        base = self.hours(skill)
        return base * (1 - self.discount) if self.related[skill] & reachable else base

    def needed_skills(self, targets: list[str], known: set[str]) -> set[str]:
        """Targets + all transitive prerequisites that the user does not know yet."""
        needed: set[str] = set()
        stack = [t for t in targets if t not in known]
        while stack:
            s = stack.pop()
            if s in needed or s in known:
                continue
            needed.add(s)
            stack.extend(self.prereqs(s))
        return needed

    # -- search ----------------------------------------------------------------
    def search(self, known: set[str], targets: list[str], algorithm: str = "astar") -> tuple[list[str], SearchStats]:
        """algorithm: 'astar' | 'ucs' (uniform cost, h=0) | 'bfs' (ignores costs)."""
        known = {k for k in known if k in self.graph}
        needed = frozenset(self.needed_skills([t for t in targets if t in self.graph], known))
        counter = itertools.count()
        reachable = known | needed
        floor = {s: self.min_cost(s, reachable) for s in needed}      # per-skill lower bound used by h

        def h(learned: frozenset) -> float:
            return sum(floor[s] for s in needed - learned) if algorithm == "astar" else 0.0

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

        # heap entries: (f, h, tie-breaker, g, state, path). Equal f -> smaller h first = the deeper state,
        # so A* dives towards the goal instead of exploring every equally-costly branch.
        frontier = [(h(start), h(start), next(counter), 0.0, start, [])]
        best_g = {start: 0.0}
        name = "A*" if algorithm == "astar" else "Uniform-cost (h=0)"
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

    # -- plan for the UI ---------------------------------------------------------
    def plan(self, known: set[str], opportunity_id: str, required: list[str]) -> LearningPlan:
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
                            total_hours=round(total, 1), weeks=round(total / STUDY_HOURS_PER_WEEK, 1),
                            astar=astar, baselines=baselines)


def is_valid_plan(graph: SkillGraph, known: set[str], required: list[str], path: list[str]) -> bool:
    """Path validity check used by the evaluation: prerequisites respected and all required skills covered."""
    have = set(known)
    for s in path:
        if any(p not in have for p in graph.prereqs(s)):
            return False
        have.add(s)
    return all(r in have for r in required)
