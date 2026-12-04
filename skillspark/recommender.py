"""Module 2 - Intelligent Opportunity Recommendation (K-Nearest Neighbours).

Design
    * Every opportunity and every user is turned into a vector with the SAME layout:
          [ skill_1 ... skill_S | experience_years | hours_per_week | machine | smartphone ]
      For a user the values mean "what I have"; for an opportunity "what is required".
    * sklearn's NearestNeighbors (brute force) finds the opportunities closest to the user.
    * The distance is a custom *suitability distance* (asymmetric on purpose): having MORE
      experience / hours / equipment than required is never penalised, having LESS is.

Tune the weights in config.KNN_WEIGHTS and measure the effect with evaluation/eval_knn.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .config import KNN_WEIGHTS
from .data_loader import load_graph_spec, load_opportunities, load_vocab, skill_label
from .schema import Recommendation, UserProfile


class OpportunityRecommender:
    def __init__(self, opportunities: pd.DataFrame | None = None, skill_ids: list[str] | None = None,
                 weights: dict | None = None):
        self.opps = (opportunities if opportunities is not None else load_opportunities()).reset_index(drop=True)
        self.skill_ids = sorted(skill_ids or load_vocab().keys())
        self.index = {s: i for i, s in enumerate(self.skill_ids)}
        self.S = len(self.skill_ids)
        self.weights = weights or KNN_WEIGHTS
        assert abs(sum(self.weights.values()) - 1.0) < 1e-9, "KNN weights must sum to 1"
        # Skill weight = hours needed to learn it (data/skill_graph.json). Missing "bridal wear" (60 h) is a much
        # bigger gap than missing "taking measurements" (8 h); counting every skill as 1 ranked a 3-skill trainer
        # job above the bridal job for an experienced bridal tailor (BUG-01).
        spec = load_graph_spec()["skills"]
        self.skill_weight = np.array([float(spec[s]["hours"]) if s in spec else 1.0 for s in self.skill_ids])
        self.X = np.vstack([self._opportunity_vector(r) for r in self.opps.itertuples()])
        self.nn = NearestNeighbors(n_neighbors=len(self.opps), algorithm="brute", metric=self._distance)
        self.nn.fit(self.X)

    # ------------------------------------------------------------------ feature engineering
    def _skill_block(self, skills) -> np.ndarray:
        v = np.zeros(self.S)
        for s in skills:
            if s in self.index:
                v[self.index[s]] = 1.0
        return v

    def _opportunity_vector(self, row) -> np.ndarray:
        return np.concatenate([self._skill_block(row.required_skills),
                               [row.min_experience_years, row.hours_per_week, row.needs_machine, row.needs_smartphone]])

    def user_vector(self, p: UserProfile) -> np.ndarray:
        return np.concatenate([self._skill_block(p.skills),
                               [p.experience_years, p.hours_per_week, float(p.has_sewing_machine), float(p.has_smartphone)]])

    # ------------------------------------------------------------------ suitability distance
    def _distance(self, u: np.ndarray, o: np.ndarray) -> float:
        S, w = self.S, self.weights
        wt = self.skill_weight
        required, have = float(np.dot(o[:S], wt)), float(np.dot(u[:S], wt))
        overlap = float(np.dot(u[:S] * o[:S], wt))
        missing = 1 - overlap / required if required else 0.0          # share of required learning hours the user lacks
        unused = 1 - overlap / have if have else 1.0                   # share of the user's skill hours this job ignores
        d_skill = 0.75 * missing + 0.25 * unused
        d_exp = min(1.0, max(0.0, o[S] - u[S]) / 5.0)
        d_hours = min(1.0, max(0.0, o[S + 1] - u[S + 1]) / max(o[S + 1], 1.0))
        d_machine = 1.0 if (o[S + 2] > 0 and u[S + 2] == 0) else 0.0
        d_phone = 1.0 if (o[S + 3] > 0 and u[S + 3] == 0) else 0.0
        return (w["skills"] * d_skill + w["experience"] * d_exp + w["hours"] * d_hours
                + w["machine"] * d_machine + w["smartphone"] * d_phone)

    # ------------------------------------------------------------------ recommend
    def recommend(self, profile: UserProfile, k: int = 5) -> list[Recommendation]:
        k = min(k, len(self.opps))
        dist, idx = self.nn.kneighbors(self.user_vector(profile).reshape(1, -1), n_neighbors=k)
        return [self._explain(profile, self.opps.iloc[i], float(d)) for d, i in zip(dist[0], idx[0])]

    def _explain(self, p: UserProfile, row: pd.Series, distance: float) -> Recommendation:
        have = set(p.skills)
        matched = [s for s in row.required_skills if s in have]
        missing = [s for s in row.required_skills if s not in have]
        notes, blockers = [], []
        notes.append(f"You have {len(matched)} of {len(row.required_skills)} required skills.")
        if p.experience_years >= row.min_experience_years:
            notes.append(f"Experience OK ({p.experience_years:g} yrs; minimum {row.min_experience_years:g}).")
        else:
            notes.append(f"Needs {row.min_experience_years:g}+ yrs experience (you have {p.experience_years:g}).")
        if p.hours_per_week < row.hours_per_week:
            notes.append(f"Typically needs ~{row.hours_per_week:g} h/week; you listed {p.hours_per_week:g}.")
        if row.needs_machine and not p.has_sewing_machine:
            blockers.append("Needs a sewing machine")
        if row.needs_smartphone and not p.has_smartphone:
            blockers.append("Needs a smartphone")
        return Recommendation(
            opportunity_id=row.opportunity_id, title=row.title, category=row.category,
            score=round((1 - distance) * 100, 1), distance=round(distance, 4),
            matched_skills=matched, missing_skills=missing, notes=notes, blockers=blockers)


def describe_skills(skill_ids: list[str]) -> str:
    return ", ".join(skill_label(s) for s in skill_ids) or "-"
