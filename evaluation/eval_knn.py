"""Evaluate Module 2: Precision@3 of the KNN recommender vs. baselines on human-judged sample users.

Run:  python -m evaluation.eval_knn
Gold = data/users_sample.csv column `relevant_opportunities` (judged by hand, NOT produced by the model).
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from skillspark.config import DATA_DIR
from skillspark.recommender import OpportunityRecommender
from skillspark.schema import UserProfile


def load_users() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "users_sample.csv")


def to_profile(row) -> UserProfile:
    return UserProfile(name=row.user_id, skills=row.skills.split(";"), experience_years=row.experience_years,
                       hours_per_week=row.hours_per_week, has_sewing_machine=bool(row.has_sewing_machine),
                       has_smartphone=bool(row.has_smartphone))


def precision_at_k(ranked: list[str], gold: set[str], k: int = 3) -> float:
    return len(set(ranked[:k]) & gold) / k


def r_precision(ranked: list[str], gold: set[str]) -> float:
    """Precision at k = |gold|. Fairer than P@3 when a user has fewer than 3 relevant opportunities."""
    return len(set(ranked[:len(gold)]) & gold) / len(gold)


def evaluate(k: int = 3, verbose: bool = True) -> dict:
    users = load_users()
    rec = OpportunityRecommender()
    ids = list(rec.opps.opportunity_id)
    # baseline 1: plain cosine KNN on skills only
    cos = NearestNeighbors(n_neighbors=len(ids), metric="cosine").fit(rec.X[:, :rec.S])
    scores = {"suitability KNN (ours)": [], "cosine KNN (skills only)": [], "random (expected)": []}
    rprec = {name: [] for name in scores}
    for row in users.itertuples():
        gold, prof = set(row.relevant_opportunities.split(";")), to_profile(row)
        ours = [r.opportunity_id for r in rec.recommend(prof, k=len(ids))]
        _, idx = cos.kneighbors(rec.user_vector(prof)[:rec.S].reshape(1, -1))
        scores["suitability KNN (ours)"].append(precision_at_k(ours, gold, k))
        scores["cosine KNN (skills only)"].append(precision_at_k([ids[i] for i in idx[0]], gold, k))
        scores["random (expected)"].append(len(gold) / len(ids))
        rprec["suitability KNN (ours)"].append(r_precision(ours, gold))
        rprec["cosine KNN (skills only)"].append(r_precision([ids[i] for i in idx[0]], gold))
        rprec["random (expected)"].append(len(gold) / len(ids))
        if verbose:
            print(f"{row.user_id}: top-{k} = {ours[:k]}  gold = {sorted(gold)}  P@{k} = {scores['suitability KNN (ours)'][-1]:.2f}")
    summary = {name: float(np.mean(v)) for name, v in scores.items()}
    r_summary = {name: float(np.mean(v)) for name, v in rprec.items()}
    if verbose:
        print(f"\nMean over {len(users)} users        P@{k}   R-precision")
        for name in summary:
            print(f"  {name:<28}{summary[name]:.3f}   {r_summary[name]:.3f}")
        print("(P@3 cannot exceed 0.67 for users with only 2 relevant opportunities - use R-precision to compare.)")
    return summary


if __name__ == "__main__":
    evaluate()
