"""Evaluate Module 2: Precision@3 of the KNN recommender vs. baselines on human-judged sample users.

Run:  python -m evaluation.eval_knn
Gold = data/users_sample.csv column `relevant_opportunities` (judged by hand, NOT produced by the model).
"""
from math import comb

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
        significance(rprec["suitability KNN (ours)"], rprec["cosine KNN (skills only)"])
    return summary


def significance(ours: list[float], base: list[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Is 'ours' really better than the baseline, or is the gap noise? With 12 users it is usually noise.
    * Sign test: count users where ours wins / loses (ties dropped); two-sided exact binomial p-value.
    * Paired bootstrap: 95% interval of the mean per-user difference."""
    diff = np.array(ours) - np.array(base)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    n = wins + losses
    p_sign = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(wins, losses) + 1)) / 2 ** n) if n else 1.0
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\nOurs vs cosine (R-precision, paired over {len(diff)} users): wins={wins} losses={losses} ties={len(diff) - n}")
    print(f"  sign test p = {p_sign:.3f}   mean difference = {diff.mean():+.3f}   95% bootstrap CI = [{lo:+.3f}, {hi:+.3f}]")
    verdict = "NOT significant" if (p_sign >= 0.05 or lo <= 0) else "significant"
    print(f"  -> difference is {verdict} at the 5% level. Report it as such; more labelled users are needed.")
    return {"wins": wins, "losses": losses, "p_sign": p_sign, "ci": (float(lo), float(hi))}


if __name__ == "__main__":
    evaluate()
