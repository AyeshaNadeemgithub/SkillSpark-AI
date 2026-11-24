"""Evaluate Module 1: precision / recall / F1 of skill extraction on manually labelled descriptions.

Run:  python -m evaluation.eval_nlp
Gold labels (data/nlp_labeled.csv) = skills explicitly stated OR obviously implied by the rules.
NOTE: the starter labels were written together with the vocabulary, so scores are optimistic.
      Add a held-out set of NEW descriptions (ideally from real people) before reporting final numbers.
"""
from collections import defaultdict

import pandas as pd

from skillspark.config import DATA_DIR
from skillspark.nlp_skills import SkillExtractor


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(fuzzy: bool = True, verbose: bool = True) -> dict:
    ex = SkillExtractor(fuzzy=fuzzy)
    df = pd.read_csv(DATA_DIR / "nlp_labeled.csv")
    counts = defaultdict(lambda: [0, 0, 0])               # language -> [tp, fp, fn]
    errors = []
    for row in df.itertuples():
        gold, pred = set(row.gold_skills.split(";")), set(ex.extract(row.text).skill_ids)
        for key in (row.language, "ALL"):
            counts[key][0] += len(gold & pred)
            counts[key][1] += len(pred - gold)
            counts[key][2] += len(gold - pred)
        if gold != pred:
            errors.append((row.id, sorted(pred - gold), sorted(gold - pred)))
    results = {k: prf(*v) for k, v in counts.items()}
    if verbose:
        print(f"{'subset':<12}{'precision':>10}{'recall':>9}{'F1':>8}")
        for k in ["english", "roman_urdu", "urdu", "ALL"]:
            p, r, f = results[k]
            print(f"{k:<12}{p:>10.3f}{r:>9.3f}{f:>8.3f}")
        print(f"\nExamples with errors: {len(errors)} / {len(df)}")
        for id_, extra, missed in errors:
            print(f"  {id_}: false positives={extra}  missed={missed}")
    return results


if __name__ == "__main__":
    print("== with fuzzy matching ==")
    evaluate(True)
    print("\n== exact matching only (ablation) ==")
    evaluate(False)
