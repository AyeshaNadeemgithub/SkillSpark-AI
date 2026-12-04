"""Evaluate Module 1: precision / recall / F1 of skill extraction on manually labelled descriptions.

Run:  python -m evaluation.eval_nlp
Gold labels = skills explicitly stated OR obviously implied by the rules. Three sets, 30-41 sentences each:
  data/nlp_labeled.csv  DEV      written together with the vocabulary -> optimistic, do not report as accuracy
  data/nlp_heldout.csv  DEV-2    written blind, scored once (F1 0.796), then USED to extend the vocabulary
  data/nlp_test.csv     TEST     written blind, never used for tuning -> the number to report
                                 (F1 0.758 before the vocabulary/rule fixes, see docs/BUG_LIST.md)
All three were written by the project team / AI assistant, not by real users. Real user descriptions
would very likely score lower - replace or extend the TEST set with them when possible.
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


def evaluate(fuzzy: bool = True, verbose: bool = True, dataset: str = "nlp_labeled.csv") -> dict:
    ex = SkillExtractor(fuzzy=fuzzy)
    df = pd.read_csv(DATA_DIR / dataset)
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
    for name, file in [("DEV (optimistic)", "nlp_labeled.csv"), ("DEV-2 (used for tuning)", "nlp_heldout.csv"),
                       ("TEST (report this one)", "nlp_test.csv")]:
        print(f"\n==== {name}: {file} ====")
        print("-- with fuzzy matching --")
        evaluate(True, dataset=file)
        print("-- exact matching only (ablation) --")
        evaluate(False, dataset=file)
