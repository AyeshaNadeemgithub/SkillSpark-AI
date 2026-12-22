# Task brief: Ayesha Nadeem
**Role:** NLP, KNN recommendation, architecture and integration
**Branch:** `ayesha/nlp-knn`

## Your files
`skillspark/nlp_skills.py`, `skillspark/recommender.py`, `data/skills_vocab.json`, `data/nlp_labeled.csv`,
`evaluation/eval_nlp.py`, `evaluation/eval_knn.py`, `tests/test_nlp.py`, `tests/test_knn.py`,
and ownership of the interfaces in `skillspark/schema.py` and `skillspark/pipeline.py`.

## What already works
- **Module 1:** Unicode/Urdu normalisation, Roman-Urdu spelling keys, longest-phrase dictionary matching, token-wise fuzzy matching,
  negation ("kadhai nahi aati", "cannot do embroidery"), rule-based skill implications, extraction of years and hours.
  Dev-set F1 = 1.00 with fuzzy matching, 0.96 without (the dev set is small and written with the vocabulary, so this is optimistic).
- **Module 2:** KNN (`sklearn NearestNeighbors`, brute force) with a custom, deliberately asymmetric *suitability distance*:
  extra experience, hours or equipment is never penalised, a shortfall is. Output: score 0-100, matched/missing skills, blockers, notes.
  R-precision = 0.90 on 12 users, same as a plain cosine baseline.

## Your tasks, in order
**A. Understand it (first)**
1. Run `python -m pytest -q` and `python -m evaluation.eval_nlp` and `eval_knn`. Read both modules fully.
2. Prepare a 5-minute explanation of the NLP pipeline (normalise, n-grams, longest match, fuzzy, negation, rules) and of the KNN distance formula.

**B. Module 1 - NLP**
3. **Grow the vocabulary with real phrasing.** Ask tailors, family, neighbours (with their consent) to describe their work in their own words.
   Add at least 30 new synonyms per language to `data/skills_vocab.json`. `tests/test_data.py` will catch duplicate phrases.
4. **Build a held-out test set** `data/nlp_heldout.csv` (same columns as `nlp_labeled.csv`): 40+ new descriptions, at least 10 per language,
   including misspellings and mixed Roman/Urdu text. **Label them before running the system on them.** This is the F1 you report.
5. **Fix two known limitations** (pick two): number words ("paanch saal", "five years"); more negation patterns ("bina", "seekhna chahti hoon" = wants to learn, not "can do");
   mixed-script sentences; extra normalisation for common Roman-Urdu variants.
6. **Error analysis:** group the mistakes on the held-out set by cause (spelling, missing synonym, negation, ambiguity) and put the table in the report.

**C. Module 2 - KNN**
7. Together with Hadia, extend `data/users_sample.csv` to **30+ users**. The `relevant_opportunities` column must be judged by a human, not copied from the model.
8. **Tune `KNN_WEIGHTS`** in `skillspark/config.py`: try at least 5 weight sets. Tune on two-thirds of the users and report on the remaining third, so you do not overfit.
9. Compare with at least two baselines (cosine skill-only is built in; add Jaccard or "most popular") and write 1 paragraph on when each wins.
   Be honest if the difference is not significant.

**D. Architecture and integration**
10. Keep `schema.py` and `pipeline.py` stable. Review teammates' merges and run all tests before each merge to `main`.
11. Own the report's architecture chapter (use the diagram in `docs/TEAM_PLAN.md`).

## Definition of done
- [x] Held-out NLP set with P / R / F1 per language (`eval_nlp`, TEST F1 0.804), plus error-analysis table
      (`evaluation/nlp_error_analysis.py` -> `evaluation/results/nlp_error_analysis.md`: 47% missing synonym, 42% close phrasing, 11% ambiguous word)
- [x] Two known limitations fixed: number words (BUG-16) and "wants to learn" (BUG-15)
- [x] 33 users in `users_sample.csv` (S14-S33 drafted by the AI assistant: **team must still re-judge the labels**)
- [x] Weight-tuning table: 6 weight sets x 3 skill splits = 18 settings, tuned on 22 users, tested on 11
      (`evaluation/tune_knn.py` -> `evaluation/results/knn_tuning.md`). Current weights are tied best, so they were kept
- [x] Baseline comparison: cosine, Jaccard, most popular (leave-one-out), random (`eval_knn`)
- [x] `python -m pytest -q` passes; new features have tests
- [ ] BUG-08 and BUG-12 still open (see `docs/BUG_LIST.md`)
- [ ] Commits on your branch and merged by pull request

## Questions you should be able to answer in the viva
- Why do we normalise before matching? What does `_roman_key` do and what can go wrong with it?
- Why is fuzzy matching done word by word? (Show the "main silai" vs "machine silai" example.)
- Why is the KNN distance asymmetric? What would a symmetric Euclidean distance do to a user with extra skills?
- What does `k` mean here when we ask for all neighbours and rank them? How is this different from KNN classification?
- Why is Precision@3 capped at 0.67 for a user with 2 relevant opportunities?
