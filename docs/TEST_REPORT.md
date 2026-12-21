# Final testing report

Filled in after execution, as the Software Testing Document (section 11) requires. Date: 2026-12-02,
re-run on 2026-12-03 after adding the cooking skill and two food opportunities (BUG-11).
Environment: Windows 11, Python 3.14.3, Streamlit 1.68, scikit-learn 1.9.1, pytest.

Run everything with:

```
python -m pytest -q                       # 116 automated tests
python -m evaluation.eval_nlp             # Module 1
python -m evaluation.eval_knn             # Module 2
python -m evaluation.eval_astar           # Module 3
python -m evaluation.eval_income          # Module 4
python -m evaluation.income_analysis      # Module 4 tables and plots for the report
python -m evaluation.eval_performance     # PERF-01..06
python -m evaluation.eval_heuristics      # Module 3 heuristic experiment
python -m evaluation.tune_knn             # Module 2 weight tuning
python -m evaluation.nlp_error_analysis   # Module 1 error analysis
```

## 1. Test execution summary

| Area | Test file | Tests | Passed | Failed | Covers (testing document IDs) |
|---|---|---|---|---|---|
| NLP | `test_nlp.py`, NLP parts of `test_scenarios.py` | 27 + 12 | 39 | 0 | NLP-01..10, number words (BUG-16), wants to learn (BUG-15), Roman Urdu spellings (BUG-17) |
| KNN | `test_knn.py` | 5 | 5 | 0 | KNN-01..07, 09, 10 |
| A* | `test_astar.py` | 14 | 14 | 0 | AST-01..10 (with `eval_astar` on 1,002 cases), heuristic comparison, deadline, activities |
| Linear Regression | `test_income.py` | 23 | 23 | 0 | LR-01..10 (one test each), plus cleaning, range and user-input tests |
| Data integrity | `test_data.py` | 5 | 5 | 0 | KNN-09, AST-07 |
| Integration | `test_db_pipeline.py`, `test_scenarios.py` | 5 + 13 | 17 | 0 | INT-01..10 (1 expected failure: BUG-12, marked `xfail`) |
| System (real app) | `test_app.py` | 11 | 11 | 0 | SYS-01..03, 06..08, 10, BUG-13/14, mehndi, Urdu labels, deadline |
| Performance | `test_performance.py` | 1 | 1 | 0 | PERF-01..06 |
| **Total** | | **116** | **115** | **0** | 1 expected failure (BUG-12, open). Updated 2026-12-21 |

User acceptance testing (UAT-01..07) needs real users and has **not** been done.

## 2. Model evaluation results (re-run 2026-12-21, after adding mehndi)

**Module 1 NLP** (precision / recall / F1 over all skills):

| Set | Purpose | Before fixes | After fixes |
|---|---|---|---|
| `nlp_labeled.csv` (47) | written with the vocabulary | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| `nlp_heldout.csv` (30) | blind, then used for tuning | 1.000 / 0.661 / 0.796 | 1.000 / 1.000 / 1.000 (no longer blind) |
| `nlp_test.csv` (30) | **blind, never tuned on: report this** | 0.923 / 0.643 / 0.758 | **0.951 / 0.696 / 0.804** |

All three sets were written by the team / AI assistant, not collected from real users. The number-word and
"wants to learn" fixes did not change the TEST score (no test sentence uses them). Error analysis of the 19 TEST
errors: 47% missing synonym, 42% close phrasing, 11% ambiguous word (`evaluation/results/nlp_error_analysis.md`).

**Module 2 KNN** (33 users; S01–S13 judged by the team, S14–S33 drafted by the AI assistant and awaiting team review):

| Method | P@3 | R-precision |
|---|---|---|
| Suitability KNN (ours) | 0.677 | **0.874** |
| Jaccard (skills only) | 0.636 | 0.813 |
| Cosine KNN (skills only) | 0.606 | 0.789 |
| Most popular (leave-one-out) | 0.071 | 0.075 |
| Random (expected) | 0.080 | 0.080 |

Ours vs cosine is **significant** (9 wins, 1 loss, 23 ties; sign test p = 0.021). Ours vs Jaccard is **not
significant** (8 wins, 2 losses; p = 0.109). Weight tuning (18 settings, 22 tuning users, 11 test users): the current
weights are tied best on the tuning users and give R-precision 0.894 on the test users, so they were kept
(`evaluation/results/knn_tuning.md`). Caution: the AI-drafted labels follow skill coverage, as the KNN does.

**Module 3 A\***: 1,002 cases, 100% valid paths, cost equal to the optimum (UCS) in 100% of cases.
A* expands 4.9 states on average against 14.3 for UCS and BFS. BFS is worse than the optimum in 4.6% of cases.
On synthetic 100-skill graphs A* expands 15.0 states against 135.4 for UCS, and BFS is non-optimal in 20% of cases;
a weaker "count" heuristic barely helps (135.0) (`evaluation/results/astar_heuristics.md`).

**Module 4 Linear Regression** (synthetic data, 1,228 train / 308 test): MAE Rs 2,894, RMSE Rs 4,850, R² 0.958, 5-fold CV R² 0.961.
The 80% range is ±16.8% of the estimate (80th percentile of out-of-fold relative errors on the training rows) and covers 76.3% of test rows.
Full comparison: `evaluation/results/model_comparison.md`.

**Performance** (median over 50 runs): NLP 1.5 ms, KNN 3 ms, A* 0.2 ms, income 2 ms, full dashboard computation 7 ms, dataset loading 3 ms. See `evaluation/results/performance.md`.

## 3. Defects

See `docs/BUG_LIST.md`: 14 resolved (each with a regression test) and 4 open (BUG-08, BUG-09, BUG-10, BUG-12). There are no open critical defects. BUG-09 (NLP recall on unseen text) is the most important open limitation.

## 4. Completion criteria (testing document section 10)

| Criterion | Status |
|---|---|
| All critical unit tests pass for the four modules | Met |
| Major integration tests pass | Met |
| Complete user workflow works | Met (`test_full_workflow`, `test_save_profile_...`) |
| Invalid inputs handled | Met (empty text, negative/missing/absurd numbers) |
| Evaluation results and limitations documented | Met (this file, `evaluation/results/`) |
| No unresolved critical/high defects | Met |
| User acceptance testing | **Not met:** needs real users |
