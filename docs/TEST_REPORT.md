# Final testing report

Filled in after execution, as the Software Testing Document (section 11) requires. Date: 2026-12-02,
re-run on 2026-12-03 after adding the cooking skill and two food opportunities (BUG-11).
Environment: Windows 11, Python 3.14.3, Streamlit 1.68, scikit-learn 1.9.1, pytest.

Run everything with:

```
python -m pytest -q                       # 91 automated tests
python -m evaluation.eval_nlp             # Module 1
python -m evaluation.eval_knn             # Module 2
python -m evaluation.eval_astar           # Module 3
python -m evaluation.eval_income          # Module 4
python -m evaluation.income_analysis      # Module 4 tables and plots for the report
python -m evaluation.eval_performance     # PERF-01..06
```

## 1. Test execution summary

| Area | Test file | Tests | Passed | Failed | Covers (testing document IDs) |
|---|---|---|---|---|---|
| NLP | `test_nlp.py`, NLP parts of `test_scenarios.py` | 16 + 12 | 28 | 0 | NLP-01..10 |
| KNN | `test_knn.py` | 5 | 5 | 0 | KNN-01..07, 09, 10 |
| A* | `test_astar.py` | 6 | 6 | 0 | AST-01..10 (with `eval_astar` on 906 cases) |
| Linear Regression | `test_income.py` | 23 | 23 | 0 | LR-01..10 (one test each), plus cleaning, range and user-input tests |
| Data integrity | `test_data.py` | 5 | 5 | 0 | KNN-09, AST-07 |
| Integration | `test_db_pipeline.py`, `test_scenarios.py` | 5 + 13 | 17 | 0 | INT-01..10 (1 expected failure: BUG-12, marked `xfail`) |
| System (real app) | `test_app.py` | 5 | 5 | 0 | SYS-01..03, 06..08, 10 (SYS-09: saved data read back from SQLite) |
| Performance | `test_performance.py` | 1 | 1 | 0 | PERF-01..06 |
| **Total** | | **91** | **90** | **0** | 1 expected failure (BUG-12, open) |

User acceptance testing (UAT-01..07) needs real users and has **not** been done.

## 2. Model evaluation results

**Module 1 NLP** (precision / recall / F1 over all skills):

| Set | Purpose | Before fixes | After fixes |
|---|---|---|---|
| `nlp_labeled.csv` (44) | written with the vocabulary | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| `nlp_heldout.csv` (30) | blind, then used for tuning | 1.000 / 0.661 / 0.796 | 1.000 / 1.000 / 1.000 (no longer blind) |
| `nlp_test.csv` (30) | **blind, never tuned on: report this** | 0.923 / 0.643 / 0.758 | **0.951 / 0.696 / 0.804** |

All three sets were written by the team / AI assistant, not collected from real users.

**Module 2 KNN** (32 users; S01–S13 judged by the team, S14–S32 drafted by the AI assistant and awaiting team review): P@3 0.688, R-precision 0.880, against 0.615 / 0.798 for cosine and 0.085 for random.
The paired comparison with cosine is **significant** (9 wins, 1 loss, 22 ties; sign test p = 0.021; 95% CI of the difference +0.016 to +0.150). Caution: the AI-drafted labels follow skill coverage, as the KNN does, so re-judge them before relying on this.

**Module 3 A\***: 906 cases, 100% valid paths, cost equal to the optimum (UCS) in 100% of cases.
A* expands 4.9 states on average against 14.3 for UCS and BFS. BFS is worse than the optimum in only 4.7% of cases (+0.08 h), so on this small graph the gain from A* is search effort, not plan quality.

**Module 4 Linear Regression** (synthetic data, 1,152 train / 288 test): MAE Rs 2,259, RMSE Rs 3,458, R² 0.970, 5-fold CV R² 0.960.
The 80% range is ±17.5% of the estimate. It is the 80th percentile of out-of-fold relative errors on the training rows, so the test rows are not used to set it, and it covers 82.3% of test rows. Full comparison: `evaluation/results/model_comparison.md`.

**Performance** (median over 50 runs): NLP 4 ms, KNN 4 ms, A* 0.6 ms, income 3 ms, full dashboard computation 10 ms, dataset loading 3 ms. See `evaluation/results/performance.md`.

## 3. Defects

See `docs/BUG_LIST.md`: 8 resolved (each with a regression test) and 3 open (BUG-08 to BUG-10). There are no open critical defects. BUG-09 (NLP recall on unseen text) is the most important open limitation.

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
