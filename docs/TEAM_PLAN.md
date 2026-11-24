# SkillSpark AI - team plan

## 1. How the pieces fit

```
 user text ──► Module 1 NLP ──► skills + profile ──► Module 2 KNN ──► ranked opportunities
                                      │                                     │
                                      │                                     ▼
                                      ├────────────► Module 3 A* ◄── chosen opportunity ──► Module 4 Regression
                                      │              (learning path)                          (income estimate)
                                      ▼
                               Streamlit dashboard (app.py)
```

Everything goes through `skillspark/pipeline.py`. The data classes in `skillspark/schema.py` are the contract.
**Rule:** do not rename or remove a field in `schema.py` or a public method in `pipeline.py` without telling the others.

| Module | Owner | Main file | Evaluated by |
|---|---|---|---|
| 1 NLP skill discovery | Ayesha | `nlp_skills.py` | `evaluation/eval_nlp.py` (P / R / F1) |
| 2 KNN recommendation | Ayesha | `recommender.py` | `evaluation/eval_knn.py` (P@3, R-precision) |
| 3 A* learning path | Urooj | `learning_path.py` | `evaluation/eval_astar.py` (validity, cost, vs baselines) |
| 4 Linear Regression income | Hadia | `income.py` | `evaluation/eval_income.py` (MAE, MSE, R²) |
| Datasets + testing | Hadia | `data/`, `tests/` | `tests/test_data.py` |
| Streamlit dashboard | Urooj | `app.py` | manual + `AppTest` |
| Architecture + integration | Ayesha | `schema.py`, `pipeline.py` | `tests/test_db_pipeline.py` |

**Note on module numbers.** The proposal's *Project Description* calls A* "Module 3" and income "Module 4", but the *Team Profile*
swaps them. This code follows the Project Description (3 = A*, 4 = income). Fix the proposal/report so both sections agree.

## 2. Git workflow (3 people, one repo)

1. One person creates the GitHub repo and pushes this folder. Everyone clones it.
2. Each person works on their own branch: `ayesha/nlp-knn`, `hadia/income-data`, `urooj/astar-ui`.
3. Commit small and often, with messages like `nlp: add negation for 'bina'`. Your commits are your evidence of contribution.
4. Before merging into `main`: `python -m pytest -q` must pass. Another member reads the change first.
5. Files owned by two people (`data/skills_vocab.json`, `data/opportunities.csv`): tell the group before editing, pull first.

## 3. Phases (map them to your real deadlines)

| Phase | Goal | Done when |
|---|---|---|
| 1. Understand | Everyone runs the app, tests and all four evaluations; reads their own module and can explain it | Each member has demoed their module to the others |
| 2. Real data | Real/better data: vocabulary from real phrasing, held-out NLP set, bigger user set, survey for earnings | New datasets committed, `test_data.py` passes |
| 3. Improve + evaluate | Each owner completes their brief's improvement and evaluation tasks | Numbers and plots for the report exist |
| 4. Polish + report | UI polish, end-to-end test, report, slides, demo rehearsal | Demo runs offline with 3 personas without errors |

## 4. Report: who writes what

- Ayesha: introduction, architecture, Module 1 and 2 sections, conclusion
- Hadia: dataset description, Module 4 section, testing chapter, limitations and ethics
- Urooj: Module 3 section, UI/user-flow chapter, demo walkthrough with screenshots
- Everyone: their own evaluation tables, their own "what I learned" paragraph

## 5. Before you submit

- Each member must be able to explain every line of their own module and answer the viva questions in their brief.
- The starter baseline in this repository was generated with AI assistance (Claude). Check your department's policy on AI-assisted
  code and state the assistance and each member's real contribution honestly in the report's acknowledgements.
- State clearly in the report that income data is synthetic unless you replaced it with real data.
- Never put real names, phone numbers or addresses of survey participants in the repo.
