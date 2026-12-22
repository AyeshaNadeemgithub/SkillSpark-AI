# SkillSpark AI
### AI-powered livelihood support for home-based women artisans in Pakistan

SkillSpark AI helps home-based women artisans and tailoring workers turn the skills they already have into
earning opportunities. A user describes her work in **Urdu, Roman Urdu or English**. SkillSpark finds her skills,
suggests suitable work, plans what to learn next, and gives a rough estimate of monthly income.

**Course:** Artificial Intelligence Lab (CSL-325) · **Degree:** BS Computer Science · **University:** Bahria University, Karachi Campus · **Semester:** Fall 2026
**Team:** Ayesha Nadeem (02-134242-093), Hadia Ishtiaq (02-134242-051), Urooj Zeeshan (02-134242-112) · **Lab Engineer:** Sir Shahid

---

## Features

| Module | AI technique | What it does |
|---|---|---|
| 1. Skill discovery | NLP + rule-based system | Finds skills, years of experience and weekly hours in Urdu, Roman Urdu and English text. Understands negation ("kadhai nahi aati"), "wants to learn" ("seekhna chahti hoon"), number words ("paanch saal") and common Roman Urdu spellings ("kai/ke", "hy/hai", "kapry/kapre") |
| 2. Opportunity recommendation | K-Nearest Neighbours | Ranks 32 earning opportunities with a custom suitability distance and explains what the user has, what she still needs and what blocks her |
| 3. Learning pathway | A\* search | Finds the cheapest order of learning on a skill-prerequisite graph, with learning activities per step, study pace and a "finish within N weeks" check |
| 4. Income estimation | Linear Regression | Estimates monthly income with a likely range; the user can enter her own prices and costs |

**Dashboard (Streamlit):** five tabs (Dashboard, My skills, Opportunities, Learning path, Income estimate),
English / اردو toggle with right-to-left layout, one chart per module, downloadable learning plan (CSV, opens in
Excel with Urdu), skill correction, and saved profiles in SQLite.

### How it works

1. **Describe your work** in any of the three languages, or try one of the examples.
2. **Check your skills**: see how each skill was found and correct the list.
3. **Explore opportunities**: ranked by match %, with an explanation for each.
4. **Plan your learning**: A\* gives the order, hours, activities and weeks at your own pace.
5. **Estimate earnings**: an approximate monthly income and range, not a guarantee.

---

## Technology

Python 3.10+, Streamlit, scikit-learn, pandas, NumPy, NetworkX, Altair, Matplotlib, SQLite, pytest.
No paid API, no GPU, runs offline on a normal laptop.

---

## Getting started

```bash
git clone https://github.com/AyeshaNadeemgithub/SkillSpark-AI.git
cd SkillSpark-AI
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
```

Install and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. The income model (`models/income_model.pkl`) is trained automatically on first
start, and again whenever `data/earnings.csv` changes.

---

## Testing and evaluation

```bash
python -m pytest -q                       
```

| Command | Module | Measures |
|---|---|---|
| `python -m evaluation.eval_nlp` | 1 | Precision, recall, F1 per language on the dev, dev-2 and test sets |
| `python -m evaluation.nlp_error_analysis` | 1 | Test-set errors grouped by cause |
| `python -m evaluation.eval_knn` | 2 | P@3, R-precision vs cosine, Jaccard, most popular and random; sign test |
| `python -m evaluation.tune_knn` | 2 | 18 weight settings, tuned on 22 users, tested on 11 |
| `python -m evaluation.eval_astar` | 3 | Path validity, optimality, A\* vs uniform-cost search vs BFS |
| `python -m evaluation.eval_heuristics` | 3 | Three heuristics on the real graph and on 60/100-skill synthetic graphs |
| `python -m evaluation.eval_income` | 4 | MAE, MSE, RMSE, R², cross-validation |
| `python -m evaluation.income_analysis` | 4 | Model comparison, correlation matrix, residual and sensitivity plots |
| `python -m evaluation.eval_performance` | all | Speed of each module (PERF-01..06) |

Results and plots are written to `evaluation/results/`. Full testing report: [docs/TEST_REPORT.md](docs/TEST_REPORT.md).
Bugs found and fixed: [docs/BUG_LIST.md](docs/BUG_LIST.md).

### Key results (21 Dec 2026)

| Module | Result |
|---|---|
| NLP (blind test set, 30 sentences) | Precision 0.951, recall 0.696, **F1 0.804**. Errors: 47% missing synonym, 42% close phrasing, 11% ambiguous word |
| KNN (33 users) | **R-precision 0.874**, P@3 0.677. Cosine 0.789, Jaccard 0.813, most popular 0.075, random 0.080. Better than cosine (p = 0.021), not significantly better than Jaccard (p = 0.109). Weight tuning kept the current weights (tied best) |
| A\* (1,002 cases) | 100% valid and optimal. Expands 4.9 states vs 14.3 for UCS. On 100-skill synthetic graphs: 15.0 vs 135.4; BFS non-optimal in 20% of cases |
| Linear Regression (synthetic data) | MAE Rs 2,894, R² 0.958, CV R² 0.961. 80% range ±16.8%, covers 76.3% of test rows |
| Speed | Full dashboard computation about 7 ms |

---

## Project structure

```text
SkillSpark-AI/
├── app.py                      Streamlit dashboard
├── requirements.txt
├── skillspark/
│   ├── config.py               settings and weights
│   ├── schema.py               shared data classes
│   ├── data_loader.py          reads the files in data/
│   ├── nlp_skills.py           Module 1: NLP skill discovery
│   ├── recommender.py          Module 2: KNN recommendations
│   ├── learning_path.py        Module 3: A* learning path
│   ├── income.py               Module 4: Linear Regression income
│   ├── pipeline.py             connects the four modules
│   └── db.py                   SQLite storage
├── data/                       vocabulary, graph, activities, opportunities, earnings, users, NLP sets
├── models/income_model.pkl     trained income model (rebuilt automatically)
├── scripts/generate_earnings.py
├── evaluation/                 evaluation scripts and results/
├── tests/                      116 automated tests
└── docs/                       team plan, task briefs, code guide, test report, bug list, viva notes, demo script
```

Every file is explained in [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md).

---

## Datasets

| File | Contents |
|---|---|
| `skills_vocab.json` | 26 skills (tailoring, embroidery, crafts, mehndi, cooking, business, digital) with English, Roman Urdu and Urdu synonyms |
| `skill_graph.json` | Learning hours, prerequisites and related skills for each skill |
| `learning_activities.json` | Two learning activities per skill (watch / practise / project), English and Urdu |
| `opportunities.csv` | 32 earning opportunities with required skills, experience, hours, equipment, price and costs |
| `earnings.csv` | 1,536 **synthetic** rows for the income model (`python -m scripts.generate_earnings`) |
| `users_sample.csv` | 33 sample users with relevant opportunities (S01–S13 judged by the team; S14–S33 drafted by the AI assistant, team review pending) |
| `nlp_labeled.csv` | 47 labelled descriptions written with the vocabulary (development set, optimistic) |
| `nlp_heldout.csv` | 30 descriptions written blind, then used to extend the vocabulary (development set 2) |
| `nlp_test.csv` | 30 descriptions written blind and never used for tuning (**the test set to report**) |

The SQLite database `skillspark.db` is created automatically with five tables: `users`, `user_skills`,
`opportunities`, `learning_activities`, `predictions`. No phone numbers, addresses or ID numbers are stored.

---

## Team responsibilities

| Member | Main responsibility | Files |
|---|---|---|
| Ayesha Nadeem | Module 1 NLP, Module 2 KNN, architecture and integration | `nlp_skills.py`, `recommender.py`, `schema.py`, `pipeline.py`, NLP/KNN evaluation |
| Hadia Ishtiaq | Module 4 Linear Regression, datasets, preprocessing, testing | `income.py`, `data/`, `generate_earnings.py`, income evaluation, `tests/`, test report |
| Urooj Zeeshan | Module 3 A\*, Streamlit dashboard, demo | `learning_path.py`, `app.py`, A\* and heuristic evaluation, demo script |

All three: planning, dataset preparation, integration, testing, report and presentation. Details in
[docs/TEAM_PLAN.md](docs/TEAM_PLAN.md) and the task briefs in `docs/`.

---

## Status

**Done:** all four modules, dashboard, database, 116 tests, all evaluations listed above, error analysis, KNN
weight tuning with two extra baselines, A\* heuristic experiment, learning activities, Urdu interface, mehndi skill,
bug list and testing report.

**Not done (needs real people, not code):**
- A real earnings survey of 20–40 artisans (questionnaire ready in `docs/SURVEY_earnings.md`)
- A local check of the opportunity prices and the skill graph's learning hours by a tailor or course outline
- Team review of the AI-drafted labels for users S14–S33
- User acceptance testing with real users (UAT-01..07)
- Open bugs: BUG-08, BUG-09, BUG-10, BUG-12 (see `docs/BUG_LIST.md`)

---

## Limitations

- **Synthetic income data.** `earnings.csv` comes from `scripts/generate_earnings.py`. The model learns the generator's
  own pattern, so R² 0.958 shows the pipeline works, not that real incomes are this predictable.
- **Evaluation data not from real users.** All NLP sets and the 33 KNN users were written by the team or the AI
  assistant. Real descriptions would very likely score lower.
- **Vocabulary coverage.** Recall on unseen text is about 0.70; everyday phrasings missing from the vocabulary are
  not recognised (BUG-09). Work outside the 26 skills (for example beauty parlour or makeup) is not covered; the app says so.
- **Predefined skill graph.** Learning hours and prerequisites are the team's estimates.
- **Income assumptions.** Unless the user enters her own numbers, 65% of her working time is assumed to be filled
  with paid orders, at the opportunity's typical price and costs.
- **Guidance only.** SkillSpark does not arrange work or guarantee income.

---
