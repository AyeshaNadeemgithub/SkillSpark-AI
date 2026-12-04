# SkillSpark AI
### AI-Powered Livelihood Intelligence for Artisans in Pakistan

**SkillSpark AI** is an AI-powered livelihood support platform designed to empower home-based women artisans and tailoring workers in Pakistan by transforming their existing skills into potential earning opportunities.

The platform helps users identify their skills, discover relevant work opportunities, plan personalized learning pathways, and estimate potential monthly earnings — all through a simple multilingual interface.

**Course Project:** Artificial Intelligence Lab (CSL-325)  
**Degree:** BS Computer Science  
**University:** Bahria University, Karachi Campus  
**Semester:** Fall 2026

---

##  Key Features

SkillSpark AI combines four AI techniques to provide personalized livelihood guidance.

| Module | AI Technique | Functionality |
|---|---|---|
|  Skill Discovery | NLP + Rule-Based Matching | Identifies skills from user descriptions in Urdu, Roman Urdu, and English. |
|  Opportunity Recommendation | K-Nearest Neighbours (KNN) | Recommends relevant earning opportunities based on identified skills. |
|  Learning Pathway | A* Search Algorithm | Finds a suitable learning path using a skill-prerequisite graph. |
|  Income Estimation | Linear Regression | Estimates potential monthly income based on relevant input features. |

### How It Works

1. **Describe Your Skills:** Users enter a description of their existing abilities in Urdu, Roman Urdu, or English.
2. **Discover Your Skills:** The NLP module extracts relevant skills using vocabulary matching and rule-based techniques.
3. **Explore Opportunities:** The KNN recommendation engine suggests earning opportunities aligned with the user's skill profile.
4. **Plan Your Growth:** A* search identifies a learning pathway based on skill prerequisites and estimated learning hours.
5. **Estimate Your Earnings:** The Linear Regression model provides an approximate monthly income estimate.

---

##  Technology Stack

- **Programming Language:** Python 3.10+
- **Frontend:** Streamlit
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Database:** SQLite
- **Testing:** Pytest
- **Algorithms:** NLP, KNN, A* Search, Linear Regression

---

##  Getting Started

Follow these instructions to run SkillSpark AI locally.

### Prerequisites

- Python 3.10 or later
- pip (Python package manager)
- Git (optional)

### 1. Clone the Repository

```bash
git clone <repository-url>
cd SkillSpark-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

---

##  Testing & Evaluation

SkillSpark AI includes a test suite and separate evaluation scripts for its four AI modules.

### Run Unit Tests

```bash
python -m pytest -q
```

### Evaluate Individual Modules

**1. NLP Skill Discovery**
```bash
python -m evaluation.eval_nlp
```

**2. KNN Opportunity Recommendation**
```bash
python -m evaluation.eval_knn
```

**3. A* Learning Pathway**
```bash
python -m evaluation.eval_astar
```

**4. Linear Regression Income Estimation**
```bash
python -m evaluation.eval_income
python -m evaluation.income_analysis     # model comparison, correlation, residual and sensitivity plots
```

**Performance (PERF-01..06)**
```bash
python -m evaluation.eval_performance
```

Results and plots are written to `evaluation/results/`. The completed testing report is
[docs/TEST_REPORT.md](docs/TEST_REPORT.md), and known and fixed defects are in [docs/BUG_LIST.md](docs/BUG_LIST.md).

### Key results (2026-12-03, after adding cooking)

| Module | Result |
|---|---|
| NLP (blind test set, 30 sentences) | Precision 0.951, recall 0.696, F1 0.804 |
| KNN (32 users) | P@3 0.688, R-precision 0.880 vs 0.798 for the cosine baseline (sign test p = 0.021). Labels for 19 of the users were drafted by the AI assistant and still need team review |
| A* (906 cases) | 100% valid and optimal; expands 4.9 states vs 14.3 for UCS/BFS |
| Linear Regression (synthetic data) | MAE Rs 2,259, R² 0.970; 80% range ±17.5%, covers 82.3% of test rows |

---

##  Project Structure

```text
SkillSpark-AI/
│
├── app.py
│
├── skillspark/
│   ├── schema.py
│   ├── config.py
│   ├── data_loader.py
│   ├── nlp_skills.py
│   ├── recommender.py
│   ├── learning_path.py
│   ├── income.py
│   ├── pipeline.py
│   └── db.py
│
├── data/
│   ├── skills_vocab.json
│   ├── skill_graph.json
│   ├── opportunities.csv
│   ├── earnings.csv
│   ├── nlp_labeled.csv
│   └── users_sample.csv
│
├── scripts/
│   └── generate_earnings.py
│
├── evaluation/
│   ├── eval_nlp.py
│   ├── eval_knn.py
│   ├── eval_astar.py
│   └── eval_income.py
│
├── tests/
│
├── docs/
│   ├── TEAM_PLAN.md
│   └── [Individual Task Briefs]
│
├── requirements.txt
└── README.md
```

### Module Overview

- **app.py:** Streamlit dashboard responsible for the user interface.
- **schema.py:** Defines shared data structures and module contracts.
- **config.py:** Stores configuration settings, weights, and assumptions.
- **data_loader.py:** Loads vocabulary, opportunities, and skill graph data.
- **nlp_skills.py:** Handles multilingual skill discovery.
- **recommender.py:** Implements KNN-based opportunity recommendations.
- **learning_path.py:** Implements A* search for learning pathways.
- **income.py:** Handles income estimation using Linear Regression.
- **pipeline.py:** Connects the four AI modules and provides the main application workflow.
- **db.py:** Manages SQLite storage for saved user profiles.

---

##  Dataset Overview

The project uses locally maintained datasets to support its AI modules.

| Dataset | Description |
|---|---|
| `skills_vocab.json` | 25 skills (tailoring, embroidery, crafts, cooking, business and digital) with English, Roman Urdu, and Urdu synonyms. |
| `skill_graph.json` | Skill prerequisites, learning hours, and related skills. |
| `opportunities.csv` | 30 sample earning opportunities (including 5 home-food ones). |
| `earnings.csv` | Synthetic training data for the income estimation model (1,440 rows). |
| `nlp_labeled.csv` | 44 labelled descriptions written with the vocabulary (development set; optimistic). |
| `nlp_heldout.csv` | 30 labelled descriptions written blind, then used to extend the vocabulary (development set 2). |
| `nlp_test.csv` | 30 labelled descriptions written blind and never used for tuning (**test set: report this one**). |
| `users_sample.csv` | 32 sample users with relevant opportunities (S01–S13 judged by the team; S14–S32 drafted by the AI assistant, team review pending). |

The SQLite database `skillspark.db` is created automatically. It has the five TRD tables (`users`, `user_skills`,
`opportunities`, `learning_activities`, `predictions`). The trained income model is saved to `models/income_model.pkl`
and retrained automatically when `earnings.csv` changes.

The earnings dataset can be regenerated using:

```bash
python -m scripts.generate_earnings
```

---

##  Limitations & Considerations

SkillSpark AI is an academic prototype. Its results should be interpreted with the following limitations in mind:

- **Synthetic Income Data:** `earnings.csv` is generated by `scripts/generate_earnings.py`. Prices, working hours and costs are illustrative assumptions, not market statistics. The model recovers the generator's own formula (its experience coefficient 0.0298 is close to the generator's 3% per year), so R² 0.970 shows that the pipeline works, not that real incomes are this predictable. No real survey has been done yet; `docs/SURVEY_earnings.md` is the questionnaire for one.
- **Evaluation Data Not From Real Users:** All NLP sets and the 32 KNN users were written by the team / AI assistant. The blind NLP test set gives F1 0.804. Descriptions from real artisans would very likely score lower.
- **Small Datasets:** 25 skills, 30 opportunities and 32 labelled users. The KNN result is now significantly better than the cosine baseline (p = 0.021), but 19 of the user labels were drafted by the AI assistant using skill coverage, the same idea the KNN uses, so this may overstate the gain until the team has re-judged them.
- **Limited Vocabulary:** Recall on unseen text is about 0.70. Everyday phrasings missing from `skills_vocab.json` are not recognised (BUG-09).
- **Number Recognition:** Only digits are understood ("5 saal", "۵ سال"). Words such as "five", "paanch" or "دس" are not. A bare "4 hours" is read as per day (×6 days).
- **Assumptions in the Income Estimate:** Unless the user enters her own numbers, 65% of working capacity is assumed to be filled with paid orders, and the typical price and costs of the opportunity are used.
- **No User Acceptance Testing:** The app has not yet been tried by real users (UAT-01..07).
- **Guidance Only:** SkillSpark does not arrange work or guarantee income.

---

## Acknowledgements

The starter code and later fixes were written with AI assistance. Each team member's own
contribution is recorded in the project report and in the git history, in line with the department's policy on
AI-assisted work.
