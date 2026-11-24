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
```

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
| `skills_vocab.json` | 24 skills with English, Roman Urdu, and Urdu synonyms. |
| `skill_graph.json` | Skill prerequisites, learning hours, and related skills. |
| `opportunities.csv` | 15 sample earning opportunities. |
| `earnings.csv` | Synthetic training data for the income estimation model. |
| `nlp_labeled.csv` | 41 manually labelled skill descriptions for development and evaluation. |
| `users_sample.csv` | 12 sample users with manually judged relevant opportunities. |

The earnings dataset can be regenerated using:

```bash
python scripts/generate_earnings.py
```

---

##  Limitations & Considerations

SkillSpark AI is an academic prototype. Its results should be interpreted with the following limitations in mind:

- **Synthetic Income Data:** The `earnings.csv` dataset contains synthetic data. Prices, working hours, and costs are illustrative assumptions rather than verified market statistics.
- **Limited Evaluation Data:** The NLP and recommendation evaluation datasets were developed alongside the vocabulary and system logic. Consequently, their evaluation results may be optimistic and do not establish generalization to unseen users.
- **Limited Vocabulary:** The current vocabulary contains 24 skills, primarily covering tailoring, embroidery, crafts, and basic digital and business skills.
- **Number Recognition:** The current implementation recognizes
