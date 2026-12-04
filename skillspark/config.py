"""Central paths and tunable constants. Change values here, not inside the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = ROOT / "skillspark.db"
MODELS_DIR = ROOT / "models"

# --- Module 1 (NLP) ---
FUZZY_THRESHOLD = 0.85          # min difflib ratio for a fuzzy phrase match
FUZZY_MIN_LENGTH = 5            # never fuzzy-match very short strings
RULE_CONFIDENCE = 0.70          # confidence given to skills inferred by implication rules

# --- Module 2 (KNN) : weights of the suitability distance (must sum to 1.0) ---
KNN_WEIGHTS = {
    "skills": 0.55,
    "experience": 0.10,
    "hours": 0.10,
    "machine": 0.15,
    "smartphone": 0.10,
}

# --- Module 3 (A*) ---
STUDY_HOURS_PER_WEEK = 8        # assumed learning time per week, used to convert hours -> weeks

# --- Module 4 (Linear Regression) ---
WEEKS_PER_MONTH = 4.3
ORDER_UTILISATION = 0.65        # assumed share of working capacity that is filled with paid orders
RANGE_QUANTILE = 0.80           # range = prediction x (1 +/- p), p = 80th percentile of relative training errors
