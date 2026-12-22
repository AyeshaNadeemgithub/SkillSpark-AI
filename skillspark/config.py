from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = ROOT / "skillspark.db"
MODELS_DIR = ROOT / "models"

FUZZY_THRESHOLD = 0.85
FUZZY_MIN_LENGTH = 5
RULE_CONFIDENCE = 0.70

KNN_WEIGHTS = {
    "skills": 0.55,
    "experience": 0.10,
    "hours": 0.10,
    "machine": 0.15,
    "smartphone": 0.10,
}
KNN_MISSING_SHARE = 0.75

STUDY_HOURS_PER_WEEK = 8

WEEKS_PER_MONTH = 4.3
ORDER_UTILISATION = 0.65
RANGE_QUANTILE = 0.80
