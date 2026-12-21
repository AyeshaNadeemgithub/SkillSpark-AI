from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from .config import DATA_DIR


@lru_cache(maxsize=1)
def load_vocab() -> dict[str, dict]:
    raw = json.loads((DATA_DIR / "skills_vocab.json").read_text(encoding="utf-8"))
    return {s["id"]: s for s in raw["skills"]}


@lru_cache(maxsize=1)
def load_graph_spec() -> dict:
    return json.loads((DATA_DIR / "skill_graph.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_activities() -> dict[str, list[dict]]:
    raw = json.loads((DATA_DIR / "learning_activities.json").read_text(encoding="utf-8"))
    return raw["activities"]


def load_opportunities() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "opportunities.csv")
    df["required_skills"] = df["required_skills"].str.split(";")
    return df


def skill_label(skill_id: str, lang: str = "en") -> str:
    spec = load_vocab().get(skill_id)
    if spec is None:
        return skill_id
    return spec["label_ur"] if lang == "ur" else spec["label_en"]
