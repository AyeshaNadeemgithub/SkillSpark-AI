"""Data integrity tests - run these after every edit to the CSV/JSON files."""
import pandas as pd

from skillspark.config import DATA_DIR
from skillspark.data_loader import load_graph_spec, load_opportunities, load_vocab
from skillspark.learning_path import SkillGraph
from skillspark.nlp_skills import normalize_text


def test_vocab_and_graph_have_same_skills():
    assert set(load_vocab()) == set(load_graph_spec()["skills"])


def test_opportunity_skills_exist():
    vocab = load_vocab()
    for _, row in load_opportunities().iterrows():
        assert set(row.required_skills) <= set(vocab), row.opportunity_id


def test_graph_is_acyclic_and_references_valid():
    spec = load_graph_spec()["skills"]
    SkillGraph()                                          # raises if cyclic
    for s, d in spec.items():
        assert set(d["prereqs"]) | set(d["related"]) <= set(spec), s


def test_no_synonym_shared_between_two_skills():
    seen = {}
    for sid, spec in load_vocab().items():
        for syns in spec["synonyms"].values():
            for syn in syns:
                key = normalize_text(syn)
                assert seen.setdefault(key, sid) == sid, f"'{syn}' is used by {seen[key]} and {sid}"


def test_sample_users_and_labels_are_valid():
    vocab, opps = set(load_vocab()), set(load_opportunities().opportunity_id)
    for r in pd.read_csv(DATA_DIR / "users_sample.csv").itertuples():
        assert set(r.skills.split(";")) <= vocab
        assert set(r.relevant_opportunities.split(";")) <= opps
    for r in pd.read_csv(DATA_DIR / "nlp_labeled.csv").itertuples():
        assert set(r.gold_skills.split(";")) <= vocab, r.id
