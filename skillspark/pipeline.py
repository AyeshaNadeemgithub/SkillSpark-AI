"""Glue layer. The Streamlit app (and the evaluation scripts) talk to the four modules ONLY through this class.

    build_profile -> recommend -> plan_learning -> estimate_income
"""
from __future__ import annotations

from .data_loader import load_opportunities, load_vocab
from .income import IncomeModel
from .learning_path import SkillGraph
from .nlp_skills import SkillExtractor, apply_resource_rules
from .recommender import OpportunityRecommender
from .schema import ExtractionResult, IncomeEstimate, LearningPlan, Recommendation, UserProfile


class SkillSparkPipeline:
    def __init__(self):
        self.vocab = load_vocab()
        self.opportunities = load_opportunities().set_index("opportunity_id", drop=False)
        self.extractor = SkillExtractor(self.vocab)
        self.recommender = OpportunityRecommender(self.opportunities.reset_index(drop=True))
        self.graph = SkillGraph()
        self.income_model = IncomeModel.load_or_train()

    # Module 1 ---------------------------------------------------------------
    def analyse_text(self, text: str) -> ExtractionResult:
        return self.extractor.extract(text)

    def build_profile(self, name: str, description: str, skills: list[str], experience_years: float,
                      hours_per_week: float, has_sewing_machine: bool, has_smartphone: bool) -> tuple[UserProfile, list[str]]:
        skills, notes = apply_resource_rules(skills, has_sewing_machine)
        profile = UserProfile(name=name, description=description, skills=sorted(set(skills)),
                              experience_years=experience_years, hours_per_week=hours_per_week,
                              has_sewing_machine=has_sewing_machine, has_smartphone=has_smartphone)
        return profile, notes

    # Module 2 ---------------------------------------------------------------
    def recommend(self, profile: UserProfile, k: int = 5) -> list[Recommendation]:
        return self.recommender.recommend(profile, k)

    # Module 3 ---------------------------------------------------------------
    def plan_learning(self, profile: UserProfile, opportunity_id: str) -> LearningPlan:
        required = list(self.opportunities.loc[opportunity_id, "required_skills"])
        return self.graph.plan(set(profile.skills), opportunity_id, required)

    # Module 4 ---------------------------------------------------------------
    def estimate_income(self, profile: UserProfile, opportunity_id: str, tasks_per_month: float | None = None,
                        avg_price: float | None = None, monthly_cost: float | None = None) -> IncomeEstimate:
        return self.income_model.estimate(profile, self.opportunities.loc[opportunity_id],
                                          tasks_per_month, avg_price, monthly_cost)
