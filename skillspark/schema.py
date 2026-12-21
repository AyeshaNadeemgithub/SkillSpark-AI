from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class SkillMatch:
    skill_id: str
    matched_text: str
    confidence: float
    method: str
    negated: bool = False


@dataclass
class ExtractionResult:
    language: str
    matches: list[SkillMatch]
    negated: list[SkillMatch]
    experience_years: float | None
    hours_per_week: float | None
    normalized_text: str = ""
    wanted: list[SkillMatch] = field(default_factory=list)

    @property
    def skill_ids(self) -> list[str]:
        return [m.skill_id for m in self.matches]


@dataclass
class UserProfile:
    name: str = ""
    description: str = ""
    skills: list[str] = field(default_factory=list)
    experience_years: float = 0.0
    hours_per_week: float = 10.0
    has_sewing_machine: bool = False
    has_smartphone: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "UserProfile":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Recommendation:
    opportunity_id: str
    title: str
    category: str
    score: float
    distance: float
    matched_skills: list[str]
    missing_skills: list[str]
    notes: list[str]
    blockers: list[str]


@dataclass
class PathStep:
    order: int
    skill_id: str
    hours: float
    cumulative_hours: float
    prerequisites: list[str]
    note: str = ""


@dataclass
class SearchStats:
    algorithm: str
    cost_hours: float
    expanded: int
    generated: int
    path: list[str] = field(default_factory=list)


@dataclass
class LearningPlan:
    opportunity_id: str
    missing_skills: list[str]
    steps: list[PathStep]
    total_hours: float
    weeks: float
    astar: SearchStats
    baselines: list[SearchStats]


@dataclass
class IncomeEstimate:
    monthly_income: float
    low: float
    high: float
    tasks_per_month: float
    avg_price: float
    monthly_cost: float
    assumptions: list[str]
