from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class PodcastRequest:
    topic: str
    angle: str
    duration_minutes: float
    tone: str
    segments: int
    mode: str
    output_dir: str
    podcast_realism_mode: bool = True


@dataclass(slots=True)
class PodcastHost:
    name: str
    description: str
    traits: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "traits": self.traits,
        }


@dataclass(slots=True)
class SegmentPlan:
    heading: str
    main_question: str
    goal: str
    emotional_note: str
    segment_style: str = "exploratory"


@dataclass(slots=True)
class ScriptTurn:
    speaker: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return {"speaker": self.speaker, "text": self.text}


@dataclass(slots=True)
class PodcastSegment:
    heading: str
    main_question: str
    talking_points: list[str] = field(default_factory=list)
    tension_point: str = ""
    emotional_note: str = ""
    segment_style: str = ""
    turns: list[ScriptTurn] = field(default_factory=list)
    segment_takeaway: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "heading": self.heading,
            "main_question": self.main_question,
            "talking_points": self.talking_points,
            "tension_point": self.tension_point,
            "emotional_note": self.emotional_note,
            "segment_style": self.segment_style,
            "turns": [turn.to_dict() for turn in self.turns],
            "segment_takeaway": self.segment_takeaway,
        }


@dataclass(slots=True)
class OutlinePlan:
    intro_hook: str
    closing_focus: str
    segments: list[PodcastSegment]


@dataclass(slots=True)
class QualityScore:
    category: str
    score: float
    explanation: str
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "score": round(self.score, 2),
            "explanation": self.explanation,
            "suggestion": self.suggestion,
        }


@dataclass(slots=True)
class ScriptEvaluation:
    overall_score: float
    summary: str
    categories: list[QualityScore] = field(default_factory=list)
    rewrite_suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_score": round(self.overall_score, 2),
            "summary": self.summary,
            "categories": [category.to_dict() for category in self.categories],
            "rewrite_suggestions": self.rewrite_suggestions,
        }


@dataclass(slots=True)
class ScriptValidation:
    is_valid: bool
    needs_revision: bool
    passed_checks: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "needs_revision": self.needs_revision,
            "passed_checks": self.passed_checks,
            "failed_checks": self.failed_checks,
            "issues": self.issues,
            "attempts": self.attempts,
        }


@dataclass(slots=True)
class PodcastProject:
    title: str
    topic: str
    angle: str
    duration_target: float
    estimated_duration: float
    estimated_word_count: int
    mode: str
    summary: str
    hosts: list[PodcastHost]
    intro_turns: list[ScriptTurn] = field(default_factory=list)
    segments: list[PodcastSegment] = field(default_factory=list)
    closing_turns: list[ScriptTurn] = field(default_factory=list)
    final_sign_off_turns: list[ScriptTurn] = field(default_factory=list)
    full_script: str = ""
    evaluation: ScriptEvaluation | None = None
    validation: ScriptValidation | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "topic": self.topic,
            "angle": self.angle,
            "duration_target": self.duration_target,
            "estimated_duration": round(self.estimated_duration, 2),
            "estimated_word_count": self.estimated_word_count,
            "mode": self.mode,
            "summary": self.summary,
            "hosts": [host.to_dict() for host in self.hosts],
            "intro": [turn.to_dict() for turn in self.intro_turns],
            "segments": [segment.to_dict() for segment in self.segments],
            "closing_summary": [turn.to_dict() for turn in self.closing_turns],
            "final_sign_off": [
                turn.to_dict() for turn in self.final_sign_off_turns
            ],
            "full_script": self.full_script,
            "evaluation": self.evaluation.to_dict() if self.evaluation else None,
            "validation": self.validation.to_dict() if self.validation else None,
        }


def build_default_hosts() -> list[PodcastHost]:
    return [
        PodcastHost(
            name="Host A",
            description="Calm, analytical, fact-oriented, and structurally minded",
            traits=["calm", "analytical", "fact-oriented", "structured thinker"],
        ),
        PodcastHost(
            name="Host B",
            description="Curious, emotional, human-like, and willing to challenge assumptions",
            traits=["curious", "emotional", "human-like", "challenging follow-up questions"],
        ),
    ]


def podcast_segment_from_plan(plan: SegmentPlan) -> PodcastSegment:
    return PodcastSegment(
        heading=plan.heading,
        main_question=plan.main_question,
        talking_points=[],
        tension_point="",
        emotional_note=plan.emotional_note,
        segment_style=plan.segment_style,
        turns=[],
        segment_takeaway=plan.goal,
    )
