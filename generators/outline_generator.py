from __future__ import annotations

from generators.ollama_client import OllamaClient
from prompts.templates import outline_generation_prompt
from utils.prompt_leakage import contains_instruction_language, looks_incomplete_thought
from utils.segment_style_plan import build_segment_style_plan, default_emotion_for_style
from utils.models import OutlinePlan, PodcastRequest, SegmentPlan, podcast_segment_from_plan
from utils.script_quality import detect_meta_prompt_leakage
from utils.spoken_english import make_spoken_question, rewrite_spoken_phrase, sounds_like_written_question


class OutlineGenerator:
    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def generate(
        self,
        request: PodcastRequest,
        question_plan: list[SegmentPlan],
    ) -> OutlinePlan:
        seed = [
            {
                "heading": segment.heading,
                "main_question": segment.main_question,
                "goal": segment.goal,
                "emotional_note": segment.emotional_note,
                "segment_style": segment.segment_style,
            }
            for segment in question_plan
        ]

        payload = self.client.generate_json(outline_generation_prompt(request, seed))
        return self._normalize(payload, question_plan, request)

    def _normalize(
        self,
        payload: dict,
        question_plan: list[SegmentPlan],
        request: PodcastRequest,
    ) -> OutlinePlan:
        raw_segments = payload.get("segments", []) if isinstance(payload, dict) else []
        style_plan = build_segment_style_plan(request.segments)
        segments = []
        for index, segment_plan in enumerate(question_plan):
            source = raw_segments[index] if index < len(raw_segments) else {}
            if not isinstance(source, dict):
                source = {}

            default_segment = podcast_segment_from_plan(segment_plan)
            talking_points = source.get("talking_points")
            fallback_points = self._fallback_points(segment_plan, request)
            if not isinstance(talking_points, list):
                talking_points = fallback_points
            else:
                normalized_points = []
                for point_index, point in enumerate(talking_points[:3]):
                    candidate = rewrite_spoken_phrase(str(point).strip())
                    if self._point_is_usable(candidate):
                        normalized_points.append(candidate)
                    elif point_index < len(fallback_points):
                        normalized_points.append(fallback_points[point_index])
                while len(normalized_points) < 3:
                    normalized_points.append(fallback_points[len(normalized_points)])
                talking_points = normalized_points

            style = style_plan[index]["style"]
            default_segment.heading = rewrite_spoken_phrase(
                str(source.get("heading") or default_segment.heading).strip()
            )
            default_segment.main_question = make_spoken_question(
                str(source.get("main_question") or default_segment.main_question).strip(),
                style=style,
                heading=default_segment.heading,
                topic=request.topic,
            )
            default_segment.talking_points = talking_points[:3]
            candidate_tension = rewrite_spoken_phrase(
                str(
                    source.get("tension_point")
                    or f"People still disagree on what matters most in {request.topic}, and there's real uncertainty in the middle of it."
                ).strip()
            )
            if not self._point_is_usable(candidate_tension):
                candidate_tension = f"People still disagree on what matters most in {request.topic}, and there's still uncertainty in the middle of it."
            default_segment.tension_point = candidate_tension
            emotional_note = str(
                source.get("emotional_note") or default_emotion_for_style(style)
            ).strip()
            default_segment.emotional_note = emotional_note.split("|")[0].strip()
            default_segment.segment_style = style
            segments.append(default_segment)

        intro_hook = ""
        closing_focus = ""
        if isinstance(payload, dict):
            intro_hook = str(payload.get("intro_hook") or "").strip()
            closing_focus = str(payload.get("closing_focus") or "").strip()

        if not intro_hook:
            intro_hook = (
                f"Open by explaining why {request.topic} matters and why the easy narrative "
                "is usually incomplete."
            )
        if not closing_focus:
            closing_focus = (
                "Land on a measured takeaway that leaves listeners better oriented, not overconfident."
            )

        return OutlinePlan(
            intro_hook=intro_hook,
            closing_focus=closing_focus,
            segments=segments,
        )

    def _fallback_points(
        self,
        plan: SegmentPlan,
        request: PodcastRequest,
    ) -> list[str]:
        topic = request.topic
        if plan.segment_style == "exploratory":
            return [
                f"The loud headline is that {topic} could replace big parts of coding work.",
                "The tradeoff is speed on one side and human judgment on the other.",
                "The real shift is uneven and messier than the first headline makes it sound.",
            ]
        if plan.segment_style == "debate":
            return [
                "The optimistic case says AI boosts output without pushing engineers aside.",
                f"The pushback is that {topic} can also be used to cut cost and shrink teams.",
                "Both things can be true at once, which is why the argument gets tense fast.",
            ]
        if plan.segment_style == "practical":
            return [
                "Teams usually notice faster first drafts and heavier review work before anything else.",
                "The first day-to-day change is often in workflow, review load, and verification habits.",
                "Humans still carry responsibility when the model output is wrong.",
            ]
        if plan.segment_style == "reflective":
            return [
                f"The pressure around {topic} can land hardest on people early in their careers.",
                "The emotional reaction makes sense because this is about identity as much as output.",
                "Training and honest transition plans matter if teams want people to trust the change.",
            ]
        if plan.segment_style == "forward-looking":
            return [
                "Hiring patterns and budget decisions will reveal more than bold product demos.",
                "A hybrid future looks likely, but the transition can still be uneven and rough.",
                "The strongest signals are adoption, wage pressure, and trust in production use.",
            ]
        return [
            f"The easy story about {topic} leaves out a messier tradeoff underneath it.",
            f"The real tension around {topic} sits in incentives, trust, and human accountability.",
            "The useful takeaway is usually quieter than the headline.",
        ]

    def _point_is_usable(self, text: str) -> bool:
        clean = str(text or "").strip()
        if not clean:
            return False
        if detect_meta_prompt_leakage(clean):
            return False
        if contains_instruction_language(clean) or looks_incomplete_thought(clean):
            return False
        if sounds_like_written_question(clean):
            return False
        if len(clean.split()) < 5 or len(clean.split()) > 18:
            return False
        if clean.lower().startswith(("and ", "but ", "or ", "however ", "meanwhile ")):
            return False
        if clean.rstrip(".!?").lower().endswith(("and", "or", "but", "to", "for", "with")):
            return False
        return True
