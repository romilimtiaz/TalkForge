from __future__ import annotations

from generators.ollama_client import OllamaClient
from prompts.templates import question_generation_prompt
from utils.models import PodcastHost, PodcastRequest, SegmentPlan
from utils.script_quality import detect_meta_prompt_leakage
from utils.segment_style_plan import build_segment_style_plan, default_emotion_for_style
from utils.spoken_english import make_spoken_question, rewrite_spoken_phrase, sounds_like_written_question


class QuestionGenerator:
    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def generate(
        self,
        request: PodcastRequest,
        hosts: list[PodcastHost],
    ) -> list[SegmentPlan]:
        payload = self.client.generate_json(question_generation_prompt(request, hosts))
        return self._normalize(payload.get("segments"), request)

    def _normalize(self, raw_segments: object, request: PodcastRequest) -> list[SegmentPlan]:
        fallback = self._fallback_segments(request)
        style_plan = build_segment_style_plan(request.segments)
        if not isinstance(raw_segments, list):
            return fallback

        segments: list[SegmentPlan] = []
        for index in range(request.segments):
            source = raw_segments[index] if index < len(raw_segments) else {}
            if not isinstance(source, dict):
                source = {}
            default = fallback[index]
            raw_heading = str(source.get("heading") or default.heading).strip()
            raw_question = str(source.get("main_question") or default.main_question).strip()
            raw_goal = str(source.get("goal") or default.goal).strip()
            if self._looks_noisy_heading(raw_heading):
                raw_heading = default.heading
            if self._looks_noisy_question(raw_question):
                raw_question = default.main_question
            if self._looks_noisy_goal(raw_goal):
                raw_goal = default.goal
            segments.append(
                SegmentPlan(
                    heading=rewrite_spoken_phrase(raw_heading),
                    main_question=make_spoken_question(
                        raw_question,
                        style=style_plan[index]["style"],
                        heading=raw_heading,
                        topic=request.topic,
                    ),
                    goal=rewrite_spoken_phrase(raw_goal),
                    emotional_note=str(
                        source.get("emotional_note")
                        or default_emotion_for_style(style_plan[index]["style"])
                    ).strip(),
                    segment_style=style_plan[index]["style"],
                )
            )
        return segments

    def _looks_noisy_heading(self, text: str) -> bool:
        clean = str(text or "").strip()
        if not clean or detect_meta_prompt_leakage(clean):
            return True
        if len(clean.split()) > 10:
            return True
        if clean.lower().startswith(("segment", "introduction", "overview", "implications")):
            return True
        return False

    def _looks_noisy_question(self, text: str) -> bool:
        clean = str(text or "").strip()
        if not clean or detect_meta_prompt_leakage(clean):
            return True
        if len(clean.split()) > 18:
            return True
        if sounds_like_written_question(clean) and len(clean.split()) > 14:
            return True
        if clean.rstrip(".!?").lower().endswith(("and", "or", "but", "to", "for", "with")):
            return True
        return False

    def _looks_noisy_goal(self, text: str) -> bool:
        clean = str(text or "").strip()
        if not clean or detect_meta_prompt_leakage(clean):
            return True
        if len(clean.split()) < 5 or len(clean.split()) > 18:
            return True
        return False

    def _fallback_segments(self, request: PodcastRequest) -> list[SegmentPlan]:
        blueprints = {
            "exploratory": (
                "What people miss at the start",
                f"What are people getting wrong at the start of the conversation about {request.topic}?",
                "Set the frame without overstating certainty.",
            ),
            "debate": (
                "Where the pushback really starts",
                f"Where does the real disagreement around {request.topic} actually begin?",
                "Surface tension and let the hosts push on each other a bit.",
            ),
            "practical": (
                "What this looks like in real work",
                f"What does {request.topic} actually look like in a real team, workflow, or product?",
                "Ground the conversation in a concrete case or example.",
            ),
            "reflective": (
                "What this does to people",
                f"What does all of this do to the people living through {request.topic} day to day?",
                "Bring out the human impact without drifting into melodrama.",
            ),
            "forward-looking": (
                "Where this goes next",
                f"So where does {request.topic} go from here, and what should people watch next?",
                "Land on scenarios, next steps, and what to monitor.",
            ),
            "closing": (
                "What really stays with you",
                f"After all of that, what is the takeaway people should actually hold onto about {request.topic}?",
                "Leave listeners with a clear closing frame.",
            ),
        }

        results: list[SegmentPlan] = []
        for index, style_item in enumerate(build_segment_style_plan(request.segments)):
            segment_style = style_item["style"]
            heading, main_question, goal = blueprints[segment_style]
            results.append(
                SegmentPlan(
                    heading=heading,
                    main_question=make_spoken_question(
                        main_question,
                        style=segment_style,
                        heading=heading,
                        topic=request.topic,
                    ),
                    goal=goal,
                    emotional_note=default_emotion_for_style(segment_style),
                    segment_style=segment_style,
                )
            )
        return results
