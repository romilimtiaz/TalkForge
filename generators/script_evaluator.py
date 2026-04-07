from __future__ import annotations

from statistics import mean

from config import AppConfig
from utils.duration import spoken_word_count
from utils.models import (
    OutlinePlan,
    PodcastRequest,
    QualityScore,
    ScriptEvaluation,
    ScriptValidation,
)
from utils.repetition_detector import (
    emotional_sequence_repetitions,
    multi_line_pattern_repetitions,
    sentence_opening_repetitions,
    turn_taking_structure_repetitions,
)
from utils.script_quality import (
    all_sentences,
    contains_contraction,
    count_sentences,
    detect_meta_prompt_leakage,
    formal_sentence_count,
    iter_turns,
    low_host_distinction_issues,
)
from utils.spoken_english import content_overlap_ratio, sounds_like_written_question


class ScriptEvaluator:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def evaluate(
        self,
        payload: dict,
        request: PodcastRequest,
        outline: OutlinePlan,
        validation: ScriptValidation,
    ) -> ScriptEvaluation:
        categories = [
            self._score_spoken_realism(payload),
            self._score_host_separation(payload),
            self._score_repetition_risk(payload),
            self._score_line_speakability(payload),
            self._score_question_leakage(payload, outline),
            self._score_segment_variety(payload, outline),
            self._score_tts_chunk_readiness(payload),
        ]

        overall = mean(category.score for category in categories)
        summary = self._build_summary(overall, validation)
        rewrite_suggestions = [
            category.suggestion
            for category in categories
            if category.score < 7.0 and category.suggestion
        ]
        return ScriptEvaluation(
            overall_score=overall,
            summary=summary,
            categories=categories + [self._score_overall_quality(overall, validation)],
            rewrite_suggestions=rewrite_suggestions[:8],
        )

    def _score_spoken_realism(self, payload: dict) -> QualityScore:
        sentences = all_sentences(payload)
        formal_hits = formal_sentence_count(payload)
        contraction_hits = sum(1 for sentence in sentences if contains_contraction(sentence))
        reaction_hits = sum(
            1
            for turn in iter_turns(payload)
            if any(marker in str(turn.get("text") or "").lower() for marker in ("yeah", "right", "wait", "okay", "hmm", "fair", "i mean"))
        )
        score = 9.4 - formal_hits * 0.5 + min(0.6, contraction_hits / max(1, len(sentences))) + min(0.8, reaction_hits * 0.06)
        score = max(1.0, min(10.0, score))
        explanation = "The script mostly reads like spoken conversation rather than polished article prose." if score >= 7 else "Too many lines still feel written rather than spoken."
        suggestion = "Shorten expository lines and replace polished summary phrasing with live reactions and cleaner spoken English."
        return QualityScore("spoken realism", score, explanation, suggestion)

    def _score_host_separation(self, payload: dict) -> QualityScore:
        issues = low_host_distinction_issues(payload)
        score = 9.2 if not issues else 5.5
        host_a_structured = sum(
            1
            for turn in iter_turns(payload)
            if turn.get("speaker") == "Host A"
            and any(
                marker in str(turn.get("text") or "").lower()
                for marker in (
                    "let me start here",
                    "here's my pushback",
                    "in the real world",
                    "the human part is this",
                    "looking ahead",
                    "bottom line",
                    "what matters",
                    "if you slow it down",
                )
            )
        )
        host_b_reactive = sum(
            1
            for turn in iter_turns(payload)
            if turn.get("speaker") == "Host B"
            and any(
                marker in str(turn.get("text") or "").lower()
                for marker in ("yeah", "right", "wait", "okay", "i mean", "hold on", "give me", "then what", "but")
            )
        )
        if host_a_structured > 0 and host_b_reactive > 0:
            score += 0.6
        score = max(1.0, min(10.0, score))
        explanation = "Host A stays steadier and clarifying while Host B feels more reactive and human." if score >= 7 else "The two hosts still blur together too often."
        suggestion = "Make Host A simplify and stabilize; make Host B react, interrupt, and challenge more often."
        return QualityScore("host separation", score, explanation, suggestion)

    def _score_repetition_risk(self, payload: dict) -> QualityScore:
        issue_count = sum(
            len(group)
            for group in (
                sentence_opening_repetitions(payload),
                emotional_sequence_repetitions(payload),
                turn_taking_structure_repetitions(payload),
                multi_line_pattern_repetitions(payload),
            )
        )
        score = max(1.0, 10.0 - issue_count * 1.3)
        explanation = "Segment rhythm feels varied instead of recycled." if score >= 7 else "Repeated openings, emotional beats, or dialogue patterns are still showing up."
        suggestion = "Change segment openings, challenge timing, and emotional sequencing so each section has a different feel."
        return QualityScore("repetition risk", score, explanation, suggestion)

    def _score_line_speakability(self, payload: dict) -> QualityScore:
        total_turns = max(1, len(iter_turns(payload)))
        long_turns = sum(
            1
            for turn in iter_turns(payload)
            if spoken_word_count(str(turn.get("text") or "")) > self.config.max_turn_words
            or count_sentences(str(turn.get("text") or "")) > self.config.max_turn_sentences
        )
        score = max(1.0, 10.0 - (long_turns / total_turns) * 12.0)
        explanation = "Most turns are short enough to say aloud naturally." if score >= 7 else "Too many turns still feel dense or over-written for spoken delivery."
        suggestion = "Keep turns to one or two sentences where possible and trim lines that feel like mini-paragraphs."
        return QualityScore("line speakability", score, explanation, suggestion)

    def _score_question_leakage(self, payload: dict, outline: OutlinePlan) -> QualityScore:
        hits = 0
        for index, segment in enumerate(payload.get("segments", [])):
            if not isinstance(segment, dict) or index >= len(outline.segments):
                continue
            main_question = outline.segments[index].main_question
            for turn in segment.get("turns", []):
                if not isinstance(turn, dict):
                    continue
                text = str(turn.get("text") or "")
                if sounds_like_written_question(text) or content_overlap_ratio(text, main_question) >= 0.72:
                    hits += 1
        hits += sum(len(detect_meta_prompt_leakage(sentence)) for sentence in all_sentences(payload))
        score = max(1.0, 10.0 - hits * 1.8)
        explanation = "Metadata questions stay in metadata instead of leaking into dialogue." if hits == 0 else "Some spoken lines still sound like outline questions or generation artifacts."
        suggestion = "Convert metadata questions into natural spoken follow-ups instead of quoting them."
        return QualityScore("question leakage", score, explanation, suggestion)

    def _score_segment_variety(self, payload: dict, outline: OutlinePlan) -> QualityScore:
        styles = [segment.segment_style for segment in outline.segments]
        unique_styles = len(set(styles))
        opener_count = len(
            {
                " ".join(str(turns[0].get("text") or "").split()[:4]).lower()
                for segment in payload.get("segments", [])
                if isinstance(segment, dict)
                for turns in ([segment.get("turns", [])] if segment.get("turns") else [])
                if turns and isinstance(turns[0], dict)
            }
        )
        score = min(10.0, 6.4 + unique_styles * 0.5 + opener_count * 0.25)
        explanation = "The segments feel different in mood and structure." if score >= 7 else "Too many segments still feel structurally interchangeable."
        suggestion = "Lean harder into the planned segment moods: opening curiosity, debate, practical case, reflection, and forward look."
        return QualityScore("segment variety", score, explanation, suggestion)

    def _score_tts_chunk_readiness(self, payload: dict) -> QualityScore:
        turns = iter_turns(payload)
        long_turns = sum(
            1
            for turn in turns
            if spoken_word_count(str(turn.get("text") or "")) > self.config.max_turn_words
        )
        dense_turns = sum(
            1
            for turn in turns
            if count_sentences(str(turn.get("text") or "")) > self.config.max_turn_sentences
        )
        score = max(1.0, 10.0 - long_turns * 0.7 - dense_turns * 0.7)
        explanation = "The script is well-shaped for clean XTTS chunking." if score >= 7 else "Several turns will be awkward to split cleanly for XTTS."
        suggestion = "Keep punctuation expressive but compact, and avoid turns that sprawl past two sentences."
        return QualityScore("TTS chunk readiness", score, explanation, suggestion)

    def _score_overall_quality(self, overall: float, validation: ScriptValidation) -> QualityScore:
        adjusted = overall - (0.8 if not validation.is_valid else 0.0)
        explanation = "The script is strong enough for XTTS-oriented post-production." if adjusted >= 7.5 else "The script is usable but still needs more rewriting before production."
        suggestion = "Fix the weakest categories first, then rerun the generator."
        return QualityScore("overall quality", max(1.0, min(10.0, adjusted)), explanation, suggestion)

    def _build_summary(self, overall: float, validation: ScriptValidation) -> str:
        if validation.is_valid and overall >= 8.0:
            return "The script feels much closer to a real spoken two-host podcast and is in good shape for XTTS."
        if validation.is_valid:
            return "The script is mostly production-ready, though a few rhythm and voice choices could still be tightened."
        return "The script still needs revision because the validator found issues that could make it sound templated or awkward in XTTS."
