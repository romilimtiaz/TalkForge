from __future__ import annotations

from typing import Any

from config import AppConfig
from utils.prompt_leakage import detect_prompt_leakage
from utils.duration import count_spoken_words, target_word_count_range
from utils.models import OutlinePlan, PodcastRequest, ScriptValidation
from utils.repetition_detector import (
    emotional_sequence_repetitions,
    multi_line_pattern_repetitions,
    sentence_opening_repetitions,
    turn_taking_structure_repetitions,
)
from utils.script_quality import (
    all_sentences,
    detect_meta_prompt_leakage,
    formal_sentence_count,
    low_host_distinction_issues,
    repeated_lines,
    tts_turn_issues,
    weak_segment_issues,
)
from utils.spoken_english import content_overlap_ratio, sounds_like_written_question


class ScriptValidator:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def validate(
        self,
        payload: dict[str, Any],
        request: PodcastRequest,
        outline: OutlinePlan,
        *,
        attempts: int,
    ) -> ScriptValidation:
        passed_checks: list[str] = []
        failed_checks: list[str] = []
        issues: list[str] = []

        leakage_hits = []
        for sentence in all_sentences(payload):
            leakage_hits.extend(detect_meta_prompt_leakage(sentence))
            leakage_hits.extend(detect_prompt_leakage(sentence))
        if leakage_hits:
            failed_checks.append("prompt leakage detection")
            issues.append("Prompt leakage or model-like planning text is still present in spoken lines.")
        else:
            passed_checks.append("prompt leakage detection")

        repetition_issues = []
        repetition_issues.extend(sentence_opening_repetitions(payload))
        repetition_issues.extend(multi_line_pattern_repetitions(payload))
        if repetition_issues or repeated_lines(payload):
            failed_checks.append("repeated segment pattern")
            issues.extend((repetition_issues + [f"Repeated line: {line}" for line in repeated_lines(payload)])[:8])
        else:
            passed_checks.append("repeated segment pattern")

        emotional_repetition = emotional_sequence_repetitions(payload)
        if emotional_repetition:
            failed_checks.append("repeated emotional sequence")
            issues.extend(emotional_repetition[:3])
        else:
            passed_checks.append("repeated emotional sequence")

        structure_repetition = turn_taking_structure_repetitions(payload)
        if structure_repetition:
            failed_checks.append("repeated turn-taking structure")
            issues.extend(structure_repetition[:3])
        else:
            passed_checks.append("repeated turn-taking structure")

        question_leaks = self._question_leakage_issues(payload, outline)
        if question_leaks:
            failed_checks.append("unnatural question leakage")
            issues.extend(question_leaks[:6])
        else:
            passed_checks.append("unnatural question leakage")

        formal_hits = formal_sentence_count(payload)
        sentence_total = max(1, len(all_sentences(payload)))
        if formal_hits / sentence_total > 0.10:
            failed_checks.append("overly formal sentence detection")
            issues.append(
                f"Too many formal or written-sounding sentences remain ({formal_hits} of {sentence_total})."
            )
        else:
            passed_checks.append("overly formal sentence detection")

        turn_issues = tts_turn_issues(
            payload,
            max_turn_words=self.config.max_turn_words,
            max_turn_sentences=self.config.max_turn_sentences,
        )
        if turn_issues:
            failed_checks.append("long-turn detection")
            issues.extend(turn_issues[:8])
        else:
            passed_checks.append("long-turn detection")

        segment_issues = weak_segment_issues(payload)
        if segment_issues:
            failed_checks.append("generic takeaway detection")
            issues.extend(segment_issues[:6])
        else:
            passed_checks.append("generic takeaway detection")

        host_issues = low_host_distinction_issues(payload)
        if host_issues:
            failed_checks.append("low host distinction")
            issues.extend(host_issues)
        else:
            passed_checks.append("low host distinction")

        instruction_issues = self._instruction_and_incomplete_issues(payload)
        if instruction_issues:
            failed_checks.append("instruction leakage")
            issues.extend(instruction_issues[:8])
        else:
            passed_checks.append("instruction leakage")

        min_words, max_words = target_word_count_range(
            request.duration_minutes,
            self.config.min_wpm,
            self.config.max_wpm,
        )
        total_words = count_spoken_words(payload)
        if total_words < min_words or total_words > max_words:
            failed_checks.append("duration range")
            issues.append(
                f"Estimated script length is {total_words} words, outside the target range of {min_words} to {max_words}."
            )
        else:
            passed_checks.append("duration range")

        is_valid = not failed_checks
        needs_revision = not is_valid
        return ScriptValidation(
            is_valid=is_valid,
            needs_revision=needs_revision,
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            issues=issues,
            attempts=attempts,
        )

    def _question_leakage_issues(
        self,
        payload: dict[str, Any],
        outline: OutlinePlan,
    ) -> list[str]:
        issues: list[str] = []
        for index, segment in enumerate(payload.get("segments", []), start=1):
            if not isinstance(segment, dict) or index - 1 >= len(outline.segments):
                continue
            main_question = outline.segments[index - 1].main_question
            for turn_index, turn in enumerate(segment.get("turns", []), start=1):
                if not isinstance(turn, dict):
                    continue
                text = str(turn.get("text") or "")
                if sounds_like_written_question(text):
                    issues.append(
                        f"Segment {index} turn {turn_index} still sounds like a written outline question."
                    )
                    continue
                if content_overlap_ratio(text, main_question) >= 0.72 and len(main_question.split()) >= 9:
                    issues.append(
                        f"Segment {index} turn {turn_index} is too close to the metadata question."
                    )
        return issues

    def _instruction_and_incomplete_issues(self, payload: dict[str, Any]) -> list[str]:
        issues: list[str] = []
        for sentence in all_sentences(payload):
            hits = detect_prompt_leakage(sentence)
            if "instruction_language" in hits:
                issues.append(f"Instruction-like spoken line detected: {sentence}")
            if "incomplete_thought" in hits:
                issues.append(f"Incomplete or broken spoken line detected: {sentence}")
        return issues
