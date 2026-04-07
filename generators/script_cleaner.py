from __future__ import annotations

import re
from typing import Any

from config import AppConfig
from utils.prompt_leakage import contains_instruction_language, detect_prompt_leakage, looks_incomplete_thought
from utils.duration import spoken_word_count
from utils.models import OutlinePlan, PodcastRequest
from utils.repetition_detector import repetition_summary
from utils.segment_style_plan import style_for_index
from utils.script_quality import (
    ALLOWED_EMOTION_TAGS,
    apply_emotion_tag,
    contains_contraction,
    count_sentences,
    detect_generic_takeaway,
    detect_meta_prompt_leakage,
    extract_leading_emotion_tag,
    normalize_emotion_tag,
    normalize_for_comparison,
    normalize_whitespace,
    split_sentences,
)
from utils.spoken_english import (
    content_overlap_ratio,
    rewrite_question_as_spoken_turn,
    rewrite_to_spoken,
    rewrite_spoken_phrase,
    sounds_like_written_question,
)


FORMAL_REPLACEMENTS = (
    ("It is important to recognize that", "What matters is"),
    ("It is important to", "What matters is"),
    ("It is worth noting that", "And here's the thing:"),
    ("The implications for society as a whole are substantial.", "Yeah, this reaches way beyond one team or one company."),
    ("Human software engineers have spent years honing their skills.", "Real engineers spend years getting good at this."),
    ("It is essential to", "We really need to"),
    ("moreover,", "and"),
    ("furthermore,", "and"),
    ("however,", "but"),
    ("therefore,", "so"),
    ("the calmer reading is that", "if you slow it down a bit"),
    ("based on current reporting", "from what we're seeing"),
)

BAD_PREFIXES = (
    "main question:",
    "takeaway:",
    "tension:",
    "instruction:",
    "outline:",
)

TURN_LEAD_IN_RE = re.compile(r"^(yeah|right|wait|okay|hmm|fair|i mean|so|then|hold on)\s*,?\s*", re.IGNORECASE)


class ScriptCleaner:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def clean(
        self,
        payload: dict[str, Any],
        request: PodcastRequest,
        outline: OutlinePlan,
    ) -> dict[str, Any]:
        cleaned = {
            "intro": self._clean_turn_block(
                payload.get("intro", []),
                request=request,
                section="intro",
                segment_context=None,
            ),
            "segments": [],
            "closing_summary": self._clean_turn_block(
                payload.get("closing_summary", []),
                request=request,
                section="closing",
                segment_context=None,
            ),
            "final_sign_off": self._clean_turn_block(
                payload.get("final_sign_off", []),
                request=request,
                section="sign_off",
                segment_context=None,
            ),
        }

        seen_openers: set[str] = set()
        for index, segment in enumerate(payload.get("segments", [])):
            outline_segment = outline.segments[index] if index < len(outline.segments) else None
            if not isinstance(segment, dict) or outline_segment is None:
                continue

            turns = self._clean_turn_block(
                segment.get("turns", []),
                request=request,
                section=f"segment_{index + 1}",
                segment_context={
                    "heading": outline_segment.heading,
                    "main_question": outline_segment.main_question,
                    "tension_point": outline_segment.tension_point,
                    "segment_style": outline_segment.segment_style,
                    "topic": request.topic,
                },
            )
            turns = self._diversify_segment_openers(turns, outline_segment.main_question, seen_openers, index)
            takeaway = self._clean_takeaway(
                str(segment.get("segment_takeaway") or outline_segment.segment_takeaway),
                outline_segment.heading,
                outline_segment.tension_point,
            )

            cleaned["segments"].append(
                {
                    "heading": outline_segment.heading,
                    "main_question": outline_segment.main_question,
                    "talking_points": outline_segment.talking_points,
                    "tension_point": outline_segment.tension_point,
                    "emotional_note": outline_segment.emotional_note,
                    "segment_style": outline_segment.segment_style,
                    "turns": turns,
                    "segment_takeaway": takeaway,
                }
            )

        self._strengthen_thin_segments(cleaned)
        self._rewrite_repeated_segments(cleaned, request)
        self._tighten_segment_turns(cleaned)
        self._repair_weak_segments(cleaned, request)
        self._limit_tag_density(cleaned)
        self._remove_duplicate_turns(cleaned)
        return cleaned

    def _clean_turn_block(
        self,
        turns: Any,
        *,
        request: PodcastRequest,
        section: str,
        segment_context: dict[str, str] | None,
    ) -> list[dict[str, str]]:
        if not isinstance(turns, list):
            turns = []

        cleaned: list[dict[str, str]] = []
        for index, turn in enumerate(turns):
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker") or "").strip()
            if speaker not in {"Host A", "Host B"}:
                speaker = "Host A" if index % 2 == 0 else "Host B"
            text = self._clean_turn_text(
                str(turn.get("text") or ""),
                speaker=speaker,
                request=request,
                section=section,
                segment_context=segment_context,
                turn_index=index,
            )
            if not text:
                continue
            cleaned.append({"speaker": speaker, "text": text})
        return cleaned

    def _clean_turn_text(
        self,
        text: str,
        *,
        speaker: str,
        request: PodcastRequest,
        section: str,
        segment_context: dict[str, str] | None,
        turn_index: int,
    ) -> str:
        tag, body = extract_leading_emotion_tag(text)
        tag = normalize_emotion_tag(tag)
        body = normalize_whitespace(body)

        if not body:
            return ""

        if any(body.lower().startswith(prefix) for prefix in BAD_PREFIXES):
            body = re.sub(r"^[^:]+:\s*", "", body).strip()

        main_question = (segment_context or {}).get("main_question", "")
        if (
            detect_meta_prompt_leakage(body)
            or detect_prompt_leakage(body)
            or self._looks_like_question_leakage(body, main_question)
        ):
            body = self._replacement_line(
                speaker=speaker,
                request=request,
                section=section,
                segment_context=segment_context,
                turn_index=turn_index,
            )
            tag = tag or self._default_tag_for_speaker(speaker)
        elif sounds_like_written_question(body):
            style = (segment_context or {}).get("segment_style", "")
            if speaker == "Host B":
                body = rewrite_question_as_spoken_turn(
                    body,
                    style=style,
                    topic=request.topic,
                    heading=(segment_context or {}).get("heading", request.topic),
                )
                tag = tag or self._default_tag_for_speaker(speaker)
            else:
                body = self._replacement_line(
                    speaker=speaker,
                    request=request,
                    section=section,
                    segment_context=segment_context,
                    turn_index=turn_index,
                )
                tag = tag or self._default_tag_for_speaker(speaker)

        for source, target in FORMAL_REPLACEMENTS:
            body = body.replace(source, target)
        body = body.replace("[Show Name]", "the show")
        body = body.replace("[Podcast Name]", "the show")
        body = re.sub(r"\bai\b", "AI", body, flags=re.IGNORECASE)
        body = re.sub(r"\bi'm\b", "I'm", body, flags=re.IGNORECASE)
        body = re.sub(r"\bi've\b", "I've", body, flags=re.IGNORECASE)
        body = re.sub(r"\bi\b", "I", body)
        body = rewrite_spoken_phrase(body)
        body = rewrite_to_spoken(
            body,
            style=(segment_context or {}).get("segment_style", ""),
            speaker=speaker,
            topic=request.topic,
            heading=(segment_context or {}).get("heading", request.topic),
        )

        body = body.replace("  ", " ").strip(" -")
        body = self._collapse_repeated_leadins(body)
        if self._sounds_too_written(body, speaker=speaker):
            body = self._spokenify_written_line(
                body,
                speaker=speaker,
                request=request,
                section=section,
                segment_context=segment_context,
                turn_index=turn_index,
            )
        body = self._dedupe_sentences(body)
        body = self._trim_turn_length(body)
        body = self._apply_host_voice(body, speaker, segment_context, turn_index)
        body = self._collapse_repeated_leadins(body)
        body = self._trim_turn_length(body)
        if detect_prompt_leakage(body):
            body = self._replacement_line(
                speaker=speaker,
                request=request,
                section=section,
                segment_context=segment_context,
                turn_index=turn_index,
            )
        body = self._ensure_punctuation(body)

        if not body:
            return ""
        return apply_emotion_tag(body, tag)

    def _replacement_line(
        self,
        *,
        speaker: str,
        request: PodcastRequest,
        section: str,
        segment_context: dict[str, str] | None,
        turn_index: int,
    ) -> str:
        topic = request.topic
        if segment_context:
            heading = segment_context.get("heading", topic)
            tension = segment_context.get("tension_point", f"there's still uncertainty around {topic}")
            style = segment_context.get("segment_style", "")
        else:
            heading = topic
            tension = f"there's still uncertainty around {topic}"
            style = ""

        if speaker == "Host A":
            option_map = {
                "exploratory": [
                    f"If you strip it back, {heading.lower()} is messier than the headline version.",
                    "The thing people miss first is the tradeoff hiding under the loud take.",
                    "What helps here is slowing it down before we pick a side too quickly.",
                ],
                "debate": [
                    "That sounds neat, but it only works if the messier evidence does not count.",
                    f"If you slow it down a bit, {tension.lower()}",
                    "A stronger argument still has to survive contact with real life.",
                ],
                "practical": [
                    "In the real world, this shows up in workflow before it shows up in big speeches.",
                    "What matters is the Monday-morning version, not the conference-slide version.",
                    "I'd keep it grounded in the day-to-day work people actually see.",
                ],
                "reflective": [
                    "The part people underrate is how personal this feels once you are inside it.",
                    "If you slow it down, the human cost becomes hard to dodge.",
                    "That is why this cannot stay a purely technical conversation.",
                ],
                "forward-looking": [
                    "Looking ahead, I would split this into a few believable paths instead of one giant prediction.",
                    "From what we're seeing, the next signals matter more than the loudest claims.",
                    "What matters now is what changes first, not who sounds most certain.",
                ],
                "closing": [
                    "If you slow it down, the useful takeaway is usually quieter than the headline.",
                    "What matters now is keeping the tradeoffs in view.",
                    "The point is not certainty. It is better judgment.",
                ],
            }
            options = option_map.get(style, option_map["exploratory"])
        else:
            option_map = {
                "exploratory": [
                    "Right, and that is the part people react to first.",
                    "Wait, are we already oversimplifying this?",
                    "That is where I start to get stuck, honestly.",
                ],
                "debate": [
                    "Yeah, but that feels too optimistic.",
                    "Hold on, doesn't that skip what people are already seeing?",
                    "I don't know if people buy that.",
                ],
                "practical": [
                    "So what does the real-world version look like then?",
                    "So what tools are people actually using day to day?",
                    "Right, but what would a normal team notice first?",
                ],
                "reflective": [
                    "Hmm, but what does that do to the people stuck in the middle?",
                    "Right, and that is not just a systems question. It is personal.",
                    "I mean, that is the part that stays with people after the numbers fade.",
                ],
                "forward-looking": [
                    "Then who is supposed to move first here?",
                    "Right, but where does this actually go next?",
                    "So what should people watch from here, realistically?",
                ],
                "closing": [
                    "Right, so what are we actually left with?",
                    "Okay, but what should people carry out of this?",
                    "I mean, what is the honest takeaway here?",
                ],
            }
            options = option_map.get(style, option_map["exploratory"])
        return options[turn_index % len(options)]

    def _sounds_too_written(self, text: str, *, speaker: str) -> bool:
        lowered = text.lower()
        if spoken_word_count(text) >= 24 and not contains_contraction(text):
            return True
        if contains_instruction_language(text) or looks_incomplete_thought(text):
            return True
        written_markers = (
            "according to recent",
            "adoption rates vary",
            "continue to advance",
            "will be crucial",
            "it is essential",
            "it's essential for workers",
            "increased productivity",
            "reduced errors",
            "implement ai",
            "future of work",
            "the current state of",
            "human judgment is still essential",
            "develop skills that complement",
            "thanks for joining us today",
            "we're excited to explore",
            "that's a great question",
            "we hope you found it enlightening",
            "show the ",
            "start with ",
            "end with ",
            "use a ",
            "name the ",
            "spell out ",
        )
        return any(marker in lowered for marker in written_markers)

    def _spokenify_written_line(
        self,
        text: str,
        *,
        speaker: str,
        request: PodcastRequest,
        section: str,
        segment_context: dict[str, str] | None,
        turn_index: int,
    ) -> str:
        style = (segment_context or {}).get("segment_style", "")
        rewritten = rewrite_to_spoken(
            text,
            style=style,
            speaker=speaker,
            topic=request.topic,
            heading=(segment_context or {}).get("heading", request.topic),
        )
        if rewritten and rewritten != normalize_whitespace(text):
            return rewritten

        lowered = text.lower()
        keyword_map = [
            (("thanks for joining", "welcome back", "joining us today"), "Today we're asking what this actually changes for engineers."),
            (("survey", "surveys", "adoption rate", "adoption rates"), "If you look at the numbers, adoption is all over the place right now."),
            (("human judgment", "nuance", "context"), "AI can move fast, but the judgment call is still human."),
            (("education", "retraining", "upskilling", "upskill"), "If this keeps moving, retraining cannot be optional."),
            (("skills", "complement automation", "high demand"), "People will need the skills AI still struggles with, not just more speed."),
            (("productivity", "reduced errors", "workflow"), "On a good day, teams move faster and spend less time on repeat work."),
            (("future of work", "job market", "displaced", "workers"), "That is where this stops being abstract and starts hitting real people."),
            (("policy", "government", "governments", "policymaker"), "Somebody has to own the transition, not just talk about it."),
            (("that's a great question",), "Yeah, and that is where this gets interesting."),
            (("found it enlightening", "continuing the conversation"), "Thanks for listening. We will keep pulling on this next time."),
        ]
        for keywords, replacement in keyword_map:
            if any(keyword in lowered for keyword in keywords):
                return replacement

        return self._replacement_line(
            speaker=speaker,
            request=request,
            section=section,
            segment_context=segment_context,
            turn_index=turn_index,
        )

    def _dedupe_sentences(self, text: str) -> str:
        seen: set[str] = set()
        kept: list[str] = []
        for sentence in split_sentences(text):
            normalized = normalize_for_comparison(sentence)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            kept.append(sentence)
        return " ".join(kept).strip()

    def _trim_turn_length(self, text: str) -> str:
        sentences = split_sentences(text)
        if not sentences:
            return text

        trimmed = sentences[: self.config.max_turn_sentences]
        while spoken_word_count(" ".join(trimmed)) > self.config.max_turn_words and len(trimmed) > 1:
            trimmed.pop()

        joined = " ".join(trimmed)
        words = joined.split()
        if len(words) > self.config.max_turn_words:
            joined = " ".join(words[: self.config.max_turn_words]).rstrip(",;:")
        return joined.strip()

    def _apply_host_voice(
        self,
        text: str,
        speaker: str,
        segment_context: dict[str, str] | None,
        turn_index: int,
    ) -> str:
        body = text.strip()
        if speaker == "Host A":
            body = re.sub(r"^(Yeah|Wait|I mean|Okay|Hmm),?\s+", "", body, flags=re.IGNORECASE)
            if not contains_contraction(body) and spoken_word_count(body) > 18:
                body = body.replace(" do not ", " don't ")
                body = body.replace(" cannot ", " can't ")
                body = body.replace(" is not ", " isn't ")
            if turn_index == 0 and segment_context and not body.lower().startswith(
                (
                    "let me start here",
                    "here's my pushback",
                    "in the real world",
                    "the human part is this",
                    "looking ahead",
                    "bottom line",
                    "if you strip it back",
                )
            ):
                opener_map = {
                    "exploratory": "Let me start here:",
                    "debate": "Here's my pushback:",
                    "practical": "In the real world:",
                    "reflective": "The human part is this:",
                    "forward-looking": "Looking ahead:",
                    "closing": "Bottom line:",
                }
                opener = opener_map.get(segment_context.get("segment_style", ""), "Let me start here:")
                body = f"{opener} {body}" if len(body) > 1 else body
        else:
            if spoken_word_count(body) > 8 and not re.match(r"^(Yeah|Right|Wait|Okay|Fair|I mean)\b", body, flags=re.IGNORECASE):
                style = (segment_context or {}).get("segment_style", "")
                prefix_map = {
                    "exploratory": ["Wait, ", "Right, ", "So, "],
                    "debate": ["Yeah, but ", "Hold on, ", "Fair, but "],
                    "reflective": ["Hmm, ", "I mean, ", "Right, "],
                    "practical": ["Okay, ", "So, ", "Right, "],
                    "forward-looking": ["Then, ", "So, ", "Right, "],
                    "closing": ["Right, ", "So, ", "I mean, "],
                }
                prefixes = prefix_map.get(style, ["Yeah, ", "Right, ", "Wait, ", "Fair, ", "I mean, "])
                body = prefixes[turn_index % len(prefixes)] + body
            if segment_context and self._needs_live_follow_up(body, turn_index):
                body = self._style_follow_up(
                    body,
                    style=segment_context.get("segment_style", ""),
                    heading=segment_context.get("heading", ""),
                    topic=segment_context.get("topic", ""),
                )
        return normalize_whitespace(body)

    def _clean_takeaway(self, takeaway: str, heading: str, tension_point: str) -> str:
        clean = normalize_whitespace(takeaway)
        if detect_meta_prompt_leakage(clean) or detect_prompt_leakage(clean) or detect_generic_takeaway(clean):
            clean = f"So the takeaway is simple: {heading.lower()} only makes sense if you keep the tradeoffs in view."
        clean = self._trim_turn_length(clean)
        return self._ensure_punctuation(clean)

    def _diversify_segment_openers(
        self,
        turns: list[dict[str, str]],
        main_question: str,
        seen_openers: set[str],
        segment_index: int,
    ) -> list[dict[str, str]]:
        if not turns:
            return turns
        opener = normalize_for_comparison(turns[0]["text"])
        if opener not in seen_openers:
            seen_openers.add(opener)
            return turns

        alternatives = [
            "[curious] Wait, let's start with the part people keep talking past.",
            "[skeptical] Okay, but here's where I think the easy story breaks.",
            "[thoughtful] Right, so maybe the cleaner question is what actually changes once you slow this down.",
        ]
        turns[0]["text"] = alternatives[segment_index % len(alternatives)]
        seen_openers.add(normalize_for_comparison(turns[0]["text"]))
        return turns

    def _limit_tag_density(self, payload: dict[str, Any]) -> None:
        for section_name in ("intro", "closing_summary", "final_sign_off"):
            self._limit_tag_density_for_turns(payload.get(section_name, []))
        for segment in payload.get("segments", []):
            if isinstance(segment, dict):
                self._limit_tag_density_for_turns(segment.get("turns", []))

    def _limit_tag_density_for_turns(self, turns: Any) -> None:
        if not isinstance(turns, list):
            return
        tagged_indexes = []
        for index, turn in enumerate(turns):
            if not isinstance(turn, dict):
                continue
            tag, body = extract_leading_emotion_tag(str(turn.get("text") or ""))
            if tag in ALLOWED_EMOTION_TAGS:
                tagged_indexes.append(index)
            turn["text"] = apply_emotion_tag(body, tag)

        max_allowed = max(1, len(turns) // 3)
        for index in tagged_indexes[max_allowed:]:
            tag, body = extract_leading_emotion_tag(str(turns[index].get("text") or ""))
            turns[index]["text"] = body

    def _remove_duplicate_turns(self, payload: dict[str, Any]) -> None:
        seen: set[str] = set()
        for section_name in ("intro", "closing_summary", "final_sign_off"):
            payload[section_name] = self._dedupe_turn_list(payload.get(section_name, []), seen)
        for segment in payload.get("segments", []):
            if isinstance(segment, dict):
                segment["turns"] = self._dedupe_turn_list(segment.get("turns", []), seen)

    def _dedupe_turn_list(self, turns: Any, seen: set[str]) -> list[dict[str, str]]:
        if not isinstance(turns, list):
            return []
        cleaned: list[dict[str, str]] = []
        local_seen: set[str] = set()
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            key = f"{turn.get('speaker')}::{self._canonical_turn_text(str(turn.get('text') or ''))}"
            if not key or key.endswith("::"):
                continue
            if key in local_seen:
                continue
            local_seen.add(key)
            if key in seen and len(cleaned) > 2:
                continue
            seen.add(key)
            cleaned.append(turn)
        return cleaned

    def _canonical_turn_text(self, text: str) -> str:
        normalized = normalize_for_comparison(text)
        normalized = TURN_LEAD_IN_RE.sub("", normalized)
        return normalize_whitespace(normalized)

    def _strengthen_thin_segments(self, payload: dict[str, Any]) -> None:
        for segment in payload.get("segments", []):
            if not isinstance(segment, dict):
                continue
            turns = segment.get("turns", [])
            if not isinstance(turns, list):
                continue
            cycle = 0
            while len(turns) < 6:
                turns.extend(self._thin_segment_pair(segment, cycle))
                cycle += 1

    def _tighten_segment_turns(self, payload: dict[str, Any]) -> None:
        for segment in payload.get("segments", []):
            if not isinstance(segment, dict):
                continue
            turns = [turn for turn in segment.get("turns", []) if isinstance(turn, dict)]
            tightened: list[dict[str, str]] = []
            for turn in turns:
                if tightened:
                    previous = tightened[-1]
                    same_speaker = previous.get("speaker") == turn.get("speaker")
                    overlap = content_overlap_ratio(
                        str(turn.get("text") or ""),
                        str(previous.get("text") or ""),
                    )
                    prev_question = "?" in str(previous.get("text") or "")
                    cur_question = "?" in str(turn.get("text") or "")
                    if same_speaker and (overlap >= 0.62 or (prev_question and cur_question)):
                        previous_words = spoken_word_count(str(previous.get("text") or ""))
                        current_words = spoken_word_count(str(turn.get("text") or ""))
                        if current_words > previous_words:
                            tightened[-1] = turn
                        continue
                tightened.append(turn)
            segment["turns"] = tightened

    def _repair_weak_segments(self, payload: dict[str, Any], request: PodcastRequest) -> None:
        for segment in payload.get("segments", []):
            if not isinstance(segment, dict):
                continue
            if self._segment_needs_rebuild(segment):
                segment["turns"] = self._rebuild_segment_turns(segment, request.topic)

    def _segment_needs_rebuild(self, segment: dict[str, Any]) -> bool:
        turns = [turn for turn in segment.get("turns", []) if isinstance(turn, dict)]
        if len(turns) < 6:
            return True

        main_question = str(segment.get("main_question") or "")
        seen: set[str] = set()
        same_speaker_runs = 0
        written_hits = 0
        for index, turn in enumerate(turns):
            text = str(turn.get("text") or "")
            canonical = self._canonical_turn_text(text)
            if canonical in seen:
                return True
            seen.add(canonical)
            if (
                sounds_like_written_question(text)
                or self._looks_like_question_leakage(text, main_question)
                or detect_prompt_leakage(text)
            ):
                written_hits += 1
            if index > 0 and turn.get("speaker") == turns[index - 1].get("speaker"):
                same_speaker_runs += 1
        return written_hits > 0 or same_speaker_runs > 1

    def _spoken_fragment(self, text: str, *, style: str, topic: str, max_words: int = 12) -> str:
        fragment = rewrite_to_spoken(
            normalize_whitespace(text),
            style=style,
            speaker="Host A",
            topic=topic,
            heading=topic,
        )
        fragment = rewrite_spoken_phrase(fragment)
        fragment = TURN_LEAD_IN_RE.sub("", fragment)
        fragment = fragment.rstrip(".!? ")
        words = fragment.split()
        fragment = " ".join(words[:max_words]).strip(",;:- ")
        return fragment or "there's a real tradeoff here"

    def _rebuild_segment_turns(self, segment: dict[str, Any], topic: str) -> list[dict[str, str]]:
        style = str(segment.get("segment_style") or "exploratory")
        points = [
            self._spoken_fragment(str(point), style=style, topic=topic, max_words=14)
            for point in (segment.get("talking_points") or [])
            if str(point).strip()
        ]
        anchor1 = points[0] if points else self._spoken_fragment(str(segment.get("heading") or topic), style=style, topic=topic, max_words=14)
        anchor2 = points[1] if len(points) > 1 else self._spoken_fragment(str(segment.get("tension_point") or topic), style=style, topic=topic, max_words=14)
        anchor3 = points[2] if len(points) > 2 else self._spoken_fragment(str(segment.get("tension_point") or topic), style=style, topic=topic, max_words=14)
        templates = {
            "exploratory": [
                {"speaker": "Host A", "text": f"[calm] Let me start here. {anchor1}."},
                {"speaker": "Host B", "text": "[curious] So what's the part people miss when they hear that?"},
                {"speaker": "Host A", "text": f"[thoughtful] Usually the tradeoff. {anchor2}."},
                {"speaker": "Host B", "text": "[curious] Right, so the first read is too neat?"},
                {"speaker": "Host A", "text": f"[serious] Exactly. {anchor3}."},
                {"speaker": "Host B", "text": "[thoughtful] And that's why people start arguing before they've really slowed it down."},
            ],
            "debate": [
                {"speaker": "Host B", "text": f"[skeptical] Yeah, but {anchor2}."},
                {"speaker": "Host A", "text": f"[serious] Fair. {anchor1}."},
                {"speaker": "Host B", "text": "[skeptical] Okay, but I still don't buy the easy version of that."},
                {"speaker": "Host A", "text": f"[thoughtful] That's the point. {anchor3}."},
                {"speaker": "Host B", "text": "[skeptical] That sounds good in theory, but reality is usually messier."},
                {"speaker": "Host A", "text": "[calm] Exactly. That's why this argument doesn't collapse into one clean answer."},
            ],
            "practical": [
                {"speaker": "Host A", "text": f"[calm] In the real world, {anchor1}."},
                {"speaker": "Host B", "text": "[curious] So what would a team actually notice first?"},
                {"speaker": "Host A", "text": f"[thoughtful] Usually it's {anchor2}."},
                {"speaker": "Host B", "text": "[skeptical] And if a team doesn't feel that shift, the hype got there first."},
                {"speaker": "Host A", "text": f"[serious] Right. {anchor3}."},
                {"speaker": "Host B", "text": "[curious] So the practical change shows up before people even have a name for it?"},
            ],
            "reflective": [
                {"speaker": "Host B", "text": f"[concerned] I keep coming back to the human side of this. {anchor1}."},
                {"speaker": "Host A", "text": f"[thoughtful] You should. {anchor2}."},
                {"speaker": "Host B", "text": "[concerned] Yeah, because for a lot of people this lands as stress before it lands as strategy."},
                {"speaker": "Host A", "text": f"[calm] Exactly. {anchor3}."},
                {"speaker": "Host B", "text": "[concerned] That's the part people carry home with them."},
                {"speaker": "Host A", "text": "[serious] And that's why the answer can't just be technical."},
            ],
            "forward-looking": [
                {"speaker": "Host A", "text": f"[serious] Looking ahead, {anchor1}."},
                {"speaker": "Host B", "text": "[curious] Then what are you actually watching next?"},
                {"speaker": "Host A", "text": f"[thoughtful] I'm watching {anchor2}."},
                {"speaker": "Host B", "text": "[skeptical] Fine, but predictions are cheap. What changes first?"},
                {"speaker": "Host A", "text": f"[calm] Usually {anchor3}."},
                {"speaker": "Host B", "text": "[thoughtful] Right. That's when the future stops sounding abstract and starts feeling real."},
            ],
        }
        return templates.get(style, templates["exploratory"])

    def _thin_segment_pair(self, segment: dict[str, Any], cycle: int) -> list[dict[str, str]]:
        heading = str(segment.get("heading") or "this issue").strip()
        main_question = str(segment.get("main_question") or "what really matters here?").strip()
        tension = str(
            segment.get("tension_point") or "there's still uncertainty in the middle of it."
        ).strip()
        style = str(segment.get("segment_style") or "").strip()

        if style == "debate":
            return [
                {
                    "speaker": "Host B",
                    "text": f"[skeptical] Yeah, but that's exactly where I push back. {tension}",
                },
                {
                    "speaker": "Host A",
                    "text": "[serious] That's fair. The careful version is usually less satisfying, but it tends to be more honest.",
                },
            ]

        if style == "practical":
            return [
                {
                    "speaker": "Host B",
                    "text": "[curious] So what would a busy team notice first?",
                },
                {
                    "speaker": "Host A",
                    "text": "[calm] It usually starts in workflow. That's where the real change shows up before anyone names it.",
                },
            ]

        if cycle % 2 == 0:
            return [
                {
                    "speaker": "Host B",
                    "text": self._style_specific_turn(
                        style,
                        speaker="Host B",
                        slot="follow_up",
                        heading=heading,
                        main_question=main_question,
                        tension=tension,
                    ),
                },
                {
                    "speaker": "Host A",
                    "text": self._style_specific_turn(
                        style,
                        speaker="Host A",
                        slot="clarify",
                        heading=heading,
                        main_question=main_question,
                        tension=tension,
                    ),
                },
            ]

        return [
            {
                "speaker": "Host B",
                "text": self._style_specific_turn(
                    style,
                    speaker="Host B",
                    slot="challenge",
                    heading=heading,
                    main_question=main_question,
                    tension=tension,
                ),
            },
            {
                "speaker": "Host A",
                "text": self._style_specific_turn(
                    style,
                    speaker="Host A",
                    slot="ground",
                    heading=heading,
                    main_question=main_question,
                    tension=tension,
                ),
            },
        ]

    def _rewrite_repeated_segments(self, payload: dict[str, Any], request: PodcastRequest) -> None:
        if not repetition_summary(payload):
            return

        for _ in range(2):
            seen_openings: set[str] = set()
            seen_emotion: set[tuple[str, ...]] = set()
            seen_structure: set[tuple[str, ...]] = set()
            changed = False

            for index, segment in enumerate(payload.get("segments", [])):
                if not isinstance(segment, dict):
                    continue
                turns = segment.get("turns", [])
                if not isinstance(turns, list) or not turns:
                    continue

                opening_sig = self._segment_opening_signature(segment)
                emotion_sig = self._segment_emotion_signature(segment)
                structure_sig = self._segment_structure_signature(segment)
                repeated = (
                    opening_sig in seen_openings
                    or emotion_sig in seen_emotion
                    or structure_sig in seen_structure
                )
                if repeated:
                    self._refresh_segment_turns(
                        segment,
                        index=index,
                        total_segments=len(payload.get("segments", [])),
                        topic=request.topic,
                    )
                    self._diversify_repeated_openings_within_segment(segment)
                    changed = True
                    opening_sig = self._segment_opening_signature(segment)
                    emotion_sig = self._segment_emotion_signature(segment)
                    structure_sig = self._segment_structure_signature(segment)

                seen_openings.add(opening_sig)
                seen_emotion.add(emotion_sig)
                seen_structure.add(structure_sig)

            if not changed:
                break

    def _refresh_segment_turns(
        self,
        segment: dict[str, Any],
        *,
        index: int,
        total_segments: int,
        topic: str,
    ) -> None:
        style = str(segment.get("segment_style") or style_for_index(index, total_segments))
        heading = str(segment.get("heading") or topic)
        main_question = str(segment.get("main_question") or topic)
        tension = str(segment.get("tension_point") or f"there's still uncertainty around {topic}")
        existing = [turn for turn in segment.get("turns", []) if isinstance(turn, dict)]
        refreshed = self._segment_refresh_pattern(style, heading, main_question, tension, index)
        tail = existing[4:] if len(existing) > 4 else []
        segment["turns"] = refreshed + tail

    def _segment_refresh_pattern(
        self,
        style: str,
        heading: str,
        main_question: str,
        tension: str,
        index: int,
    ) -> list[dict[str, str]]:
        if style == "exploratory":
            return [
                {"speaker": "Host A", "text": "[calm] Let me start here. People hear the headline first and the tradeoff second."},
                {"speaker": "Host B", "text": "[curious] Right, and that already bends the whole conversation."},
                {"speaker": "Host A", "text": "[thoughtful] Exactly. Slow it down and the messier version starts making more sense."},
                {"speaker": "Host B", "text": "[curious] So the first mistake is acting like the simple story is the real one?"},
            ]
        if style == "debate":
            return [
                {"speaker": "Host B", "text": "[skeptical] Yeah, but that sounds too clean to me."},
                {"speaker": "Host A", "text": "[serious] Fair. The cleaner answer is usually the weaker one."},
                {"speaker": "Host B", "text": "[skeptical] Okay, but doesn't that ignore what people are already seeing at work?"},
                {"speaker": "Host A", "text": "[thoughtful] Only if we stop at the loudest example and pretend it explains everything."},
            ]
        if style == "practical":
            return [
                {"speaker": "Host A", "text": "[calm] Let's make it concrete. The first change usually shows up in workflow, not in slogans."},
                {"speaker": "Host B", "text": "[curious] So what would a real team notice on a Tuesday afternoon?"},
                {"speaker": "Host A", "text": "[thoughtful] It is usually speed, review load, and who is now doing less repeat work."},
                {"speaker": "Host B", "text": "[skeptical] And if a team does not feel that shift, the hype probably outran reality."},
            ]
        if style == "reflective":
            return [
                {"speaker": "Host B", "text": "[concerned] I keep coming back to the human side of this."},
                {"speaker": "Host A", "text": "[thoughtful] You should. That's where the conversation stops being theoretical."},
                {"speaker": "Host B", "text": "[concerned] Yeah, because for a lot of people this lands as fear before it lands as strategy."},
                {"speaker": "Host A", "text": "[calm] And that's exactly why a purely technical answer usually misses the point."},
            ]
        if style == "forward-looking":
            return [
                {"speaker": "Host A", "text": "[serious] Looking ahead, I would resist the one-big-prediction version of this."},
                {"speaker": "Host B", "text": "[curious] Then what are you actually watching next?"},
                {"speaker": "Host A", "text": "[thoughtful] I would watch adoption, incentives, and whether the quality bar really moves."},
                {"speaker": "Host B", "text": "[skeptical] Right. That is where future talk has to cash out in real behavior."},
            ]
        return [
            {"speaker": "Host A", "text": "[calm] The simple version usually misses the real tradeoff."},
            {"speaker": "Host B", "text": "[curious] Right, and that's the part people react to."},
            {"speaker": "Host A", "text": "[thoughtful] Exactly. Slow it down and the shape changes."},
            {"speaker": "Host B", "text": "[curious] Okay, and that's where the conversation gets interesting."},
        ]

    def _segment_opening_signature(self, segment: dict[str, Any]) -> str:
        turns = [turn for turn in segment.get("turns", [])[:2] if isinstance(turn, dict)]
        parts = []
        for turn in turns:
            text = self._canonical_turn_text(str(turn.get("text") or ""))
            parts.append(" ".join(text.split()[:4]))
        return " | ".join(parts)

    def _segment_emotion_signature(self, segment: dict[str, Any]) -> tuple[str, ...]:
        tags = []
        for turn in segment.get("turns", [])[:6]:
            if not isinstance(turn, dict):
                continue
            tag, _ = extract_leading_emotion_tag(str(turn.get("text") or ""))
            tags.append(tag or "-")
        return tuple(tags)

    def _segment_structure_signature(self, segment: dict[str, Any]) -> tuple[str, ...]:
        signature = []
        for turn in segment.get("turns", [])[:6]:
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker") or "").strip()
            text = str(turn.get("text") or "")
            kind = "ask" if "?" in text else "push" if any(
                marker in text.lower()
                for marker in ("but", "don't buy", "not fully convinced", "too optimistic", "push back", "ignore")
            ) else "react" if spoken_word_count(text) <= 7 else "explain"
            signature.append(f"{speaker}:{kind}")
        return tuple(signature)

    def _diversify_repeated_openings_within_segment(self, segment: dict[str, Any]) -> None:
        seen: set[str] = set()
        for turn in segment.get("turns", []):
            if not isinstance(turn, dict):
                continue
            opening = " ".join(self._canonical_turn_text(str(turn.get("text") or "")).split()[:3])
            if not opening:
                continue
            if opening in seen:
                style = str(segment.get("segment_style") or "exploratory")
                turn["text"] = self._style_specific_turn(
                    style,
                    speaker=str(turn.get("speaker") or "Host A"),
                    slot="ground" if str(turn.get("speaker") or "Host A") == "Host A" else "challenge",
                    heading=str(segment.get("heading") or ""),
                    main_question=str(segment.get("main_question") or ""),
                    tension=str(segment.get("tension_point") or ""),
                )
                opening = " ".join(self._canonical_turn_text(str(turn.get("text") or "")).split()[:3])
            seen.add(opening)

    def _style_specific_turn(
        self,
        style: str,
        *,
        speaker: str,
        slot: str,
        heading: str,
        main_question: str,
        tension: str,
    ) -> str:
        lines = {
            ("exploratory", "Host B", "follow_up"): "[curious] So what's the part people skip past too fast?",
            ("exploratory", "Host A", "clarify"): "[thoughtful] Usually the tradeoff. That's where the easy version starts to fall apart.",
            ("exploratory", "Host B", "challenge"): "[curious] Right, and that's the part people react to before they really sit with it.",
            ("exploratory", "Host A", "ground"): "[calm] Exactly. Once you slow it down, the shape of the issue changes.",
            ("debate", "Host B", "follow_up"): "[skeptical] Hold on, doesn't that sound better in theory than in reality?",
            ("debate", "Host A", "clarify"): "[serious] It can. That's why the argument has to survive real-world pressure.",
            ("debate", "Host B", "challenge"): "[skeptical] Yeah, but that feels too optimistic to me.",
            ("debate", "Host A", "ground"): "[thoughtful] Fair. The stronger case is usually the less glamorous one.",
            ("practical", "Host B", "follow_up"): "[curious] So what would that look like in a real workflow?",
            ("practical", "Host A", "clarify"): "[calm] Usually it shows up in review load, speed, and where human judgment still matters.",
            ("practical", "Host B", "challenge"): "[skeptical] And if a team cannot feel that change, the hype got ahead of reality.",
            ("practical", "Host A", "ground"): "[thoughtful] The first clue is usually not the headline. It's the change in day-to-day work.",
            ("reflective", "Host B", "follow_up"): "[concerned] I mean, what does that feel like for the people inside it?",
            ("reflective", "Host A", "clarify"): "[thoughtful] It feels personal fast. That's why the human angle matters here.",
            ("reflective", "Host B", "challenge"): "[concerned] That's the part people remember after the technical details fade.",
            ("reflective", "Host A", "ground"): "[calm] Exactly. Once the human stakes are clear, the rest sounds different.",
            ("forward-looking", "Host B", "follow_up"): "[curious] Then what are you actually watching next?",
            ("forward-looking", "Host A", "clarify"): "[serious] I'd watch incentives, adoption, and whether quality really moves.",
            ("forward-looking", "Host B", "challenge"): "[skeptical] Fine, but predictions are cheap. What changes first?",
            ("forward-looking", "Host A", "ground"): "[thoughtful] Exactly. That's where the next phase becomes visible.",
            ("closing", "Host B", "follow_up"): "[thoughtful] So what's the honest takeaway people should keep?",
            ("closing", "Host A", "clarify"): "[calm] Probably that certainty is cheaper than clarity, and less useful.",
            ("closing", "Host B", "challenge"): "[thoughtful] Right, and that's what people are wrestling with.",
            ("closing", "Host A", "ground"): "[serious] Which is why the careful read still matters.",
        }
        return lines.get((style, speaker, slot), "[thoughtful] That's where the real tension sits.")

    def _looks_like_question_leakage(self, body: str, main_question: str) -> bool:
        if not main_question:
            return False
        overlap = content_overlap_ratio(body, main_question)
        if overlap >= 0.72 and len(main_question.split()) >= 9:
            return True
        normalized_body = normalize_for_comparison(body)
        normalized_question = normalize_for_comparison(main_question)
        return normalized_body == normalized_question

    def _needs_live_follow_up(self, body: str, turn_index: int) -> bool:
        return False

    def _style_follow_up(self, body: str, *, style: str, heading: str, topic: str) -> str:
        follow_ups = {
            "exploratory": "What are people missing there?",
            "debate": "Does that really hold up?",
            "practical": "What does that look like in practice?",
            "reflective": "What does that do to people?",
            "forward-looking": "So what happens next?",
            "closing": "So what do you actually take from that?",
        }
        follow_up = follow_ups.get(style)
        if not follow_up:
            return body
        return f"{body} {follow_up}"

    def _default_tag_for_speaker(self, speaker: str) -> str:
        return "thoughtful" if speaker == "Host A" else "curious"

    def _collapse_repeated_leadins(self, text: str) -> str:
        cleaned = normalize_whitespace(text)
        replacements = (
            (r"^So,\s+so\b", "So"),
            (r"^Right,\s+so\b", "Right, so"),
            (r"^Okay,\s+so\b", "Okay, so"),
            (r"^Wait,\s+so\b", "Wait, so"),
            (r"^I mean,\s+i mean\b", "I mean"),
            (r"^Right,\s+and\b", "Right, and"),
            (r"^So,\s+and\b", "So"),
            (r"^Okay,\s+and\b", "Okay, and"),
        )
        for pattern, replacement in replacements:
            cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^(So\s+){2,}", "So ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^(Right,\s+){2,}", "Right, ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^(Okay,\s+){2,}", "Okay, ", cleaned, flags=re.IGNORECASE)
        return normalize_whitespace(cleaned)

    def _ensure_punctuation(self, text: str) -> str:
        text = normalize_whitespace(text)
        if not text:
            return text
        if text[-1] not in ".!?":
            text += "."
        return text
