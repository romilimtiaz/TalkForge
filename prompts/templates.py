from __future__ import annotations

import json

from utils.models import OutlinePlan, PodcastHost, PodcastRequest
from utils.segment_style_plan import render_style_plan


PODCAST_SYSTEM_PROMPT = """
You are a senior podcast writer creating English scripts for later XTTS dual-host voice synthesis.
Write for audio, not for reading.
Every line must sound speakable aloud by a human.
Avoid meta-text, outline leakage, prompt leakage, academic prose, and repeated dialogue structures.
Return valid JSON only when asked for JSON.
Sensitive topics must stay balanced, careful, and uncertainty-aware.
""".strip()


def _host_block(hosts: list[PodcastHost]) -> str:
    lines = []
    for host in hosts:
        traits = ", ".join(host.traits)
        lines.append(f"- {host.name}: {host.description}. Traits: {traits}")
    return "\n".join(lines)


def _outline_payload(outline: OutlinePlan) -> str:
    data = {
        "intro_hook": outline.intro_hook,
        "closing_focus": outline.closing_focus,
        "segments": [
            {
                "heading": segment.heading,
                "main_question": segment.main_question,
                "talking_points": segment.talking_points,
                "tension_point": segment.tension_point,
                "emotional_note": segment.emotional_note,
                "segment_style": segment.segment_style,
            }
            for segment in outline.segments
        ],
    }
    return json.dumps(data, indent=2)


def _realism_note(request: PodcastRequest) -> str:
    if request.podcast_realism_mode:
        return (
            "Podcast realism mode is ON. Prioritize spoken rhythm, host contrast, emotional realism, "
            "fresh turn-taking, and XTTS-friendly line lengths."
        )
    return "Podcast realism mode is OFF. Keep the script clear and natural anyway."


def question_generation_prompt(request: PodcastRequest, hosts: list[PodcastHost]) -> str:
    angle = request.angle or "broad but grounded coverage"
    return f"""
Create a plan for a two-host English podcast episode.

Episode inputs:
- Topic: {request.topic}
- Angle: {angle}
- Target duration: {request.duration_minutes:.1f} minutes
- Tone: {request.tone}
- Required segments: {request.segments}
- {_realism_note(request)}

Hosts:
{_host_block(hosts)}

Required segment style plan:
{render_style_plan(request.segments)}

Planning rules:
- Return exactly {request.segments} segments.
- Follow the required segment style plan exactly.
- Write one main question per segment as writer metadata, not as a line to paste directly into dialogue.
- Keep headings concise and podcast-friendly.
- Avoid generic topic labels such as "introduction" or "implications".
- Keep sensitive topics balanced and uncertainty-aware.
- Do not write anything that sounds like an instruction to the model.

Return JSON only with this shape:
{{
  "segments": [
    {{
      "heading": "short spoken-style heading",
      "main_question": "one strong question a host could actually ask aloud",
      "goal": "what the segment should uncover",
      "emotional_note": "calm | curious | concerned | serious | skeptical | thoughtful | slightly amused",
      "segment_style": "exploratory | debate | practical | reflective | forward-looking | closing"
    }}
  ]
}}
""".strip()


def outline_generation_prompt(request: PodcastRequest, outline_seed: list[dict[str, str]]) -> str:
    return f"""
Turn this podcast question plan into a spoken-audio outline for a two-host show.

Episode inputs:
- Topic: {request.topic}
- Angle: {request.angle or "broad but grounded coverage"}
- Duration target: {request.duration_minutes:.1f} minutes
- Tone: {request.tone}
- {_realism_note(request)}

Question plan:
{json.dumps(outline_seed, indent=2)}

Required segment style plan:
{render_style_plan(request.segments)}

Outline rules:
- Preserve the same number of segments.
- Follow the required segment style plan exactly.
- Give each segment 3 concise talking points, written as content notes, not instructions.
- Talking points must be content statements, not commands.
- Do not write imperative fragments like "show the tradeoff", "use a real example", "end with a takeaway", or "name the signals".
- Add one tension point per segment that could trigger a real conversational pushback.
- Keep every segment stylistically different from the others.
- No planning language like "one host might argue" or "the hosts may disagree".
- Keep sensitive topics balanced.

Return JSON only with this shape:
{{
  "intro_hook": "how the episode should open in spoken terms",
  "closing_focus": "how the episode should land in spoken terms",
  "segments": [
    {{
      "heading": "segment heading",
      "main_question": "main spoken question",
      "talking_points": ["point 1", "point 2", "point 3"],
      "tension_point": "a real source of tension or uncertainty",
      "emotional_note": "calm | curious | concerned | serious | skeptical | thoughtful | slightly amused",
      "segment_style": "exploratory | debate | practical | reflective | forward-looking | closing"
    }}
  ]
}}
""".strip()


def title_generation_prompt(request: PodcastRequest, outline: OutlinePlan) -> str:
    return f"""
Write one strong podcast episode title in English.

Episode inputs:
- Topic: {request.topic}
- Angle: {request.angle or "broad but grounded coverage"}
- Tone: {request.tone}
- {_realism_note(request)}

Outline:
{_outline_payload(outline)}

Required segment style plan:
{render_style_plan(request.segments)}

Requirements:
- Sound like a real podcast title, not a blog post headline.
- Keep it concise, vivid, and human.
- Avoid clickbait.
- Avoid sensational phrasing on sensitive topics.

Return JSON only:
{{
  "title": "final title"
}}
""".strip()


def summary_generation_prompt(
    request: PodcastRequest,
    title: str,
    outline: OutlinePlan,
) -> str:
    return f"""
Write a short episode summary for this podcast.

Episode title: {title}
Topic: {request.topic}
Angle: {request.angle or "broad but grounded coverage"}
Tone: {request.tone}

Outline:
{_outline_payload(outline)}

Required segment style plan:
{render_style_plan(request.segments)}

Requirements:
- 2 to 4 sentences.
- Clear, warm, balanced, and suitable for episode metadata.
- Mention the central tension without sounding dramatic.
- Avoid academic phrasing.

Return JSON only:
{{
  "summary": "episode summary"
}}
""".strip()


def draft_dialogue_prompt(
    request: PodcastRequest,
    title: str,
    summary: str,
    outline: OutlinePlan,
    hosts: list[PodcastHost],
    target_words: int,
    min_words: int,
    max_words: int,
) -> str:
    return f"""
Write a full two-host podcast script in English for XTTS-style audio generation.

Episode title: {title}
Episode summary: {summary}
Topic: {request.topic}
Angle: {request.angle or "broad but grounded coverage"}
Tone: {request.tone}
Target duration: {request.duration_minutes:.1f} minutes
Target total words: about {target_words}
Allowed total words: {min_words} to {max_words}
{_realism_note(request)}

Hosts:
{_host_block(hosts)}

Outline:
{_outline_payload(outline)}

Critical dialogue rules:
- Write like two people talking on a podcast, not like an essay, article, or textbook.
- Every turn must sound natural when spoken aloud.
- Use contractions.
- Keep most turns to 1 to 3 sentences.
- Keep most lines under 42 spoken words.
- Host A should sound calm, clear, structured, and analytical without sounding academic.
- Host B should sound reactive, curious, human, and more emotionally expressive.
- Host B should ask follow-up questions and occasionally interrupt or challenge.
- Follow the required segment style plan exactly.
- Segment 1 should feel exploratory and set the stage.
- Segment 2 should feel argumentative and more debate-like.
- Segment 3 should feel practical and grounded in a real case, workflow, or example.
- Segment 4 should feel reflective and more human.
- Segment 5 should feel forward-looking and strategic.
- Segment 1 should open with framing and curiosity, not conflict.
- Segment 2 should start with Host B pushing back in a human way.
- Segment 3 should sound concrete and workplace-specific.
- Segment 4 should sound more personal and emotionally grounded.
- Segment 5 should focus on signals, scenarios, and next steps.
- Do not repeat the same 3-line or 4-line exchange pattern in multiple segments.
- Do not let multiple segments open with the same filler pattern such as "Okay, so what..." or "Right, but...".
- Include occasional short reactions: "Yeah," "Right," "Wait," "Fair," "I mean," but do not overuse them.
- Use emotional tags only when useful: [calm], [curious], [concerned], [serious], [skeptical], [thoughtful], [slightly amused].
- Do not tag every line.
- At least two segments should contain mild disagreement or tension.
- End each segment with a concise spoken takeaway.

Absolute bans:
- Do not include prompt text, outline text, or instruction-like wording inside dialogue.
- Treat main questions as metadata only. Do not quote or paste them verbatim into spoken lines.
- Do not write phrases like "clarify the segment", "one host might argue", "the hosts may disagree", "main question", "talking point", "return JSON", or anything similar.
- Do not write phrases like "the calmer reading is that" or "based on current reporting".
- Do not write interview-style questions like "What role do you think..." or "What kinds of challenges do you see...".
- Do not use directive fragments such as "show", "explain", "describe", "end with", "use", "outline", "list", "walk through", or "demonstrate" unless they are clearly natural spoken dialogue.
- Do not write long formal monologues.
- Do not let both hosts sound the same.
- Do not output incomplete or half-finished sentences.

For sensitive or political topics:
- Stay balanced.
- Avoid extreme certainty.
- Use phrases like "from what we're seeing", "one way to look at it", "there's still a lot we don't know", or "that depends on how you look at it" when appropriate.

Return JSON only with this shape:
{{
  "intro": [
    {{"speaker": "Host A", "text": "spoken line"}},
    {{"speaker": "Host B", "text": "spoken line"}}
  ],
  "segments": [
    {{
      "heading": "segment heading",
      "main_question": "main question",
      "turns": [
        {{"speaker": "Host A", "text": "spoken line"}},
        {{"speaker": "Host B", "text": "spoken line"}}
      ],
      "segment_takeaway": "short spoken takeaway"
    }}
  ],
  "closing_summary": [
    {{"speaker": "Host A", "text": "spoken line"}},
    {{"speaker": "Host B", "text": "spoken line"}}
  ],
  "final_sign_off": [
    {{"speaker": "Host A", "text": "spoken line"}},
    {{"speaker": "Host B", "text": "spoken line"}}
  ]
}}
""".strip()


def refinement_prompt(
    request: PodcastRequest,
    title: str,
    summary: str,
    outline: OutlinePlan,
    draft_payload: dict,
    target_words: int,
    min_words: int,
    max_words: int,
    current_words: int,
    feedback_notes: list[str] | None = None,
) -> str:
    feedback_notes = feedback_notes or []
    return f"""
Refine this podcast draft for spoken realism and XTTS readiness.

Episode title: {title}
Episode summary: {summary}
Topic: {request.topic}
Angle: {request.angle or "broad but grounded coverage"}
Tone: {request.tone}
Desired total words: about {target_words}
Allowed total words: {min_words} to {max_words}
Current estimated spoken words: {current_words}
{_realism_note(request)}

Outline:
{_outline_payload(outline)}

Required segment style plan:
{render_style_plan(request.segments)}

Draft JSON:
{json.dumps(draft_payload, indent=2)}

Validation and quality feedback:
{json.dumps(feedback_notes, indent=2)}

Refinement rules:
- Rewrite robotic phrasing into spoken phrasing.
- Remove prompt leakage, planning text, and template artifacts.
- Remove instruction-like verbs or directive fragments if they appear in spoken lines.
- Keep Host A and Host B clearly distinct in rhythm and attitude.
- Break up long turns into shorter speakable turns when needed.
- Vary turn openings so segments do not echo each other.
- Do not reuse the same curiosity -> reflective -> skeptical rhythm in multiple segments.
- Remove interview-style questions and rewrite them into natural spoken follow-ups.
- Make each segment feel structurally different: exploratory, debate, practical, reflective, forward-looking.
- Do not paste main questions directly into dialogue.
- If a line sounds written instead of spoken, rewrite it.
- If a line sounds like an instruction to a writer instead of something a host would say aloud, rewrite it completely.
- If a line is incomplete or trails off unnaturally, complete or replace it.
- Keep emotional tags light and natural.
- Preserve balance and careful wording on sensitive topics.
- If the script is short, add meaningful follow-up questions and grounded answers.
- If the script is long, tighten the least valuable exposition.
- Do not introduce any instruction-like wording.

Return the same JSON structure only:
{{
  "intro": [{{"speaker": "Host A", "text": "spoken line"}}],
  "segments": [
    {{
      "heading": "segment heading",
      "main_question": "main question",
      "turns": [{{"speaker": "Host A", "text": "spoken line"}}],
      "segment_takeaway": "spoken takeaway"
    }}
  ],
  "closing_summary": [{{"speaker": "Host A", "text": "spoken line"}}],
  "final_sign_off": [{{"speaker": "Host A", "text": "spoken line"}}]
}}
""".strip()


def short_test_generation_prompt(topic: str, duration_seconds: int) -> str:
    return f"""
Create a very short English podcast clip for two hosts.

Topic: {topic}
Target duration: about {duration_seconds} seconds

Hosts:
- HOST_A: male, calm, analytical, concise
- HOST_B: female, curious, reactive, human

Rules:
- Return exactly 4 to 6 short dialogue lines total.
- Alternate speakers naturally.
- Keep the whole clip around 10 to 20 seconds when spoken aloud.
- Keep each turn to 1 or 2 short sentences.
- Use natural spoken English, not essay language.
- Use contractions.
- No prompt leakage, no instruction text, no outline fragments.
- No line should sound like writer guidance or metadata.
- No long monologues.
- No subtitles or stage directions.

Return JSON only with this shape:
{{
  "title": "short clip title",
  "summary": "one sentence summary",
  "lines": [
    {{"speaker": "HOST_A", "text": "spoken line"}},
    {{"speaker": "HOST_B", "text": "spoken line"}}
  ]
}}
""".strip()
