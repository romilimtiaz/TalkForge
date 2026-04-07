from __future__ import annotations

from utils.models import PodcastProject
from utils.script_quality import extract_leading_emotion_tag, normalize_whitespace


def _speaker_label(speaker: str) -> str:
    return speaker.upper().replace(" ", "_")


def _format_turn(speaker: str, text: str) -> list[str]:
    tag, body = extract_leading_emotion_tag(text)
    label = _speaker_label(speaker)
    if tag:
        return [f"{label} [{tag}]:", body, ""]
    return [f"{label}:", body, ""]


def render_project_text(project: PodcastProject) -> str:
    lines = [
        f"Title: {project.title}",
        f"Episode Summary: {project.summary}",
        "",
    ]

    if project.mode in {"questions", "outline"}:
        lines.append("[HOST PERSONAS]")
        lines.append("")
        for host in project.hosts:
            lines.append(f"{_speaker_label(host.name)}: {host.description}")
        lines.append("")

        section_title = "[QUESTION PLAN]" if project.mode == "questions" else "[OUTLINE]"
        lines.append(section_title)
        lines.append("")
        for index, segment in enumerate(project.segments, start=1):
            lines.append(f"[SEGMENT {index}: {segment.heading}]")
            lines.append(f"Main question: {segment.main_question}")
            if segment.segment_style:
                lines.append(f"Style: {segment.segment_style}")
            for point in segment.talking_points:
                lines.append(f"- {point}")
            if segment.tension_point:
                lines.append(f"Tension: {segment.tension_point}")
            lines.append("")

        return "\n".join(lines).strip()

    lines.append("[INTRO]")
    lines.append("")
    for turn in project.intro_turns:
        lines.extend(_format_turn(turn.speaker, turn.text))

    for index, segment in enumerate(project.segments, start=1):
        lines.append(f"[SEGMENT {index}: {segment.heading}]")
        lines.append(f"Main question: {segment.main_question}")
        lines.append("")
        for turn in segment.turns:
            lines.extend(_format_turn(turn.speaker, turn.text))
        if segment.segment_takeaway:
            lines.append("Takeaway:")
            lines.append(normalize_whitespace(segment.segment_takeaway))
            lines.append("")

    lines.append("[CLOSING SUMMARY]")
    lines.append("")
    for turn in project.closing_turns:
        lines.extend(_format_turn(turn.speaker, turn.text))

    lines.append("[FINAL SIGN-OFF]")
    lines.append("")
    for turn in project.final_sign_off_turns:
        lines.extend(_format_turn(turn.speaker, turn.text))

    return "\n".join(lines).strip()


def render_project_markdown(project: PodcastProject) -> str:
    return render_project_text(project)

