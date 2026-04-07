from __future__ import annotations


STYLE_LIBRARY: dict[str, dict[str, str]] = {
    "exploratory": {
        "label": "exploratory / setting the stage",
        "description": "Open the topic with curiosity and frame what people are missing.",
        "host_a_role": "set the frame simply",
        "host_b_role": "probe and ask what feels unclear",
        "mood": "opening curiosity",
        "emotion": "curious",
    },
    "debate": {
        "label": "disagreement / debate",
        "description": "Push into friction, disagreement, and challenge moments.",
        "host_a_role": "clarify without sounding defensive",
        "host_b_role": "push back harder and challenge optimistic claims",
        "mood": "argumentative tension",
        "emotion": "skeptical",
    },
    "practical": {
        "label": "practical example / grounded case",
        "description": "Use a real-world case, workflow, or concrete example.",
        "host_a_role": "ground the discussion in examples",
        "host_b_role": "ask what it looks like in reality",
        "mood": "concrete and grounded",
        "emotion": "thoughtful",
    },
    "reflective": {
        "label": "reflective / human impact",
        "description": "Shift toward human stakes, emotion, and lived impact.",
        "host_a_role": "name the tradeoff clearly",
        "host_b_role": "bring out the emotional and human angle",
        "mood": "human and reflective",
        "emotion": "concerned",
    },
    "forward-looking": {
        "label": "forward-looking / prediction and next steps",
        "description": "Look ahead, compare scenarios, and name what to watch next.",
        "host_a_role": "map possible paths",
        "host_b_role": "push for what happens next in practice",
        "mood": "strategic and future-facing",
        "emotion": "serious",
    },
    "closing": {
        "label": "closing / synthesis",
        "description": "Tie together the episode and leave listeners with a final frame.",
        "host_a_role": "synthesize the signal",
        "host_b_role": "land the emotional takeaway",
        "mood": "measured wrap-up",
        "emotion": "thoughtful",
    },
}


def build_segment_style_plan(total_segments: int) -> list[dict[str, str]]:
    if total_segments <= 0:
        return []

    if total_segments == 4:
        styles = ["exploratory", "debate", "practical", "reflective"]
    elif total_segments == 5:
        styles = ["exploratory", "debate", "practical", "reflective", "forward-looking"]
    else:
        styles = [
            "exploratory",
            "debate",
            "practical",
            "reflective",
            "forward-looking",
            "closing",
        ][:total_segments]

    plan = []
    for index, style in enumerate(styles, start=1):
        details = STYLE_LIBRARY[style]
        plan.append(
            {
                "index": str(index),
                "style": style,
                "label": details["label"],
                "description": details["description"],
                "host_a_role": details["host_a_role"],
                "host_b_role": details["host_b_role"],
                "mood": details["mood"],
                "emotion": details["emotion"],
            }
        )
    return plan


def render_style_plan(total_segments: int) -> str:
    lines = []
    for item in build_segment_style_plan(total_segments):
        lines.append(
            f"- Segment {item['index']}: {item['label']}. "
            f"Host A should {item['host_a_role']}; Host B should {item['host_b_role']}."
        )
    return "\n".join(lines)


def style_for_index(index: int, total_segments: int) -> str:
    plan = build_segment_style_plan(total_segments)
    if 0 <= index < len(plan):
        return plan[index]["style"]
    return "closing"


def default_emotion_for_style(style: str) -> str:
    return STYLE_LIBRARY.get(style, STYLE_LIBRARY["exploratory"])["emotion"]
