from __future__ import annotations

import re

from utils.prompt_leakage import contains_instruction_language, looks_incomplete_thought
from utils.script_quality import normalize_whitespace


LEAD_IN_RE = re.compile(r"^(yeah|right|wait|okay|hmm|fair|i mean|look|but here's the thing)\s*,?\s*", re.IGNORECASE)

SPOKEN_REWRITE_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bbased on current reporting\b", re.IGNORECASE), "from what we're seeing"),
    (re.compile(r"\bthe calmer reading is that\b", re.IGNORECASE), "if you slow it down a bit"),
    (re.compile(r"\bit is important to recognize that\b", re.IGNORECASE), "the thing people miss is"),
    (re.compile(r"\bit is important to recognize\b", re.IGNORECASE), "the thing people miss is"),
    (re.compile(r"\bit is important to\b", re.IGNORECASE), "what matters is"),
    (re.compile(r"\bit is worth noting that\b", re.IGNORECASE), "and here's the thing"),
    (re.compile(r"\bthe implications are significant\b", re.IGNORECASE), "that could change a lot"),
    (re.compile(r"\bthe implications for society as a whole are substantial\b", re.IGNORECASE), "that could change a lot for a lot of people"),
    (re.compile(r"\bwhat specific ai tools and techniques are being used\b", re.IGNORECASE), "so what tools are we actually talking about"),
    (re.compile(r"\bwhat responsibilities should industry leaders take on\b", re.IGNORECASE), "so what are companies supposed to do here"),
    (re.compile(r"\bwhat responsibilities should companies take on\b", re.IGNORECASE), "so what are companies supposed to do here"),
    (re.compile(r"\bwhat specific\b", re.IGNORECASE), "what"),
    (re.compile(r"\bthe structural implications\b", re.IGNORECASE), "what this changes"),
    (re.compile(r"\bhuman software engineers have spent years honing their skills\b", re.IGNORECASE), "real engineers spend years getting good at this"),
    (re.compile(r"\bfrom one perspective\b", re.IGNORECASE), "one way to look at it"),
    (re.compile(r"\bthere is still uncertainty here\b", re.IGNORECASE), "there's still a lot we don't know"),
    (re.compile(r"\baccording to (recent )?surveys\b", re.IGNORECASE), "if you look at the numbers"),
    (re.compile(r"\bai adoption rates vary widely\b", re.IGNORECASE), "AI adoption is all over the place right now"),
    (re.compile(r"\bcontinue to advance\b", re.IGNORECASE), "keep moving fast"),
    (re.compile(r"\bwill be crucial in helping\b", re.IGNORECASE), "is going to matter a lot if it actually helps"),
    (re.compile(r"\bit's essential for workers to develop skills that complement automation\b", re.IGNORECASE), "people are going to need skills AI still doesn't cover well"),
    (re.compile(r"\bincreased productivity and reduced errors\b", re.IGNORECASE), "faster work and fewer repeat mistakes"),
    (re.compile(r"\bimplement ai technologies\b", re.IGNORECASE), "roll AI into their work"),
    (re.compile(r"\bthe future of work\b", re.IGNORECASE), "what work looks like next"),
    (re.compile(r"\bthe current state of\b", re.IGNORECASE), "where things stand with"),
]


QUESTION_SHAPED_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"^what specific ai tools and techniques are being used to .*$", re.IGNORECASE),
        "So what tools are people actually using when they say AI is changing this?",
    ),
    (
        re.compile(r"^what responsibilities should .* take on.*$", re.IGNORECASE),
        "So what are companies actually supposed to do here?",
    ),
    (
        re.compile(r"^what are the implications.*$", re.IGNORECASE),
        "So what changes if that's true?",
    ),
]


def rewrite_spoken_phrase(text: str) -> str:
    rewritten = text or ""
    for pattern, replacement in SPOKEN_REWRITE_RULES:
        rewritten = pattern.sub(replacement, rewritten)
    rewritten = re.sub(r"^(so[\s,]+){2,}", "So ", rewritten, flags=re.IGNORECASE)
    rewritten = re.sub(r"^(okay[\s,]+){2,}", "Okay, ", rewritten, flags=re.IGNORECASE)
    rewritten = re.sub(r"^(right[\s,]+){2,}", "Right, ", rewritten, flags=re.IGNORECASE)
    rewritten = re.sub(r"^(i mean[\s,]+){2,}", "I mean, ", rewritten, flags=re.IGNORECASE)
    rewritten = re.sub(r"\bAI\b", "AI", rewritten)
    return normalize_whitespace(rewritten)


def strip_spoken_lead_in(text: str) -> str:
    return normalize_whitespace(LEAD_IN_RE.sub("", text or "", count=1))


def make_spoken_question(
    question: str,
    *,
    style: str,
    heading: str,
    topic: str,
) -> str:
    raw = normalize_whitespace(question.strip())
    if not raw:
        raw = topic

    for pattern, replacement in QUESTION_SHAPED_PATTERNS:
        if pattern.match(raw):
            return replacement

    lower = raw.lower().rstrip("?")
    if len(lower.split()) > 16:
        style_map = {
            "exploratory": f"So what are people missing here at the start?",
            "debate": f"Okay, but where does the real disagreement start?",
            "practical": f"So what does this look like in an actual team or workflow?",
            "reflective": f"What does this do to the people caught in the middle of it?",
            "forward-looking": f"So where does this go from here?",
            "closing": f"So what are we supposed to take from all this?",
        }
        return style_map.get(style, f"So what are we really talking about here?")

    if not lower.endswith("?"):
        lower = f"{lower}?"

    prefix_map = {
        "exploratory": "So",
        "debate": "Yeah, but",
        "practical": "Okay, so",
        "reflective": "I mean,",
        "forward-looking": "So",
        "closing": "Right, so",
    }
    prefix = prefix_map.get(style, "So")
    clean_lower = lower.strip()
    prefix_check = prefix.lower().replace(",", "")
    if clean_lower.startswith(prefix_check) or clean_lower.startswith(strip_spoken_lead_in(prefix_check)):
        spoken = clean_lower
    else:
        spoken = f"{prefix} {clean_lower}"
    spoken = rewrite_spoken_phrase(spoken)
    spoken = spoken[0].upper() + spoken[1:] if spoken else spoken
    return spoken


def rewrite_question_as_spoken_turn(
    text: str,
    *,
    style: str,
    topic: str,
    heading: str,
) -> str:
    lowered = normalize_whitespace(text.lower())
    lowered = strip_spoken_lead_in(lowered)

    keyword_templates = [
        (
            ("tool", "tools", "technique", "techniques", "workflow", "team", "teams", "used", "using"),
            {
                "practical": "So what would the real-world version look like? What would a team actually notice first?",
                "exploratory": "So what are people actually using right now?",
                "default": "So what are we actually talking about on the ground?",
            },
        ),
        (
            ("responsibil", "company", "companies", "government", "governments", "policy", "policymaker", "leader"),
            {
                "forward-looking": "So who's actually supposed to move first here?",
                "reflective": "So who carries this when it lands on real people?",
                "default": "So who's supposed to step up here?",
            },
        ),
        (
            ("skill", "skills", "learn", "learning", "adapt", "adapting", "retrain", "upskill"),
            {
                "practical": "So what do people actually need to get good at now?",
                "forward-looking": "So what should people start learning now, realistically?",
                "default": "So what skills actually matter if this keeps moving?",
            },
        ),
        (
            ("job", "jobs", "worker", "workers", "people", "career", "careers", "layoff", "layoffs", "displace", "displaced"),
            {
                "reflective": "Yeah, but what does this do to actual people?",
                "forward-looking": "So what does this mean for people's jobs next year?",
                "default": "So what does that mean for the people doing the work?",
            },
        ),
        (
            ("future", "next", "ahead", "prepare", "watch", "signals"),
            {
                "forward-looking": "Then what are you watching next, realistically?",
                "default": "So where does this go next?",
            },
        ),
        (
            ("risk", "risks", "bias", "biases", "trust", "safety", "safe"),
            {
                "debate": "Okay, but how much trust does that really deserve?",
                "default": "So how much trust are we supposed to put in that?",
            },
        ),
    ]

    for keywords, templates in keyword_templates:
        if any(keyword in lowered for keyword in keywords):
            return templates.get(style, templates["default"])

    fallback = {
        "exploratory": "So what's the part people are missing at the start?",
        "debate": "Okay, but what's the strongest case against that?",
        "practical": "So what would a real team notice first?",
        "reflective": "I mean, what does that feel like for actual people?",
        "forward-looking": "Then what are you watching next, realistically?",
        "closing": "So what are people actually supposed to take from that?",
    }
    return fallback.get(style, make_spoken_question(text, style=style, heading=heading, topic=topic))


def rewrite_to_spoken(
    text: str,
    *,
    style: str,
    speaker: str,
    topic: str,
    heading: str,
) -> str:
    raw = rewrite_spoken_phrase(normalize_whitespace(text))
    lowered = raw.lower()

    if contains_instruction_language(raw):
        style_map = {
            "exploratory": {
                "Host A": "What people don't see at first is the tradeoff under the headline.",
                "Host B": "Yeah, but what's the part people are skipping over?",
            },
            "debate": {
                "Host A": "The cleaner story leaves out the part people argue about.",
                "Host B": "Okay, but where does that story start breaking down?",
            },
            "practical": {
                "Host A": "In a real team, this usually shows up in workflow before anything else.",
                "Host B": "So what would a normal team actually notice first?",
            },
            "reflective": {
                "Host A": "The human part is where this stops feeling abstract.",
                "Host B": "Right, but what does that actually feel like for people?",
            },
            "forward-looking": {
                "Host A": "What matters next is which signals start moving first.",
                "Host B": "So what should people actually watch from here?",
            },
            "closing": {
                "Host A": "So if you zoom out, this is where things actually stand.",
                "Host B": "Right, so what's the honest takeaway here?",
            },
        }
        return style_map.get(style, style_map["exploratory"]).get(speaker, raw)

    if sounds_like_written_question(raw):
        if speaker == "Host B":
            return rewrite_question_as_spoken_turn(raw, style=style, topic=topic, heading=heading)
        return {
            "exploratory": "The easy version leaves out the messier part.",
            "debate": "The cleaner case sounds nice, but it doesn't settle the argument.",
            "practical": "The real shift shows up in day-to-day work before anything else.",
            "reflective": "The human side is harder to brush past once you slow down.",
            "forward-looking": "The real story is in what changes next, not what gets predicted.",
            "closing": "The useful takeaway is usually quieter than the headline.",
        }.get(style, "The useful part is slowing this down and looking at what really changes.")

    if looks_incomplete_thought(raw):
        completion_map = {
            "exploratory": "The easy story breaks once you look at the tradeoff.",
            "debate": "That sounds neat, but the real picture is messier.",
            "practical": "The real shift shows up in workflow and review habits.",
            "reflective": "That lands on people before anyone has a perfect answer.",
            "forward-looking": "The next phase depends on what actually changes in practice.",
            "closing": "So the honest takeaway is that this stays more mixed than simple.",
        }
        return completion_map.get(style, "The honest version is more complicated than the headline.")

    if "implications" in lowered and "significant" in lowered:
        return "This actually changes a lot."

    return raw


def content_overlap_ratio(text: str, reference: str) -> float:
    text_tokens = {token for token in re.findall(r"[a-z0-9']+", text.lower()) if len(token) > 2}
    ref_tokens = {token for token in re.findall(r"[a-z0-9']+", reference.lower()) if len(token) > 2}
    if not text_tokens or not ref_tokens:
        return 0.0
    return len(text_tokens & ref_tokens) / max(1, len(ref_tokens))


def sounds_like_written_question(text: str) -> bool:
    chunks = [
        strip_spoken_lead_in(chunk.lower())
        for chunk in re.split(r"(?<=[.!?])\s+", normalize_whitespace(text))
        if chunk.strip()
    ]
    if not chunks:
        return False

    long_question_re = re.compile(
        r"^(what|how|which|why)\b.*\b("
        r"do you think|do you see|should|responsibilities|role|kinds of|kind of|specific|"
        r"tools|techniques|policymakers|governments|industry leaders|current state|future of work"
        r")\b",
        re.IGNORECASE,
    )
    bad_starts = (
        "what specific",
        "what kinds of",
        "what kind of",
        "what role should",
        "what role do",
        "what role could",
        "what responsibilities",
        "what are the implications",
        "what does the current state",
        "what kinds of challenges",
        "what kinds of skills",
        "how can we prepare",
        "what happens when",
        "how will",
        "i'd like to ask",
        "i'd like to start by asking",
    )

    for chunk in chunks:
        if len(chunk.split()) < 9:
            continue
        if chunk.startswith(bad_starts) or long_question_re.match(chunk):
            return True
        if chunk.endswith("?") and len(chunk.split()) >= 15 and not chunk.startswith(
            ("so ", "okay, so", "okay but", "yeah but", "right, so", "wait, are", "then what")
        ):
            return True
    return False
