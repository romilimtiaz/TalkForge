from __future__ import annotations

from generators.ollama_client import OllamaClient
from prompts.templates import summary_generation_prompt
from utils.models import OutlinePlan, PodcastRequest


class SummaryGenerator:
    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def generate(
        self,
        request: PodcastRequest,
        title: str,
        outline: OutlinePlan,
    ) -> str:
        payload = self.client.generate_json(
            summary_generation_prompt(request, title, outline)
        )
        summary = ""
        if isinstance(payload, dict):
            summary = str(payload.get("summary") or "").strip()
        return summary or self._fallback_summary(request, outline)

    def _fallback_summary(self, request: PodcastRequest, outline: OutlinePlan) -> str:
        first_question = outline.segments[0].main_question if outline.segments else request.topic
        return (
            f"Host A and Host B unpack {request.topic} through a grounded, conversational lens. "
            f"They begin with {first_question.lower()} and then work through the main tensions, "
            "uncertainties, and practical takeaways without drifting into overstatement."
        )
