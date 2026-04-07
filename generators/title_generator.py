from __future__ import annotations

from generators.ollama_client import OllamaClient
from prompts.templates import title_generation_prompt
from utils.models import OutlinePlan, PodcastRequest


class TitleGenerator:
    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def generate(self, request: PodcastRequest, outline: OutlinePlan) -> str:
        payload = self.client.generate_json(title_generation_prompt(request, outline))
        title = ""
        if isinstance(payload, dict):
            title = str(payload.get("title") or "").strip()
        return title or self._fallback_title(request)

    def _fallback_title(self, request: PodcastRequest) -> str:
        if request.angle:
            return f"{request.topic}: {request.angle.title()}"
        return f"{request.topic}: A Two-Host AI Podcast"
