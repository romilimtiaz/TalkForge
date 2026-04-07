from __future__ import annotations

import json
import os
import subprocess
from typing import Any
from urllib import error, request

from config import AppConfig
from prompts.templates import PODCAST_SYSTEM_PROMPT
from utils.parsing import parse_json_text


class OllamaClientError(RuntimeError):
    """Raised when the local Ollama API cannot satisfy a request."""


class OllamaClient:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str = PODCAST_SYSTEM_PROMPT,
        model: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "model": model or self.config.model,
            "system": system_prompt,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": options or self.config.ollama_options,
        }
        response_data = self._post("/api/generate", payload)
        raw_response = response_data.get("response", "")
        if not raw_response:
            raise OllamaClientError("Ollama returned an empty response body.")

        parsed = parse_json_text(raw_response)
        if not isinstance(parsed, dict):
            raise OllamaClientError("Ollama response was not a JSON object.")
        return parsed

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        endpoint = f"{self.config.ollama_host.rstrip('/')}{path}"
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=self.config.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise OllamaClientError(
                f"Ollama HTTP error {exc.code}: {detail or exc.reason}"
            ) from exc
        except error.URLError as exc:
            if self._should_try_windows_fallback():
                raw = self._post_via_windows_powershell(path, payload)
            else:
                raise OllamaClientError(
                    "Could not reach Ollama. Make sure it is running locally "
                    f"at {self.config.ollama_host}."
                ) from exc
        except TimeoutError as exc:
            raise OllamaClientError("Ollama request timed out.") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaClientError("Ollama returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise OllamaClientError("Unexpected Ollama response format.")
        return data

    def _should_try_windows_fallback(self) -> bool:
        if "WSL_DISTRO_NAME" not in os.environ:
            return False

        host = self.config.ollama_host.lower()
        return "127.0.0.1" in host or "localhost" in host

    def _post_via_windows_powershell(self, path: str, payload: dict[str, Any]) -> str:
        endpoint = f"{self.config.ollama_host.rstrip('/')}{path}"
        command = (
            "$body = [Console]::In.ReadToEnd(); "
            "$response = Invoke-WebRequest -UseBasicParsing "
            f"-Method Post -Uri '{endpoint}' "
            "-ContentType 'application/json' "
            "-Body $body; "
            "$response.Content"
        )

        try:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", command],
                check=True,
                capture_output=True,
                text=True,
                input=json.dumps(payload),
                timeout=self.config.timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise OllamaClientError(
                "Could not reach Ollama from WSL, and powershell.exe is not available "
                "for the Windows fallback path."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise OllamaClientError("Ollama request timed out.") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            raise OllamaClientError(
                "Could not reach Ollama. Make sure it is running locally "
                f"at {self.config.ollama_host}. {detail}".strip()
            ) from exc

        return result.stdout.strip()
