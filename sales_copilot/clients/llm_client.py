from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from sales_copilot.config import Settings


class LLMClientInterface(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        ...


def _post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str]
) -> dict[str, Any]:
    request_headers = {"Content-Type": "application/json", **headers}
    body = json.dumps(payload).encode("utf-8")
    request = Request(url=url, data=body, headers=request_headers, method="POST")
    try:
        with urlopen(request, timeout=120) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {error_body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach {url}: {exc.reason}") from exc

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response from {url}.") from exc


class OllamaLLMClient(LLMClientInterface):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def generate(self, prompt: str) -> str:
        url = f"{self._settings.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self._settings.ollama_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        data = _post_json(url=url, payload=payload, headers={})
        message = data.get("message") or {}
        content = message.get("content")
        if not content:
            raise RuntimeError("Ollama response did not contain 'message.content'.")
        return str(content).strip()


class OpenAILLMClient(LLMClientInterface):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def generate(self, prompt: str) -> str:
        if not self._settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": self._settings.openai_chat_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        headers = {"Authorization": f"Bearer {self._settings.openai_api_key}"}
        data = _post_json(url=url, payload=payload, headers=headers)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenAI response did not contain any choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not content:
            raise RuntimeError("OpenAI response did not contain message content.")
        return str(content).strip()


def get_llm_client(settings: Settings) -> LLMClientInterface:
    """
    Factory for provider-specific LLM clients.
    """
    provider = settings.llm_provider.lower().strip()
    if provider == "openai":
        return OpenAILLMClient(settings)
    if provider in {"ollama", "local"}:
        return OllamaLLMClient(settings)
    raise ValueError(
        f"Unsupported LLM_PROVIDER={settings.llm_provider!r}. Use 'ollama' or 'openai'."
    )

