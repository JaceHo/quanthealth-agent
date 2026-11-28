"""HTTP client for the LOCAL aiserv gateway (Anthropic Messages API compatible).

Everything here is *plumbing*: the model is only allowed to do format
conversion (文档5). Never put domain rules in this module — the gateway is a
transport, not a decision maker.

Endpoint: POST {ai_base_url}/v1/messages
Headers : content-type / x-api-key / anthropic-version
Response: {"content":[{"type":"thinking",...},{"type":"text","text":"..."}], ...}

NOTE: real responses carry a `thinking` block BEFORE the `text` block, so the
answer must be read from the LAST block whose type == "text" (never content[0]).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import httpx

from app.config import Settings, get_settings

ContentBlocks = Sequence[Dict[str, Any]]
UserContent = Union[str, ContentBlocks]

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*")


class LLMUnavailable(Exception):
    """The local gateway cannot be reached, or returned nothing usable."""


# --------------------------------------------------------------------------- #
# JSON extraction helpers (pure, unit-testable without network)
# --------------------------------------------------------------------------- #

def strip_fences(text: str) -> str:
    """Remove ``` / ```json fences, keeping the payload inside."""
    return _FENCE_RE.sub("", text or "")


def _balanced_json_slice(text: str, start: int) -> Optional[str]:
    """Return the balanced {...} slice starting at `start`, or None.

    Brace counting is string-aware (quotes + escapes), so nested objects and
    braces inside string values are handled correctly.
    """
    depth = 0
    in_string = False
    quote = ""
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                in_string = False
            continue
        if ch in ('"', "'"):
            in_string = True
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first balanced JSON *object* from a model answer.

    Tolerates ```json fences, prose before/after, and multiple candidates
    (an unparsable candidate falls through to the next '{').
    Returns None when nothing parseable is found.
    """
    if not text:
        return None
    cleaned = strip_fences(text)
    pos = cleaned.find("{")
    while pos != -1:
        candidate = _balanced_json_slice(cleaned, pos)
        if candidate:
            try:
                obj = json.loads(candidate)
            except (ValueError, TypeError):
                obj = None
            if isinstance(obj, dict):
                return obj
        pos = cleaned.find("{", pos + 1)
    return None


def extract_text_from_content(content: Any) -> Optional[str]:
    """Pick the text of the LAST content block whose type == "text"."""
    if isinstance(content, str):
        return content.strip() or None
    if not isinstance(content, (list, tuple)):
        return None
    texts: List[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            value = block.get("text")
            if isinstance(value, str) and value.strip():
                texts.append(value.strip())
    return texts[-1] if texts else None


def image_block(data: str, media_type: str = "image/jpeg") -> Dict[str, Any]:
    """Build an Anthropic image content block (base64 payload, no prefix)."""
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


def text_block(text: str) -> Dict[str, Any]:
    return {"type": "text", "text": text}


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #

class LLMClient:
    """Thin, dependency-injectable client for the local aiserv gateway."""

    MODEL_SETTING = "ai_model"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        # lazy: settings are read on first use so imports never touch .env I/O
        self._settings = settings
        self._health: Optional[Dict[str, Any]] = None
        self._health_ts: float = 0.0

    # ---- settings -------------------------------------------------------- #
    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = get_settings()
        return self._settings

    @property
    def model(self) -> str:
        return self.settings.ai_model

    @property
    def endpoint(self) -> str:
        return f"{self.settings.ai_base_url.rstrip('/')}/v1/messages"

    def available(self) -> bool:
        """Config-level availability (never performs I/O).

        Reachability is a separate, cached probe: :meth:`health`.
        """
        try:
            s = self.settings
        except Exception:  # settings broken -> treat as unavailable
            return False
        return bool(s.llm_enabled) and bool(s.ai_base_url) and bool(s.ai_model)

    # ---- health ---------------------------------------------------------- #
    def health(self) -> Dict[str, Any]:
        """Short probe, cached for 30s, never raises."""
        model = ""
        try:
            s = self.settings
            model = s.ai_model
            if not s.llm_enabled:
                return {"reachable": False, "error": "llm disabled", "model": model}
        except Exception as exc:  # pragma: no cover - defensive
            return {"reachable": False, "error": f"settings error: {exc}", "model": model}

        now = time.monotonic()
        if self._health is not None and (now - self._health_ts) < 30.0:
            return dict(self._health)

        try:
            payload = self._payload("", "ping", max_tokens=8)
            self._request(payload, timeout=min(float(self.settings.ai_timeout), 5.0))
            result = {"reachable": True, "error": None, "model": model}
        except Exception as exc:
            result = {"reachable": False, "error": str(exc) or exc.__class__.__name__,
                      "model": model}
        self._health = result
        self._health_ts = now
        return dict(result)

    # ---- transport ------------------------------------------------------- #
    def _payload(self, system: str, user_content: UserContent, max_tokens: int) -> Dict[str, Any]:
        if isinstance(user_content, str):
            content: Any = [text_block(user_content)]
        else:
            content = list(user_content)
        return {
            "model": self.model,
            "max_tokens": int(max_tokens),
            "system": system or "",
            "messages": [{"role": "user", "content": content}],
        }

    def _headers(self) -> Dict[str, str]:
        return {
            "content-type": "application/json",
            "x-api-key": self.settings.ai_api_key,
            "anthropic-version": "2023-06-01",
        }

    def _request(self, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        """Perform the HTTP call. Overridable/monkeypatchable in tests."""
        if timeout is None:
            timeout = float(self.settings.ai_timeout)
        response = httpx.post(
            self.endpoint,
            headers=self._headers(),
            json=payload,
            timeout=timeout,
        )
        if response.status_code >= 400:
            raise LLMUnavailable(f"gateway HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise LLMUnavailable(f"gateway returned non-JSON body: {exc}") from exc

    # ---- public API ------------------------------------------------------ #
    def complete(self, system: str, user_content: UserContent, max_tokens: int = 1024) -> str:
        """Call the gateway and return the answer text. Raises LLMUnavailable."""
        if not self.available():
            raise LLMUnavailable("llm disabled by settings")
        try:
            payload = self._payload(system, user_content, max_tokens)
            data = self._request(payload)
        except LLMUnavailable:
            raise
        except Exception as exc:
            raise LLMUnavailable(f"gateway unreachable: {exc}") from exc

        text = extract_text_from_content(data.get("content") if isinstance(data, dict) else None)
        if not text:
            raise LLMUnavailable("gateway response has no text block")
        return text

    def complete_json(
        self,
        system: str,
        user_content: UserContent,
        validator: Optional[Callable[[Dict[str, Any]], Any]] = None,
        max_tokens: int = 1024,
        retries: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Call the gateway and return the first JSON object in the answer.

        Retries (文档5 §5.4: at most `ai_max_retries` attempts in total) when
        extraction or validation fails. Raises LLMUnavailable when exhausted.
        """
        attempts = retries if retries is not None else int(self.settings.ai_max_retries)
        attempts = max(1, attempts)
        last_error = "unknown"
        for _ in range(attempts):
            try:
                text = self.complete(system, user_content, max_tokens)
            except LLMUnavailable as exc:
                last_error = str(exc)
                continue
            obj = extract_first_json_object(text)
            if obj is None:
                last_error = "no JSON object in response"
                continue
            if validator is not None:
                try:
                    verdict = validator(obj)
                except Exception as exc:
                    last_error = f"validator rejected: {exc}"
                    continue
                if verdict is False or verdict is None:
                    last_error = "validator rejected payload"
                    continue
                if isinstance(verdict, dict):
                    obj = verdict
            return obj
        raise LLMUnavailable(f"json completion failed: {last_error}")


_CLIENT: Optional[LLMClient] = None


def get_client() -> LLMClient:
    """Module-level singleton accessor (tests monkeypatch this symbol)."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = LLMClient()
    return _CLIENT


def set_client(client: Optional[LLMClient]) -> None:
    """Replace the singleton (used by tests / app startup)."""
    global _CLIENT
    _CLIENT = client


__all__ = [
    "LLMUnavailable", "LLMClient", "get_client", "set_client",
    "extract_first_json_object", "extract_text_from_content", "strip_fences",
    "image_block", "text_block",
]
