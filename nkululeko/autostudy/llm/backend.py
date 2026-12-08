"""The settings, records and interface shared by every LLM backend (F2a).

The user chooses the server and the model; nothing requires a paid API.
The default server is a local vLLM at http://localhost:8000/v1. A paid API
works only when the user configures it, and its key is read from an
environment variable whose *name* is in the settings. The key itself is
never stored in settings, records, logs or the manifest.
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

DEFAULT_BASE_URL = "http://localhost:8000/v1"

# Environment variables read by settings_from_env.
ENV_BASE_URL = "AUTOSTUDY_LLM_BASE_URL"
ENV_MODEL = "AUTOSTUDY_LLM_MODEL"
ENV_API_KEY_ENV = "AUTOSTUDY_LLM_API_KEY_ENV"

# A valid environment variable name. A key such as "sk-..." does not match,
# so a key pasted into api_key_env by mistake is refused, not stored.
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class BackendError(Exception):
    """A network failure, an HTTP error, a missing setting or a missing recording."""


@dataclass(frozen=True)
class LLMSettings:
    """Which server and model to talk to, and how.

    model: required; there is no default model.
    base_url: the server's address; default a local vLLM server.
    api_key_env: the NAME of an environment variable holding the key, or
        None for a server without a key (local vLLM).
    extra_body: extra request fields for the server, e.g. for Qwen on vLLM
        {"chat_template_kwargs": {"enable_thinking": False}}. Empty by default.
    """

    model: str
    base_url: str = DEFAULT_BASE_URL
    api_key_env: str | None = None
    temperature: float = 0.0
    seed: int = 0
    max_tokens: int | None = None
    timeout_s: float = 120.0
    extra_body: dict | None = None

    def __post_init__(self) -> None:
        """Refuse an empty model, and an api_key_env that is not a variable name."""
        if not self.model:
            raise BackendError("no LLM model given")
        if self.api_key_env is not None and not ENV_NAME.match(self.api_key_env):
            # The value is not repeated in the message: it may be a key.
            raise BackendError(
                "api_key_env must be the NAME of an environment variable "
                "(e.g. MY_API_KEY), not the key itself"
            )


def settings_from_env(**overrides) -> LLMSettings:
    """Settings from AUTOSTUDY_LLM_* environment variables; overrides win.

    Overrides with the value None are ignored, so CLI flags that were not
    given can be passed straight through.
    """
    values = {
        "base_url": os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL,
        "model": os.environ.get(ENV_MODEL, ""),
        "api_key_env": os.environ.get(ENV_API_KEY_ENV) or None,
    }
    values.update({key: value for key, value in overrides.items() if value is not None})
    if not values["model"]:
        raise BackendError(
            f"no LLM model given: set {ENV_MODEL} or pass the model explicitly"
        )
    return LLMSettings(**values)


@dataclass(frozen=True)
class LLMCall:
    """One request and its reply, for the manifest and for replay.

    There is no field for an API key. ``structured`` says whether the
    server enforced the JSON Schema ("json_schema") or not ("none").
    """

    time: str
    server: str
    model: str
    revision: str | None
    request_sha256: str
    request: dict
    response: str
    tokens_in: int | None
    tokens_out: int | None
    latency_s: float
    structured: str


@dataclass(frozen=True)
class LLMReply:
    """What a backend returns: the reply text and the record of the call."""

    text: str
    call: LLMCall


class LLMBackend(Protocol):
    """The one interface the planner (and later the LLM proposer) uses."""

    def complete_json(
        self, system: str, user: str, schema: dict, schema_name: str
    ) -> LLMReply:
        """Ask for a reply that follows the JSON Schema ``schema``."""
        ...

    def describe(self) -> dict:
        """Server, model and revision, for the manifest. Never a key."""
        ...


def request_sha256(system: str, user: str, schema: dict, model: str) -> str:
    """SHA-256 of a request's canonical JSON (keys sorted).

    Replay finds recorded replies by this hash, so any change to the prompt,
    the schema or the model gives a new hash.
    """
    request = {"system": system, "user": user, "schema": schema, "model": model}
    text = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now() -> str:
    """The current time in UTC, ISO 8601, to the second."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
