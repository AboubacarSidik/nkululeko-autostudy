"""A backend for any OpenAI-compatible server: vLLM, or an API the user chooses (F2a).

The ``openai`` package is imported only when a backend is built without a
client, so the rest of autostudy (and its tests) works without it.
Install it with ``pip install -e ".[autostudy]"``.
"""

import os
import time

from nkululeko.autostudy.llm.backend import (
    BackendError,
    LLMCall,
    LLMReply,
    LLMSettings,
    now,
    request_sha256,
)

# Placeholder key for servers without one; vLLM accepts any key.
NO_KEY = "EMPTY"

# HTTP status codes with which a server rejects a request it can't handle,
# e.g. an unsupported response_format.
REJECTED = (400, 422)


def read_api_key(settings: LLMSettings) -> str:
    """The key from the environment variable named in the settings, or NO_KEY."""
    if settings.api_key_env is None:
        return NO_KEY
    key = os.environ.get(settings.api_key_env)
    if not key:
        raise BackendError(f"environment variable {settings.api_key_env} is not set")
    return key


class OpenAICompatBackend:
    """Talks to one OpenAI-compatible server with the chat completions API."""

    def __init__(self, settings: LLMSettings, client=None) -> None:
        """Build the backend; ``client`` lets tests pass a fake client.

        The key is handed to the client and not kept on this object.
        """
        self.settings = settings
        if client is None:
            import openai  # here, so that importing this module needs no openai

            client = openai.OpenAI(
                base_url=settings.base_url,
                api_key=read_api_key(settings),
                timeout=settings.timeout_s,
                max_retries=0,  # every request is made, and logged, by us
            )
        self.client = client

    def describe(self) -> dict:
        """Server, model and request settings, for the manifest. Never a key."""
        return {
            "server": self.settings.base_url,
            "model": self.settings.model,
            "api_key_env": self.settings.api_key_env,
            "temperature": self.settings.temperature,
            "seed": self.settings.seed,
            "extra_body": self.settings.extra_body,
        }

    def _arguments(
        self, system: str, user: str, schema: dict | None, name: str
    ) -> dict:
        """The arguments of chat.completions.create; schema None: no response_format."""
        arguments = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.temperature,
            "seed": self.settings.seed,
        }
        if schema is not None:
            arguments["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": schema, "strict": True},
            }
        if self.settings.max_tokens is not None:
            arguments["max_tokens"] = self.settings.max_tokens
        if self.settings.extra_body:
            arguments["extra_body"] = self.settings.extra_body
        return arguments

    def _create(self, arguments: dict):
        """Send one request; any failure becomes a BackendError."""
        try:
            return self.client.chat.completions.create(**arguments)
        except Exception as error:  # the openai package's errors, network errors
            raise BackendError(f"LLM request failed: {error}") from error

    def complete_json(
        self, system: str, user: str, schema: dict, schema_name: str
    ) -> LLMReply:
        """Ask for JSON following ``schema``.

        If the server rejects the json_schema response format (HTTP 400 or
        422), ask once more without it and mark the call structured="none";
        the caller validates the reply either way.
        """
        start = time.monotonic()
        structured = "json_schema"
        try:
            response = self._create(self._arguments(system, user, schema, schema_name))
        except BackendError as error:
            if getattr(error.__cause__, "status_code", None) not in REJECTED:
                raise
            structured = "none"
            response = self._create(self._arguments(system, user, None, schema_name))
        latency = time.monotonic() - start
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        request = {
            "system": system,
            "user": user,
            "schema_name": schema_name,
            "schema": schema,
            "temperature": self.settings.temperature,
            "seed": self.settings.seed,
            "extra_body": self.settings.extra_body,
        }
        call = LLMCall(
            time=now(),
            server=self.settings.base_url,
            model=getattr(response, "model", None) or self.settings.model,
            revision=getattr(response, "system_fingerprint", None),
            request_sha256=request_sha256(system, user, schema, self.settings.model),
            request=request,
            response=text,
            tokens_in=getattr(usage, "prompt_tokens", None),
            tokens_out=getattr(usage, "completion_tokens", None),
            latency_s=round(latency, 3),
            structured=structured,
        )
        return LLMReply(text, call)
