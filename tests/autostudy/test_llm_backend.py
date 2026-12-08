"""Tests for nkululeko/autostudy/llm/ (F2a: settings, OpenAI-compatible backend, replay).

No network and no `openai` package needed: the backend gets a fake client,
and where it builds its own client, a fake `openai` module is put in
sys.modules for the duration of the test.
"""

import importlib
import json
import sys
from dataclasses import asdict, fields
from types import SimpleNamespace

import pytest

from nkululeko.autostudy.llm import openai_compat
from nkululeko.autostudy.llm.backend import (
    DEFAULT_BASE_URL,
    BackendError,
    LLMCall,
    LLMSettings,
    request_sha256,
    settings_from_env,
)
from nkululeko.autostudy.llm.openai_compat import NO_KEY, OpenAICompatBackend
from nkululeko.autostudy.llm.replay import RecordingBackend, ReplayBackend

SECRET = "sk-THIS-MUST-NEVER-BE-STORED"
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


class Rejected(Exception):
    """What a server's 'unsupported response_format' looks like to the backend."""

    status_code = 400


class FakeClient:
    """Stands in for openai.OpenAI: records each request, replies with fixed JSON."""

    def __init__(self, reject_schema: bool = False, fail: bool = False) -> None:
        self.requests = []
        self.reject_schema = reject_schema
        self.fail = fail
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **arguments):
        """Like chat.completions.create."""
        self.requests.append(arguments)
        if self.fail:
            raise ConnectionError("server unreachable")
        if self.reject_schema and "response_format" in arguments:
            raise Rejected("response_format json_schema is not supported")
        message = SimpleNamespace(content='{"answer": "yes"}')
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            model=arguments["model"],
            system_fingerprint="fp_123",
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=5),
        )


def backend_with(client: FakeClient, **settings) -> OpenAICompatBackend:
    """A backend for model 'qwen' that uses the fake client."""
    return OpenAICompatBackend(LLMSettings(model="qwen", **settings), client=client)


# --- Settings ------------------------------------------------------------------


def test_settings_default_to_local_vllm_and_need_a_model():
    settings = LLMSettings(model="qwen")
    assert settings.base_url == DEFAULT_BASE_URL == "http://localhost:8000/v1"
    assert settings.api_key_env is None and settings.temperature == 0.0
    with pytest.raises(BackendError, match="no LLM model"):
        LLMSettings(model="")


def test_settings_from_env(monkeypatch):
    monkeypatch.delenv("AUTOSTUDY_LLM_MODEL", raising=False)
    monkeypatch.delenv("AUTOSTUDY_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("AUTOSTUDY_LLM_API_KEY_ENV", raising=False)
    with pytest.raises(BackendError, match="AUTOSTUDY_LLM_MODEL"):
        settings_from_env()
    monkeypatch.setenv("AUTOSTUDY_LLM_MODEL", "qwen")
    monkeypatch.setenv("AUTOSTUDY_LLM_API_KEY_ENV", "MY_KEY")
    settings = settings_from_env(base_url=None, seed=3)
    assert (settings.model, settings.base_url) == ("qwen", DEFAULT_BASE_URL)
    assert settings.api_key_env == "MY_KEY" and settings.seed == 3
    assert settings_from_env(model="llama").model == "llama"


def test_a_key_in_place_of_a_variable_name_is_refused_without_repeating_it():
    with pytest.raises(BackendError) as caught:
        LLMSettings(model="qwen", api_key_env=SECRET)
    assert SECRET not in str(caught.value)


# --- Requests --------------------------------------------------------------------


def test_request_uses_the_schema_temperature_and_seed():
    client = FakeClient()
    reply = backend_with(client, seed=7).complete_json("sys", "hi", SCHEMA, "answer")
    sent = client.requests[0]
    assert sent["model"] == "qwen"
    assert sent["temperature"] == 0.0 and sent["seed"] == 7
    assert sent["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": SCHEMA, "strict": True},
    }
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert "max_tokens" not in sent and "extra_body" not in sent
    assert reply.text == '{"answer": "yes"}'
    call = reply.call
    assert (call.tokens_in, call.tokens_out, call.revision) == (11, 5, "fp_123")
    assert call.structured == "json_schema"
    assert call.request_sha256 == request_sha256("sys", "hi", SCHEMA, "qwen")


def test_extra_body_and_max_tokens_are_passed_on():
    client = FakeClient()
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    backend_with(client, extra_body=extra, max_tokens=500).complete_json(
        "s", "u", SCHEMA, "a"
    )
    assert client.requests[0]["extra_body"] == extra
    assert client.requests[0]["max_tokens"] == 500


def test_rejected_schema_is_retried_once_without_it():
    client = FakeClient(reject_schema=True)
    reply = backend_with(client).complete_json("s", "u", SCHEMA, "a")
    assert len(client.requests) == 2
    assert "response_format" not in client.requests[1]
    assert reply.call.structured == "none"


def test_other_failures_become_backend_errors_without_retry():
    client = FakeClient(fail=True)
    with pytest.raises(BackendError, match="server unreachable"):
        backend_with(client).complete_json("s", "u", SCHEMA, "a")
    assert len(client.requests) == 1


# --- The API key -------------------------------------------------------------------


def fake_openai_module(created: list) -> SimpleNamespace:
    """A stand-in for the openai package whose OpenAI() records its arguments."""

    def make_client(**arguments):
        created.append(arguments)
        return FakeClient()

    return SimpleNamespace(OpenAI=make_client)


def test_key_is_read_from_the_named_variable_and_never_stored(monkeypatch):
    created = []
    monkeypatch.setitem(sys.modules, "openai", fake_openai_module(created))
    monkeypatch.setenv("MY_KEY", SECRET)
    settings = LLMSettings(model="qwen", base_url="https://x/v1", api_key_env="MY_KEY")
    backend = OpenAICompatBackend(settings)
    assert created[0]["api_key"] == SECRET  # handed to the client ...
    assert created[0]["base_url"] == "https://x/v1"
    reply = backend.complete_json("s", "u", SCHEMA, "a")
    stored = json.dumps([backend.describe(), asdict(reply.call), asdict(settings)])
    assert SECRET not in stored  # ... and nowhere else
    assert SECRET not in json.dumps(vars(backend), default=str)


def test_local_server_gets_a_placeholder_key(monkeypatch):
    created = []
    monkeypatch.setitem(sys.modules, "openai", fake_openai_module(created))
    OpenAICompatBackend(LLMSettings(model="qwen"))
    assert created[0]["api_key"] == NO_KEY


def test_missing_key_variable_is_an_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", fake_openai_module([]))
    monkeypatch.delenv("MY_KEY", raising=False)
    with pytest.raises(BackendError, match="MY_KEY is not set"):
        OpenAICompatBackend(LLMSettings(model="qwen", api_key_env="MY_KEY"))


def test_llm_call_has_no_field_for_a_key():
    names = {field.name for field in fields(LLMCall)}
    assert not any("key" in name or "secret" in name for name in names)


def test_module_imports_without_the_openai_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)  # makes "import openai" fail
    module = importlib.reload(openai_compat)
    backend = module.OpenAICompatBackend(LLMSettings(model="q"), client=FakeClient())
    assert backend.complete_json("s", "u", SCHEMA, "a").text
    with pytest.raises(ImportError):
        module.OpenAICompatBackend(LLMSettings(model="q"))
    monkeypatch.undo()
    importlib.reload(openai_compat)


# --- Recording and replay ---------------------------------------------------------


def test_request_hash_is_stable_across_key_order():
    one = request_sha256("s", "u", {"a": 1, "b": {"c": 2, "d": 3}}, "m")
    two = request_sha256("s", "u", {"b": {"d": 3, "c": 2}, "a": 1}, "m")
    assert one == two
    assert one != request_sha256("s", "u", {"a": 1, "b": {"c": 2, "d": 3}}, "m2")


def test_record_then_replay(tmp_path):
    path = tmp_path / "recordings.json"
    recorder = RecordingBackend(backend_with(FakeClient()), path, source="qwen@fp_123")
    live = recorder.complete_json("sys", "hi", SCHEMA, "answer")
    data = json.loads(path.read_text())
    assert data["source"] == "qwen@fp_123" and data["model"] == "qwen"
    assert len(data["calls"]) == 1
    replay = ReplayBackend(path)
    again = replay.complete_json("sys", "hi", SCHEMA, "answer")
    assert again.text == live.text and again.call == live.call
    assert replay.describe()["server"] == "replay:recordings.json"


def test_replay_of_a_changed_prompt_fails_naming_the_hash(tmp_path):
    path = tmp_path / "recordings.json"
    RecordingBackend(backend_with(FakeClient()), path, "x").complete_json(
        "sys", "hi", SCHEMA, "answer"
    )
    changed = request_sha256("sys, edited", "hi", SCHEMA, "qwen")
    with pytest.raises(BackendError, match=changed):
        ReplayBackend(path).complete_json("sys, edited", "hi", SCHEMA, "answer")


def test_the_same_request_twice_replays_in_order(tmp_path):
    path = tmp_path / "recordings.json"
    recorder = RecordingBackend(backend_with(FakeClient()), path, "x")
    recorder.complete_json("s", "u", SCHEMA, "a")
    recorder.complete_json("s", "u", SCHEMA, "a")
    replay = ReplayBackend(path)
    replay.complete_json("s", "u", SCHEMA, "a")
    replay.complete_json("s", "u", SCHEMA, "a")
    with pytest.raises(BackendError, match="2 recorded, 2 used"):
        replay.complete_json("s", "u", SCHEMA, "a")
