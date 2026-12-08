# F2a: the LLM backend (`llm/`)

## What it does, in plain words

The planner (F2b) needs to ask a language model a question and get JSON
back. F2a is the small layer that does the asking. It talks to any server
that speaks the OpenAI chat API; by default that is a local vLLM server at
`http://localhost:8000/v1`. The user chooses the server and the model.
Nothing requires a paid API, and a key, if one is used, is read from an
environment variable and never stored.

Tests must never call a real server. So there is also a **replay**
backend, which answers from a file of recorded replies, and a
**recording** backend, which makes such files from a live server.

## Files

- `nkululeko/autostudy/llm/backend.py`:
  - `LLMSettings` and `settings_from_env`;
  - `LLMCall` and `LLMReply`;
  - the `LLMBackend` interface;
  - `request_sha256` and `BackendError`.
- `nkululeko/autostudy/llm/openai_compat.py`: `OpenAICompatBackend` and `read_api_key`.
- `nkululeko/autostudy/llm/replay.py`: `ReplayBackend` and `RecordingBackend`.
- `nkululeko/autostudy/llm/__init__.py`: makes `llm` a package.
- `pyproject.toml`, `setup.py`: `openai>=1.40` added to the `autostudy` extra.
- `tests/autostudy/test_llm_backend.py`: 16 tests.

## How it works, function by function

### `LLMSettings` and `settings_from_env`

```python
@dataclass(frozen=True)
class LLMSettings:
    model: str
    base_url: str = DEFAULT_BASE_URL
    api_key_env: str | None = None
    temperature: float = 0.0
    seed: int = 0
    max_tokens: int | None = None
    timeout_s: float = 120.0
    extra_body: dict | None = None
```

- `model` has no default: you must say which model. A silent choice would be a hidden default (Decision 2).
- `api_key_env` holds the **name** of an environment variable, such as `MY_KEY`, never the key. `__post_init__` refuses anything that isn't a valid variable name, so a key pasted there by mistake (`sk-...`) is refused, and the message doesn't print it.
- `temperature = 0.0` and a fixed `seed` make replies as repeatable as the server allows.
- `extra_body` passes server-specific options. For example, `{"chat_template_kwargs": {"enable_thinking": False}}` turns off Qwen's "thinking" mode on vLLM (Decision 7).

`settings_from_env()` reads `AUTOSTUDY_LLM_BASE_URL`,
`AUTOSTUDY_LLM_MODEL` and `AUTOSTUDY_LLM_API_KEY_ENV`. Keyword arguments
override them; `None` values are ignored, so the CLI (F7) can pass flags
that were not given.

### `LLMCall`, `LLMReply`, `LLMBackend`

- `LLMCall` records one request and reply: time, server, model, revision, request hash, the request, the reply text, tokens in and out, latency, and `structured` ("json_schema" if the server enforced the schema, "none" if not). It has **no field for a key**, and a test checks the field names.
- `LLMReply` is the reply text plus its `LLMCall`.
- `LLMBackend` is a `Protocol`: any object with `complete_json(system, user, schema, schema_name)` and `describe()` counts as a backend. The planner only ever uses these two methods, so it works the same with a live server or a replay file.

### `request_sha256(system, user, schema, model)`

```python
request = {"system": system, "user": user, "schema": schema, "model": model}
text = json.dumps(request, sort_keys=True, ensure_ascii=False)
return hashlib.sha256(text.encode("utf-8")).hexdigest()
```

A fingerprint of a request. `sort_keys=True` makes the same request give
the same text, whatever order the dict keys were in. Replay looks replies
up by this hash. So if someone edits the prompt and forgets to record new
replies, the tests fail with a clear message instead of silently using an
old reply.

### `OpenAICompatBackend(settings, client=None)`

```python
if client is None:
    import openai  # here, so that importing this module needs no openai
    client = openai.OpenAI(
        base_url=settings.base_url,
        api_key=read_api_key(settings),
        timeout=settings.timeout_s,
        max_retries=0,
    )
```

- **The import is inside the constructor.** The module can be imported, and tested with a fake `client`, without the `openai` package installed.
- **`read_api_key`** returns the value of the named variable, or `"EMPTY"` when no key is configured (vLLM accepts any key). If the variable is named but not set, it raises `BackendError("environment variable MY_KEY is not set")`. The key goes to the client and is not kept on the backend.
- **`max_retries=0`:** the openai package would otherwise silently repeat failed requests. With 0, every request is one we make and log.

`complete_json` sends the system and user messages with:

```python
"response_format": {
    "type": "json_schema",
    "json_schema": {"name": name, "schema": schema, "strict": True},
}
```

This asks the server to only produce JSON that fits the schema. vLLM
supports it; some servers don't and answer with HTTP 400 or 422. In that
case the backend asks once more without `response_format`, and marks the
call `structured = "none"` (Decision 3). The planner validates every reply
with pydantic anyway. Any other failure, such as an unreachable server,
becomes a `BackendError`.

### `ReplayBackend(path)` and `RecordingBackend(inner, path, source)`

A recordings file looks like:

```json
{"source": "hand-written", "model": "qwen", "calls": [ {LLMCall fields...}, ... ]}
```

- `ReplayBackend.complete_json` computes the request's hash and returns the recorded reply with that hash. If none is found, it raises `BackendError` naming the hash. It never touches the network.
- If the same request was recorded twice (e.g. the planner asked again), the replies come back in recorded order.
- `RecordingBackend` wraps a live backend. It passes each call on and appends the `LLMCall` to the file. It's for recording real replies by hand from vLLM, and is never used in CI.

## Python ideas used

- **`Protocol`** (from `typing`): describes the methods an object must have, without forcing it to inherit from a class. That is "duck typing" with a type hint: if it has `complete_json` and `describe`, it is a backend.
- **`@dataclass(frozen=True)` and `__post_init__`:** a frozen dataclass can't be changed after it is made. `__post_init__` runs right after `__init__`; here it checks the values.
- **Lazy import:** `import openai` inside a function runs only when the function runs.
- **`raise ... from error`:** makes a new exception while keeping the original as its `__cause__`. The backend looks at `error.__cause__.status_code` to spot a rejected schema.
- **`getattr(obj, "name", None)`:** reads an attribute if it exists, otherwise `None`. Used for reply fields some servers leave out (`usage`, `system_fingerprint`).
- **`monkeypatch.setitem(sys.modules, "openai", fake)`** (in the tests): Python looks in `sys.modules` before importing, so putting a fake there makes `import openai` return the fake. The test undoes it at the end.

## Design choices

- **One adapter for every server** (CLAUDE.md §2). Local vLLM is the default; a paid API is just another `base_url` plus `api_key_env`.
- **The key never leaves the environment and the client.** No settings field, record or `describe()` output contains it, and the tests search for a fake key in all of them.
- **Fail loudly on stale recordings** through the request hash.
- **No hidden retries.** At most one retry, without the schema, and it is recorded in `structured`. The planner's own retries (F2b) are counted there.

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
pip install -e ".[autostudy]"
python -m pytest tests/autostudy/test_llm_backend.py -v
```

- `pip install -e ".[autostudy]"` installs Nkululeko in editable mode with the `autostudy` extra, which now includes `openai`. The tests don't need it, but a real server does.
- Expected: `16 passed`, in under a second.

Once a vLLM server is running (e.g. `vllm serve Qwen/Qwen3-8B --port 8000`):

```bash
export AUTOSTUDY_LLM_MODEL=Qwen/Qwen3-8B
python -c "
from nkululeko.autostudy.llm.backend import settings_from_env
from nkululeko.autostudy.llm.openai_compat import OpenAICompatBackend
b = OpenAICompatBackend(settings_from_env())
r = b.complete_json('Answer in JSON.', 'Is 7 prime?',
                    {'type': 'object', 'properties': {'prime': {'type': 'boolean'}},
                     'required': ['prime']}, 'answer')
print(r.text, r.call.structured, r.call.tokens_in, r.call.tokens_out)
"
```

- `export AUTOSTUDY_LLM_MODEL=...` (bash) names the model the server serves. In csh: `setenv AUTOSTUDY_LLM_MODEL Qwen/Qwen3-8B`.
- Expected: `{"prime": true} json_schema` followed by two token counts.
- Without a server you get `BackendError: LLM request failed: Connection error.`

## What the tests check

- **Settings:**
  - the default server is local vLLM;
  - an empty model is refused;
  - the environment variables are read, and overrides win (`None` ignored);
  - a key in place of a variable name is refused without being printed.
- **Requests:**
  - the schema, temperature 0 and the seed are sent;
  - `max_tokens` and `extra_body` are sent only when set;
  - tokens and revision are recorded;
  - the request hash matches.
- **Schema rejected:** one retry without `response_format`, marked `structured = "none"`.
- **Other failures:** `BackendError`, with no retry.
- **The key:**
  - read from the named variable and handed to the client;
  - not in `describe()`, the `LLMCall`, the settings or the backend object;
  - a placeholder is used for local servers;
  - a named but unset variable is an error;
  - `LLMCall` has no key-like field.
- **No openai:** the module imports, and works with a fake client, when `openai` can't be imported.
- **Replay:**
  - the request hash is stable across key order and changes with the model;
  - record-then-replay gives the same reply;
  - a changed prompt fails, naming the hash;
  - repeated requests replay in order.
- **Not tested here:** a real server. A manual live test (`AUTOSTUDY_LIVE=1`) comes with the planner (F2b).

## Open questions

1. **Retries on network errors.** With `max_retries=0`, a brief network glitch stops a plan. Is that right, or should the planner retry `BackendError` once (and log it)?
2. **Which paid APIs support `json_schema`** is not checked yet; it needs a key, and we are not using paid APIs. The fallback handles those that don't.
