# Design F2: LLM planner (`planner.py`, `llm/`)

Status: design for review (8 December 2026). No code yet.

## What and why

The planner reads a study prompt written by a person and returns:
- a filled `StudyForm`;
- a readable `PLAN.md` with fixed sections;
- the questions it could not answer from the prompt;
- the requests Nkululeko cannot do.

It talks to the LLM through one small adapter for any OpenAI-compatible
server. The user sets the address and model; the default address is a
local vLLM server. A paid API works only if the user configures it, and
its key is read from an environment variable and never stored.

The LLM's reply is constrained by a JSON Schema where the server supports
it, and is **always** validated again with pydantic and the registry. A
bad reply is asked again a fixed number of times, then the planner stops
with an error. Tests use recorded replies only, so they run anywhere
without a network.

## Already in Nkululeko?

No. There is no LLM client code in `nkululeko/`. The only "openai" hits
are Whisper models (`autopredict/whisper_transcriber.py`,
`feat_extract/feats_whisper.py`). The `openai` package is not installed in
the `nkulu` environment yet.

## Files

- `nkululeko/autostudy/llm/__init__.py` (new).
- `nkululeko/autostudy/llm/backend.py` (new): `LLMBackend` protocol, `LLMCall`, `LLMReply`, `LLMSettings`, `BackendError`.
- `nkululeko/autostudy/llm/openai_compat.py` (new): `OpenAICompatBackend`.
- `nkululeko/autostudy/llm/replay.py` (new): `ReplayBackend`, `RecordingBackend`.
- `nkululeko/autostudy/llm/prompts/plan_system.md` (new): the versioned system prompt text.
- `nkululeko/autostudy/planner.py` (new): `plan`, `PlanResult`, `PlannerReply`, `render_plan_md`, `save_plan`.
- `pyproject.toml`, `setup.py`: add `openai>=1.40` to the `autostudy` extra (to check the minimum version when building), and package data for `llm/prompts/*.md`.
- `tests/autostudy/test_llm_backend.py`, `tests/autostudy/test_planner.py` (new).
- `tests/autostudy/recordings/` (new): recorded replies as JSON.
- `docs/autostudy/explained/F2a-llm.md`, `F2b-planner.md` (new).

## `llm/`: functions and classes

| Name | Inputs → output | What it does |
|---|---|---|
| `LLMSettings` (frozen dataclass) | `base_url`, `model`, `api_key_env: str \| None`, `temperature=0.0`, `seed=0`, `max_tokens`, `timeout_s=120`, `extra_body: dict \| None` | Who to talk to.<ul><li>`base_url` defaults to `http://localhost:8000/v1` (local vLLM).</li><li>`model` has **no default** (Decision 2).</li><li>`api_key_env` is the **name** of an environment variable, never the key itself.</li></ul> |
| `settings_from_env(**overrides) -> LLMSettings` | env and CLI values → settings | Reads `AUTOSTUDY_LLM_BASE_URL`, `AUTOSTUDY_LLM_MODEL` and `AUTOSTUDY_LLM_API_KEY_ENV`. Raises if no model is given. |
| `LLMCall` (frozen dataclass) | `time`, `server`, `model`, `revision`, `request_sha256`, `request`, `response`, `tokens_in`, `tokens_out`, `latency_s`, `structured: str` | One request and reply, for the manifest and replay. **No field can hold the key.** `structured` records whether the server enforced the schema (`json_schema`) or not (`none`). |
| `LLMReply` (dataclass) | `text`, `call: LLMCall` | What a backend returns. |
| `LLMBackend` (Protocol) | `complete_json(system, user, schema, schema_name) -> LLMReply`; `describe() -> dict` | The one interface the planner and the later `LLMProposer` use. `describe()` gives server, model and revision for the manifest, without a key. |
| `request_sha256(system, user, schema, model) -> str` | → hex | Hash of the canonical JSON of a request. Replay looks replies up by it. |
| `BackendError(Exception)` | – | Network failure, HTTP error, or no reply recorded. |
| `OpenAICompatBackend(settings, client=None)` | → backend | Builds an `openai.OpenAI(base_url=..., api_key=...)` client. The key comes from `os.environ[settings.api_key_env]`; with no `api_key_env` (local vLLM) a placeholder `"EMPTY"` is used, which vLLM accepts. The `openai` import happens inside the constructor, so the module imports without the package. `client` lets tests pass a fake. |
| `OpenAICompatBackend.complete_json(...)` | → reply | Calls `chat.completions.create` with `temperature`, `seed` and `response_format={"type": "json_schema", "json_schema": {"name", "schema", "strict": true}}`. If the server rejects `json_schema`, it retries once without it and sets `structured = "none"`; pydantic validation still applies (Decision 3). |
| `ReplayBackend(path)` | recordings file → backend | Returns the recorded reply whose `request_sha256` matches. A missing reply raises `BackendError` naming the hash. No network, ever. Because the hash covers the prompt text, editing the system prompt without re-recording fails loudly in the tests. |
| `RecordingBackend(inner, path)` | live backend → backend | Passes each call to `inner` and appends the request and reply to the recordings file. Used by hand, never in CI, to record real replies from vLLM. |

About 220 lines of code.

## `planner.py`: functions and classes

| Name | Inputs → output | What it does |
|---|---|---|
| `PlanSections` (pydantic, strict) | `question`, `data`, `split`, `features`, `model`, `balancing`, `selection`, `metrics_and_seeds`, `search`, `assumptions: list[str]` | The fixed `PLAN.md` sections from §3 F2, as fields, so none can be skipped. |
| `PlannerReply` (pydantic, strict) | `sections: PlanSections`, `form: StudyForm \| None`, `questions: list[str]`, `unsupported: list[str]` | The JSON Schema the LLM must follow. `form` is null when a required field is unknown. |
| `PlanResult` (dataclass) | `form: StudyForm \| None`, `plan_md: str`, `questions: list[str]`, `unsupported: list[str]`, `llm_log: list[LLMCall]` | As in §5.3. |
| `PlannerError(Exception)` | – | No valid reply after `max_attempts`. |
| `system_prompt(registry) -> str` | registry → text | Fills `prompts/plan_system.md` (with `string.Template`, Decision 4). It contains:<ul><li>the behaviour rules: unsupported requests are listed, never dropped; a request that breaks a safeguard is written into the form as asked; never invent a required value;</li><li>the dataset names and descriptions (never data);</li><li>the allowed model and feature types, from F4's lists.</li></ul> |
| `check_reply(text, registry) -> (PlannerReply \| None, problems)` | raw reply → parsed reply or problems | `PlannerReply.model_validate_json`, then `registry.check_form` on the form. Problems are returned as text, so they can be sent back to the LLM. |
| `plan(prompt, backend, registry, max_attempts=3) -> PlanResult` | §5.3 interface | Asks the LLM. If `check_reply` finds problems, it asks again with the problems appended, up to `max_attempts`, then raises `PlannerError`. If `questions` is not empty, `form` is set to `None`: **no silent defaults**; the person answers first. |
| `render_plan_md(reply) -> str` | → markdown | Writes the fixed sections in order, plus "Open questions" and "Unsupported requests". Always present, even when empty ("None."). |
| `save_plan(result, out_dir) -> list[Path]` | → files | Writes `PLAN.md`, `form.yaml` (via `save_form`, only if the form is not None), `questions.md` (only if there are questions) and `llm_calls.jsonl`. |

About 200 lines of code, plus about 60 lines of prompt text.

## Tests (recorded replies only)

The recordings are JSON files in `tests/autostudy/recordings/`. At first
they are **written by hand** in the reply format, because vLLM is not
running yet. They are replaced by real recordings once it is (Decision 5).

- **`test_llm_backend.py`:**
  - `ReplayBackend` returns the recorded reply for a matching request;
  - a changed system prompt gives a different hash and a `BackendError` naming it;
  - `request_sha256` is stable across key order;
  - `OpenAICompatBackend` with a **fake client** (a small class recording its arguments):
    - sends `response_format` with the schema, `temperature = 0` and the seed;
    - reads the key from the named environment variable (set with `monkeypatch`);
    - `describe()` and every `LLMCall` contain neither the key nor the variable's value;
    - a fake rejection of `json_schema` leads to one retry without it and `structured = "none"`;
  - the `openai` package is **not** needed for these tests.
- **`test_planner.py`:**
  - a recorded good reply for the DementiaNet prompt gives a form equal to `examples/autostudy/dementianet_form.yaml`, a `PLAN.md` with every fixed section, and no questions;
  - a reply with questions gives `form = None` and writes `questions.md`;
  - an unknown dataset is caught by `check_reply`, asked again, and the second recorded reply passes, so the log has 2 calls;
  - three bad replies raise `PlannerError`;
  - a reply with a leaky request (random split) keeps it in the form, because refusing is the compiler's job;
  - `unsupported` is copied into `PLAN.md`;
  - `save_plan` writes exactly the expected files.
- **A manual live test** (`tests/autostudy/live/test_live_vllm.py`, skipped unless `AUTOSTUDY_LIVE=1`): one real request to the configured server, for checking a new model. Never run in CI.

## Size and branches

About 420 lines of code plus prompt text, so two branches:
- **`feat/F2a-llm`:** `llm/backend.py`, `openai_compat.py` and `replay.py`, the extra and their tests (about 220 lines).
- **`feat/F2b-planner`:** `planner.py`, the prompt and the recordings (about 200 lines). Depends on F2a.

## Depends on

F1a (`StudyForm`, `save_form`), F1b (`Registry`, `check_form`), F4b
(value lists for the allowed types). Independent of S1S4, F3, F6, F8 and
F11, so it can be built in parallel.

## Decisions for abou

1. **Configuration.** *Recommendation:* environment variables (`AUTOSTUDY_LLM_BASE_URL`, `AUTOSTUDY_LLM_MODEL`, `AUTOSTUDY_LLM_API_KEY_ENV`), overridable by CLI flags (F7). A paid key then goes in e.g. `export MY_KEY=...` with `AUTOSTUDY_LLM_API_KEY_ENV=MY_KEY`. The tool only ever stores the variable's name.
2. **No default model name.** CLAUDE.md fixes the default *server* (local vLLM) but not a model.
   - *Recommendation:* make the model required.
   - The alternative is to ask the server's `/v1/models` and use it when exactly one model is served (vLLM's usual case). It's convenient, but it's a hidden choice.
3. **Servers without `json_schema` support.** *Recommendation:* retry once without `response_format`, mark the call `structured = "none"`, and rely on pydantic validation and the retry loop, as the plan says (§5.5). The alternative, refusing such servers, would exclude some paid APIs. Which providers support it is still to check when building, as the plan notes.
4. **Prompt templates.** The plan names `.j2` (Jinja2) files, but Jinja2 is not a declared Nkululeko dependency. *Recommendation:* plain `.md` files with `string.Template` placeholders (`$datasets`), standard library only. Deviation from §5.2 noted here.
5. **Hand-written recordings first.** *Recommendation:* yes, for F2a/F2b unit tests, marked `"source": "hand-written"` in the file. Replace them with real vLLM recordings (`"source": "<model>@<revision>"`) once the server runs. The planner logic is tested either way; only the realism of the replies changes.
6. **Answering questions.** *Recommendation:* the person writes the answers into `answers.md`, and `plan` is run again with the prompt plus answers. That's stateless and every step is a file. The alternative is a chat-style follow-up request, which is more state to replay.
7. **Thinking mode (Qwen).** vLLM accepts `extra_body={"chat_template_kwargs": {"enable_thinking": false}}`. *Recommendation:* support `extra_body` in `LLMSettings`, empty by default. Our experiment scripts set it explicitly, and the manifest records it.
8. **`max_attempts = 3`.** *Recommendation:* 3. Every attempt is logged and counted, for the RQ1 cost table.
9. **`openai` in the test requirements?** *Recommendation:* no. The tests use a fake client and the lazy import, so CI does not need the package. It is only in the `autostudy` extra.

## Changes during build: F2a (9 December 2026)

- **Branch `feat/F2a-llm`, started from `autostudy`** (as instructed), not from the S1S4 to F8 stack. It needs only F1, which is already merged.
- **`LLMSettings` checks itself** (`__post_init__`):
  - an empty model is refused;
  - `api_key_env` must look like an environment variable name (`^[A-Za-z_][A-Za-z0-9_]*$`). A key pasted there by mistake (e.g. `sk-...`, which has a `-`) is refused, and the error message does not repeat it.
- **`model` is the first field,** because Python dataclasses need fields without defaults first. It is still required, with no default (Decision 2).
- **`settings_from_env(**overrides)` ignores overrides that are `None`,** so CLI flags that were not given (F7) can be passed straight through.
- **"The server rejected `json_schema`"** means an exception with `status_code` 400 or 422. openai's `BadRequestError`/`UnprocessableEntityError` carry that attribute (checked with openai 3.66.0). Reading the attribute instead of catching openai's classes keeps the module, and the tests, independent of the package. Any other failure becomes a `BackendError` with no retry.
- **`max_retries=0` on the openai client.** The SDK otherwise repeats failed requests itself (2 times by default) without our knowing. With 0, every request the server sees is one we make and log, for the RQ1 cost table. A network failure then stops the plan with a `BackendError`; the caller may run it again.
- **`LLMCall.revision`** is the reply's `system_fingerprint`, when the server sends one (vLLM usually doesn't). `LLMSettings` has no revision field. The model weights' revision is for the experiment scripts to record (Decision 5: `"source": "<model>@<revision>"`).
- **`describe()`** also returns `api_key_env` (the variable's name), `temperature`, `seed` and `extra_body`. That way the manifest can record the request settings, Decision 7. F8's `add_llm_calls` keeps only its 7 call fields, so `describe()` is where these are recorded.
- **The recordings format:**

  ```json
  {"source": "hand-written or <model>@<revision>", "model": "...", "calls": [LLMCall, ...]}
  ```

  `model` is the name used in the request hash. If the same request was recorded twice, the replies are replayed in recorded order, and asking a third time is an error ("2 recorded, 2 used").
- **The tests also need no `openai`** where the backend builds its own client: a fake `openai` module is put in `sys.modules`. One test proves that the module imports when `openai` can't be imported.
- **Package data for `llm/prompts/*.md`** moves to F2b, together with the prompt it is for.

## Changes during build: F2b (9 December 2026)

- **`feat/F2b-planner` merges `feat/F4c-validate-split` and `feat/F11-stats`** (two merge commits; nothing rewritten). Two reasons:
  - the planner lists the allowed types from F4's value lists, which F4c moved to `validate_values.py`;
  - F11 made `data.positive_label` required, so the recorded replies must contain it.

  Without the merges, both would break silently once those branches reach `autostudy`, with no textual conflict to warn us. Consequence: **merge F4c, S1S4 and F11 before F2b.** Once they are in `autostudy`, the F2b pull request shows only F2a and F2b's own commits.
- **Hand-written recordings are made by a script,** `tests/autostudy/recordings/make_hand_written.py`. The replies are written by hand in the script. It runs the real planner with a backend that returns them in order and records each call, so every request hash matches the current prompt and schema. After changing the prompt, run the script again and review the diff. The files carry `"source": "hand-written"` and `"model": "hand-written"`.
- **The tests import the prompts from the script** (`sys.path` + `import make_hand_written`), so a test and its recording can't use different prompt texts.
- **Error lines for a whole reply read `(reply): ...`.** That is `reply_problems`, a copy of `form.validation_problems` with that one label. The form's helper writes `(form)`, which would be wrong here.
- **`check_reply` also refuses `form: null` without questions.** A reply with no form and nothing to ask can't be used.
- **`PlannerError` carries the calls (`llm_log`),** so failed attempts are still counted in the cost table.
- **`prompt_with_answers(prompt, answers)`** (Decision 6) adds the person's answers below the prompt. The CLI (F7) will read them from `answers.md`.
- **`PLAN.md`** starts with `# Study plan: <form title>` (`draft` while there is no form) and ends with a sentence pointing at `divergences.md`.
- **System prompt:** 46 lines.
  - Each dataset line gives the name, description, labels, label and speaker columns, and the official split file names. Never data.
  - It does not mention test scores or INI text, since the LLM never sees either.
- **Package data:** `autostudy/llm/prompts/*.md` is added in `pyproject.toml` and `setup.py`. Checked by building a wheel offline: the prompt is in it.
- **The JSON Schema sent is `PlannerReply.model_json_schema()`,** which uses `$defs`/`$ref` and does not set `additionalProperties: false`. vLLM's guided decoding accepts such schemas. OpenAI's own `strict` mode requires `additionalProperties: false` everywhere and may reject it, in which case the backend's retry without the schema applies (F2a). Not checked against a live server yet.
