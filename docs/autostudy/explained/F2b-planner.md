# F2b: the LLM planner (`planner.py`)

## What it does, in plain words

A person describes a study in plain language: "Detect dementia from speech
on DementiaNet with Praat features and XGBoost ...". The planner sends that
text to a language model and gets back:
- the **study form** filled in (F1);
- a readable **`PLAN.md`** with fixed sections;
- **questions** it could not answer from the text;
- requests that are **unsupported**.

The language model only reads language. It never writes INI text or code,
and never sees audio or scores. Every reply is checked by our own code
before it is used. If anything is missing, the planner asks the person
instead of guessing (no silent defaults).

## Files

- `nkululeko/autostudy/planner.py`:
  - `plan` and `PlanResult`;
  - `PlannerReply`, `PlanSections` and `PlannerError`;
  - `system_prompt`, `check_reply`, `render_plan_md`, `save_plan` and `prompt_with_answers`.
- `nkululeko/autostudy/llm/prompts/plan_system.md`: the system prompt text, with `$placeholders`.
- `tests/autostudy/recordings/*.json`: 5 recorded conversations (hand-written replies).
- `tests/autostudy/recordings/make_hand_written.py`: makes those files.
- `tests/autostudy/test_planner.py`: 12 tests.
- `tests/autostudy/live/test_live_vllm.py`: a manual test against a real server, skipped unless `AUTOSTUDY_LIVE=1`.
- `pyproject.toml`, `setup.py`: install the prompt file with the package.
- `.gitignore`: lets `tests/autostudy/recordings/*.json` be committed.

## How it works, function by function

### What the LLM must reply: `PlannerReply`

```python
class PlannerReply(BaseModel):
    model_config = STRICT
    sections: PlanSections
    form: StudyForm | None
    questions: list[str]
    unsupported: list[str]
```

- `sections` holds the plan's texts: question, data, split, features, model, balancing, selection, metrics and seeds, search, and a list of assumptions. Each is a field, so none can be left out.
- `form` is the full study form, or `null` if something required is unknown.
- `PlannerReply.model_json_schema()` turns this class into a JSON Schema. The backend sends it with the request, and the server then only produces JSON of that shape (where it supports this, F2a).

### `system_prompt(registry)`

Reads `prompts/plan_system.md` and fills in the placeholders with
`string.Template`:
- `$datasets`: one line per registered dataset (name, description, labels, columns, official split files);
- `$model_types`, `$feature_types`, `$scalers`, `$balancing`, `$metrics`: F4's lists of allowed values.

The prompt's rules include:
- never invent a required value; ask instead and set `form` to null;
- list every unsupported request, never drop one;
- write a request that breaks a safeguard into the form **as asked**. The compiler (F3) corrects it and records the correction, so the record of what was asked is not lost.

### `check_reply(text, registry)`

```python
try:
    reply = PlannerReply.model_validate_json(text)
except ValidationError as error:
    return None, reply_problems(error)
...
problems = [f"form.{problem}" for problem in check_form(reply.form, registry)]
```

Two checks, both ours:
1. **pydantic** parses the JSON and applies every rule of the form, e.g. "labels must not repeat", "official_split is required when split_mode is official", "positive_label must be one of labels".
2. **The registry** (`check_form`): does the dataset exist, do the labels and columns belong to it, do the official file names match?

It returns `(reply, [])` or `(None, problems)`. Each problem is one line,
such as `form.data: unknown dataset 'dementia_net'; known datasets:
dementiabank, dementianet`.

### `plan(prompt, backend, registry, max_attempts=3)`

```python
for _ in range(max_attempts):
    answer = backend.complete_json(system, user, schema, SCHEMA_NAME)
    log.append(answer.call)
    reply, problems = check_reply(answer.text, registry)
    if reply is not None:
        break
    user = retry_message(prompt, problems)
else:
    raise PlannerError(problems, log)
form = reply.form if not reply.questions else None
```

- Ask; check; if there are problems, ask again with the original prompt plus the list of problems (`retry_message`). After 3 failed attempts, `PlannerError`.
- **`for ... else`:** the `else` block runs only if the loop finished *without* `break`, i.e. no attempt succeeded.
- Every call is logged, including failed ones (`PlannerError.llm_log`), for the cost table.
- **No silent defaults:** if the reply has questions, the form is dropped (`None`), even if the LLM filled one in. The person answers in `answers.md`, and the planner runs again on `prompt_with_answers(prompt, answers)`.

### `render_plan_md(reply)` and `save_plan(result, out_dir)`

`PLAN.md` always has the same headings in the same order:
- Question, Data, Split, Features, Model, Balancing, Feature selection, Metrics and seeds, Search;
- then Assumptions, Open questions and Unsupported requests, each with "None." when empty.

`save_plan` writes `PLAN.md`, then:
- `form.yaml`, only if there is a form;
- `questions.md`, only if there are questions;
- `llm_calls.jsonl`: one line per LLM call. It contains no key; F2a guarantees that.

## The recordings

The tests never talk to a real LLM. They use `ReplayBackend` (F2a) with
files in `tests/autostudy/recordings/`. vLLM isn't running yet, so the
replies are **written by hand** (Decision 5), in
`make_hand_written.py`. The script runs the real `plan()` with a backend
that returns those replies one by one, and records each call.

| File | Prompt | Replies | Expected result |
|---|---|---|---|
| `dementianet_good.json` | DementiaNet, official split, Praat, XGB | 1 good | the example form |
| `questions.json` | "some voice features" | 1 with 3 questions, no form | form None, `questions.md` |
| `unknown_dataset_then_good.json` | DementiaNet | `dementia_net` (typo), then good | form after 2 calls |
| `three_bad.json` | DementiaNet | not JSON; an empty form; the typo | `PlannerError` after 3 calls |
| `leaky.json` | random split, tune on test, best of 5 seeds, MFCC delta-deltas | 1 | leaky values kept; MFCC unsupported |

Because replies are found by a hash of the exact request, changing one
word of the system prompt makes the tests fail with "no recorded reply".
That's intended. Run `python tests/autostudy/recordings/make_hand_written.py`
again, and check with `git diff` that only the expected parts changed.

## Python ideas used

- **`string.Template`** (standard library): `$name` placeholders filled by `substitute(name=...)`. Unlike `str.format`, it leaves `{` and `}` alone, which JSON examples in a prompt need. `substitute` raises if a placeholder is not filled.
- **`importlib.resources.files(...)`:** finds a file that is installed *inside* a Python package, wherever the package is installed. That's why the prompt must be listed as package data.
- **`model_validate_json`** (pydantic): parses JSON text and validates it in one step, with the same strict rules as the form.
- **`for ... else`:** see `plan` above.
- **A union with None in a pydantic model** (`StudyForm | None`): the field must be present, but may be `null`.

## Design choices

- **The LLM fills in; our code decides.** Every reply goes through pydantic and the registry; nothing the LLM writes is run.
- **Leaky requests are kept, not fixed, by the planner.** The compiler is the one place that corrects them, and it logs each correction. Fixing them here as well would hide what was asked.
- **Retry with the problems listed,** up to 3 times (Decision 8), with every attempt logged.
- **Stateless answers** (Decision 6): prompt + answers, run again; no chat history to replay.

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
python -m pytest tests/autostudy/test_planner.py -v
```

Expected: `12 passed`, in about 3 seconds.

See a plan written from a recording:

```bash
python -c "
import sys; sys.path.insert(0, 'tests/autostudy/recordings')
import make_hand_written as hand
from nkululeko.autostudy.llm.replay import ReplayBackend
from nkululeko.autostudy.planner import plan
from nkululeko.autostudy.registry import load_registry
r = plan(hand.PROMPT_LEAKY, ReplayBackend('tests/autostudy/recordings/leaky.json'), load_registry())
print(r.plan_md)
"
```

- `sys.path.insert(0, ...)` lets Python import the script that holds the prompts.
- Expected: a `PLAN.md` with the random split under "Split", the kept requests under "Assumptions", and "MFCC delta-deltas" under "Unsupported requests".

With a running vLLM server (once available):

```bash
AUTOSTUDY_LIVE=1 AUTOSTUDY_LLM_MODEL=Qwen/Qwen3-8B pytest tests/autostudy/live/test_live_vllm.py -s
```

- `AUTOSTUDY_LIVE=1` switches the live test on (otherwise it is skipped). In csh, set the variables with `setenv` first.
- `-s` shows the printed plan.

## What the tests check

- All recordings are marked `hand-written`.
- **Good reply:** the form equals `examples/autostudy/dementianet_form.yaml`, with every heading in `PLAN.md`, no questions, and 1 call.
- **Questions:** no form; `save_plan` writes `PLAN.md`, `questions.md` and `llm_calls.jsonl`, but not `form.yaml`; the title is "draft".
- **Unknown dataset:**
  - asked again with the problem in the message;
  - the second reply gives the form;
  - 2 calls.
- **Three bad replies:** `PlannerError` with 3 calls logged.
- **Leaky:** random split, choose on test, best seed and 5 seeds are kept; MFCC delta-deltas are listed as unsupported and appear in `PLAN.md`.
- **`save_plan`:** the written `form.yaml` loads back equal; the call log has one line.
- **A changed prompt:** replay fails with "no recorded reply".
- **`system_prompt`:** lists both datasets, their split files and allowed values; no `$` is left.
- **`check_reply`:**
  - invalid JSON → a `(reply): ...` problem;
  - `form: null` without questions → refused.
- **The reply schema** contains the form and requires all four parts.
- **`prompt_with_answers`:** the exact text format.
- **Not tested:** a real model. Its replies may need prompt changes; that is what the live test and real recordings are for.

## Open questions

1. **Real recordings.** Which open-weights model and revision should we record with first (e.g. Qwen3-8B on the A100)?
2. **The schema with OpenAI-style `strict` mode.** pydantic's schema leaves out `additionalProperties: false`, which strict providers require. vLLM doesn't need it. If we ever test a paid API, we may need to add it, or rely on the fallback without the schema.
3. **Merge order:** F2b contains F4c, S1S4 and F11 (merged in). Merge those three first.
