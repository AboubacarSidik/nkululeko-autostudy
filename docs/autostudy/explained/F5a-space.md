# F5a: the search space, changes and proposers

## What it does, in plain words

The self-adjusting loop (F5b, next) improves a study by trying **one
change at a time**. This branch defines what a change is and who suggests
it. A change sets one form field to one value from a fixed, reviewed list,
for example "balancing: none → smote". It never touches INI text: the
loop will hand the changed form to the compiler (F3), which applies all
its rules again.

The branch adds three things:
- `space.py`: the list of what may be changed (the search space) and the function that applies a change;
- `proposer.py`: two simple proposers, one random and one in a fixed order. The LLM proposer comes in F5c;
- eight new fields on `Attempt` (the attempt log, F8), so the loop can record each change in structured form.

Nothing runs Nkululeko here. The loop that uses these pieces is F5b.

## Files

- `nkululeko/autostudy/space.py` (new): `Dimension`, `UNIVERSE`, `NOT_AVAILABLE`, `SearchSpace`, `Change`, `Proposal`, `load_space`, `save_space`, `apply_change`, `neighbours`, `form_key` and small helpers.
- `nkululeko/autostudy/proposer.py` (new): `Proposer`, `RandomProposer`, `CoordinateProposer`, `untried_neighbours`, `SpaceExhausted`.
- `nkululeko/autostudy/manifest.py`: eight new `Attempt` fields and the list `ATTEMPT_STATUSES`.
- `examples/autostudy/search_space_v1.yaml` (new): the shared space v1, in the shape of the form's `search.search_space`.
- `tests/autostudy/test_space.py`, `test_proposer.py` (new); `test_manifest.py` and `conftest.py` changed.
- `docs/autostudy/BACKLOG.md`: one entry (MLP best epoch chosen on the evaluation split).

## How it works, function by function

### `Dimension` and `UNIVERSE`

A `Dimension` is one form field the loop may change:

```python
@dataclass(frozen=True)
class Dimension:
    name: str
    path: tuple[str, ...]
    values: tuple[Value, ...]
    applies_to_model: str | None = None
```

- `name` is what a study writes in its space, e.g. `"svm.C_val"`.
- `path` is where the field sits in the form: `("model", "model_params", "C_val")` means `form.model.model_params["C_val"]`.
- `values` are the values it may take.
- `applies_to_model` says that `svm.C_val` only makes sense while the model is `svm`.

`UNIVERSE` is the tuple of all 11 dimensions, with every value the code
will ever allow. It is fixed in code, so you can review it in one place:

| Dimension | Values in `UNIVERSE` |
|---|---|
| `features.feature_types` | `praat`, `os`, `wavlm-base-plus` |
| `features.scale` | `none`, `standard`, `robust`, `speaker` |
| `balancing` | `none`, `ros`, `smote` |
| `model.model_type` | `svm`, `xgb`, `knn` |
| `svm.C_val` / `svm.kernel` | 0.1, 1, 10 / `rbf`, `linear` |
| `xgb.n_estimators` / `max_depth` / `learning_rate` | 100, 300 / 3, 6 / 0.1, 0.3 |
| `knn.K_val` / `knn.KNN_weights` | 3, 5, 11 / `uniform`, `distance` |

The parameter keys are the ones Nkululeko's models read
(`model_svm.py:16–17`, `model_xgb.py:30–32`, `model_knn.py:16–17`).

`NOT_AVAILABLE` is a dictionary of the four plan dimensions that can't be
searched yet, each with its reason: feature selection `k` (needs F10),
ComParE (no form field for `FEATS.set`), MLP (no epochs field, and the best
epoch is chosen on the evaluation split) and SVM `gamma` (hard-coded). It
is written into `search_space.yaml`, so the report can say what wasn't
searched.

**Space values are plain scalars.** The form's `search_space` field only
holds strings, numbers and booleans, not lists or `null`. So two
dimensions translate the value into the form's field value, in
`field_value`:

```python
def field_value(dimension: Dimension, value: Value) -> object:
    if dimension.name == "features.feature_types":
        return [value]
    if dimension.name == "features.scale" and value == "none":
        return None
    return value
```

So `"praat"` becomes the list `["praat"]`, and the scale `"none"` becomes
`null` (no scaling). Nkululeko has no scaler called "none", so the name
can't be confused with a real scaler.

### `load_space(form) -> SearchSpace`

This reads the study's space from `form.search.search_space` and checks it
against `UNIVERSE`. It collects **every** problem before raising
`SpaceError`, so the person sees all of them at once:
- an unknown dimension name (e.g. `svm.gamma`);
- a value `UNIVERSE` doesn't allow (e.g. balancing `adasyn`);
- a repeated value;
- an empty space while `search_enabled` is true. This is an error, not a silent default.

The returned `SearchSpace` keeps the dimensions and values in `UNIVERSE`
order, whatever order the YAML file uses. That makes the coordinate
proposer's order fixed and reviewable.

One detail: in Python, `True == 1` is true. So `same_value` refuses to
call a boolean equal to a number. Without it, `svm.C_val: [true]` would
be accepted as `1`.

```python
def same_value(a: object, b: object) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b
```

### `apply_change(form, change, space) -> (StudyForm, list[str])`

This is the only way the loop changes a form. It checks, in this order,
and raises `ChangeRefused` with a reason at the first failure:
1. the dimension is in this study's space;
2. the value is one of its values;
3. the dimension applies to this form (`svm.C_val` needs model `svm`);
4. the value differs from the current one (a no-op isn't a change).

Then it changes a **copy**:

```python
data = form.model_dump(mode="python")
...
target[dimension.path[-1]] = field_value(dimension, change.value)
return StudyForm.model_validate(data), side_effects
```

- `model_dump` turns the form into nested dictionaries. That is a fresh copy, so the original form is never changed.
- The loop walks down `path` to the right dictionary and sets the field.
- `StudyForm.model_validate` checks the whole form again, with all of F1's checks.

**Coupled resets.** Two changes make another field meaningless:
- **A new model type:** the old `model_params` belonged to the old model, so they are reset to `{}`.
- **A new feature type while `feature_subset` is set:** the subset names belonged to the old feature type, so the subset is reset to null.

Each reset is returned as a sentence in `side_effects`, e.g.
`"model.model_params reset to {} (were {'max_depth': 3})"`. F5b writes it
into the attempt record, so nothing changes silently (Decision 7).

### `neighbours(form, space) -> list[Change]`

This lists every change `apply_change` would accept from this form, in
space order. For the DementiaNet example (praat, speaker scaling, no
balancing, xgb) and space v1 there are 14:
- 1 feature type;
- 3 scalings;
- 2 balancings;
- 2 models;
- 6 xgb values.

An xgb parameter the form doesn't set counts as different from every
value (`UNSET`), so `xgb.max_depth: 6` is a neighbour even though 6 is
Nkululeko's default. Writing it out changes nothing in the result, but
`form_key` treats it as a new form.

### `form_key(form) -> str`

This is the SHA-256 hash of the form **without** `study` and `search`. Two
forms that differ only in their title or their search settings run the
same experiment, so they get the same key. The proposers use the key to
avoid proposing a configuration that was already tried, and F5b will use
it to mark duplicates.

It is not the same as the compiler's `form_hash`, which hashes the whole
form and names the INI files.

### `save_space(space, path)`

This writes `search_space.yaml` with two parts: `dimensions` (the
effective space) and `not_available`.

### `Proposer`, `RandomProposer`, `CoordinateProposer` (`proposer.py`)

`Proposer` is the interface: a `name`, and
`propose(form, space, history) -> Proposal`. A `Proposal` is a `Change`
plus one sentence of rationale. `history` is the list of `Attempt`
records from `attempts.jsonl`, which holds validation scores only.

Both proposers start from the same helper:

```python
tried = {attempt.form_key for attempt in history if attempt.form_key}
untried = []
for change in neighbours(form, space):
    new_form, _ = apply_change(form, change, space)
    if form_key(new_form) not in tried:
        untried.append(change)
```

- A change is "tried" if any earlier attempt produced the same form, **whatever its status**. A configuration that timed out, crashed or was kept is never proposed again.
- Attempts with no `form_key` (refused before a form existed) are skipped.
- If nothing is left, `SpaceExhausted` is raised. F5b stops with `stop_reason = "space_exhausted"`.

The two proposers then pick from that list:
- **`RandomProposer(seed)`** picks with `random.Random(seed).choice`. The same seed and the same sequence of calls give the same proposals.
- **`CoordinateProposer()`** takes the first untried change. It works through the feature type, then scaling, balancing, the model and the model's parameters, each in value order.

### New `Attempt` fields (`manifest.py`)

| Field | Meaning |
|---|---|
| `dimension`, `value` | The structured change (None for the baseline). The readable `change` text stays. |
| `side_effects` | The declared resets from `apply_change`. |
| `seed_metrics` | Validation metrics per search seed (`[]` if not run). |
| `kept` | Whether the change became the current configuration. |
| `parent_key`, `form_key` | The `form_key` it started from and the one it produced. |
| `error` | Why it was refused or failed. |

`ATTEMPT_STATUSES` lists the six statuses:
- `ok`;
- `refused`;
- `inconclusive_budget`;
- `crash`;
- `config_error`;
- `duplicate`.

The new fields are required and have no defaults, like the old ones.
F8's test that no field name contains "test" also covers them.

## Python ideas used

- **`@dataclass(frozen=True)`**: a dataclass writes `__init__`, `==` and a readable `repr` for you from the field list. `frozen=True` forbids changing a field after creation. That makes a `Change` safe to compare and to put in a set.
- **`Protocol`** (from `typing`): describes an interface by its shape. Any class with a `name` and a matching `propose` method counts as a `Proposer`, without inheriting from it. Type checkers use this; at run time it does nothing.
- **`random.Random(seed)`**: a private random-number generator. Using it instead of the module-level `random.choice` means no other code can change the sequence.
- **pydantic `model_dump` / `model_validate`**: turn a form into plain dictionaries and back. `model_validate` reruns every check, so a changed form is as trustworthy as a loaded one.
- **`hashlib.sha256` over `json.dumps(..., sort_keys=True)`**: sorting the keys gives the same text, and so the same hash, for equal forms.
- **pytest fixtures in `conftest.py`**: `v1_form` and `make_form` are shared by `test_space.py` and `test_proposer.py`. pytest finds `conftest.py` by itself, so the tests ask for them by argument name without importing them.

## Design choices

- **Space values as scalars with two translations, not a form change.** The design shows `[praat]` and `null`. The form's `search_space` type allows neither, and changing it is an F1 change outside F5a. `"praat"` → `["praat"]` and `"none"` → `null` are fixed in one function, documented in the example file, and tested. *Alternative:* widen `SearchSpec.search_space` to allow lists and `null`. This is listed under open questions.
- **Every rule from the design, as approved:** coupled resets as declared side effects (Decision 7); the four exclusions in `NOT_AVAILABLE` (Decision 5); WavLM in `UNIVERSE` but not in the v1 example file until the pilot (Decision 6).
- **"Tried" counts every status.** A timeout is never retried, as the design says (§4 step 3). Crashes aren't retried either.
- **Order from `UNIVERSE`, not from the YAML file.** Two studies with the same space in a different order behave the same.

## How to try it yourself

Run the new tests:

```bash
pytest tests/autostudy/test_space.py tests/autostudy/test_proposer.py tests/autostudy/test_manifest.py -v
```

- `pytest` runs test functions (those whose names start with `test_`) in the files given.
- `-v` ("verbose") prints one line per test with PASSED or FAILED.
- Expect `42 passed`, in about 10 seconds. Most of the time goes to the test that compiles 24 neighbour forms.

The whole autostudy suite:

```bash
pytest tests/autostudy/
```

Expect `295 passed`.

See the neighbours of the DementiaNet example and one change:

```bash
python - <<'EOF'
import yaml
from pathlib import Path
from nkululeko.autostudy.form import StudyForm, load_form
from nkululeko.autostudy.space import Change, apply_change, load_space, neighbours
from nkululeko.autostudy.proposer import CoordinateProposer

data = load_form(Path("examples/autostudy/dementianet_form.yaml")).model_dump()
data["search"].update(search_enabled=True, max_runs=40, patience=8,
    search_space=yaml.safe_load(open("examples/autostudy/search_space_v1.yaml")))
form = StudyForm.model_validate(data)
space = load_space(form)
for change in neighbours(form, space):
    print(change)
new_form, side_effects = apply_change(form, Change("model.model_type", "svm"), space)
print(new_form.model, side_effects)
print(CoordinateProposer().propose(form, space, []))
EOF
```

- `python - <<'EOF' ... EOF` runs the lines between the two `EOF` markers as a Python script. The `-` tells Python to read the script from standard input, and `<<'EOF'` (a "here document") feeds it the text.
- The script loads the example form, switches the search on with the v1 space, and prints the 14 neighbours.
- It then switches the model to svm. Expect `model_type='svm' model_params={}` and `[]`: the example has no parameters, so there is nothing to reset.
- Last it prints the coordinate proposer's first proposal: `Change(dimension='features.feature_types', value='os')` with the rationale `coordinate: next value of features.feature_types`.

## What the tests check

`test_space.py`:
- `test_v1_space_loads_in_universe_order`: the v1 file loads; dimensions and values come out in `UNIVERSE` order.
- `test_unknown_names_and_values_are_all_listed`: an unknown dimension and two bad values give three problems in one error.
- `test_a_bool_is_not_a_number`: `True` is refused as a `C_val`.
- `test_repeated_values_are_refused`.
- `test_empty_space_while_enabled_is_refused` and `test_empty_space_while_disabled_is_fine`.
- `test_save_space_writes_dimensions_and_not_available`: the YAML holds the space and the four exclusions.
- `test_bad_changes_are_refused` (6 cases): a dimension not in the space, a value not in the space, a parameter of another model, and three no-ops.
- `test_apply_change_returns_a_copy`: the original form is unchanged.
- `test_space_values_become_form_values`: `"os"` → `["os"]`, `"none"` → `null`, `max_depth` lands in `model_params`.
- `test_model_change_resets_params_with_a_side_effect` and `test_feature_change_resets_the_subset_with_a_side_effect`.
- `test_neighbours_of_the_baseline`: 14 neighbours, the first is the feature type, no svm or knn parameters.
- `test_form_key_ignores_study_and_search`: a new title doesn't change the key; a new balancing does.
- `test_every_neighbour_compiles_validates_and_stays_locked`: every neighbour of the baseline, and of the baseline switched to svm and to knn (24 forms), compiles in search mode. For each INI the test checks four things:
  - it passes F4 and the known traps;
  - it doesn't name the test file;
  - it has the same divergences as the baseline (no new compiler correction, Decision 9);
  - it holds the expected INI line.

  Together these cover every value of space v1.

`test_proposer.py`:
- the two proposers have the `Proposer` shape;
- random: the same seed gives the same 10 proposals, and another seed gives different ones;
- random: the rationale is `"random draw"`, and the change is a neighbour;
- random: it never proposes a tried form (statuses mixed in), and raises `SpaceExhausted` when all were tried;
- attempts without a `form_key` are ignored;
- coordinate: it walks all 14 neighbours in order and then raises `SpaceExhausted`;
- coordinate: its first proposal is the feature type;
- coordinate: after a kept change it continues from the new form, skipping the way back to the baseline.

`test_manifest.py`: the round trip with the new fields, no field name with "test", and the six statuses.

**Not tested yet:**
- that a proposer's history never holds test data. This needs the loop, so it is F5b's spy-proposer test;
- WavLM features (not in the v1 file, and the test would need a model download).

## Open questions

1. **`"none"` as the no-scaling value.** Is the translation fine, or would you rather widen the form's `search_space` type to allow `null` and lists (an F1 change, maybe together with F5b's two new search fields)?
2. **An unset parameter counts as different from Nkululeko's default.** For example, `xgb.max_depth: 6` (Nkululeko's default) is proposed even when unset, which costs one attempt for an identical model. It could be skipped by writing Nkululeko's defaults into `UNIVERSE`, but those defaults would then have to be kept in step with Nkululeko. I left it as is.
3. **Size.** `space.py` is 306 lines and `proposer.py` 91, docstrings and comments included. That is about 400 lines, above the 100–300 guideline; the code without docstrings, comments and blank lines is about 230 lines.
