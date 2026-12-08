# F4b: INI key and value validator

## What it does, in plain words

The compiler (F3) will write Nkululeko INI files. Before anything runs, F4b checks each file. It reports three kinds of problems: sections and keys Nkululeko doesn't know (usually a typo), values of the wrong kind, and values outside the set Nkululeko accepts (`type = svmm`). Without this, Nkululeko silently ignores an unknown key and uses its default, or crashes in the middle of a run on a bad value.

It uses the key inventory from F4a (`nkululeko/config_keys.json`) for the keys. For the values of the keys the compiler writes, it keeps lists of allowed values copied from the Nkululeko code, and tests keep those lists in step with the code.

## Files

- `nkululeko/autostudy/validate.py`: `Issue`, `KeySchema`, `load_key_schema`, the `check_*` value functions, `check_keys`, `check_values` and `validate_ini`.
  *(F4c later split this file: the allowed-value lists, the `check_*` functions and the rule tables moved to `validate_values.py`; see `F4c-validate-split.md`.)*
- `tests/autostudy/test_validate.py`: 38 tests.
- `docs/autostudy/BACKLOG.md`: two entries — the ignored keys and crashing values in shipped INI files, and the `eval()` limit of the inventory.
- This branch also contains F4a (merged in), because the validator needs `config_keys.json`. Once F4a is merged into `autostudy`, the PR shows only F4b.

## How it works, function by function

### `Issue`

```python
@dataclass(frozen=True)
class Issue:
    section: str
    key: str
    kind: Literal["unknown_section", "unknown_key", "bad_value"]
    message: str

    def __str__(self) -> str:
        return f"[{self.section}] {self.key}: {self.message}"
```

One problem. `__str__` defines how `print(issue)` looks, for example `[FEATS] scael: unknown key (did you mean scale?)`.

### `KeySchema` and `load_key_schema(path=None)`

`KeySchema` holds the parts of the inventory the validator needs: `keys` (section → key → kind), `patterns` (section → patterns such as `*.model`), `dataset_keys` (keys written `DATA.<db>.<key>`) and `open_sections` (`FLAGS`, `OPTIM`).

`load_key_schema` reads `config_keys.json` from the installed Nkululeko package (`Path(nkululeko.__file__).parent`). A missing or broken file raises `KeySchemaError`. It never returns an empty schema, because an empty schema would make every key "unknown", or, worse, if open, make every key valid.

### `validate_ini(cfg, schema) -> list[Issue]`

```python
return check_keys(cfg, schema) + check_values(cfg, schema)
```

`cfg` is a `ConfigParser`, the same object Nkululeko reads INI files into. All key issues come first, then all value issues. An empty list means the file is fine.

### `check_keys(cfg, schema)`

For each section:
1. An open section (`FLAGS`, `OPTIM`) is skipped: any key is valid there.
2. An unknown section is one issue, with a hint: `[MODLE] : unknown section (did you mean MODEL?)`.
3. Each key must be in the section's keys or match one of its patterns. Keys named in `MODEL.tuning_params` are also allowed, because that setting can name any `MODEL` key.

Keys in a `[DEFAULT]` section are reported too: Nkululeko doesn't use it, and `ConfigParser` copies its keys into every section.

The hint comes from the standard library:

```python
close = difflib.get_close_matches(word, list(candidates), n=1, cutoff=0.75)
```

`difflib.get_close_matches` returns the known names most similar to `word`; `cutoff=0.75` means "at least 75% similar", so unrelated names aren't suggested.

### The DATA section

`DATA` mixes three kinds of keys:

```ini
[DATA]
databases = ['train', 'test']        ; a normal DATA key
train = ./data/x/train.csv           ; the path of database "train"
train.split_strategy = train         ; a per-database key: DATA.<db>.<key>
```

`_check_data_key` handles them in this order:
1. The key is a listed database name → fine (it's that database's path).
2. `<db>.<key>` for a listed database → `<key>` must be a per-database key; otherwise `unknown key for database 'test'`.
3. The name is used like a database (`test.split_strategy = ...`) but `test` isn't listed in `databases`, `tests` or `trains` → `database 'test' is not listed ...`. This is checked **before** the DATA patterns, because the pattern `*.split_strategy` would otherwise accept it. `data/ravdess/exp.ini` has exactly this mistake.
4. Otherwise, a normal DATA key.

If a database list itself is broken (`databases = train`, not a list), the DATA keys are not checked at all. Nobody can tell which keys belong to a database then, and checking would bury the one real problem under a dozen follow-on issues. `check_values` reports the broken list.

### `check_values(cfg, schema)`

For each key, it picks one rule:

```python
rule = VALUE_RULES.get((section, key))
if rule is None:
    rule = KIND_RULES.get(schema.keys[section].get(key, "any"))
if rule is None and section == "DATA":
    ...
        rule = DATASET_VALUE_RULES.get(rest)
message = rule(value) if rule else None
```

1. A rule for this exact key (`VALUE_RULES`), for the keys the compiler writes.
2. Otherwise, a rule for the key's kind from the inventory: `bool` → `check_bool`, `list` → `check_list`. `any` has no rule.
3. Otherwise, for `DATA.<db>.<key>`, a per-database rule (`split_strategy`, `type`, `absolute_path`).

Each rule is a small function that takes the text value and returns an error message, or `None` if the value is fine. For example:

```python
def check_positive_int(value: str) -> str | None:
    if value.strip().isdigit() and int(value) > 0:
        return None
    return f"'{value}' is not a whole number greater than 0"
```

The rules:

| Key | Rule |
|---|---|
| `MODEL.type` | one of the 19 model types |
| `FEATS.type` | a Python list; each entry an exact feature type or starting with a family prefix (`wav2vec2`, `hubert`, …) |
| `FEATS.scale` | one of the 9 scalers. `False` is rejected: Nkululeko stops with "unknown scaler: False". Leave the key out for no scaling. |
| `FEATS.balancing` | a `DataBalancer` method (any case), or `False`/`none`/empty for "off" |
| `EXP.sample_selection` | `all`, `train`, `test` or `dev` |
| `EXP.runs`, `EXP.epochs` | a whole number > 0 |
| `EXP.save`, `DATA.<db>.absolute_path` | exactly `True` or `False` (see below) |
| `DATA.databases`, `tests`, `trains`, `MODEL.tuning_params` | a Python list of strings |
| `DATA.<db>.split_strategy` | one of 10 strategies, or a Python list of test speakers |
| `DATA.<db>.type` | `audformat` or `csv` |
| other keys of kind `bool` | `true`/`false`/`1`/`0`/`yes`/`no` (what `config_val_bool` understands) |

**Why exactly `True` or `False` for `EXP.save` and `absolute_path`?** Nkululeko reads them with `eval(...)` or `ast.literal_eval(...)`, which evaluate the text as Python. `True` is Python; `true` is a `NameError` and the run crashes. Other keys read with `config_val_bool` accept `true` too, so they get the looser `check_bool`.

### The allowed-value lists

```python
# nkululeko/modelrunner.py, ModelRunner._select_model
MODEL_TYPES = (
    "svm", "svr", "xgb", "xgr", "bayes", "finetune", "gmm", "knn", "knn_reg",
    ...
)  # fmt: skip
```

Each list names the Nkululeko function it comes from. `# fmt: skip` tells `black` to keep the compact layout instead of one name per line.

## Python ideas used

- **`configparser.ConfigParser`.** The standard library's INI reader, which Nkululeko also uses. `cfg.sections()` lists the sections; `cfg["FEATS"]["scale"]` reads a value as text. It lower-cases key names, not section names.
- **`@dataclass(frozen=True)`** (see F1b) for `Issue` and `KeySchema`.
- **`__str__`.** A special method Python calls for `str(x)` and `print(x)`.
- **Functions as values.** `VALUE_RULES` is a dict whose values are functions (`check_model_type`, not `check_model_type()`). `rule(value)` then calls whichever function was picked. The type hint `Callable[[str], str | None]` means "a function taking a string and returning a string or None".
- **`ast.literal_eval(text)`.** It safely turns text like `"['os', 'praat']"` into a Python list. Unlike `eval`, it can't run code; it only reads literals.
- **`fnmatch.fnmatchcase(key, pattern)`.** It checks a name against a shell-style pattern (`*.model`).
- **`str.startswith(tuple)`.** `name.startswith(("bert", "wav2vec2"))` is True if the name starts with any of them.
- **In the tests, `ast.walk`** visits every node of a parsed source file; the tests use it to collect the strings a Nkululeko function compares against (`model_type == "svm"`).

## Design choices

- **Return issues, don't raise.** As with `check_form` in F1b, the compiler collects everything and reports it at once.
- **Value rules only for the keys the compiler writes.** Writing rules for all 293 keys would mean guessing for many of them. Every other key is still checked for existence and for its kind where the inventory knows it.
- **Lists copied by hand, checked by tests.** Reading the lists from the Nkululeko code at run time (with `ast`) would always be current, but much harder to read and debug. A hand-written list plus a test that compares it with the code gives both: readable code, and a failing test the day upstream adds a model type.
- **Hints only above 75% similarity.** A wrong hint is worse than none.
- **`data_roots.ini` files are out of scope.** They are a different kind of file (default dataset locations), not an experiment config.

## How to try it yourself

Run these from the repository root, in bash, with the `nkulu` environment active, on branch `feat/F4b-validate`.

**1. Run the tests.**

```bash
python -m pytest tests/autostudy/test_validate.py -v
```

Expected: `38 passed`.

**2. Check a shipped recipe.**

```bash
python -c "
import configparser
from nkululeko.autostudy.validate import load_key_schema, validate_ini
cfg = configparser.ConfigParser()
cfg.read('data/dementianet/exp.ini')
for issue in validate_ini(cfg, load_key_schema()):
    print(issue)
"
```

- `configparser.ConfigParser()` makes an empty INI reader; `cfg.read(...)` loads the file.
- `load_key_schema()` reads the inventory shipped with Nkululeko.
- The loop prints each issue.

Expected: `[EXPL] sample_selection: unknown key`. The recipe's author meant feature ranking on all data, but Nkululeko never reads `sample_selection` from `[EXPL]`. It reads the key from three sections, each for a different job: `EXP.sample_selection` (feature ranking and selection, plots, resample, segment), `DATA.sample_selection` (which samples `augment` uses; `experiment.py:359`) and `PREDICT.sample_selection` (which samples `predict` labels; `experiment.py:397`). For feature ranking (S6) only `EXP.sample_selection` counts.

**3. Break a file and check it.**

```bash
cp data/dementiabank/exp.ini /tmp/broken.ini
sed -i 's/^scale = standard/scael = standard/; s/^type = xgb/type = svmm/' /tmp/broken.ini
python -c "
import configparser
from nkululeko.autostudy.validate import load_key_schema, validate_ini
cfg = configparser.ConfigParser()
cfg.read('/tmp/broken.ini')
for issue in validate_ini(cfg, load_key_schema()):
    print(issue)
"
```

- `sed -i` edits the copy in place: it misspells `scale`, and changes the model type to `svmm`.

Expected:
```
[RESAMPLE] sample_selection: unknown key
[FEATS] scael: unknown key (did you mean scale?)
[MODEL] type: 'svmm' is not one of: svm, svr, xgb, xgr, bayes, finetune, gmm, knn, knn_reg, lin_reg, tree, tree_reg, cnn, mlp, mlp_reg, adm, aasist, lstm, lstm_reg
```

The first line is a real issue in the shipped DementiaBank recipe (see the backlog).

## What the tests check

**Schema:** the inventory loads; a missing or incomplete file raises `KeySchemaError`.

**Whole files:**
- `test_good_ini_has_no_issues`: a compiler-like INI (DementiaNet, praat + wav2vec2, xgb) gives no issues.
- `test_shipped_dementia_inis`: each shipped dementia recipe gives exactly its one ignored `sample_selection` key.
- `test_every_inventory_key_is_accepted`: an INI holding every key of the inventory gives no key issues, so the validator and the inventory agree.

**Keys:** a misspelled key with its hint; an unknown section with its hint; a key in the wrong section (`EXP.random_seed`); an unknown per-database key (`test.testsplit`); keys for a database missing from `databases` (all four reported as "not listed"); `tuning_params` keys allowed; open sections accept anything; `[DEFAULT]` reported.

**Values** (`test_bad_values`, 12 cases, each giving exactly one issue): `svmm`; `wav2vec3`; `type = praat` without a list; `scale = False`; `balancing = magic`; `save = true`; `runs = 0`; `sample_selection = some`; `databases = train`; `split_strategy = train_test`; `type = excel`; `absolute_path = no`. Also: `SMOTE`, `False`, `none` and `ros` are accepted as balancing; a speaker list is accepted as split strategy; `bidirectional = Ture` is caught through the inventory's `bool` kind.

**Lists match Nkululeko** (`ast` checks): model types (`modelrunner.py`), feature types and prefixes (`feature_extractor.py`), scalers (`scaler.py`), split strategies (`dataset.py`), dataset types (`experiment.py`), sample selections (`datasplitter.py`, plus `dev`), balancing methods (`balance.py`).

**Not tested yet:**
- Values of keys outside `VALUE_RULES` and the inventory's `bool`/`list` kinds: these are checked for existence only.
- Keys read with `eval()` other than `EXP.save` and `absolute_path` (see the backlog).
- Running the 265 shipped INI files is a one-off check reported below, not a test, because their known mistakes would make it fail until upstream fixes them.

## Results on all shipped INI files

149 of the 265 experiment INI files have no issues. The others have 135 uses of ignored keys (the same list as in F4a) and 10 bad values. All 10 would make Nkululeko stop at run time:
- `type = os` (or another single name) without a list, in 8 example files: `config_val_list` can't parse it;
- `type = ['wav2vec']`: "unknown feats_type";
- `split_strategy = train_test`: "unknown split strategy".

There were no false alarms: I checked each one against the Nkululeko code. Details are in `docs/autostudy/BACKLOG.md`.

## Open questions

1. **Size.** `validate.py` is 437 lines: about 55 are the allowed-value lists and their comments, and many are docstrings. It's over the 300-line guideline. If you prefer, I can move the value checks (the lists, the `check_*` functions and the rule tables) into `validate_values.py` (~200 lines each).
2. **`eval()`-read keys.** About 43 places read a value with `eval()`. Teaching the F4a scanner to recognise them (a new kind, `literal`) would let the validator check all of them, not only the two the compiler writes. It's logged in the backlog; it's an F4a change, so I didn't do it here.
3. **Upstream.** The 10 crashing values and 135 ignored keys in shipped files are good evidence for PR-A. Fixing them upstream would be a separate small PR (also logged).
