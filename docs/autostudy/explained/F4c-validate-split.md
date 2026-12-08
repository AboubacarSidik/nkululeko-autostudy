# F4c: split the INI validator in two

## What it does, in plain words

F4b put the whole INI validator in one file, `validate.py`, at 437 lines,
well over our 300-line guideline. F4c splits it in two, without changing
what it does:
- `validate.py` keeps the **key** side: which sections and keys exist;
- the new `validate_values.py` holds the **value** side: which values a key accepts.

Every check gives exactly the same answer as before. The 38 validator
tests pass with only their import lines changed.

## Files

- `nkululeko/autostudy/validate.py` (437 → 242 lines):
  - `Issue`, `KeySchema`, `KeySchemaError`, `load_key_schema`;
  - the key checks (`check_keys` and its helpers);
  - a short `check_values` loop;
  - `validate_ini`;
  - `DATABASE_LIST_KEYS`, which the key side uses to find database names.
- `nkululeko/autostudy/validate_values.py` (new, 222 lines):
  - the allowed-value lists (`MODEL_TYPES`, `FEATURE_TYPES`, `SCALERS`, …);
  - the `check_*` functions;
  - the rule tables (`VALUE_RULES`, `DATASET_VALUE_RULES`, `KIND_RULES`);
  - `parse_literal`;
  - one new function, `value_problem`.
- `tests/autostudy/test_validate.py`: import lines only. The tests that compare the value lists with Nkululeko's code now read them from `validate_values` instead of `validate`.
- `docs/autostudy/explained/F4b-validate.md`: one text fix about `sample_selection` (below), and a pointer to this file.

## How it works, function by function

Only one function is new. Everything else was moved unchanged, apart
from one rename (below).

**`value_problem(section, key, value, kind, databases)`** in
`validate_values.py`. It checks one value and returns an error message,
or `None`. This is the rule-choosing code that used to sit inside
`check_values`, moved as it was:

```python
rule = VALUE_RULES.get((section, key))
if rule is None:
    rule = KIND_RULES.get(kind)
if rule is None and section == "DATA":
    name, dot, rest = key.partition(".")
    if name in databases and dot:
        rule = DATASET_VALUE_RULES.get(rest)
return rule(value) if rule else None
```

- First, an explicit rule for this exact key, such as `MODEL.type`.
- If there is none, a rule for the key's kind from the inventory (`bool` or `list`).
- If there is still none and the key is a per-database key such as `train.split_strategy`, the per-database rule.
- No rule at all means any value is accepted.

**`check_values`** in `validate.py` is now a short loop. For every key it
looks up the kind in the inventory and asks `value_problem`:

```python
kind = schema.keys[section].get(key, "any")
message = value_problem(section, key, cfg[section][key], kind, databases)
```

**`parse_literal`** was called `_parse_literal`. The underscore marks a
name as private to its file. Because `validate.py` now imports it from
`validate_values.py`, it lost the underscore.

## Python ideas used

- **Importing from your own module.** `from nkululeko.autostudy.validate_values import parse_literal, value_problem` makes the two names usable in `validate.py`. The import goes one way only: `validate_values.py` never imports `validate.py`, so there is no import loop.
- **Leading underscore.** `_name` is a convention meaning "only used inside this file". Python doesn't enforce it, but readers rely on it, so a name used by two files gets no underscore.

## Design choices

- **The split line.** The value side knows nothing about `ConfigParser` or the key inventory: it gets plain strings and returns messages. That makes it easy to test, and the compiler (F3) can call a single check directly. The key side owns the INI file and the inventory.
- **Where `check_values` lives.** It stays in `validate.py`: it walks the INI file and builds `Issue` objects, both of which are key-side types. Its real work, choosing and running a rule, is `value_problem` in the value file.
- **No re-exports.** `validate.py` does not re-export the value lists. Code that needs `MODEL_TYPES` imports it from `validate_values`, so each name has one home.

## The `sample_selection` text fix in F4b's explanation

The F4b explanation said Nkululeko "only reads `EXP.sample_selection`".
That's not right: it reads the key from three sections, each for a
different job.
- `EXP.sample_selection`: feature ranking and selection, plots, resample, segment.
- `DATA.sample_selection`: which samples `augment` uses (`experiment.py:359`).
- `PREDICT.sample_selection`: which samples `predict` labels (`experiment.py:397`).

For feature ranking (S6) only `EXP.sample_selection` matters. The
conclusion about `[EXPL]` and `[RESAMPLE]` holds: Nkululeko never reads
the key from those sections.

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
python -m pytest tests/autostudy/test_validate.py -q
```

- `python -m pytest` runs the test runner from the active Python environment.
- `tests/autostudy/test_validate.py` is the validator's test file.
- `-q` prints one dot per passing test.

Expected: `38 passed`.

```bash
python -c "from nkululeko.autostudy.validate_values import check_model_type; print(check_model_type('svmm'))"
```

This calls one value check directly, without an INI file. Expected:
`'svmm' is not one of: svm, svr, xgb, ...`.

## What the tests check

- The 38 F4b tests, unchanged except for the import lines. They show the split changed no behaviour: shipped INIs, bad values, the hints, the broken database lists, and the cross-checks of every value list against Nkululeko's code.
- **Not tested separately:** `value_problem` on its own. It is the old code moved, and every value test goes through it.

## Open questions

None.
