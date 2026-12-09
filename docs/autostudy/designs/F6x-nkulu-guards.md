# Design F6x: guards against six Nkululeko problems

Status: design for review (9 December 2026). No code yet.

## What and why

While building F3b and F6 we found six places where Nkululeko behaves in a
way that can hurt a study (listed in `~/autostudy-night-report.md`). This
branch guards our module against them **without changing Nkululeko**:

| # | Problem | Guard in this branch |
|---|---|---|
| 1 | `[EXP] balancing` crashes (`Util` has no `balance_data`) | validator error (`KNOWN_TRAPS`) |
| 2 | `[EXP] save_test` is written relative to the start folder | validator error (`KNOWN_TRAPS`) |
| 3 | XGB and SVM fix `random_state=42`, ignoring `MODEL.random_seed` | none: one sentence in the docs (below) |
| 4 | A cached split is reused by `EXP.name` and file times | `DATA.no_reuse = True` in every compiled INI |
| 5 | Imported features still read every audio file's duration | none: BACKLOG entry only |
| 6 | Threads: one tiny run starts 145 threads | the runner sets three thread variables to 1 |

All six get a `BACKLOG.md` entry (problem 5's index layout entry already
exists; the five others are new).

Branch: `feat/F6x-nkulu-guards`, from the tip of `feat/F8-manifest`.

## Facts checked for this design

### Threads (problem 6)

I measured three runs of the real Nkululeko on the 8 shipped files in
`data/test/audio`. The setup was the F6 integration test's: imported
features, XGB, no GPU, 48 cores, `/usr/bin/time -v`, and the peak thread
count of the process sampled every 0.2 s.

| Setting | Wall time | CPU time (user + system) | Peak threads |
|---|---|---|---|
| default environment | 19.6 s | 312.2 s | 145 |
| `OMP/MKL/OPENBLAS_NUM_THREADS=1` | 9.6 s | 8.8 s | 4 |
| same + `[MODEL] n_jobs = 1` | 9.9 s | 8.8 s | 4 |

- **Setting the three variables to 1 is enough.** `MODEL.n_jobs = 1` changes nothing measurable.
- XGBoost doesn't get `n_jobs` from Nkululeko (`model_xgb.py:20–49` builds `XGBClassifier` without it), so its thread count comes from OpenMP, which reads `OMP_NUM_THREADS`.
- `MODEL.n_jobs` (default 8, `model.py:235`) only sets joblib's `parallel_backend("threading", n_jobs=...)` (`model.py:345/424/494`). Our models don't use joblib inside that block.
- `n_jobs` **is** a known key in `config_keys.json` (section MODEL), so we could write it later if a model turns out to need it.
- **Not measured: a DementiaNet run.** The DementiaNet audio isn't on this machine, and downloads aren't approved, so I couldn't do the real DementiaNet XGB measurement you asked for. Proposal: do it in the build step as soon as the audio is there, with the same three settings, and add the numbers to this table. If it can't wait, the build can go ahead with the test-audio numbers, and DementiaNet is added later.

### Split cache (problem 4)

- `DATA.no_reuse` is a known key (section DATA in `config_keys.json`).
- In the code paths our INIs use, it only switches off split reuse (`utils/dataframe.py:314`, `should_reuse_split`). It also appears in `multidb.py`, `explore.py` and `augment.py`, which our INIs never use.
- Feature reuse is a separate key, `FEATS.no_reuse`, which we don't set.

### Validator rules (problems 1 and 2)

- `EXP.balancing` is in the key list (so F4 accepts it today).
- Nkululeko then calls `self.util.balance_data` (`modelrunner.py:342`), which `Util` doesn't define.
- `EXP.save_test` is written with `df.to_csv(self.name)` (`testing_predictor.py:58/75/84`).
- F3a's `NEVER_WRITE` already stops *the compiler* from writing `EXP.balancing`. The new rule makes the *validator* also warn anyone checking a hand-written INI.

## Files

- `nkululeko/autostudy/known_traps.py` (new, about 40 lines): `KNOWN_TRAPS`, `check_traps`.
- `nkululeko/autostudy/validate.py`: `validate_ini` also runs `check_traps`; `Issue.kind` gets the value `"known_trap"` (3 lines).
- `nkululeko/autostudy/ini_text.py`: writes `no_reuse = True` with its comment (2 lines).
- `nkululeko/autostudy/runner.py`: `thread_env`, `THREAD_VARS`, and `RunResult.threads` (about 25 lines).
- `nkululeko/autostudy/manifest.py`: `Attempt.threads` (1 line; see Decision 2).
- `tests/autostudy/golden/*.ini`: the 5 golden INIs get the new two lines.
- `tests/autostudy/test_known_traps.py` (new), plus additions to `test_compiler.py`, `test_runner.py`, `test_manifest.py` and `fake_nkululeko.py`.
- `docs/autostudy/BACKLOG.md`: 5 new entries.
- `docs/autostudy/explained/F6x-nkulu-guards.md` (new).
- `docs/autostudy/explained/S1S4-splits.md` and `F11-stats.md`: the seed sentence (below).

About 70 lines of code and 120 lines of tests.

## Functions and changes

### `known_traps.py`

| Name | Inputs → output | What it does |
|---|---|---|
| `KNOWN_TRAPS` | – | A tuple of `(section, key, test, message)` entries. Each entry is one Nkululeko problem; when Nkululeko fixes it upstream, we delete that entry. A comment above each entry names the Nkululeko file and line. |
| `check_traps(cfg) -> list[Issue]` | parsed INI → issues | For each entry whose key is present and whose `test(value)` is true: one `Issue(section, key, "known_trap", message)`. |

The two entries:

| Section, key | Trips when | Message |
|---|---|---|
| `EXP`, `balancing` | any value | `EXP.balancing crashes Nkululeko (Util has no balance_data); use [FEATS] balancing = smote instead` |
| `EXP`, `save_test` | the path isn't absolute (`Path(value).is_absolute()` is false) | `save_test is written relative to the folder Nkululeko is started from; use an absolute path` |

`test` is a short named function (`always`, `is_relative_path`), not a
lambda, so it reads clearly.

### `validate.py`

`validate_ini` returns `check_keys(...) + check_values(...) + check_traps(cfg)`.
Nothing else changes. The compiler's `check_ini` already turns any `Issue`
into a `CompileError`, so compiled INIs are covered too.

### `ini_text.py`

In `[DATA]`, after `databases`:

```ini
; autostudy: never reuse a cached split (seeds must differ)
no_reuse = True
```

This goes into every compiled INI: search, final and null.

### `runner.py`

| Name | Inputs → output | What it does |
|---|---|---|
| `THREAD_VARS` | – | `("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")` |
| `thread_env(env: dict \| None) -> dict` | caller's env or None → env for the child | Starts from a copy of `env`, or of `os.environ` if `env` is None. Sets each `THREAD_VARS` entry to `"1"` **only if it isn't set already**: the caller wins. |
| `run_ini(...)` | unchanged signature | Starts Nkululeko with `thread_env(env)`. |
| `RunResult.threads: dict[str, str]` | new field | The values of the three variables the child actually got, for every status (ok, timeout, crash, config_error). |

### Manifest record (`manifest.py`)

The manifest has no per-run entry; runs are written to `attempts.jsonl`
(search) and `final.jsonl` (final and null). So:
- **`final.jsonl`:** the caller writes the `RunResult` with `append_jsonl`, which includes `threads`. No code change is needed in F8.
- **`attempts.jsonl`:** `Attempt` gets a field `threads: dict`, the thread variables of its runs (the same for all seeds of one attempt).

## Tests

- **`test_known_traps.py`:**
  - `[EXP] balancing = True` → one `known_trap` issue with the exact message;
  - `[EXP] balancing = smote` → the same issue (any value);
  - `[EXP] save_test = preds/x.csv` → the relative-path issue;
  - `[EXP] save_test = /abs/x.csv` → no issue;
  - an INI without either key → no issue;
  - `KNOWN_TRAPS` keys are all known to `config_keys.json`, so a typo in the table can't make a rule silently dead.
- **`test_compiler.py`:**
  - all compiled INIs (both examples, all modes) still pass `validate_ini`. This test exists already; it now also runs the new rules;
  - **new:** the DementiaNet search INIs for seeds 0 and 1 both have `[DATA] no_reuse = True` and different `EXP.name` values;
  - the golden files are regenerated (`AUTOSTUDY_UPDATE_GOLDEN=1`) and the diff is checked: only the two new lines per file.
- **`test_runner.py`** (fake Nkululeko, which gets a new `behave = print_env`: it prints the three variables and writes the predictions):
  - no env given, with the variables removed from `os.environ` (`monkeypatch.delenv`) → the child sees `1, 1, 1`, and `RunResult.threads` says so;
  - the caller's env has `OMP_NUM_THREADS=4` → the child sees 4 for OMP and 1 for the other two (the caller wins);
  - `os.environ` has `MKL_NUM_THREADS=2` and no env is given → the child sees 2 (an inherited setting counts as the caller's);
  - a timeout still fills `RunResult.threads`.
- **`test_manifest.py`:** the attempts round trip includes `threads`.
- **No new real-Nkululeko test.** The existing slow test keeps setting the variables itself; with the caller-wins rule, its result is unchanged.

## Problems 3 and 5: no code

**Problem 3 (seed 42).** This sentence goes into the S1S4 explanation (the
seeds section), the F11 explanation (where the CI over seeds is
described), and, later, the report (F7):

> For xgb and svm the 20 seeds vary the speaker split only; Nkululeko fixes the model seed at 42.

**Problem 5 (audio read with imported features).**
`audformat.utils.to_segmented_index(..., allow_nat=False)` in
`data/dataset.py:404/408` and `:527/530/533` (and the CSV loader's segmented index) reads
each file's duration. That's why the runner's integration test needs real
audio. It costs time on large datasets, but doesn't change any result, so
it gets a BACKLOG entry only.

## BACKLOG.md: five new entries

Each gives the file and line, what happens, how autostudy guards it, and
whether it's a candidate upstream fix. No upstream pull request is opened.

1. **`EXP.balancing` crashes** (`modelrunner.py:342`; `balance.py:242`). Guard: `NEVER_WRITE` (F3a) and `KNOWN_TRAPS`. Upstream: yes, small (route `EXP.balancing` to `DataBalancer`, or remove the key).
2. **`save_test` relative to the start folder** (`testing_predictor.py:58/75/84`). Guard: the compiler writes absolute paths (F3b), plus `KNOWN_TRAPS`. Upstream: yes, small (resolve against `EXP.root`, or document it).
3. **XGB/SVM `random_state=42`** (`model_xgb.py:41`, plus the validation split at `:108`; `model_svm.py:27`). Guard: none; the seed sentence above. Upstream: yes (use `MODEL.random_seed` when it is set). Affects the meaning of "20 seeds".
4. **Split cache reuse by `EXP.name`** (`utils/dataframe.py:289–330`). Guard: unique names (F3b) and `DATA.no_reuse = True` (this branch). Upstream: maybe; it works as designed, so a documentation note is enough.
5. **Imported features still read audio durations** (`data/dataset.py:404–408, 527–533`). Guard: none needed. Upstream: maybe (skip the read when `start`/`end` are given or the features are imported).

## Decisions for abou

1. **The DementiaNet measurement.** Asked for, but the audio isn't here. *Recommendation:* build with the test-audio numbers above, and add DementiaNet before/after numbers as soon as the audio is available. No code depends on it.
2. **Where the thread values are recorded.** The manifest has no per-run entry. *Recommendation:* `RunResult.threads` (so `final.jsonl` gets it), plus `Attempt.threads` for `attempts.jsonl`. *Alternative:* one `thread_env` field in `manifest.json` for the whole study. It's simpler, but it can't show a caller who changed it per run.
3. **The caller wins, including inherited values.** If you `export OMP_NUM_THREADS=8` in your shell, runs get 8. *Recommendation:* yes, since it is a choice someone made, and `RunResult.threads` records it. *Alternative:* always force 1 unless `env` is passed explicitly.
4. **`MODEL.n_jobs`.** *Recommendation:* don't write it; the measurement shows no effect for XGB. Revisit if a later model (e.g. SVM with grid search) proves otherwise.
5. **`Issue.kind = "known_trap"`.** A new kind, so a report can tell "Nkululeko bug" apart from "unknown key". *Alternative:* reuse `"bad_value"`.

## abou's review (9 December 2026)

Decisions 1, 2, 4 and 5: as recommended. **Decision 3: the alternative.**
`thread_env` always sets the three variables to "1" unless the caller
passes `env` explicitly. Values inherited from `os.environ` do not count.
The inherited-value test now expects 1; the explicit-env test
(`OMP_NUM_THREADS=4` → the child sees 4) is kept.

## Changes during build: F6x (9 December 2026)

- **`thread_env(env)` follows the review:**
  - `env` None: a copy of `os.environ` with all three variables forced to "1";
  - `env` given: a copy of it, where the caller's values win and missing ones become "1".
- **`RunResult.threads`** is filled for every status, timeout included, and is a keyword field with a default. Existing callers and tests are unaffected.
- **`check_traps` imports `Issue` inside the function.** `validate.py` imports `known_traps`, so importing `Issue` at the top of `known_traps.py` would be a circular import.
- **`is_relative_path` strips quotes** before checking, like F3a's `never_written`, so `save_test = '/abs/x.csv'` counts as absolute.
- **The test for "any value of `EXP.balancing`"** runs three values (`True`, `smote`, `False`), so there are 8 trap tests instead of the designed 6.
- **The seed sentence** is in `S1S4-splits.md` (after the S4 paragraph) and `F11-stats.md` (above `mean_ci`).
- **The DementiaNet measurement** is still open (Decision 1): add it to the table above once the audio is here.
