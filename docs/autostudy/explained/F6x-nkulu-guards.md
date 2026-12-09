# F6x: guards against six Nkululeko problems

## What it does, in plain words

While building the compiler and the runner we found six places where
Nkululeko does something surprising: a setting that crashes, a file
written to the wrong folder, a cached split that may be reused, one tiny
run starting 145 threads, and two that only need a note. This branch
protects autostudy against them **without changing Nkululeko**:
- the compiler writes one more line into every INI;
- the validator knows two "traps";
- the runner limits threads.

Every problem has an entry in `docs/autostudy/BACKLOG.md`, so a later
upstream fix can be proposed.

| # | Problem | Guard |
|---|---|---|
| 1 | `[EXP] balancing` crashes | validator error |
| 2 | a relative `[EXP] save_test` lands in the start folder | validator error |
| 3 | XGB and SVM fix their seed at 42 | a sentence in the docs |
| 4 | a cached split can be reused by name | `[DATA] no_reuse = True` |
| 5 | imported features still read the audio | BACKLOG only |
| 6 | too many threads | the runner sets three variables to 1 |

## Files

- `nkululeko/autostudy/known_traps.py` (new): `KNOWN_TRAPS` and `check_traps`.
- `nkululeko/autostudy/validate.py`: `validate_ini` also runs `check_traps`; a new issue kind, `"known_trap"`.
- `nkululeko/autostudy/ini_text.py`: writes `no_reuse = True` in `[DATA]`.
- `nkululeko/autostudy/runner.py`: `THREAD_VARS`, `thread_env` and `RunResult.threads`.
- `nkululeko/autostudy/manifest.py`: `Attempt.threads`.
- `tests/autostudy/test_known_traps.py` (new).
- `tests/autostudy/test_runner.py`, `test_compiler.py`, `test_manifest.py` and `fake_nkululeko.py`: new tests and a new fake mode.
- `tests/autostudy/golden/*.ini`: two new lines each.
- `docs/autostudy/BACKLOG.md`: five new entries.
- `docs/autostudy/explained/S1S4-splits.md`, `F11-stats.md`: the seed sentence.

## How it works, function by function

### Known traps (problems 1 and 2)

```python
KNOWN_TRAPS = (
    # modelrunner.py:342 calls self.util.balance_data, which Util does not have.
    ("EXP", "balancing", always, "EXP.balancing crashes Nkululeko (...)"),
    # testing_predictor.py:58/75/84 write the file with df.to_csv(name).
    ("EXP", "save_test", is_relative_path, "save_test is written relative to (...)"),
)
```

Each entry is a tuple: the section, the key, a function that decides
whether the value is a problem, and the message. Keeping the rules in one
table means fixing one later is a one-line deletion.
- `always(value)` returns `True`: any value of `EXP.balancing` is an error, even `False`, because Nkululeko's `config_val` would still find a value there.
- `is_relative_path(value)` strips quotes and asks `Path(...).is_absolute()`.

`check_traps(cfg)` goes through the table. For each key that is present
and trips its rule, it returns an `Issue(section, key, "known_trap",
message)`. `validate_ini` adds these to its other issues:

```python
return check_keys(cfg, schema) + check_values(cfg, schema) + check_traps(cfg)
```

The compiler checks every INI with `validate_ini` before saving it. So a
compiled INI can never contain either trap, and anyone validating a
hand-written INI is warned.

### No split reuse (problem 4)

Every compiled INI now has, in `[DATA]`:

```ini
; autostudy: never reuse a cached split (seeds must differ)
no_reuse = True
```

Nkululeko keeps its train/test split in `<root>/<name>/store/` and reuses
it when the files look current. Our experiment names are already unique
per seed (F3b). `no_reuse` is a second lock on the same door: even if two
INIs ever shared a name, the split is computed from the INI's own CSVs.
In our runs, the key affects only the split cache; feature reuse is a
separate key (`FEATS.no_reuse`), which we leave alone.

### Threads (problem 6)

```python
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

def thread_env(env):
    if env is None:
        child = dict(os.environ)
        child.update({name: "1" for name in THREAD_VARS})
        return child
    child = dict(env)
    for name in THREAD_VARS:
        child.setdefault(name, "1")
    return child
```

- **The three variables** tell the numeric libraries how many threads to start: OpenMP (used by XGBoost), Intel MKL and OpenBLAS (used by numpy and scikit-learn). Unset, each starts one thread per core. On our 48-core server, one tiny XGB run started 145 threads and used 312 s of CPU time for 20 s of wall time. With all three at 1, it used 4 threads and 9 s of CPU time, and finished in half the time.
- **No `env` given:** the run gets a copy of our environment with all three forced to "1". Values set in your shell do **not** count (your decision).
- **`env` given explicitly:** the caller's values win; only missing ones become "1". So `env={..., "OMP_NUM_THREADS": "4"}` gives 4, 1, 1.
- `dict.setdefault(key, value)` sets the key only if it is missing.

`run_ini` starts Nkululeko with `thread_env(env)`, and records the three
values the child really got in `RunResult.threads`, for every outcome,
timeouts included. The loop will copy them into `Attempt.threads`
(`attempts.jsonl`); final runs are written from the `RunResult` itself
(`final.jsonl`).

### Problems 3 and 5: notes, no code

- **Seed 42:** for xgb and svm the 20 seeds vary the speaker split only; Nkululeko fixes the model seed at 42. This sentence is now in the S1S4 and F11 explanations, and will be in the report.
- **Audio read:** Nkululeko reads every audio file's duration, even with imported features. It costs time but changes no result, so it gets a BACKLOG entry only.

## Python ideas used

- **Functions as values.** `KNOWN_TRAPS` stores the functions `always` and `is_relative_path` themselves (no brackets), and `check_traps` calls them later with `trips(value)`. That keeps each rule's test next to its message.
- **Circular imports.** `validate.py` imports `known_traps.py`, and `known_traps.py` needs `Issue` from `validate.py`. If both imports were at the top of the files, Python would meet a half-loaded module. Importing `Issue` inside `check_traps` delays it until both modules are loaded.
- **`monkeypatch.setenv` / `delenv`** (pytest): change an environment variable for one test only, undone afterwards.
- **Environment of a child process.** `subprocess.Popen(..., env=child_env)` gives the child exactly that dictionary as its environment; the parent's stays unchanged.

## Design choices

- **Guard, don't patch.** Nkululeko's behaviour stays the same for its other users (CLAUDE.md §2). Upstream fixes are proposed separately (BACKLOG), only with your OK.
- **One table for traps,** so each rule is easy to find and to delete.
- **Threads forced to 1 unless the caller explicitly says otherwise** (your decision). A shell setting can't silently change a study, and every run records what it got.
- **`MODEL.n_jobs` is not written.** Measured: it made no difference for XGB (9.6 s vs 9.9 s wall time, the same CPU time).

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
python -m pytest tests/autostudy/test_known_traps.py tests/autostudy/test_runner.py -m "not slow" -v
```

- `-m "not slow"` skips the one real Nkululeko run.
- Expected: `8 passed` for the traps, and `17 passed, 1 deselected` for the runner.

See a trap reported:

```bash
printf '[EXP]\nbalancing = True\nsave_test = preds/x.csv\n' > /tmp/trap.ini
python -c "
import configparser
from nkululeko.autostudy.validate import load_key_schema, validate_ini
cfg = configparser.ConfigParser(); cfg.read('/tmp/trap.ini')
for issue in validate_ini(cfg, load_key_schema()): print(issue)
"
```

- `printf` writes a three-line INI.
- Expected: two lines, `[EXP] balancing: EXP.balancing crashes Nkululeko ...` and `[EXP] save_test: save_test is written relative to ...`.

The whole autostudy suite:

```bash
python -m pytest tests/autostudy/
```

Expected: `264 passed`.

## What the tests check

- **Traps:**
  - `EXP.balancing` with `True`, `smote` or `False` → the balancing error;
  - a relative `save_test` → its error; an absolute one, or an INI without the keys → nothing;
  - `validate_ini` includes the traps;
  - every key in `KNOWN_TRAPS` is a real Nkululeko key, so a typo can't make a rule silently dead.
- **Compiler:**
  - all compiled INIs still pass `validate_ini`, now including the traps;
  - DementiaNet's seed 0 and seed 1 search INIs both have `no_reuse = True` and different names;
  - every compiled INI has `no_reuse = True`;
  - the golden files changed by exactly the two new lines.
- **Runner** (the fake Nkululeko prints the variables it got):
  - no env → 1, 1, 1;
  - `MKL_NUM_THREADS=2` inherited from the environment → still 1, 1, 1;
  - an explicit env with `OMP_NUM_THREADS=4` → 4, 1, 1;
  - a timeout still records the threads.
- **Manifest:** `Attempt.threads` round-trips through `attempts.jsonl`.
- **Not tested:** thread counts of a real run. They were measured by hand (table in the design).

## Open questions

1. **The DementiaNet before/after measurement** is still to do once its audio is here (Decision 1).
2. **Upstream fixes** for problems 1, 2, 3 and 5 are listed in `BACKLOG.md`; none is opened without your OK.
