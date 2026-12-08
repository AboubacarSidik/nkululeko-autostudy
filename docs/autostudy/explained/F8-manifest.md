# F8: the manifest, attempt log and test lock (`manifest.py`)

## What it does, in plain words

A study produces three record files:
- **`manifest.json`:** what is needed to rerun and check the study. That means the software versions, a fingerprint (SHA-256 hash) of every split file and INI, the seeds, the LLM calls (never an API key), and the **test lock**.
- **`attempts.jsonl`:** one line per search attempt, with validation scores only.
- **`final.jsonl`:** one line per final or null run.

The test lock (safeguard S3) makes sure the test set is used only at the
end, and that every use is counted. Before any INI runs, `before_run`
checks it:
- If the INI names the test file while the lock is closed, it refuses.
- If the lock is open, it counts the run.

At the end, `check_test_access` compares that count with the number of
final and null runs that were planned.

## Files

- `nkululeko/autostudy/manifest.py`: `Manifest`, `TestLockError`, `Attempt`, `append_jsonl`, `read_attempts`, and two helpers that read versions.
- `tests/autostudy/test_manifest.py`: 11 tests.

## How it works, function by function

### `Manifest` and `Manifest.create(out_dir, compiled, seeds)`

`Manifest` is a dataclass with one field per entry of `manifest.json`.
`create` fills it from a compiled study (`CompiledStudy`, F3b):

```python
manifest = cls(
    path=Path(out_dir) / MANIFEST_FILE,
    created=now(),
    nkululeko_version=version("nkululeko"),
    nkululeko_commit=nkululeko_commit(),
    python=platform.python_version(),
    packages=package_versions(),
    seeds=list(seeds),
    split_hashes=dict(compiled.split_hashes),
    test_path=str(compiled.split_paths["test"]),
    test_path_hash=compiled.test_path_hash,
)
manifest.add_inis(compiled.ini_paths)
```

- `version("nkululeko")` comes from `importlib.metadata`: it reads the version of an installed package (here 1.14.13).
- `nkululeko_commit()` runs `git rev-parse HEAD` in Nkululeko's folder and returns the commit, or `None` if it is not a git checkout. Our fork changes the code without changing the version number, so the commit is the precise record.
- `package_versions()` records numpy, pandas, scikit-learn, xgboost, torch and pydantic: the packages whose versions can change a result. A missing one is `None`.
- `add_inis` stores each INI's SHA-256 under its file name. It can be called again later, e.g. for the final INIs compiled after the search.

### `save()` and `load(path)`

```python
tmp = self.path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
os.replace(tmp, self.path)
```

`save` writes the JSON to a temporary file and then renames it.
`os.replace` swaps the file in one step, so a crash during writing leaves
the old manifest, never half a file. `load` reads the JSON back into a
`Manifest`.

### The test lock

```python
def before_run(self, ini_text: str) -> None:
    if not self.uses_test(ini_text):
        return
    if not self.test_lock_released:
        raise TestLockError("this INI uses the test set, but the test lock is closed (S3)")
    self.test_access += 1
    self.save()
```

- `uses_test` is true when the INI text contains the study's test CSV path. Compiled final and null INIs name it; search INIs never do. The compiler checks that, F3b.
- `release_test_lock(expected_runs)` opens the lock and records how many test runs are planned (e.g. 20 final + 10 null = 30). A second release raises `TestLockError`: the lock opens once per study.
- `before_run` saves the count **before** the run starts, so a run that crashes still counts as a use of the test set.
- `check_test_access()` returns a list of problems, empty when all is well. Example: `"2 runs used the test set, but 30 were expected (S3)"`. The report (F7) will print it.

### `add_llm_calls(calls)`

```python
LLM_CALL_KEYS = ("server", "model", "revision", "time",
                 "tokens_in", "tokens_out", "request_sha256")
...
self.llm_calls.append({key: data.get(key) for key in LLM_CALL_KEYS})
```

Only these seven fields are kept, and everything else is dropped. So even
if an API key ended up in a call record by mistake, it would never be
written to the manifest (CLAUDE.md §2).

### `Attempt`, `append_jsonl` and `read_attempts`

- `Attempt` is one search attempt: the change tried, its rationale, the proposer, seeds, status, validation metrics, time taken, and the INI and log paths. It has **no field for a test score**, and a test checks the field names. The proposer (F5) reads only `attempts.jsonl`, so it can never see a test result.
- `append_jsonl(path, record)` adds one line of JSON to a file. It flushes the line and calls `os.fsync`, so a crash loses at most the line being written.
- `read_attempts(path)` reads them back as `Attempt` objects, or returns an empty list if the file doesn't exist yet.

## Python ideas used

- **JSON Lines (`.jsonl`).** One JSON object per line. Appending is cheap and safe: each line stands alone, so a crash can't damage earlier lines.
- **`@dataclass`, `field(default_factory=dict)`.** A dataclass writes `__init__` and `__eq__` for you. A mutable default (a dict or list) must use `default_factory`, so each object gets its own new dict instead of all sharing one.
- **`@classmethod`.** A method called on the class, not on an object: `Manifest.load(path)` builds and returns a new `Manifest`. It is a common way to write alternative constructors.
- **`dataclasses.asdict` and `fields`.** `asdict` turns a dataclass into a dict. `fields` lists a dataclass's fields; the test uses it to check that `Attempt` has no test field.
- **`os.replace` and `os.fsync`.** An atomic rename, and "write this file to disk now".
- **`monkeypatch`** (pytest). It replaces a function for one test only. The tests swap the version helpers for fixed answers, so the result doesn't depend on what is installed.

## Design choices

- **The lock is checked on the INI text,** the thing that actually runs, not on a flag that a caller might forget to set.
- **The count is saved before the run, not after.** A crash cannot hide a use of the test set.
- **An allow-list for LLM fields, not a block-list.** A block-list (e.g. "drop `api_key`") misses keys under other names; an allow-list can't.
- **No test field in `Attempt`.** The search can only learn from validation scores, by construction.

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
python -m pytest tests/autostudy/test_manifest.py -v
```

Expected: `11 passed`.

To see the lock work by hand:

```bash
python -c "
from pathlib import Path
from nkululeko.autostudy.form import load_form
from nkululeko.autostudy.registry import load_registry
from nkululeko.autostudy.compiler import compile_study
from nkululeko.autostudy.manifest import Manifest, TestLockError
out = Path('/tmp/try_f8')
form, reg = load_form('examples/autostudy/dementianet_form.yaml'), load_registry()
search = compile_study(form, reg, out, 'search', [0])
final = compile_study(form, reg, out, 'final', [0])
m = Manifest.create(out, search, [0])
m.before_run(search.ini_paths[0].read_text()); print('search INI: allowed')
try:
    m.before_run(final.ini_paths[0].read_text())
except TestLockError as e:
    print('final INI before release:', e)
m.release_test_lock(1)
m.before_run(final.ini_paths[0].read_text())
print('test_access =', m.test_access, m.check_test_access())
"
cat /tmp/try_f8/manifest.json
```

- The first `before_run` passes silently: a search INI does not name the test file.
- The second raises `TestLockError`: the lock is still closed.
- After `release_test_lock(1)`, the final INI is counted: `test_access = 1 []`.
- `manifest.json` shows the versions, the hashes and `"test_access": 1`.

## What the tests check

- **`create`:** it records the (mocked) versions and commit, the split hashes, the test hash, the seeds, and every search and final INI by name. The lock starts closed with 0 uses.
- **`save` / `load`:** a round trip returns an equal manifest and leaves no temporary file.
- **`before_run`:**
  - search INIs pass and are not counted;
  - a final INI with the lock closed raises, and the count stays 0;
  - after release, 20 runs count to 20, `check_test_access` is clean, and the count is already on disk.
- **The lock** releases only once.
- **A mismatch** (2 runs, 30 expected) is reported with both numbers.
- **LLM calls:** a dict and a dataclass, each carrying a fake API key. The key is not in `manifest.json`, and only the allowed fields are kept.
- **Attempts:** three attempts round-trip through `attempts.jsonl`; a dict with a `Path` is written as text.
- **`Attempt`** has no field with "test" in its name.
- **Not tested yet:** the loop and the `final` command calling `before_run` (F5, F7).

## Open questions

1. **Who calls `release_test_lock`?** The plan says the `final` command (F7). It needs the expected count, which is final seeds + null permutations, e.g. 20 + 10.
