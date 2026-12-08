# Design F6/F8: runner and manifest (`runner.py`, `manifest.py`)

Status: design for review (8 December 2026). No code yet.

## What and why

**F6** runs one compiled INI with Nkululeko in a subprocess with a hard
300-second timeout. It sorts the outcome into `ok`, `timeout`, `crash` or
`config_error`, and computes every metric from the prediction file with
F11, so every arm and paper is scored by the same code.

**F8** keeps the audit trail:
- `manifest.json`: versions, hashes, seeds, LLM settings, test-access counter;
- `attempts.jsonl`: one line per search attempt;
- `final.jsonl`: final and null runs.

The test lock (S3) is enforced here at run time, not only in the
compiler: a run whose INI references the test file is refused unless the
lock was released, and every such run is counted.

## Already in Nkululeko?

- **No timeout or budget code anywhere.** Searching `nkululeko/` for
  `timeout`, `time_limit` and `max_time` finds nothing; `subprocess` is
  used only for SPTK and ffmpeg calls.
- **`nkululeko.bundle`** writes a `manifest.json` with versions for an
  exported model only. There is no per-experiment log of the
  configurations tried.
- **`EXP.save_test`** (`experiment.py:752`, `testing_predictor.py`) writes
  the evaluation rows with a `predictions` column. We reuse it.
- **Class probabilities** are written separately by
  `Reporter.print_probabilities` (`reporter.py:263`) to
  `results/run_0/pred_<target>_<model>.csv`. We read that file for AUC
  (see Decision 3).

## Files

- `nkululeko/autostudy/runner.py` (new).
- `nkululeko/autostudy/manifest.py` (new).
- `tests/autostudy/test_runner.py`, `tests/autostudy/test_manifest.py` (new).
- `tests/autostudy/fake_nkululeko.py` (new, test helper).
- `docs/autostudy/explained/F6-runner.md`, `F8-manifest.md` (new).

## `runner.py`: functions and classes

| Name | Inputs → output | What it does |
|---|---|---|
| `RunResult` (dataclass) | `status`, `metrics: dict`, `preds_path: Path \| None`, `wall_s: float`, `log_path: Path`, `error: str \| None` | As in §5.3, plus `error`: a short reason for non-`ok` runs (Decision 4). |
| `NKULULEKO_COMMAND` | list | `[sys.executable, "-m", "nkululeko.nkululeko", "--config"]`. |
| `run_ini(ini, timeout_s=300, command=None, env=None) -> RunResult` | INI path → result | Starts the command in its own process group (`start_new_session=True`), writes stdout and stderr to `<ini>.log`, and waits up to `timeout_s`. On timeout it kills the **whole group** (`os.killpg`), because Nkululeko may start worker processes. It then calls `classify` and, if `ok`, `parse_result`. `command` and `env` are only for tests and for choosing GPUs (Decision 5). |
| `classify(returncode, log_text, preds_exist) -> (status, error)` | → status | `0` and a predictions file → `ok`. A line starting `ERROR:` (Nkululeko's `util.error` raises and exits with 1; `nkululeko.py:158`) → `config_error`. `MemoryError` or `CUDA out of memory` → `crash` with error `oom`. Anything else → `crash`, with the last traceback line as `error`. |
| `result_dir(ini) -> Path` | INI → folder | `<EXP.root>/<EXP.name>/results/run_0/`, as Nkululeko builds it (`util.get_path`). |
| `read_predictions(ini) -> pd.DataFrame` | INI → table | Reads the `save_test` file: truth (`DATA.target`), `predictions` and `speaker`. Then joins the class-probability columns from `pred_<target>_*.csv` on the file index, if that file exists. |
| `parse_result(ini, positive_label) -> (metrics, preds_path)` | → metrics | `stats.binary_metrics(...)` plus `n_rows`, `n_speakers` and `collapse` (S7). |

Retries: the runner never retries. The loop (F5) decides, and the plan
allows retries for technical failures only.

About 170 lines of code.

## `manifest.py`: functions and classes

| Name | Inputs → output | What it does |
|---|---|---|
| `TestLockError(Exception)` | – | A test-referencing INI was about to run while the lock was closed, or the lock was released twice. |
| `Manifest` (dataclass) | the fields below | Saved as `manifest.json`. |
| `Manifest.create(out_dir, compiled, seeds) -> Manifest` | → manifest | Records:<ul><li>Nkululeko version and git commit (`git rev-parse HEAD` if available);</li><li>Python and package versions: numpy, pandas, scikit-learn, xgboost, torch, pydantic;</li><li>split hashes and the test-path hash;</li><li>SHA-256 of every INI;</li><li>seeds.</li></ul> |
| `Manifest.load(path)`, `.save()` | – | JSON round-trip, written atomically: a temporary file, then a rename. |
| `Manifest.add_llm_calls(calls)` | `list[LLMCall]` → – | Server address, model, revision hash and tokens. **Never an API key:** `LLMCall` has no field for one, and a test checks the saved file. |
| `Manifest.release_test_lock(n_final)` | count → – | Opens the lock once and records the expected number of test runs. A second call → `TestLockError`. |
| `Manifest.before_run(ini_text) -> None` | INI text → – | If the text references the test CSV: refuse if the lock is closed, otherwise increment `test_access`. Called by whoever runs an INI (the loop and the `final` command), before `run_ini`. |
| `Manifest.check_test_access() -> list[str]` | → problems | At the end: `test_access` must equal the expected count (final seeds plus null permutations). |
| `Attempt` (dataclass) | `id`, `time`, `form_hash`, `change`, `rationale`, `proposer`, `seeds`, `status`, `metrics` (validation only), `wall_s`, `ini_paths`, `log_paths` | One search attempt. It has **no field for test scores.** |
| `append_jsonl(path, record) -> None` | → – | Appends one JSON line and flushes it, so a crash loses at most the current line. |
| `read_attempts(path) -> list[Attempt]` | → list | For the loop and the report. |

About 190 lines of code.

## How the tests avoid audio and the GPU

1. **A fake Nkululeko for the runner tests.**
   - `tests/autostudy/fake_nkululeko.py` is a 30-line script passed as `command`. It reads one key, `[TEST] behave`, from the INI it is given and then:
     - sleeps (to test the timeout, with `timeout_s=1`);
     - raises an exception (crash);
     - prints `ERROR: ...` and exits with 1 (config_error);
     - prints `CUDA out of memory` (oom);
     - or writes a hand-made predictions file and probability file in the folder Nkululeko would use (ok).
   - Each test takes under 2 seconds. Nothing imports torch, and no audio exists.
2. **Parser tests on hand-written CSVs.** Small predictions and probability files in `tmp_path`, in the same column layout Nkululeko writes, with known metric values.
3. **One real integration test** (`@pytest.mark.slow`, about 30 s).
   - It runs the real `python -m nkululeko.nkululeko` on a 20-row synthetic feature table with `FEATS.type = ['import']`, so no audio features are computed.
   - The rows point at the audio files shipped in `data/test/audio`, so Nkululeko's file checks pass; the audio is never decoded.
   - Model: `xgb`. Environment: `CUDA_VISIBLE_DEVICES=""`, so it never touches a GPU.
   - It checks the real layout of the `save_test` and probability files, which protects the parser against Nkululeko changes.

   **Still to check when building:** that Nkululeko's CSV loader does not open the audio when features are imported. If it does, the test uses the 2–3 shortest files in `data/test/audio`.
4. **Timeout kill test.** The fake command starts a child process that sleeps. The test checks that after the timeout both the parent and the child are gone.
5. **Manifest tests:**
   - everything in `tmp_path`;
   - the package versions are monkeypatched, so the result does not depend on the machine;
   - the lock tests feed INI text directly.

## Tests (summary)

- **Runner:**
  - the four statuses;
  - the timeout kills the process group, and `wall_s` is close to the timeout;
  - the log file is written;
  - metrics from known predictions;
  - a missing probability file → `auc` is `None`, not an error;
  - the slow real-run test.
- **Manifest:**
  - a round-trip leaves the content unchanged;
  - `before_run`: a search INI passes; a test INI with the lock closed raises `TestLockError` and the counter stays 0; after `release_test_lock(20)`, 20 test INIs count to 20;
  - a second release raises;
  - `check_test_access` reports a mismatch;
  - no key-like text is in `manifest.json` after `add_llm_calls`;
  - `append_jsonl` and `read_attempts` round-trip;
  - `Attempt` has no test field (checked against its field names).

## Size and branches

About 360 lines of code, so two branches:
- **`feat/F6-runner`:** `runner.py` and the fake helper (about 170 lines). Depends on F11 for metrics.
- **`feat/F8-manifest`:** `manifest.py` (about 190 lines). Depends only on F3's `CompiledStudy`.

## Depends on

F11 (`binary_metrics`, `collapse_warning`) and F3b (`CompiledStudy`,
compiled INIs). F8's `add_llm_calls` uses the `LLMCall` type from F2a. F8
can be built first with `LLMCall` defined in `llm/backend.py` as part of
F2a, or with a plain dict until F2a lands (Decision 6).

## Decisions for abou

1. **Build order.** CLAUDE.md lists F6/F8 before F11, but the runner computes its metrics with F11. *Recommendation:* build F11 first. It's pure maths with no dependencies.
2. **What the 300 s cover.** *Recommendation:* training and evaluation of one INI, as the plan proposes. Feature extraction is warmed up separately (F3 Decision 1). Until the warm-up exists, extraction time counts too, and a timeout is logged as "inconclusive (budget)".
3. **Where AUC scores come from.** The `save_test` file has labels and predictions but no probabilities. These are written separately by `print_probabilities`. *Recommendation:* join that file on the file index, and set `auc = None` when it is missing. Don't change Nkululeko. An upstream option to put the probabilities into `save_test` could join PR-F.
4. **`RunResult.error`.** Not in §5.3. *Recommendation:* add it. Without it, a `crash` or `config_error` says nothing about why.
5. **GPU choice.** *Recommendation:* `run_ini` passes the parent environment through unchanged. The user or the loop sets `CUDA_VISIBLE_DEVICES`, e.g. to keep GPU 0 for vLLM (§5.5). No GPU logic in the runner.
6. **Where `LLMCall` lives.** *Recommendation:* in `llm/backend.py` (F2a). Until then, F8 stores LLM calls as plain dicts with a fixed key list: `server`, `model`, `revision`, `time`, `tokens_in`, `tokens_out`, `request_sha256`.
7. **Search vs. final records.** *Recommendation:* two files. `attempts.jsonl` holds search attempts only; `final.jsonl` holds final and null runs. The proposer reads `attempts.jsonl`, so by construction it can never see a test score.
8. **Positive class.** `binary_metrics` needs to know the positive class for F1 and AUC; see the F11 design, Decision 1.

## Changes during build: F6 (9 December 2026)

- **`run_ini(ini, timeout_s=300, positive=None, command=None, env=None)`.** The design passed the positive class only to `parse_result`; `run_ini` now takes it too, because it calls `parse_result`. Without it, F1 and AUC are `None` and the other metrics are unaffected. This extends the §5.3 signature with keyword arguments only.
- **The run starts in the INI's folder** (`cwd = ini.parent`). Compiled INIs use absolute paths, so this only matters for hand-written INIs with relative paths.
- **Nkululeko writes the sample index in two layouts** (found with the real run):
  - three columns `file,start,end`, with `start` written as `0 days`;
  - one unnamed column with the tuple's text, e.g. `('/a.wav', Timedelta('0 days 00:00:00'), Timedelta('0 days 00:00:03.2'))`. Seen in the probability file when the data has no `gender` column.

  `_with_key` turns both into the same key `(file, start, end)` with times as `Timedelta`, and the two files are joined on it. The fake Nkululeko writes both layouts, so both are tested without the real run. Logged in `BACKLOG.md` as a small Nkululeko inconsistency.
- **Nkululeko reads every audio file's duration, even with imported features.** So the integration test needs real audio. It uses all 8 files in `data/test/audio` (3 MB, shipped with Nkululeko), as the review allowed.
- **Thread limits in the integration test.** With default settings, the 12-second run used 8 minutes of CPU time (36 s wall clock) on the A100 server, because the libraries start many threads. The test sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1 (12 s wall clock, 8 s CPU). The runner itself passes the caller's environment unchanged (Decision 5).
- **`slow` marker.** It is registered in `tests/autostudy/conftest.py`, not in `pyproject.toml`, so Nkululeko's own settings stay untouched. CI still runs the test; `pytest -m "not slow"` skips it locally.

## Changes during build: F8 (9 December 2026)

- **How "uses the test set" is decided.** `Manifest.uses_test(ini_text)` is true when the INI text contains the study's test CSV path (`compiled.split_paths["test"]`, an absolute path). Compiled INIs always name it that way. The compiler's own text check (F3b, `check_test_lock`) is stricter for search INIs: it also refuses the bare name `test.csv` and the official test file name. The two checks together cover both directions: search INIs never name the test set, and every run that does name it is counted.
- **`before_run` saves the manifest at once** after counting. The count is then on disk before Nkululeko starts, so a crashed or killed run still counts as a use of the test set.
- **`check_test_access` also reports test runs without a released lock.** `before_run` makes this impossible, but a hand-edited manifest could contain it.
- **LLM calls.** As approved, they are plain dicts until F2a. `add_llm_calls` keeps only the seven listed keys (`LLM_CALL_KEYS`) and drops everything else, so a key that slipped into a call is never saved. It also accepts dataclasses (`dataclasses.asdict`), so F2a's `LLMCall` will work without changes here. The test passes a dict and a dataclass, both with an `api_key` field, and checks that the secret is not in `manifest.json`.
- **`append_jsonl` also calls `os.fsync`.** Flushing only empties Python's buffer, while `fsync` asks the operating system to write to disk. It accepts dicts (for `final.jsonl`) and dataclasses (for `attempts.jsonl`), and writes paths as text (`default=str`).
- **The test file imports `TestLockError` as `LockError`.** pytest tries to collect any imported class whose name starts with `Test` and warns that it can't. The class keeps the design's name.
- **The manifest is about 235 lines** (design estimate: 190), mostly docstrings.
