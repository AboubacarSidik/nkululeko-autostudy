# F6: the runner (`runner.py`)

## What it does, in plain words

The runner runs one compiled INI file with Nkululeko and reports what
happened. It starts `python -m nkululeko.nkululeko --config <ini>` as a
separate process, waits at most 300 seconds, and returns one of four
statuses:
- `ok`: finished, with metrics;
- `timeout`: killed after the time limit;
- `config_error`: Nkululeko stopped with its own error message;
- `crash`: anything else, such as an exception or running out of memory.

For `ok` runs it reads Nkululeko's predictions file and computes every
metric with F11's code, so all runs and all papers are scored the same
way. The loop (F5) calls it once per attempt and seed.

## Files

- `nkululeko/autostudy/runner.py`: `run_ini`, `RunResult`, `classify`, `read_predictions`, `parse_result`.
- `tests/autostudy/test_runner.py`: 14 tests, one of them a real Nkululeko run.
- `tests/autostudy/fake_nkululeko.py`: a stand-in for Nkululeko, used by the tests.
- `tests/autostudy/conftest.py`: registers the `slow` test marker.
- `docs/autostudy/BACKLOG.md`: a new entry about the two index layouts (below).

## How it works, function by function

### `run_ini(ini, timeout_s=300, positive=None, command=None, env=None)`

```python
process = subprocess.Popen(
    (command or NKULULEKO_COMMAND) + [str(ini)],
    cwd=ini.parent, stdout=log, stderr=subprocess.STDOUT,
    env=env, start_new_session=True,
)
try:
    returncode = process.wait(timeout=timeout_s)
except subprocess.TimeoutExpired:
    _kill_group(process)
```

- `subprocess.Popen` starts a program and returns at once; `process.wait(timeout=...)` then waits, but raises `TimeoutExpired` when the time is up.
- `stdout=log, stderr=subprocess.STDOUT` sends everything the program prints, including error messages, to one log file next to the INI (`<ini>.log`).
- `start_new_session=True` puts Nkululeko in its own **process group**. Nkululeko can start helper processes (feature extraction, model training threads). On a timeout, `_kill_group` uses `os.killpg(process.pid, signal.SIGKILL)` to stop the whole group, so no helper keeps running and using the GPU after the run is "over".
- `command` and `env` are for tests (a fake Nkululeko) and for the caller's choices, e.g. `CUDA_VISIBLE_DEVICES` to keep a GPU free for vLLM. The runner itself has no GPU logic.
- `positive` is the form's `data.positive_label`, needed for F1 and AUC.

After the run, `classify` decides the status; for `ok`, `parse_result` computes the metrics. The result is a `RunResult` with `status`, `metrics`, `preds_path`, `wall_s` (seconds, measured with `time.monotonic()`), `log_path` and `error` (a short reason when the status is not `ok`).

### `classify(returncode, log_text, preds_exist)`

| Situation | Status | `error` |
|---|---|---|
| exit code 0 and a predictions file | `ok` | – |
| "CUDA out of memory", `OutOfMemoryError` or `MemoryError` in the log | `crash` | `oom` |
| a line starting with `ERROR:` | `config_error` | that line |
| exit code 0 but no predictions file | `crash` | "Nkululeko finished but wrote no predictions file" |
| anything else | `crash` | the last line that looks like an exception, e.g. `KeyError: 'speaker'` |

Nkululeko's own errors go through `Util.error()`, which logs
`ERROR: <where>: <message>` and exits with code 1 (`nkululeko.py`). That's
how a configuration problem is told apart from a crash.

### Reading the results: `read_predictions` and `parse_result`

Nkululeko writes two files that the runner joins:
- **the `EXP.save_test` file:** one row per evaluated sample with `file`, `start`, `end`, `speaker`, the true label (column named after `DATA.target`) and `predictions`;
- **the class-probability file:** `<root>/<name>/results/run_0/pred_<target>_<model>.csv`, with one column per class (the probability of that class), plus `predicted` and `truth`.

The two files identify a sample by `(file, start, end)`, but not always
in the same layout (found with the real run; logged in `BACKLOG.md`).
Usually there are three columns; sometimes the probability file has one
column holding the tuple's text, e.g.
`('/a.wav', Timedelta('0 days 00:00:00'), Timedelta('0 days 00:00:03.2'))`.
`_with_key` turns both into the same key, with times converted by
`pd.to_timedelta`, so `0 days` and `0 days 00:00:00` compare equal. A
regular expression (`TUPLE_INDEX`) reads the tuple text.

`parse_result` then calls `stats.binary_metrics(truth, predictions,
scores, positive)`, where `scores` is the positive class's probability
column, and adds:
- `n_rows`;
- `n_speakers`;
- `collapse`: S7's warning, or `None`.

If there is no probability file, or more than one, `auc` is `None`; the
other metrics are unaffected.

## Python ideas used

- **`subprocess.Popen` vs. `subprocess.run`.** `run` waits until the program ends; `Popen` gives you the running process, so you can wait with a time limit and kill it.
- **Process groups and signals.** A signal is a message from the operating system to a process; `SIGKILL` ends it immediately. `os.killpg` sends a signal to every process in a group.
- **`time.monotonic()`** is a clock that never jumps (unlike the wall clock, which can be changed), which makes it right for measuring durations.
- **Regular expressions** (`re.compile`). `TUPLE_INDEX` describes the shape of the tuple text. Named groups like `(?P<file>...)` let `str.extract` return columns called `file`, `start` and `end`.
- **A fake program in the tests.** `fake_nkululeko.py` is a small script that behaves like Nkululeko in one chosen way (success, crash, timeout, ...). The runner can't tell the difference, so every branch of the runner is tested in a second or two, with no audio, torch or GPU.

## Design choices

- **The runner never retries.** Whether a crash deserves a second try is the loop's decision (F5): the plan allows retries only for technical failures, never because a score was low.
- **Metrics from files, not from Nkululeko's own report.** Every arm and paper is then scored by the same code (F11).
- **Kill the whole process group** on a timeout, not just the main process.
- **AUC is optional.** A missing probability file gives `auc = None`, never an error.

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
python -m pytest tests/autostudy/test_runner.py -v
```

Expected: `14 passed`, in about 40 seconds. The real Nkululeko run takes
about 15–25 seconds of that.

To skip the real run while working:

```bash
python -m pytest tests/autostudy/test_runner.py -m "not slow" -v
```

- `-m "not slow"` selects only the tests *not* marked `@pytest.mark.slow`. Expected: `13 passed, 1 deselected`.

Run a single INI yourself. This uses the test's own setup, so the
simplest way is to keep the test's files:

```bash
python -m pytest tests/autostudy/test_runner.py -k real --basetemp=/tmp/f6try
cat /tmp/f6try/test_real*/real.log | tail -5
cat /tmp/f6try/test_real*/preds/real.csv
```

- `-k real` runs only tests whose name contains "real".
- `--basetemp=/tmp/f6try` makes pytest keep its temporary files there.
- The log ends with `DONE`; the predictions file has two rows with a `predictions` column.

## What the tests check

- **`ok`:**
  - metrics from the fake's known predictions (acc 0.75, UAR 0.75, AUC 1.0, 4 rows, 3 speakers, no collapse);
  - the predictions path and the log file.
- **Probability file:**
  - missing → `auc` is `None`;
  - tuple-index layout → joined correctly (AUC 1.0);
  - no positive class → F1 and AUC are `None`.
- **Failures:** crash, config error, out of memory and "no predictions" each give the right status and reason.
- **Timeout:**
  - `status = timeout` after about 1 s;
  - a child process started by the fake is also killed.
- `classify` on its own, including the "last exception line" rule.
- The collapse warning appears when every prediction is one class.
- **Real Nkululeko** (`slow`): 8 shipped audio files, imported random features, XGB, no GPU, one thread. Status `ok`, 2 test rows and 2 speakers, and the probability file is found (AUC computed).
- **Not tested yet:** GPU runs, and very large prediction files.

## Open questions

1. **When Nkululeko uses the tuple-index layout** is not fully pinned down. It was seen when the data had no `gender` column. The runner handles both layouts either way; a small upstream fix is noted in `BACKLOG.md`.
