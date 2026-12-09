"""Run one compiled INI with Nkululeko, with a hard time limit (F6).

``run_ini`` starts ``python -m nkululeko.nkululeko --config <ini>`` in a
subprocess and waits at most ``timeout_s`` seconds (300 by default). The
outcome is one of four statuses:

- ``ok``: Nkululeko finished and wrote its predictions file;
- ``timeout``: the time limit was reached and the run was killed;
- ``config_error``: Nkululeko stopped with one of its own error messages;
- ``crash``: anything else, e.g. a Python exception or running out of memory.

For ``ok`` runs the metrics are computed from the predictions file with
``stats.py`` (F11), so every run is scored by the same code. The runner never
retries and has no GPU logic: the caller decides both.
"""

import configparser
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nkululeko.autostudy.stats import binary_metrics, collapse_warning
from nkululeko.autostudy.validate_values import parse_literal

NKULULEKO_COMMAND = [sys.executable, "-m", "nkululeko.nkululeko", "--config"]

# Columns that join Nkululeko's predictions file and its probabilities file.
INDEX_COLUMNS = ["file", "start", "end"]

# Log text that means the run ran out of memory (CPU or GPU).
OOM_SIGNS = ("CUDA out of memory", "OutOfMemoryError", "MemoryError")

# Thread settings of the numeric libraries. Left alone, one small XGB run
# started 145 threads and used 312 s of CPU time for 20 s of wall time;
# with these at 1: 4 threads, 9 s of CPU time (design F6x).
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@dataclass
class RunResult:
    """The outcome of one run (plan §5.3, plus ``error``)."""

    status: str  # ok, timeout, crash or config_error
    metrics: dict = field(default_factory=dict)
    preds_path: Path | None = None
    wall_s: float = 0.0
    log_path: Path | None = None
    error: str | None = None  # a short reason when status is not ok
    threads: dict[str, str] = field(default_factory=dict)  # THREAD_VARS the run got


def thread_env(env: dict | None) -> dict:
    """The environment for a run, with the THREAD_VARS settled.

    env None: a copy of this process's environment with every THREAD_VARS
    entry set to "1", whatever this process inherited. env given: a copy of
    it, where the caller's own THREAD_VARS values win and only missing ones
    are set to "1".
    """
    if env is None:
        child = dict(os.environ)
        child.update({name: "1" for name in THREAD_VARS})
        return child
    child = dict(env)
    for name in THREAD_VARS:
        child.setdefault(name, "1")
    return child


def read_ini(ini: Path) -> configparser.ConfigParser:
    """Read an INI file."""
    cfg = configparser.ConfigParser()
    cfg.read(ini)
    return cfg


def predictions_path(cfg: configparser.ConfigParser, ini: Path) -> Path:
    """Where Nkululeko writes the predictions (EXP.save_test).

    Nkululeko writes the file relative to the folder it runs in; the runner
    runs it in the INI's folder. Compiled INIs use absolute paths anyway.
    """
    return (Path(ini).parent / cfg["EXP"]["save_test"]).resolve()


def result_dir(cfg: configparser.ConfigParser, ini: Path) -> Path:
    """Nkululeko's results folder for run 0: <root>/<name>/results/run_0/."""
    root = Path(ini).parent / cfg["EXP"]["root"]
    return (root / cfg["EXP"]["name"] / "results" / "run_0").resolve()


def _last_error_line(log_text: str) -> str:
    """The last line that looks like an exception, or the last non-empty line."""
    lines = [line.strip() for line in log_text.splitlines() if line.strip()]
    for line in reversed(lines):
        name = line.split(":", 1)[0]
        if name.endswith(("Error", "Exception")) or name == "KeyboardInterrupt":
            return line
    return lines[-1] if lines else "no output"


def classify(
    returncode: int, log_text: str, preds_exist: bool
) -> tuple[str, str | None]:
    """Sort a finished run into ok, config_error or crash, with a reason."""
    if returncode == 0 and preds_exist:
        return "ok", None
    if any(sign in log_text for sign in OOM_SIGNS):
        return "crash", "oom"
    # Nkululeko's Util.error() logs "ERROR: <caller>: <message>" and exits 1.
    errors = [line for line in log_text.splitlines() if line.startswith("ERROR:")]
    if errors:
        return "config_error", errors[-1]
    if returncode == 0:
        return "crash", "Nkululeko finished but wrote no predictions file"
    return "crash", _last_error_line(log_text)


# How Nkululeko sometimes writes its (file, start, end) index: as one column
# holding the tuple's text, e.g. "('/a.wav', Timedelta('0 days 00:00:00'),
# Timedelta('0 days 00:00:03'))". Seen when the data has no gender column.
TUPLE_INDEX = re.compile(
    r"""^\((['"])(?P<file>.*)\1, Timedelta\('(?P<start>[^']*)'\), """
    r"""Timedelta\('(?P<end>[^']*)'\)\)$"""
)


def _with_key(table: pd.DataFrame) -> pd.DataFrame:
    """Add a column "key" = (file, start, end), with times as Timedelta.

    Nkululeko writes the same sample index in different ways: three columns
    file, start, end ("0 days" or "0 days 00:00:00"), or one column with the
    tuple's text. Both become the same key, so the two files can be joined.
    """
    table = table.copy()
    if all(column in table.columns for column in INDEX_COLUMNS):
        parts = table[INDEX_COLUMNS].astype(str)
    else:
        parts = table.iloc[:, 0].astype(str).str.extract(TUPLE_INDEX)
        parts = parts[["file", "start", "end"]]
    table["key"] = list(
        zip(
            parts["file"],
            pd.to_timedelta(parts["start"]),
            pd.to_timedelta(parts["end"]),
        )
    )
    return table


def _probabilities(cfg: configparser.ConfigParser, ini: Path) -> pd.DataFrame | None:
    """Nkululeko's class-probability file (pred_<target>_*.csv), if there is one."""
    target = cfg["DATA"]["target"]
    found = sorted(result_dir(cfg, ini).glob(f"pred_{target}_*.csv"))
    if len(found) != 1:
        return None  # none, or more than one: AUC is then left out
    return _with_key(pd.read_csv(found[0], dtype={"predicted": str, "truth": str}))


def read_predictions(cfg: configparser.ConfigParser, ini: Path) -> pd.DataFrame:
    """One row per evaluated sample: truth, predictions, speaker, class scores.

    Reads the EXP.save_test file and joins the class-probability columns
    from Nkululeko's probability file on (file, start, end), if it exists.
    """
    target = cfg["DATA"]["target"]
    preds = pd.read_csv(predictions_path(cfg, ini), dtype={target: str})
    table = _with_key(preds.rename(columns={target: "truth"}))
    table["predictions"] = table["predictions"].astype(str)
    probas = _probabilities(cfg, ini)
    labels = parse_literal(cfg["DATA"].get("labels", "[]")) or []
    if probas is not None:
        class_columns = [label for label in labels if label in probas.columns]
        scores = probas[["key"] + class_columns].rename(
            columns={label: f"score_{label}" for label in class_columns}
        )
        table = table.merge(scores, on="key", how="left")
    return table.drop(columns="key")


def parse_result(
    cfg: configparser.ConfigParser, ini: Path, positive: str | None = None
) -> dict:
    """The metrics of one finished run, computed with stats.binary_metrics."""
    table = read_predictions(cfg, ini)
    score_column = f"score_{positive}"
    scores = table[score_column] if score_column in table.columns else None
    metrics = binary_metrics(table["truth"], table["predictions"], scores, positive)
    labels = parse_literal(cfg["DATA"].get("labels", "[]")) or []
    metrics["n_rows"] = len(table)
    metrics["n_speakers"] = int(table["speaker"].nunique())
    metrics["collapse"] = collapse_warning(table["predictions"], labels)
    return metrics


def _kill_group(process: subprocess.Popen) -> None:
    """Kill the process and every process it started (its process group)."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # already gone
    process.wait()


def run_ini(
    ini: Path,
    timeout_s: int = 300,
    positive: str | None = None,
    command: list[str] | None = None,
    env: dict | None = None,
) -> RunResult:
    """Run one INI with Nkululeko and return its status and metrics.

    Args:
        ini: the INI file to run.
        timeout_s: hard time limit in seconds; the run is killed after it.
        positive: the positive class (form data.positive_label), for F1 and AUC.
        command: the program to start, with the INI path added at the end.
            Default: python -m nkululeko.nkululeko --config. Tests pass a fake.
        env: the environment for the run, e.g. to choose GPUs with
            CUDA_VISIBLE_DEVICES. Default: this process's environment. Either
            way, thread_env settles the thread settings (see there).
    """
    ini = Path(ini).resolve()
    cfg = read_ini(ini)
    log_path = ini.with_suffix(".log")
    preds = predictions_path(cfg, ini)
    preds.parent.mkdir(parents=True, exist_ok=True)
    child_env = thread_env(env)
    threads = {name: child_env[name] for name in THREAD_VARS}
    start = time.monotonic()
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            (command or NKULULEKO_COMMAND) + [str(ini)],
            cwd=ini.parent,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=child_env,
            start_new_session=True,  # its own process group, so we can kill it all
        )
        try:
            returncode = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_group(process)
            wall_s = time.monotonic() - start
            reason = f"no result within {timeout_s} s"
            return RunResult("timeout", {}, None, wall_s, log_path, reason, threads)
    wall_s = time.monotonic() - start
    log_text = log_path.read_text(errors="replace")
    status, error = classify(returncode, log_text, preds.exists())
    if status != "ok":
        return RunResult(status, {}, None, wall_s, log_path, error, threads)
    metrics = parse_result(cfg, ini, positive)
    return RunResult("ok", metrics, preds, wall_s, log_path, None, threads)
