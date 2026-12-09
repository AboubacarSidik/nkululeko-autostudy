"""Tests for nkululeko/autostudy/runner.py (F6: run an INI with a time limit).

Most tests run a fake Nkululeko (fake_nkululeko.py): no audio, torch or GPU,
each under 2 seconds. One integration test runs the real Nkululeko on the
eight audio files shipped in data/test/audio, with imported features, XGB
and no GPU (about 12 seconds).
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nkululeko.autostudy.runner import (
    NKULULEKO_COMMAND,
    THREAD_VARS,
    RunResult,
    classify,
    parse_result,
    read_ini,
    run_ini,
)

REPO = Path(__file__).resolve().parents[2]
FAKE = [sys.executable, str(Path(__file__).parent / "fake_nkululeko.py"), "--config"]


def write_ini(folder: Path, behave: str) -> Path:
    """An INI with the keys the runner reads, plus [TEST] behave for the fake."""
    ini = folder / "ini" / f"{behave}.ini"
    ini.parent.mkdir(parents=True, exist_ok=True)
    ini.write_text(
        f"[EXP]\nroot = {folder / 'nkulu'}/\nname = {behave}\nruns = 1\n"
        f"save_test = {folder / 'preds' / behave}.csv\n"
        "[DATA]\ntarget = label\nlabels = ['a', 'b']\n"
        f"[TEST]\nbehave = {behave}\n"
    )
    return ini


# --- Statuses -----------------------------------------------------------------


def test_ok_run_gives_metrics(tmp_path):
    result = run_ini(
        write_ini(tmp_path, "ok"), timeout_s=30, positive="a", command=FAKE
    )
    assert result.status == "ok" and result.error is None
    # truth a a b b, predictions a b b b: recall a = 1/2, recall b = 1
    assert result.metrics["acc"] == 0.75
    assert result.metrics["uar"] == 0.75
    assert result.metrics["auc"] == 1.0  # every "a" scores above every "b"
    assert result.metrics["n_rows"] == 4 and result.metrics["n_speakers"] == 3
    assert result.metrics["collapse"] is None
    assert result.preds_path == tmp_path / "preds" / "ok.csv"
    assert result.log_path.read_text().startswith("DEBUG: fake: starting")


def test_missing_probabilities_leave_auc_empty(tmp_path):
    ini = write_ini(tmp_path, "ok_no_probas")
    result = run_ini(ini, timeout_s=30, positive="a", command=FAKE)
    assert result.status == "ok"
    assert result.metrics["auc"] is None
    assert result.metrics["uar"] == 0.75


def test_probabilities_with_a_tuple_index_are_joined(tmp_path):
    """Nkululeko sometimes writes (file, start, end) as one column of text."""
    ini = write_ini(tmp_path, "ok_tuple_index")
    result = run_ini(ini, timeout_s=30, positive="a", command=FAKE)
    assert result.metrics["auc"] == 1.0


def test_without_positive_f1_and_auc_are_empty(tmp_path):
    result = run_ini(write_ini(tmp_path, "ok"), timeout_s=30, command=FAKE)
    assert result.metrics["f1"] is None and result.metrics["auc"] is None


@pytest.mark.parametrize(
    "behave, status, error",
    [
        ("crash", "crash", "ValueError: something went wrong inside"),
        (
            "config_error",
            "config_error",
            "ERROR: modelrunner: unknown model type: svmm",
        ),
        ("oom", "crash", "oom"),
        ("no_preds", "crash", "Nkululeko finished but wrote no predictions file"),
    ],
)
def test_failed_runs_are_classified(tmp_path, behave, status, error):
    result = run_ini(write_ini(tmp_path, behave), timeout_s=30, command=FAKE)
    assert (result.status, result.error) == (status, error)
    assert result.metrics == {} and result.preds_path is None


def test_timeout_stops_the_run(tmp_path):
    start = time.monotonic()
    result = run_ini(write_ini(tmp_path, "sleep"), timeout_s=1, command=FAKE)
    assert result.status == "timeout"
    assert result.error == "no result within 1 s"
    assert 1 <= result.wall_s < 10
    assert time.monotonic() - start < 10


def process_alive(pid: int) -> bool:
    """True if a process with this PID still runs (and is not a zombie)."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return False
    return "State:\tZ" not in status


def test_timeout_kills_child_processes_too(tmp_path):
    ini = write_ini(tmp_path, "child_sleep")
    result = run_ini(ini, timeout_s=2, command=FAKE)
    assert result.status == "timeout"
    child = int((ini.parent / "child.pid").read_text())
    for _ in range(50):  # the kill is immediate; allow a moment for cleanup
        if not process_alive(child):
            break
        time.sleep(0.1)
    assert not process_alive(child)


# --- Thread settings (F6x) ------------------------------------------------------


def child_threads(log_path: Path) -> dict:
    """The thread variables the fake Nkululeko printed."""
    lines = log_path.read_text().splitlines()
    return dict(
        line.split("=", 1) for line in lines if line.split("=")[0] in THREAD_VARS
    )


ONES = {name: "1" for name in THREAD_VARS}


def test_without_env_the_child_gets_one_thread(tmp_path, monkeypatch):
    for name in THREAD_VARS:
        monkeypatch.delenv(name, raising=False)
    result = run_ini(write_ini(tmp_path, "print_env"), timeout_s=30, command=FAKE)
    assert result.status == "ok"
    assert child_threads(result.log_path) == ONES == result.threads


def test_inherited_values_do_not_count(tmp_path, monkeypatch):
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    result = run_ini(write_ini(tmp_path, "print_env"), timeout_s=30, command=FAKE)
    assert child_threads(result.log_path) == ONES == result.threads


def test_an_explicit_env_wins(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in THREAD_VARS}
    env["OMP_NUM_THREADS"] = "4"
    ini = write_ini(tmp_path, "print_env")
    result = run_ini(ini, timeout_s=30, command=FAKE, env=env)
    expected = {**ONES, "OMP_NUM_THREADS": "4"}
    assert child_threads(result.log_path) == expected == result.threads


def test_a_timeout_still_records_the_threads(tmp_path):
    result = run_ini(write_ini(tmp_path, "sleep_env"), timeout_s=1, command=FAKE)
    assert result.status == "timeout"
    assert result.threads == ONES


# --- Classification on its own -------------------------------------------------


def test_classify():
    assert classify(0, "", True) == ("ok", None)
    assert classify(1, "x\nERROR: a: b\n", False) == ("config_error", "ERROR: a: b")
    assert classify(1, "MemoryError\n", False) == ("crash", "oom")
    trace = "Traceback\n  File x\nKeyError: 'speaker'\nsome cleanup line\n"
    assert classify(1, trace, False) == ("crash", "KeyError: 'speaker'")
    assert classify(-9, "", False) == ("crash", "no output")


def test_default_command_is_nkululeko():
    assert NKULULEKO_COMMAND[1:] == ["-m", "nkululeko.nkululeko", "--config"]


def test_collapse_is_reported(tmp_path):
    ini = write_ini(tmp_path, "ok")
    run_ini(ini, timeout_s=30, command=FAKE)
    preds = tmp_path / "preds" / "ok.csv"
    table = pd.read_csv(preds)
    table["predictions"] = "b"
    table.to_csv(preds, index=False)
    metrics = parse_result(read_ini(ini), ini, positive="a")
    assert "100% of 4 predictions are 'b'" in metrics["collapse"]


# --- The real Nkululeko ----------------------------------------------------------


@pytest.mark.slow
def test_real_nkululeko_run_on_shipped_test_audio(tmp_path):
    """End to end: the real Nkululeko, imported features, XGB, no GPU.

    Nkululeko reads each audio file's duration even with imported features,
    so the rows point at the 8 short files in data/test/audio (3 MB).
    """
    audio = REPO / "data" / "test" / "audio"
    files = sorted(p.name for p in audio.glob("*.wav"))
    rows = pd.DataFrame(
        {
            "file": files,
            "label": ["a" if i % 2 == 0 else "b" for i in range(len(files))],
            "speaker": [f"p{i}" for i in range(len(files))],
        }
    )
    rows.iloc[:6].to_csv(tmp_path / "train.csv", index=False)
    rows.iloc[6:].to_csv(tmp_path / "test.csv", index=False)
    rng = np.random.default_rng(0)
    feats = pd.DataFrame(
        {"file": [str(audio / f) for f in files], "f1": rng.normal(size=len(files))}
    )
    feats.to_csv(tmp_path / "feats.csv", index=False)
    lines = [
        "[EXP]",
        f"root = {tmp_path / 'nkulu'}/",
        "name = real",
        "runs = 1",
        f"save_test = {tmp_path / 'preds' / 'real.csv'}",
        "sample_selection = train",
        "[DATA]",
        "databases = ['train', 'test']",
    ]
    for db, strategy in (("train", "train"), ("test", "test")):
        lines += [
            f"{db} = {tmp_path / db}.csv",
            f"{db}.type = csv",
            f"{db}.absolute_path = False",
            f"{db}.audio_path = {audio}/",
            f"{db}.split_strategy = {strategy}",
        ]
    lines += [
        "target = label",
        "labels = ['a', 'b']",
        "[FEATS]",
        "type = ['import']",
        f"import_file = ['{tmp_path / 'feats.csv'}']",
        "[MODEL]",
        "type = xgb",
    ]
    ini = tmp_path / "real.ini"
    ini.write_text("\n".join(lines) + "\n")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    result = run_ini(ini, timeout_s=240, positive="a", env=env)
    assert result.status == "ok", result.log_path.read_text()[-2000:]
    assert result.metrics["n_rows"] == 2 and result.metrics["n_speakers"] == 2
    assert result.metrics["auc"] is not None  # the probability file was found
    assert isinstance(result, RunResult)
