"""A stand-in for `python -m nkululeko.nkululeko`, used by test_runner.py.

It reads the INI given as the last argument and does what `[TEST] behave`
says, without audio, torch or a GPU:

- ok: write a predictions file and a probability file where Nkululeko would;
- ok_no_probas: write only the predictions file;
- ok_tuple_index: like ok, but the probability file has its index as one
  column of tuple text, as Nkululeko writes it when the data has no gender
  column;
- no_preds: exit 0 without writing anything;
- sleep: sleep for a long time (to test the timeout);
- child_sleep: start a child process that sleeps, write its PID, then sleep;
- crash: raise a Python exception;
- config_error: print a Nkululeko-style error line and exit 1;
- oom: print an out-of-memory error and exit 1;
- print_env: print the thread variables it got, then act like ok;
- sleep_env: print the thread variables it got, then sleep;
- warmup: act like a feature warm-up run (cache.py): write the store table
  pool_<type>_all.csv for every pool file, and a predictions file;
- warmup_drop_row: as warmup, but the table misses the last pool file.

The warm-up INI has no [TEST] section, so for it the behaviour comes from
the environment variable FAKE_NKULULEKO_BEHAVE.
"""

import ast
import configparser
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

# Four samples: truth a, a, b, b; predictions a, b, b, b; speakers s1, s1, s2, s3.
ROWS = {
    "file": ["/x/1.wav", "/x/2.wav", "/x/3.wav", "/x/4.wav"],
    "start": ["0 days"] * 4,
    "end": ["0 days 00:00:01"] * 4,
    "speaker": ["s1", "s1", "s2", "s3"],
    "label": ["a", "a", "b", "b"],
    "predictions": ["a", "b", "b", "b"],
}
SCORES_A = [0.9, 0.4, 0.3, 0.1]


def write_outputs(
    cfg: configparser.ConfigParser, ini: Path, probas: bool, tuple_index: bool = False
) -> None:
    """Write the files Nkululeko would write, in its column layouts."""
    preds_path = ini.parent / cfg["EXP"]["save_test"]
    pd.DataFrame(ROWS).to_csv(preds_path, index=False)
    if not probas:
        return
    results = Path(cfg["EXP"]["root"]) / cfg["EXP"]["name"] / "results" / "run_0"
    results.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        {
            "file": ROWS["file"],
            "start": ROWS["start"],
            "end": ROWS["end"],
            "a": SCORES_A,
            "b": [1 - s for s in SCORES_A],
            "predicted": ROWS["predictions"],
            "truth": ROWS["label"],
        }
    )
    if tuple_index:
        keys = [
            f"('{f}', Timedelta('0 days 00:00:00'), Timedelta('0 days 00:00:01'))"
            for f in ROWS["file"]
        ]
        table = table.drop(columns=["file", "start", "end"])
        table.insert(0, "", keys)
    table.to_csv(results / "pred_label_xgb_import.csv", index=False)


def write_warmup_outputs(
    cfg: configparser.ConfigParser, ini: Path, drop_row: bool
) -> None:
    """Write a warm-up's store table and predictions, in Nkululeko's layout."""
    pool = pd.read_csv(cfg["DATA"]["pool"])
    if drop_row:
        pool = pool.iloc[:-1]
    audio = cfg["DATA"]["pool.audio_path"]
    feature_type = ast.literal_eval(cfg["FEATS"]["type"])[0]
    store = Path(cfg["EXP"]["root"]) / cfg["EXP"]["name"] / "store"
    store.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        {
            "file": [os.path.join(audio, file) for file in pool["file"]],
            "start": "0 days",
            "end": "0 days 00:00:01",
            "f1": [float(i) for i in range(len(pool))],
        }
    )
    table.to_csv(store / f"pool_{feature_type}_all.csv", index=False)
    probe = pd.read_csv(cfg["DATA"]["probe"])
    preds = pd.DataFrame(
        {
            "file": [os.path.join(audio, file) for file in probe["file"]],
            "start": "0 days",
            "end": "0 days 00:00:01",
            "speaker": probe["speaker"],
            "warmup_label": probe["warmup_label"],
            "predictions": probe["warmup_label"],
        }
    )
    preds.to_csv(ini.parent / cfg["EXP"]["save_test"], index=False)


def main() -> None:
    """Act as told by [TEST] behave (or FAKE_NKULULEKO_BEHAVE)."""
    ini = Path(sys.argv[-1])
    cfg = configparser.ConfigParser()
    cfg.read(ini)
    if cfg.has_section("TEST"):
        behave = cfg["TEST"]["behave"]
    else:
        behave = os.environ["FAKE_NKULULEKO_BEHAVE"]
    print("DEBUG: fake: starting", flush=True)
    if behave in ("print_env", "sleep_env"):
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            print(f"{name}={os.environ.get(name)}", flush=True)
        behave = "ok" if behave == "print_env" else "sleep"
    if behave in ("ok", "ok_no_probas", "ok_tuple_index"):
        write_outputs(
            cfg,
            ini,
            probas=behave != "ok_no_probas",
            tuple_index=behave == "ok_tuple_index",
        )
    elif behave in ("warmup", "warmup_drop_row"):
        write_warmup_outputs(cfg, ini, drop_row=behave == "warmup_drop_row")
    elif behave == "sleep":
        time.sleep(60)
    elif behave == "child_sleep":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        (ini.parent / "child.pid").write_text(str(child.pid))
        time.sleep(60)
    elif behave == "crash":
        raise ValueError("something went wrong inside")
    elif behave == "config_error":
        print("ERROR: modelrunner: unknown model type: svmm", flush=True)
        sys.exit(1)
    elif behave == "oom":
        print("torch.OutOfMemoryError: CUDA out of memory.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
