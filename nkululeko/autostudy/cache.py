"""Feature warm-up: extract each feature type once, then import it (F5w).

Every search attempt runs 3 seeds, and each seed would extract the same
features from the same audio again. Instead, before the search, one
Nkululeko run per feature type extracts the features of every pool file
(train and dev, never the test set) into one table. The compiler then
writes ``FEATS.type = ['import']`` and points at that table
(``compile_study(..., feature_tables=...)``).

This is safe because, checked in Nkululeko's code:
- ``feats_import.py`` keeps only the rows of the run's own data;
- ``util.filter_filepath`` puts the features in the labels' row order;
- scaling is still fitted per run, on that run's training features.

**How the warm-up run looks (verified on data/test).** Nkululeko has no
"extract only" command, and it extracts features per *database*. So the
warm-up INI has two databases:
- ``pool``: every pool file, ``split_strategy = train``. Its store file
  ``pool_<type>_all.csv`` holds the features of all pool files;
- ``probe``: the first two pool files, ``split_strategy = test``, only so
  that the run has a test set and finishes normally.

The label is a dummy (``a``, ``b``, ``a``, ...): features don't depend on
labels, and the throwaway model trained in the warm-up is never used.
"""

import json
import os
import shutil
from pathlib import Path

import pandas as pd

from nkululeko.autostudy.runner import run_ini
from nkululeko.autostudy.splits import sha256_file

# The dummy label column of the warm-up tables, and its two values.
WARMUP_TARGET = "warmup_label"
WARMUP_LABELS = ("a", "b")

# The columns that identify a sample in Nkululeko (start and end are optional).
INDEX_COLUMNS = ("file", "start", "end")

# The record of a warm-up, next to the tables.
WARMUP_RECORD = "warmup.json"


class WarmupError(Exception):
    """A warm-up could not produce a complete feature table."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("feature warm-up failed:\n  " + "\n  ".join(problems))


def sample_path(audio: Path, file: str) -> str:
    """The file path as Nkululeko writes it in its index.

    For ``absolute_path = False``, Nkululeko joins ``audio_path`` and the
    file column with os.path.join (data/dataset_csv.py), and the compiler
    writes ``audio_path = <audio>/``.
    """
    return os.path.join(f"{audio}/", file)


def pool_table(split_csvs: list[Path]) -> pd.DataFrame:
    """Every sample of these split files once, with a dummy label.

    Keeps the index columns (file, and start and end if present) and the
    speaker column, which the runner reads from the predictions. Rows keep
    the order in which they first appear.
    """
    tables = [pd.read_csv(path) for path in split_csvs]
    keys = [column for column in INDEX_COLUMNS if column in tables[0].columns]
    table = pd.concat(tables)[keys + ["speaker"]]
    table = table.drop_duplicates(subset=keys).reset_index(drop=True)
    table[WARMUP_TARGET] = [WARMUP_LABELS[i % 2] for i in range(len(table))]
    return table


def warmup_ini(
    feature_type: str, pool_csv: Path, probe_csv: Path, audio: Path, out_dir: Path
) -> str:
    """The text of the warm-up INI for one feature type (see the module docstring)."""
    name = f"warmup_{feature_type}"
    lines = [
        "[EXP]",
        f"root = {out_dir / 'nkulu'}/",
        f"name = {name}",
        "runs = 1",
        "; autostudy: the runner needs a predictions file; it is not used",
        f"save_test = {out_dir / 'preds' / name}.csv",
        "",
        "[DATA]",
        "databases = ['pool', 'probe']",
        "no_reuse = True",
    ]
    for database, csv, strategy in (
        ("pool", pool_csv, "train"),
        ("probe", probe_csv, "test"),
    ):
        lines += [
            f"{database} = {csv}",
            f"{database}.type = csv",
            f"{database}.absolute_path = False",
            f"{database}.audio_path = {audio}/",
            f"{database}.split_strategy = {strategy}",
        ]
    lines += [
        f"target = {WARMUP_TARGET}",
        f"labels = {list(WARMUP_LABELS)!r}",
        "",
        "[FEATS]",
        f"type = [{feature_type!r}]",
        "; autostudy: never reuse an old store file; a CSV table to import",
        "no_reuse = True",
        "store_format = csv",
        "",
        "[MODEL]",
        "; autostudy: a throwaway model, only so that the run finishes",
        "type = knn",
    ]
    return "\n".join(lines) + "\n"


def check_table(table_csv: Path, pool: pd.DataFrame, audio: Path) -> list[str]:
    """Problems with a store table: it must hold every pool file, exactly once."""
    found = pd.read_csv(table_csv, usecols=["file"])["file"]
    expected = {sample_path(audio, file) for file in pool["file"]}
    problems = []
    missing = expected - set(found)
    if missing:
        problems.append(
            f"{table_csv.name}: {len(missing)} of {len(expected)} pool files have "
            f"no features, e.g. {sorted(missing)[0]}"
        )
    if len(found) != len(pool):
        problems.append(
            f"{table_csv.name}: {len(found)} rows for {len(pool)} pool samples"
        )
    return problems


def warm_up(
    feature_types: list[str],
    split_csvs: list[Path],
    audio: Path,
    cache_dir: Path,
    timeout_s: int,
    env: dict | None = None,
    command: list[str] | None = None,
) -> dict[str, Path]:
    """Extract each feature type once for every sample of ``split_csvs``.

    Writes ``<cache_dir>/<type>.csv`` per type and ``warmup.json`` with each
    table's SHA-256, row count, wall time and thread settings. Returns
    {feature type: table path}. Raises WarmupError if a run fails or a
    table misses a sample. ``env`` and ``command`` are passed to run_ini:
    ``env`` e.g. to choose a GPU for SSL features; ``command`` is the fake
    Nkululeko in tests.
    """
    cache_dir = Path(cache_dir).resolve()
    work = cache_dir / "warmup"
    (work / "preds").mkdir(parents=True, exist_ok=True)
    pool = pool_table(split_csvs)
    if len(pool) < 2:
        raise WarmupError([f"the pool has {len(pool)} samples; at least 2 needed"])
    pool_csv, probe_csv = work / "pool.csv", work / "probe.csv"
    pool.to_csv(pool_csv, index=False)
    pool.iloc[:2].to_csv(probe_csv, index=False)

    tables, record = {}, {}
    for feature_type in feature_types:
        ini = work / f"warmup_{feature_type}.ini"
        ini.write_text(
            warmup_ini(feature_type, pool_csv, probe_csv, audio, work),
            encoding="utf-8",
        )
        result = run_ini(
            ini,
            timeout_s=timeout_s,
            positive=WARMUP_LABELS[0],
            command=command,
            env=env,
        )
        if result.status != "ok":
            problem = f"{feature_type}: {result.status} ({result.error})"
            raise WarmupError([f"{problem}; see {result.log_path}"])
        store = work / "nkulu" / f"warmup_{feature_type}" / "store"
        store_csv = store / f"pool_{feature_type}_all.csv"
        if not store_csv.is_file():
            raise WarmupError([f"{feature_type}: Nkululeko wrote no {store_csv}"])
        problems = check_table(store_csv, pool, audio)
        if problems:
            raise WarmupError(problems)
        table = cache_dir / f"{feature_type}.csv"
        shutil.copyfile(store_csv, table)
        tables[feature_type] = table
        record[feature_type] = {
            "table": str(table),
            "sha256": sha256_file(table),
            "rows": len(pool),
            "wall_s": round(result.wall_s, 1),
            "threads": result.threads,
        }
    (cache_dir / WARMUP_RECORD).write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
    )
    return tables


# --- Checks used by the compiler's import mode --------------------------------


def table_files(table_csv: Path) -> set[str]:
    """The file paths in a feature table (only the file column is read)."""
    return set(pd.read_csv(table_csv, usecols=["file"])["file"])


def split_files(split_csv: Path, audio: Path) -> set[str]:
    """The file paths of a split CSV, as Nkululeko will index them."""
    return {sample_path(audio, file) for file in pd.read_csv(split_csv)["file"]}


def check_feature_tables(
    feature_types: list[str],
    feature_tables: dict[str, Path],
    used_csvs: list[Path],
    test_csv: Path,
    audio: Path,
    search: bool,
) -> list[str]:
    """Problems with the feature tables of one compile (empty: none).

    - every feature type of the form needs a table (no silent fallback to
      extraction);
    - every file the INIs use needs a row: Nkululeko would otherwise drop
      the sample from the labels with only a warning;
    - in search mode, a table must not hold a test-set file: the test
      audio stays untouched until the test lock is released (S3).
    """
    needed = set()
    for csv in used_csvs:
        needed |= split_files(csv, audio)
    test_files = split_files(test_csv, audio)
    problems = []
    for feature_type in feature_types:
        table = feature_tables.get(feature_type)
        if table is None:
            problems.append(f"features: no warm-up table for '{feature_type}'")
            continue
        files = table_files(table)
        missing = needed - files
        if missing:
            problems.append(
                f"features: {table} has no row for {len(missing)} files of this "
                f"study, e.g. {sorted(missing)[0]}"
            )
        leaked = test_files & files
        if search and leaked:
            problems.append(
                f"features: {table} holds {len(leaked)} test-set files; a search "
                "table must hold pool files only (S3)"
            )
    return problems
