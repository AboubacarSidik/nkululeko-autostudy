"""Speaker-disjoint train, dev and test splits, and how seeds change them.

S1: no speaker may appear in two of train, dev and test. Every function here
that returns a split checks this with ``assert_speaker_disjoint``, official
splits included, and ``write_split`` checks it again before writing.

S4: a seed changes the split, never the test set. The test set is fixed
once per study: it is the official test set, or it is carved once with
``lock_test``. Each seed then splits the remaining speakers into train and
dev again, stratified by label. On a clean official split, seed 0 is the
official train/dev split itself.

All functions take and return pandas tables. Only ``load_official_parts``
and ``write_split`` touch the disk. CSVs are read as text (``dtype=str``),
so they are written back exactly as they were read.
"""

import hashlib
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from nkululeko.autostudy.registry import DatasetInfo, csv_paths

# How many speakers' IDs an error message shows at most.
MAX_SHOWN = 10


class SpeakerOverlapError(Exception):
    """S1 failed: a speaker appears in two parts of a split."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("speakers shared between parts:\n- " + "\n- ".join(problems))


class SplitError(Exception):
    """A split cannot be built (missing speaker IDs, too few speakers, ...)."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("cannot build the split:\n- " + "\n- ".join(problems))


@dataclass(frozen=True)
class SplitSet:
    """One complete split for one seed.

    ``source`` says how it was made: "official" (the dataset's own split),
    "official_test+resplit" (official test, train and dev split again) or
    "resampled" (test carved by lock_test, train and dev split from the rest).
    """

    train: pd.DataFrame
    dev: pd.DataFrame
    test: pd.DataFrame
    seed: int
    source: str


# --- Checks -------------------------------------------------------------------


def check_speaker_ids(df: pd.DataFrame, speaker_col: str) -> list[str]:
    """Report a missing speaker column or empty speaker IDs (rule R7).

    Returns a list of problems; an empty list means every row has an ID.
    """
    if speaker_col not in df.columns:
        return [f"no speaker column '{speaker_col}'"]
    ids = df[speaker_col]
    empty = ids.isna() | (ids.astype(str).str.strip() == "")
    if empty.any():
        return [f"{int(empty.sum())} rows have no speaker ID in '{speaker_col}'"]
    return []


def shared_speakers(
    parts: dict[str, pd.DataFrame], speaker_col: str
) -> dict[tuple[str, str], set]:
    """For every pair of parts, the speakers both contain (empty sets left out)."""
    shared = {}
    for first, second in combinations(parts, 2):
        common = set(parts[first][speaker_col]) & set(parts[second][speaker_col])
        if common:
            shared[(first, second)] = common
    return shared


def assert_speaker_disjoint(parts: dict[str, pd.DataFrame], speaker_col: str) -> None:
    """S1: raise SpeakerOverlapError if any two parts share a speaker."""
    problems = []
    for (first, second), common in shared_speakers(parts, speaker_col).items():
        shown = ", ".join(sorted(map(str, common))[:MAX_SHOWN])
        more = " ..." if len(common) > MAX_SHOWN else ""
        problems.append(
            f"{first} and {second} share {len(common)} speakers: {shown}{more}"
        )
    if problems:
        raise SpeakerOverlapError(problems)


# --- Building blocks ----------------------------------------------------------


def speaker_labels(df: pd.DataFrame, speaker_col: str, label_col: str) -> pd.Series:
    """One label per speaker, used to stratify: the speaker's most frequent label.

    Ties go to the alphabetically first label, so the result never depends
    on row order. The index is the speaker ID, sorted.
    """
    counts = df.groupby([speaker_col, label_col]).size().reset_index(name="n")
    counts = counts.sort_values(
        [speaker_col, "n", label_col], ascending=[True, False, True]
    )
    first = counts.drop_duplicates(speaker_col)
    return first.set_index(speaker_col)[label_col].sort_index()


def mixed_label_speakers(
    df: pd.DataFrame, speaker_col: str, label_col: str
) -> list[str]:
    """Speakers with more than one label (listed in the divergence notes)."""
    per_speaker = df.groupby(speaker_col)[label_col].nunique()
    return sorted(str(s) for s in per_speaker[per_speaker > 1].index)


def held_count(n_speakers: int, share: float) -> int:
    """How many speakers a share means: rounded, at least 1, leaving at least 1."""
    n_held = max(1, round(share * n_speakers))
    if n_held >= n_speakers:
        raise SplitError([f"a share of {share} leaves no speakers out of {n_speakers}"])
    return n_held


def _check_stratifiable(labels: pd.Series, n_held: int) -> None:
    """Raise SplitError unless every label can appear on both sides."""
    problems = []
    for label, n in labels.value_counts().sort_index().items():
        if n < 2:
            problems.append(f"label '{label}' has only {n} speaker(s); need 2")
    n_classes = labels.nunique()
    n_rest = len(labels) - n_held
    if n_held < n_classes or n_rest < n_classes:
        problems.append(
            f"{n_held} held-out and {n_rest} remaining speakers cannot both "
            f"contain all {n_classes} labels"
        )
    if problems:
        raise SplitError(problems)


def split_by_speaker(
    df: pd.DataFrame, speaker_col: str, label_col: str, n_held: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out n_held speakers, stratified by speaker label. Returns (rest, held)."""
    labels = speaker_labels(df, speaker_col, label_col)
    _check_stratifiable(labels, n_held)
    _, held_speakers = train_test_split(
        list(labels.index),
        test_size=n_held,
        stratify=list(labels.values),
        random_state=seed,
    )
    is_held = df[speaker_col].isin(held_speakers)
    return df[~is_held], df[is_held]


# --- Splits -------------------------------------------------------------------


def official_split(parts: dict[str, pd.DataFrame], speaker_col: str) -> SplitSet:
    """The dataset's own split, unchanged, as seed 0. Raises if it breaks S1."""
    assert_speaker_disjoint(parts, speaker_col)
    return SplitSet(parts["train"], parts["dev"], parts["test"], 0, "official")


def seed_split(
    pool: pd.DataFrame,
    test: pd.DataFrame,
    speaker_col: str,
    label_col: str,
    n_dev: int,
    seed: int,
    source: str = "resampled",
) -> SplitSet:
    """S4: one seed's train and dev split of the pool; test stays unchanged."""
    assert_speaker_disjoint({"pool": pool, "test": test}, speaker_col)
    train, dev = split_by_speaker(pool, speaker_col, label_col, n_dev, seed)
    split = SplitSet(train, dev, test, seed, source)
    assert_speaker_disjoint({"train": train, "dev": dev, "test": test}, speaker_col)
    return split


def resplit_train_dev(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    speaker_col: str,
    label_col: str,
    seed: int,
) -> SplitSet:
    """Keep the official test; pool train and dev and split them again.

    Dev gets as many speakers as the official dev had, so the size comes
    from the data. Used when the official split breaks S1 (DementiaNet), and
    for seeds 1 and up on a clean official split.
    """
    pool = pd.concat([train, dev])
    n_dev = dev[speaker_col].nunique()
    return seed_split(
        pool, test, speaker_col, label_col, n_dev, seed, "official_test+resplit"
    )


def lock_test(
    df: pd.DataFrame,
    speaker_col: str,
    label_col: str,
    test_share: float,
    test_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve the test speakers once per study (no official split).

    Returns (pool, test). Every seed then splits only the pool, so no seed
    can put a speaker the search has seen into the test set.
    """
    n_test = held_count(df[speaker_col].nunique(), test_share)
    pool, test = split_by_speaker(df, speaker_col, label_col, n_test, test_seed)
    assert_speaker_disjoint({"pool": pool, "test": test}, speaker_col)
    return pool, test


def search_seeds(n: int = 3) -> list[int]:
    """Seeds of the search runs (F5): 0, 1, 2."""
    return list(range(n))


def final_seeds(n: int) -> list[int]:
    """Seeds of the final runs (S4): 0 to n-1."""
    return list(range(n))


def permutation_seeds(n: int = 10) -> list[int]:
    """Seeds of the shuffled-label null runs (S5): 0 to n-1."""
    return list(range(n))


# --- Files --------------------------------------------------------------------


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV as text, so it can be written back unchanged."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def apply_filters(df: pd.DataFrame, filters: dict[str, list[str]]) -> pd.DataFrame:
    """Keep the rows whose column value is listed, e.g. {"task": ["picture"]}."""
    missing = [column for column in filters if column not in df.columns]
    if missing:
        raise SplitError([f"filter column(s) not in the data: {missing}"])
    for column, values in filters.items():
        df = df[df[column].isin(values)]
    return df


def load_official_parts(
    info: DatasetInfo, filters: dict[str, list[str]]
) -> dict[str, pd.DataFrame]:
    """Read a dataset's CSVs (train, dev, test and/or full), with filters applied."""
    return {
        role: apply_filters(_read_csv(path), filters)
        for role, path in csv_paths(info).items()
    }


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, as hex (for the manifest)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_split(
    split: SplitSet, out_dir: Path, speaker_col: str
) -> dict[str, tuple[Path, str]]:
    """Write one split to out_dir/splits/ and return {part: (path, sha256)}.

    Train and dev go to seed<k>_train.csv and seed<k>_dev.csv. The test set
    goes to test.csv, which is the same for every seed: if the file already
    exists with other content, that is an error, never an overwrite.
    """
    parts = {"train": split.train, "dev": split.dev, "test": split.test}
    assert_speaker_disjoint(parts, speaker_col)
    folder = Path(out_dir) / "splits"
    folder.mkdir(parents=True, exist_ok=True)
    written = {}
    for part, df in parts.items():
        name = "test.csv" if part == "test" else f"seed{split.seed}_{part}.csv"
        path = folder / name
        text = df.to_csv(index=False)
        if part == "test" and path.exists() and path.read_text() != text:
            raise SplitError([f"{path} exists with a different test set"])
        path.write_text(text)
        written[part] = (path, sha256_file(path))
    return written
