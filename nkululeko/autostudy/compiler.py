"""Compile a study form into Nkululeko INI files (F3).

``compile_study`` turns a ``StudyForm`` and the dataset registry into INI
files that ``python -m nkululeko.nkululeko --config <file>`` runs unchanged,
for one of three modes:

- ``search``: train on train, evaluate on dev; the test file is never named;
- ``final``: train on train, evaluate on the locked test set;
- ``null``: as final, with the speakers' training labels shuffled (S5).

Before writing anything it applies the rules R1–R9 (``rules.py``) and builds
speaker-disjoint splits (``splits.py``). Every INI is rendered as plain text
(``ini_text.py``) and must pass the key and value validator (F4), the
never-write check and, in search mode, the test lock (S3) before it is saved. Every place where the study differs from the request is listed in
``divergences.md``.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nkululeko.autostudy.cache import check_feature_tables
from nkululeko.autostudy.form import StudyForm
from nkululeko.autostudy.ini_text import (
    Mode,
    check_ini,
    check_test_lock,
    ini_lines,
    write_divergences,
)
from nkululeko.autostudy.registry import DatasetInfo, Registry, check_form
from nkululeko.autostudy.rules import (
    CompileError,
    Divergence,
    apply_rules,
    r7_speaker_ids,
    r9_power,
)
from nkululeko.autostudy.splits import (
    SpeakerOverlapError,
    SplitError,
    SplitSet,
    held_count,
    load_official_parts,
    lock_test,
    mixed_label_speakers,
    official_split,
    resplit_train_dev,
    seed_split,
    sha256_file,
    shared_speakers,
    write_split,
)
from nkululeko.autostudy.stats import shuffle_labels
from nkululeko.autostudy.validate import load_key_schema

# Nkululeko's CSV loader expects this speaker column name.
SPEAKER = "speaker"

# The test set of a study without an official split is carved with this seed.
TEST_SEED = 0


@dataclass
class CompiledStudy:
    """What compile_study wrote (interface of plan §5.3, plus notes)."""

    ini_paths: list[Path]
    split_paths: dict[str, Path]
    split_hashes: dict[str, str]
    test_path_hash: str
    divergences: list[Divergence]
    notes: list[str] = field(default_factory=list)


def form_hash(form: StudyForm) -> str:
    """SHA-256 of the form's canonical JSON: same form, same hash."""
    text = json.dumps(form.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- Splits -------------------------------------------------------------------


def _load_tables(form: StudyForm, info: DatasetInfo) -> dict[str, pd.DataFrame]:
    """Read the dataset's CSVs, check speaker IDs (R7), rename the column if needed."""
    tables = load_official_parts(info, form.data.filters)
    problems = r7_speaker_ids(form, tables).problems
    if problems:
        raise CompileError(problems)
    column = form.data.speaker_column
    if column == SPEAKER:
        return tables
    for name, table in tables.items():
        if SPEAKER in table.columns:
            raise CompileError([f"{name}: has both '{column}' and '{SPEAKER}' columns"])
    return {name: t.rename(columns={column: SPEAKER}) for name, t in tables.items()}


def _official_splits(
    tables: dict[str, pd.DataFrame], target: str, seeds: list[int]
) -> tuple[dict[int, SplitSet], list[Divergence]]:
    """Splits from an official split: as is for seed 0 if it passes S1."""
    parts = {role: tables[role] for role in ("train", "dev", "test")}
    shared = shared_speakers(parts, SPEAKER)
    if any("test" in pair for pair in shared):
        raise CompileError(
            ["the official test set shares speakers with train or dev (S1)"]
        )
    divergences = []
    if shared:
        n = len(shared[("train", "dev")])
        divergences.append(
            Divergence(
                "S1",
                "official train/dev split",
                "official test kept; train+dev split again by speaker, "
                f"stratified by label, with {parts['dev'][SPEAKER].nunique()} "
                "dev speakers",
                f"the official train and dev share {n} speakers",
            )
        )
    splits = {}
    for seed in seeds:
        if seed == 0 and not shared:
            splits[seed] = official_split(parts, SPEAKER)
        else:
            splits[seed] = resplit_train_dev(
                parts["train"], parts["dev"], parts["test"], SPEAKER, target, seed
            )
    return splits, divergences


def _resampled_splits(
    form: StudyForm, tables: dict[str, pd.DataFrame], seeds: list[int]
) -> dict[int, SplitSet]:
    """Splits without an official split: test carved once, then one per seed."""
    full = tables.get("full")
    if full is None:
        full = pd.concat([tables[r] for r in ("train", "dev", "test") if r in tables])
    target = form.data.target
    pool, test = lock_test(full, SPEAKER, target, form.split.test_share, TEST_SEED)
    n_dev = held_count(pool[SPEAKER].nunique(), form.split.dev_share)
    return {
        seed: seed_split(pool, test, SPEAKER, target, n_dev, seed) for seed in seeds
    }


def build_splits(
    form: StudyForm, tables: dict[str, pd.DataFrame], seeds: list[int]
) -> tuple[dict[int, SplitSet], list[Divergence], list[str]]:
    """One speaker-disjoint split per seed, the divergences and the notes."""
    divergences, notes = [], []
    if form.split.split_mode == "official":
        splits, divergences = _official_splits(tables, form.data.target, seeds)
    else:
        splits = _resampled_splits(form, tables, seeds)
    mixed = mixed_label_speakers(pd.concat(tables.values()), SPEAKER, form.data.target)
    if mixed:
        notes.append(
            f"{len(mixed)} speakers have more than one label; they are stratified "
            f"by their most frequent label: {', '.join(mixed[:10])}"
        )
    if form.data.speaker_column != SPEAKER:
        notes.append(
            f"the speaker column '{form.data.speaker_column}' is renamed to "
            f"'{SPEAKER}' in the split files, as Nkululeko expects"
        )
    return splits, divergences, notes


def _test_names(info: DatasetInfo, test_csv: Path) -> list[str]:
    """Every string that would reveal the test file in a search INI."""
    names = [str(test_csv), test_csv.name]
    if info.meta.official_split is not None:
        names.append(info.meta.official_split.test)
    return names


def _train_file(
    split: SplitSet, form: StudyForm, out_dir: Path, mode: Mode, seed: int
) -> Path:
    """The training CSV of one INI; in null mode, a label-shuffled copy (S5)."""
    if mode != "null":
        return out_dir / "splits" / f"seed{seed}_train.csv"
    shuffled = shuffle_labels(split.train, form.data.target, SPEAKER, seed)
    path = out_dir / "splits" / f"null{seed}_train.csv"
    path.write_text(shuffled.to_csv(index=False))
    return path


def _import_tables(
    form: StudyForm,
    feature_tables: dict[str, Path],
    split_paths: dict[str, Path],
    audio: Path,
    mode: Mode,
    seeds: list[int],
    notes: list[str],
) -> list[Path]:
    """Check the warm-up tables (F5w) and return them in the form's type order.

    Raises CompileError if a type has no table, a used file has no row, or
    (search mode) a table holds a test-set file. Adds a note per table.
    """
    used = []
    for seed in seeds:
        used.append(split_paths[f"seed{seed}_train"])
        if mode == "search":
            used.append(split_paths[f"seed{seed}_dev"])
        else:
            used.append(split_paths["test"])
    problems = check_feature_tables(
        form.features.feature_types,
        feature_tables,
        used,
        split_paths["test"],
        audio,
        search=mode == "search",
    )
    if problems:
        raise CompileError(problems)
    tables = [Path(feature_tables[t]).resolve() for t in form.features.feature_types]
    for feature_type, table in zip(form.features.feature_types, tables):
        notes.append(f"features '{feature_type}' are imported from {table} (F5w)")
    return tables


def compile_study(
    form: StudyForm,
    registry: Registry,
    out_dir: Path,
    mode: Mode,
    seeds: list[int],
    feature_tables: dict[str, Path] | None = None,
) -> CompiledStudy:
    """Compile a form into INI files, split files and divergences.md.

    In null mode, ``seeds`` are the permutation seeds: permutation i uses the
    split of seed i and shuffles its training labels with seed i.
    ``feature_tables`` ({feature type: warm-up table}, F5w) makes the INIs
    import the features instead of extracting them; the tables' hashes go
    into ``split_hashes`` as ``features_<type>``.
    Raises CompileError listing every problem if the form can't be compiled.
    """
    out_dir = Path(out_dir).resolve()
    ruled = apply_rules(form)
    fixed = ruled.form
    problems = ruled.problems + check_form(fixed, registry)
    if problems:
        raise CompileError(problems)
    info = registry.get(fixed.data.dataset)
    try:
        tables = _load_tables(fixed, info)
        splits, split_divergences, notes = build_splits(fixed, tables, seeds)
    except (SplitError, SpeakerOverlapError) as error:
        raise CompileError(error.problems) from error
    divergences = ruled.divergences + split_divergences
    first = splits[seeds[0]]
    notes += r9_power(first.test[SPEAKER].nunique())

    split_paths, split_hashes = {}, {}
    for seed, split in splits.items():
        for part, (path, digest) in write_split(split, out_dir, SPEAKER).items():
            key = "test" if part == "test" else f"seed{seed}_{part}"
            split_paths[key], split_hashes[key] = path, digest
    test_csv = split_paths["test"]

    schema = load_key_schema()
    audio = (info.folder / info.meta.audio_path).resolve()
    tables = None
    if feature_tables is not None:
        tables = _import_tables(
            fixed, feature_tables, split_paths, audio, mode, seeds, notes
        )
        for feature_type, table in zip(fixed.features.feature_types, tables):
            split_hashes[f"features_{feature_type}"] = sha256_file(table)
    short_hash = form_hash(fixed)[:8]
    (out_dir / "ini").mkdir(exist_ok=True)
    (out_dir / "preds").mkdir(exist_ok=True)
    ini_paths = []
    for seed, split in splits.items():
        if mode == "search":
            name = f"search_{short_hash}_seed{seed}"
            eval_csv = out_dir / "splits" / f"seed{seed}_dev.csv"
        else:
            name = f"{mode}_{short_hash}_seed{seed}"
            eval_csv = test_csv
        train_csv = _train_file(split, fixed, out_dir, mode, seed)
        if mode == "null":
            key = f"null{seed}_train"
            split_paths[key], split_hashes[key] = train_csv, sha256_file(train_csv)
        files = {"train": train_csv, "eval": eval_csv}
        text = "\n".join(
            ini_lines(fixed, files, audio, mode, seed, name, out_dir, tables)
        )
        text += "\n"
        check_ini(text, schema)
        if mode == "search":
            check_test_lock(text, _test_names(info, test_csv))
        file_name = {
            "search": f"search_{short_hash}_seed{seed}.ini",
            "final": f"final_seed{seed}.ini",
            "null": f"null_{seed}.ini",
        }[mode]
        path = out_dir / "ini" / file_name
        path.write_text(text, encoding="utf-8")
        ini_paths.append(path)

    write_divergences(divergences, notes, out_dir / "divergences.md")
    return CompiledStudy(
        ini_paths,
        split_paths,
        split_hashes,
        sha256_file(test_csv),
        divergences,
        notes,
    )
