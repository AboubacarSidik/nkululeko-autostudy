"""The dataset registry: what autostudy knows about each dataset.

A study prompt rarely says where the CSV files are, which column holds the
label or the speaker, or whether the dataset has an official split. The
registry supplies these facts. For each dataset folder in ``data/`` it reads:

- ``descr.yml``: Nkululeko's existing description (name, access, license);
- ``autostudy.yml``: autostudy's own metadata (columns, labels, split files).

Only folders with an ``autostudy.yml`` are registered. Loading needs no audio:
only the YAML files, and the CSV files for the ``check_`` functions.

The ``check_`` functions return a list of problems instead of raising, so
that the caller can collect the problems from the form, the registry and
later checks, and report them all together. An empty list means "no problems".
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from nkululeko.autostudy.form import (
    STRICT,
    OfficialSplit,
    StudyForm,
    validation_problems,
)

# The keys every descr.yml has (see data/make_readme.py) that the registry uses.
DESCR_KEYS = ("name", "description", "access", "license")


class RegistryError(Exception):
    """The registry could not be loaded or used. Lists every problem found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("dataset registry problem:\n  " + "\n  ".join(problems))


class UnknownDatasetError(RegistryError):
    """A dataset name that the registry does not know."""


class DatasetMeta(BaseModel):
    """The contents of one ``data/<name>/autostudy.yml``."""

    model_config = STRICT
    label_column: str = Field(min_length=1)
    labels: list[str] = Field(min_length=2)
    speaker_column: str = Field(min_length=1)
    # File names are relative to the dataset folder.
    official_split: OfficialSplit | None
    full_csv: str | None = Field(min_length=1)
    # Same meaning as Nkululeko's DATA.<db>.audio_path.
    audio_path: str = Field(min_length=1)
    notes: list[str]

    @model_validator(mode="after")
    def check_labels_and_files(self) -> "DatasetMeta":
        """Labels must not repeat, and at least one way to the data must exist."""
        problems = []
        if len(set(self.labels)) != len(self.labels):
            problems.append("labels must not repeat")
        if self.official_split is None and self.full_csv is None:
            problems.append("official_split and full_csv cannot both be null")
        if problems:
            raise ValueError("; ".join(problems))
        return self


@dataclass(frozen=True)
class DatasetInfo:
    """Everything the registry knows about one dataset."""

    name: str
    folder: Path
    description: str
    access: str
    license: str
    meta: DatasetMeta


@dataclass
class Registry:
    """The registered datasets, by name."""

    datasets: dict[str, DatasetInfo]

    def names(self) -> list[str]:
        """Return the known dataset names, sorted."""
        return sorted(self.datasets)

    def get(self, name: str) -> DatasetInfo:
        """Return one dataset; raise UnknownDatasetError if the name is unknown."""
        if name not in self.datasets:
            known = ", ".join(self.names())
            raise UnknownDatasetError(
                [f"unknown dataset '{name}'; known datasets: {known}"]
            )
        return self.datasets[name]


def default_data_dir() -> Path:
    """Return the ``data/`` folder of the source checkout (pip install -e .)."""
    return Path(__file__).resolve().parents[2] / "data"


def _read_yaml(path: Path) -> dict:
    """Read a YAML file that must hold a mapping; raise RegistryError if not."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise RegistryError([f"{path}: cannot read: {error}"]) from error
    if not isinstance(raw, dict):
        raise RegistryError([f"{path}: must be a YAML mapping"])
    return raw


def _load_entry(folder: Path) -> DatasetInfo:
    """Read one dataset folder; raise RegistryError listing all its problems."""
    problems = []
    descr_path = folder / "descr.yml"
    descr = {}
    if not descr_path.is_file():
        problems.append(f"{folder.name}: descr.yml is missing")
    else:
        descr = _read_yaml(descr_path)
        for key in DESCR_KEYS:
            if not isinstance(descr.get(key), str) or not descr[key].strip():
                problems.append(f"{folder.name}/descr.yml: '{key}' must be a text")
        if descr.get("name") not in (None, folder.name):
            problems.append(
                f"{folder.name}/descr.yml: name '{descr['name']}' "
                f"does not match the folder name"
            )

    meta = None
    try:
        meta = DatasetMeta.model_validate(_read_yaml(folder / "autostudy.yml"))
    except ValidationError as error:
        for line in validation_problems(error):
            problems.append(f"{folder.name}/autostudy.yml: {line}")

    if problems:
        raise RegistryError(problems)
    return DatasetInfo(
        name=folder.name,
        folder=folder.resolve(),
        description=descr["description"],
        access=descr["access"],
        license=descr["license"],
        meta=meta,
    )


def load_registry(data_dir: Path | None = None) -> Registry:
    """Load every ``data_dir/*/autostudy.yml`` with the ``descr.yml`` beside it.

    With no argument, uses the ``data/`` folder of the source checkout.
    Raises RegistryError listing the problems of every broken entry.
    """
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    if not data_dir.is_dir():
        raise RegistryError(
            [f"data folder not found: {data_dir}; pass data_dir explicitly"]
        )
    datasets = {}
    problems = []
    for meta_path in sorted(data_dir.glob("*/autostudy.yml")):
        try:
            info = _load_entry(meta_path.parent)
            datasets[info.name] = info
        except RegistryError as error:
            problems.extend(error.problems)
    if problems:
        raise RegistryError(problems)
    if not datasets:
        raise RegistryError([f"no autostudy.yml found in {data_dir}/*/"])
    return Registry(datasets)


def csv_paths(info: DatasetInfo) -> dict[str, Path]:
    """Map each CSV role (train, dev, test, full) to its absolute path."""
    paths = {}
    split = info.meta.official_split
    if split is not None:
        paths["train"] = info.folder / split.train
        paths["dev"] = info.folder / split.dev
        paths["test"] = info.folder / split.test
    if info.meta.full_csv is not None:
        paths["full"] = info.folder / info.meta.full_csv
    return paths


def check_dataset_files(info: DatasetInfo) -> list[str]:
    """Check a dataset's CSV files against its autostudy.yml.

    Reports missing files, missing label or speaker columns, label values that
    are not declared (or declared but never found), and empty speaker IDs.
    Speaker overlap between splits is not checked here; that is S1.
    """
    meta = info.meta
    problems = []
    labels_found = set()
    for role, path in csv_paths(info).items():
        where = f"{info.name} {role} ({path.name})"
        if not path.is_file():
            problems.append(f"{where}: file not found")
            continue
        df = pd.read_csv(path)
        missing = [c for c in (meta.label_column, meta.speaker_column) if c not in df]
        if missing:
            problems.append(f"{where}: missing column(s) {missing}")
            continue
        labels = df[meta.label_column]
        if labels.isna().any():
            problems.append(f"{where}: {labels.isna().sum()} row(s) without a label")
        found = set(labels.dropna().astype(str))
        labels_found |= found
        undeclared = sorted(found - set(meta.labels))
        if undeclared:
            problems.append(
                f"{where}: labels not declared in autostudy.yml: {undeclared}"
            )
        speakers = df[meta.speaker_column]
        empty = speakers.isna() | (speakers.astype(str).str.strip() == "")
        if empty.any():
            problems.append(f"{where}: {empty.sum()} row(s) without a speaker ID")
    never_found = sorted(set(meta.labels) - labels_found)
    if never_found and labels_found:
        problems.append(
            f"{info.name}: declared labels never found in the CSVs: {never_found}"
        )
    return problems


def _check_columns(form: StudyForm, info: DatasetInfo, field: str) -> list[str]:
    """Check that the form's target and speaker column match one dataset."""
    problems = []
    if form.data.target != info.meta.label_column:
        problems.append(
            f"{field}: {info.name} keeps its labels in column "
            f"'{info.meta.label_column}', but data.target is '{form.data.target}'"
        )
    if form.data.speaker_column != info.meta.speaker_column:
        problems.append(
            f"{field}: {info.name} keeps its speaker IDs in column "
            f"'{info.meta.speaker_column}', but data.speaker_column is "
            f"'{form.data.speaker_column}'"
        )
    return problems


def check_form(form: StudyForm, registry: Registry) -> list[str]:
    """Check a valid StudyForm against the registry.

    Returns a list of problems, each starting with the form field it concerns.
    """
    problems = []
    for name in [form.data.dataset, *form.data.extra_datasets]:
        if name not in registry.datasets:
            problems.append(
                f"data: unknown dataset '{name}'; "
                f"known datasets: {', '.join(registry.names())}"
            )
    if form.data.dataset in form.data.extra_datasets:
        problems.append("data.extra_datasets: must not repeat data.dataset")
    if form.data.dataset not in registry.datasets:
        return problems

    info = registry.get(form.data.dataset)
    problems += _check_columns(form, info, "data.dataset")
    for name in form.data.extra_datasets:
        if name in registry.datasets:
            problems += _check_columns(form, registry.get(name), "data.extra_datasets")

    unknown = [label for label in form.data.labels if label not in info.meta.labels]
    if unknown:
        problems.append(
            f"data.labels: {unknown} not in {info.name}'s labels {info.meta.labels}"
        )

    if form.split.split_mode == "official":
        if info.meta.official_split is None:
            problems.append(f"split.split_mode: {info.name} has no official split")
        elif form.split.official_split != info.meta.official_split:
            problems.append(
                f"split.official_split: {form.split.official_split.model_dump()} "
                f"does not match {info.name}'s {info.meta.official_split.model_dump()}"
            )

    for path in csv_paths(info).values():
        if not path.is_file():
            continue  # check_dataset_files reports missing files
        header = pd.read_csv(path, nrows=0).columns
        for column in form.data.filters:
            if column not in header:
                problems.append(
                    f"data.filters: column '{column}' is not in {path.name}"
                )
    return problems
