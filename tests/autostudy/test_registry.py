"""Tests for nkululeko/autostudy/registry.py (F1b: the dataset registry)."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from nkululeko.autostudy.form import StudyForm, load_form
from nkululeko.autostudy.registry import (
    RegistryError,
    UnknownDatasetError,
    check_dataset_files,
    check_form,
    csv_paths,
    load_registry,
)

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
EXAMPLE_FORM = REPO / "examples" / "autostudy" / "dementianet_form.yaml"

# A small, valid fake dataset used to build broken variants in tmp_path.
FAKE_META = {
    "label_column": "label",
    "labels": ["healthy", "sick"],
    "speaker_column": "speaker",
    "official_split": None,
    "full_csv": "all.csv",
    "audio_path": "./",
    "notes": [],
}
FAKE_ROWS = {
    "file": ["a.wav", "b.wav", "c.wav", "d.wav"],
    "label": ["healthy", "sick", "healthy", "sick"],
    "speaker": ["s1", "s2", "s3", "s4"],
}


def make_dataset(
    data_dir: Path,
    name: str = "fake",
    meta: dict | None = None,
    rows: dict | None = None,
    descr_name: str | None = None,
) -> Path:
    """Write a fake dataset folder (descr.yml, autostudy.yml, all.csv)."""
    folder = data_dir / name
    folder.mkdir(parents=True)
    descr = {
        "name": descr_name or name,
        "target": "x",
        "description": "fake data",
        "access": "public",
        "license": "MIT",
    }
    (folder / "descr.yml").write_text(yaml.safe_dump(descr), encoding="utf-8")
    full_meta = {**FAKE_META, **(meta or {})}
    (folder / "autostudy.yml").write_text(yaml.safe_dump(full_meta), encoding="utf-8")
    pd.DataFrame(rows or FAKE_ROWS).to_csv(folder / "all.csv", index=False)
    return folder


@pytest.fixture
def registry():
    """The real registry from the repository's data/ folder."""
    return load_registry(DATA)


@pytest.fixture
def form() -> StudyForm:
    """The DementiaNet example form from F1a, fresh for every test."""
    return load_form(EXAMPLE_FORM)


# --- loading ---------------------------------------------------------------


def test_real_entries_load(registry):
    assert registry.names() == ["dementiabank", "dementianet"]
    info = registry.get("dementianet")
    assert info.meta.speaker_column == "speaker"
    assert info.access == "public"


def test_default_data_dir_is_the_checkout(registry):
    assert load_registry().names() == registry.names()


def test_unknown_name_lists_known_names(registry):
    with pytest.raises(UnknownDatasetError) as caught:
        registry.get("svd")
    assert "dementiabank, dementianet" in caught.value.problems[0]


def test_every_broken_entry_is_reported_together(tmp_path):
    make_dataset(tmp_path, "good")
    make_dataset(tmp_path, "typo", meta={"speeker_column": "speaker"})
    make_dataset(tmp_path, "nofiles", meta={"full_csv": None})
    make_dataset(tmp_path, "renamed", descr_name="other")
    (make_dataset(tmp_path, "nodescr") / "descr.yml").unlink()
    with pytest.raises(RegistryError) as caught:
        load_registry(tmp_path)
    text = "\n".join(caught.value.problems)
    assert "typo/autostudy.yml: speeker_column" in text
    assert "nofiles/autostudy.yml" in text and "cannot both be null" in text
    assert "renamed/descr.yml: name 'other'" in text
    assert "nodescr: descr.yml is missing" in text
    assert "good" not in text


def test_repeated_labels_are_rejected(tmp_path):
    make_dataset(tmp_path, meta={"labels": ["sick", "sick"]})
    with pytest.raises(RegistryError, match="labels must not repeat"):
        load_registry(tmp_path)


def test_missing_or_empty_data_folder(tmp_path):
    with pytest.raises(RegistryError, match="data folder not found"):
        load_registry(tmp_path / "nowhere")
    with pytest.raises(RegistryError, match="no autostudy.yml found"):
        load_registry(tmp_path)


# --- csv_paths and check_dataset_files ---------------------------------------


def test_csv_paths_exist_for_real_datasets(registry):
    for name in registry.names():
        paths = csv_paths(registry.get(name))
        assert paths, name
        for path in paths.values():
            assert path.is_absolute() and path.is_file(), path
    assert set(csv_paths(registry.get("dementianet"))) == {"train", "dev", "test"}
    assert set(csv_paths(registry.get("dementiabank"))) == {
        "train",
        "dev",
        "test",
        "full",
    }


def test_real_dataset_files_pass(registry):
    for name in registry.names():
        assert check_dataset_files(registry.get(name)) == []


def check_fake(tmp_path: Path, rows: dict) -> list[str]:
    """Build a fake dataset with the given CSV rows and check its files."""
    make_dataset(tmp_path, rows=rows)
    return check_dataset_files(load_registry(tmp_path).get("fake"))


def test_fake_dataset_passes(tmp_path):
    assert check_fake(tmp_path, FAKE_ROWS) == []


def test_missing_column_is_reported(tmp_path):
    rows = {k: v for k, v in FAKE_ROWS.items() if k != "speaker"}
    problems = check_fake(tmp_path, rows)
    assert any("missing column(s) ['speaker']" in p for p in problems)


def test_undeclared_label_is_reported(tmp_path):
    rows = {**FAKE_ROWS, "label": ["healthy", "sick", "unsure", "sick"]}
    problems = check_fake(tmp_path, rows)
    assert any("not declared" in p and "unsure" in p for p in problems)


def test_declared_label_never_found_is_reported(tmp_path):
    rows = {**FAKE_ROWS, "label": ["healthy"] * 4}
    problems = check_fake(tmp_path, rows)
    assert any("never found" in p and "sick" in p for p in problems)


def test_empty_speaker_id_is_reported(tmp_path):
    rows = {**FAKE_ROWS, "speaker": ["s1", None, " ", "s4"]}
    problems = check_fake(tmp_path, rows)
    assert any("2 row(s) without a speaker ID" in p for p in problems)


def test_missing_file_is_reported(tmp_path):
    folder = make_dataset(tmp_path)
    (folder / "all.csv").unlink()
    problems = check_dataset_files(load_registry(tmp_path).get("fake"))
    assert any("file not found" in p for p in problems)


# --- check_form --------------------------------------------------------------


def test_example_form_passes(form, registry):
    assert check_form(form, registry) == []


def test_unknown_dataset_in_form(form, registry):
    form.data.dataset = "svd"
    problems = check_form(form, registry)
    assert len(problems) == 1 and "unknown dataset 'svd'" in problems[0]


def test_unknown_extra_dataset_in_form(form, registry):
    form.data.extra_datasets = ["modma"]
    assert any("unknown dataset 'modma'" in p for p in check_form(form, registry))


def test_extra_dataset_must_not_repeat_main(form, registry):
    form.data.extra_datasets = ["dementianet"]
    assert any("must not repeat" in p for p in check_form(form, registry))


def test_wrong_target_in_form(form, registry):
    form.data.target = "diagnosis"
    assert any(
        p.startswith("data.dataset:") and "'dementia'" in p
        for p in check_form(form, registry)
    )


def test_wrong_speaker_column_in_form(form, registry):
    form.data.speaker_column = "ID"
    assert any(
        "speaker IDs in column 'speaker'" in p for p in check_form(form, registry)
    )


def test_unknown_label_in_form(form, registry):
    form.data.labels = ["dementia", "control"]
    assert any(
        p.startswith("data.labels:") and "control" in p
        for p in check_form(form, registry)
    )


def test_mismatched_official_files_in_form(form, registry):
    form.split.official_split.dev = "dementianet_dev.csv"
    assert any(
        p.startswith("split.official_split:") for p in check_form(form, registry)
    )


def test_official_split_on_dataset_without_one(tmp_path):
    make_dataset(tmp_path)
    fake_registry = load_registry(tmp_path)
    raw = yaml.safe_load(EXAMPLE_FORM.read_text(encoding="utf-8"))
    raw["data"].update(
        dataset="fake",
        target="label",
        labels=["healthy", "sick"],
        positive_label="sick",
    )
    problems = check_form(StudyForm.model_validate(raw), fake_registry)
    assert problems == ["split.split_mode: fake has no official split"]


def test_unknown_filter_column_in_form(form, registry):
    form.data.filters = {"task": ["picture"]}
    problems = check_form(form, registry)
    assert len(problems) == 3  # one per official CSV
    assert all("column 'task'" in p for p in problems)
