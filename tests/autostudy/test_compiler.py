"""Tests for nkululeko/autostudy/compiler.py and ini_text.py (F3b: the compiler).

Golden files: tests/autostudy/golden/*.ini hold reviewed INIs. A test compiles
the example forms and compares byte for byte, after replacing the output
folder with <OUT> and the repository with <REPO>. To update them after an
intended change, run with AUTOSTUDY_UPDATE_GOLDEN=1 and review the diff.
"""

import configparser
import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nkululeko.autostudy.compiler import compile_study, form_hash
from nkululeko.autostudy.form import load_form
from nkululeko.autostudy.ini_text import SEEDED_MODELS, check_test_lock
from nkululeko.autostudy.registry import load_registry
from nkululeko.autostudy.rules import CompileError, never_written
from nkululeko.autostudy.splits import assert_speaker_disjoint
from nkululeko.autostudy.validate import load_key_schema, validate_ini

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples" / "autostudy"
GOLDEN = Path(__file__).parent / "golden"


@pytest.fixture(scope="module")
def registry():
    """The real registry (CSV files only; no audio is read)."""
    return load_registry(REPO / "data")


def example(name: str):
    """A fresh copy of an example form."""
    return load_form(EXAMPLES / f"{name}_form.yaml")


def parse(path: Path) -> configparser.ConfigParser:
    """Read a compiled INI."""
    cfg = configparser.ConfigParser()
    cfg.read(path)
    return cfg


def golden_text(path: Path, out_dir: Path) -> str:
    """INI text with machine-specific folders replaced by placeholders."""
    text = path.read_text(encoding="utf-8")
    return text.replace(str(out_dir.resolve()), "<OUT>").replace(str(REPO), "<REPO>")


# --- Golden files ---------------------------------------------------------------

GOLDEN_CASES = [
    # (example form, mode, seeds, compiled file, golden file)
    ("dementianet", "search", [0], "search_{h}_seed0.ini", "dementianet_search_seed0"),
    ("dementianet", "final", [0], "final_seed0.ini", "dementianet_final_seed0"),
    ("dementianet", "null", [0], "null_0.ini", "dementianet_null_0"),
    (
        "dementiabank",
        "search",
        [0],
        "search_{h}_seed0.ini",
        "dementiabank_search_seed0",
    ),
    ("dementiabank", "final", [1], "final_seed1.ini", "dementiabank_final_seed1"),
]


@pytest.mark.parametrize("name, mode, seeds, compiled, golden", GOLDEN_CASES)
def test_golden_files(registry, tmp_path, name, mode, seeds, compiled, golden):
    form = example(name)
    compile_study(form, registry, tmp_path, mode, seeds)
    path = tmp_path / "ini" / compiled.format(h=form_hash(form)[:8])
    text = golden_text(path, tmp_path)
    expected = GOLDEN / f"{golden}.ini"
    if os.environ.get("AUTOSTUDY_UPDATE_GOLDEN") == "1":
        expected.write_text(text, encoding="utf-8")
    assert text == expected.read_text(encoding="utf-8")


# --- Every INI is valid, safe and locked ----------------------------------------


@pytest.fixture(scope="module")
def all_compiled(registry, tmp_path_factory):
    """Both examples compiled in all three modes: {(name, mode): (out, study)}."""
    compiled = {}
    for name in ("dementianet", "dementiabank"):
        for mode, seeds in (("search", [0, 1, 2]), ("final", [0, 1]), ("null", [0, 1])):
            out = tmp_path_factory.mktemp(f"{name}_{mode}")
            compiled[(name, mode)] = (
                out,
                compile_study(example(name), registry, out, mode, seeds),
            )
    return compiled


def test_every_ini_passes_the_validator(all_compiled):
    schema = load_key_schema()
    for out, study in all_compiled.values():
        for path in study.ini_paths:
            assert validate_ini(parse(path), schema) == [], path.name


def test_every_ini_forces_s6_and_writes_nothing_forbidden(all_compiled):
    for out, study in all_compiled.values():
        for path in study.ini_paths:
            cfg = parse(path)
            assert cfg["EXP"]["sample_selection"] == "train"
            assert never_written(cfg) == []


def test_search_inis_never_name_the_test_file(all_compiled, registry):
    """S3: checked as text over every search INI the suite compiles."""
    for name in ("dementianet", "dementiabank"):
        out, study = all_compiled[(name, "search")]
        official_test = registry.get(name).meta.official_split.test
        for path in study.ini_paths:
            text = path.read_text()
            assert "test.csv" not in text
            assert official_test not in text
            assert str(study.split_paths["test"]) not in text


def test_final_and_null_inis_use_the_locked_test_file(all_compiled):
    for (name, mode), (out, study) in all_compiled.items():
        if mode == "search":
            continue
        for path in study.ini_paths:
            assert parse(path)["DATA"]["test"] == str(study.split_paths["test"])


def test_exp_names_are_unique(all_compiled):
    names = [
        parse(path)["EXP"]["name"]
        for out, study in all_compiled.values()
        for path in study.ini_paths
    ]
    assert len(names) == len(set(names))


def test_every_ini_switches_off_split_reuse(all_compiled):
    """F6x: Nkululeko must never reuse a cached split from another seed."""
    out, study = all_compiled[("dementianet", "search")]
    seed0, seed1 = parse(study.ini_paths[0]), parse(study.ini_paths[1])
    assert seed0["DATA"]["no_reuse"] == seed1["DATA"]["no_reuse"] == "True"
    assert seed0["EXP"]["name"] != seed1["EXP"]["name"]
    for out, study in all_compiled.values():
        for path in study.ini_paths:
            assert parse(path)["DATA"]["no_reuse"] == "True", path.name


def test_check_test_lock_refuses_a_test_path():
    check_test_lock("dev = /x/seed0_dev.csv", ["/x/test.csv", "test.csv"])
    with pytest.raises(CompileError, match="S3"):
        check_test_lock("dev = /x/test.csv", ["/x/test.csv", "test.csv"])


# --- DementiaNet: the official split fails S1 -----------------------------------


def test_dementianet_resplit_divergence_and_locked_test(all_compiled, registry):
    out, study = all_compiled[("dementianet", "search")]
    s1 = [d for d in study.divergences if d.rule == "S1"]
    assert len(s1) == 1
    assert s1[0].reason == "the official train and dev share 18 speakers"
    assert "23 dev speakers" in s1[0].applied
    assert "| S1 |" in (out / "divergences.md").read_text()
    official = pd.read_csv(
        registry.get("dementianet").folder / "dementianet_test.csv",
        dtype=str,
        keep_default_na=False,
    )
    written = pd.read_csv(study.split_paths["test"], dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(written, official)
    for seed in (0, 1, 2):
        parts = {
            part: pd.read_csv(study.split_paths[f"seed{seed}_{part}"])
            for part in ("train", "dev")
        }
        assert_speaker_disjoint({**parts, "test": written}, "speaker")


def test_dementianet_is_flagged_under_powered(all_compiled):
    out, study = all_compiled[("dementianet", "search")]
    assert any("25 speakers" in note for note in study.notes)


def test_dementiabank_seed0_is_the_official_split(all_compiled, registry):
    out, study = all_compiled[("dementiabank", "search")]
    assert [d.rule for d in study.divergences] == []
    folder = registry.get("dementiabank").folder
    for part, official in (
        ("train", "dementiabank_train"),
        ("dev", "dementiabank_val"),
    ):
        written = pd.read_csv(study.split_paths[f"seed0_{part}"])
        original = pd.read_csv(folder / f"{official}.csv")
        pd.testing.assert_frame_equal(written, original)


# --- Determinism and seeds ------------------------------------------------------


def test_compiling_twice_gives_the_same_bytes(registry, tmp_path):
    first = compile_study(
        example("dementianet"), registry, tmp_path / "a", "search", [0, 1]
    )
    again = compile_study(
        example("dementianet"), registry, tmp_path / "b", "search", [0, 1]
    )
    assert first.split_hashes == again.split_hashes
    for one, two in zip(first.ini_paths, again.ini_paths):
        assert golden_text(one, tmp_path / "a") == golden_text(two, tmp_path / "b")


def test_seeds_change_train_and_dev_but_not_test(all_compiled):
    out, study = all_compiled[("dementianet", "search")]
    hashes = study.split_hashes
    assert len({hashes[f"seed{s}_train"] for s in (0, 1, 2)}) == 3
    assert len({hashes[f"seed{s}_dev"] for s in (0, 1, 2)}) == 3
    assert study.test_path_hash == hashes["test"]


# --- Null mode (S5) -------------------------------------------------------------


def test_null_mode_shuffles_training_labels_by_speaker(all_compiled):
    out, study = all_compiled[("dementianet", "null")]
    for perm in (0, 1):
        original = pd.read_csv(out / "splits" / f"seed{perm}_train.csv")
        shuffled = pd.read_csv(study.split_paths[f"null{perm}_train"])
        assert parse(study.ini_paths[perm])["DATA"]["train"] == str(
            study.split_paths[f"null{perm}_train"]
        )
        assert (shuffled.groupby("speaker")["dementia"].nunique() == 1).all()
        speakers_per_label = lambda df: df.groupby("dementia")["speaker"].nunique()
        assert speakers_per_label(shuffled).equals(speakers_per_label(original))
        assert not shuffled["dementia"].equals(original["dementia"])


# --- Leaky and refused forms ----------------------------------------------------


def test_leaky_form_gives_one_divergence_per_rule(registry, tmp_path):
    form = example("dementiabank")
    form.split.split_mode = "random"
    form.split.official_split = None
    form.split.test_share = 0.2
    form.split.dev_share = 0.2
    form.evaluation.choose_on = "test"
    form.evaluation.report = "best_seed"
    form.evaluation.seeds = 5
    form.features.sample_selection = "all"
    study = compile_study(form, registry, tmp_path, "search", [0])
    assert [d.rule for d in study.divergences] == ["R1", "R2", "R3", "R4", "R6"]
    table = (tmp_path / "divergences.md").read_text()
    for rule in ("R1", "R2", "R3", "R4", "R6"):
        assert f"| {rule} |" in table


def test_refused_form_lists_every_problem(registry, tmp_path):
    form = example("dementianet")
    form.model.model_type = "svmm"
    form.features.scale = "zscore"
    with pytest.raises(CompileError) as error:
        compile_study(form, registry, tmp_path, "search", [0])
    assert len(error.value.problems) == 2
    assert not (tmp_path / "ini").exists()  # nothing written


def write_fake_dataset(data_dir: Path, speakers: list) -> None:
    """A registered dataset with a full CSV only (no official split)."""
    folder = data_dir / "fake"
    folder.mkdir(parents=True)
    descr = {"name": "fake", "description": "x", "access": "public", "license": "MIT"}
    (folder / "descr.yml").write_text(yaml.safe_dump(descr))
    meta = {
        "label_column": "label",
        "labels": ["a", "b"],
        "speaker_column": "spk",
        "official_split": None,
        "full_csv": "all.csv",
        "audio_path": "./",
        "notes": [],
    }
    (folder / "autostudy.yml").write_text(yaml.safe_dump(meta))
    rows = [
        {"file": f"{i}.wav", "label": "a" if i % 2 else "b", "spk": spk}
        for i, spk in enumerate(speakers)
    ]
    pd.DataFrame(rows).to_csv(folder / "all.csv", index=False)


def fake_form():
    """The example form pointed at the fake dataset, resampled split."""
    form = example("dementianet")
    form.data.dataset = "fake"
    form.data.target = "label"
    form.data.labels = ["a", "b"]
    form.data.positive_label = "a"
    form.data.speaker_column = "spk"
    form.split.split_mode = "speaker_resample"
    form.split.official_split = None
    form.split.test_share = 0.2
    form.split.dev_share = 0.25
    return form


def test_missing_speaker_ids_stop_compilation(tmp_path):
    write_fake_dataset(tmp_path / "data", ["s1", "", "s3", None] * 5)
    registry = load_registry(tmp_path / "data")
    with pytest.raises(CompileError, match="R7"):
        compile_study(fake_form(), registry, tmp_path / "out", "search", [0])


def test_speaker_column_is_renamed_and_noted(tmp_path):
    speakers = [f"p{i // 2}" for i in range(40)]  # 20 speakers, 2 rows each
    write_fake_dataset(tmp_path / "data", speakers)
    registry = load_registry(tmp_path / "data")
    study = compile_study(fake_form(), registry, tmp_path / "out", "final", [0])
    assert any("renamed to 'speaker'" in note for note in study.notes)
    train = pd.read_csv(study.split_paths["seed0_train"])
    assert "speaker" in train.columns and "spk" not in train.columns
    test = pd.read_csv(study.split_paths["test"])
    assert test["speaker"].nunique() == 4  # 20 % of 20 speakers


# --- Model seeds (S4) -----------------------------------------------------------


def test_seeded_models_get_random_seed_in_final_mode_only(registry, tmp_path):
    form = example("dementianet")
    form.model.model_type = "mlp"
    form.model.model_params = {"layers": "{'l1': 16}"}
    final = compile_study(form, registry, tmp_path / "f", "final", [3])
    assert parse(final.ini_paths[0])["MODEL"]["random_seed"] == "3"
    search = compile_study(form, registry, tmp_path / "s", "search", [0])
    assert "random_seed" not in parse(search.ini_paths[0])["MODEL"]
    xgb = compile_study(example("dementianet"), registry, tmp_path / "x", "final", [3])
    assert "random_seed" not in parse(xgb.ini_paths[0])["MODEL"]


@pytest.mark.parametrize("model", SEEDED_MODELS)
def test_seeded_models_really_read_random_seed(model):
    """Cross-check SEEDED_MODELS against the Nkululeko model code."""
    files = {
        "mlp": "model_mlp.py",
        "mlp_reg": "model_mlp_regression.py",
        "adm": "model_adm.py",
        "aasist": "model_aasist.py",
        "lstm": "rnn_core.py",
        "lstm_reg": "rnn_core.py",
    }
    source = (REPO / "nkululeko" / "models" / files[model]).read_text()
    assert '"random_seed"' in source
