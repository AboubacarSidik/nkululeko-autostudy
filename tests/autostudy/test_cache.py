"""Tests for nkululeko/autostudy/cache.py and the compiler's import mode (F5w).

The warm-up tests run the fake Nkululeko (mode "warmup", chosen through the
environment variable FAKE_NKULULEKO_BEHAVE). The compiler tests use the real
DementiaNet CSVs (no audio is read). One slow test runs the real Nkululeko
on the 8 short files in data/test/audio and checks that importing warm-up
features gives the same result as extracting them.
"""

import configparser
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from nkululeko.autostudy.cache import (
    WARMUP_TARGET,
    WarmupError,
    check_table,
    pool_table,
    sample_path,
    warm_up,
    warmup_ini,
)
from nkululeko.autostudy.compiler import compile_study, form_hash
from nkululeko.autostudy.form import StudyForm, load_form
from nkululeko.autostudy.registry import load_registry
from nkululeko.autostudy.rules import CompileError
from nkululeko.autostudy.runner import run_ini
from nkululeko.autostudy.splits import sha256_file
from nkululeko.autostudy.validate import load_key_schema, validate_ini

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples" / "autostudy"
GOLDEN = Path(__file__).parent / "golden"
FAKE = [sys.executable, str(Path(__file__).parent / "fake_nkululeko.py"), "--config"]


def fake_env(behave: str) -> dict:
    """The environment that tells the fake Nkululeko what to do."""
    return {**os.environ, "FAKE_NKULULEKO_BEHAVE": behave}


def parse_text(text: str) -> configparser.ConfigParser:
    """Read INI text."""
    cfg = configparser.ConfigParser()
    cfg.read_string(text)
    return cfg


# --- pool_table and warmup_ini --------------------------------------------------


def write_split(path: Path, files: list[str], speakers: list[str]) -> Path:
    """A split CSV as the compiler writes it (file, label, speaker)."""
    pd.DataFrame({"file": files, "label": "x", "speaker": speakers}).to_csv(
        path, index=False
    )
    return path


def test_pool_table_joins_splits_once_with_a_dummy_label(tmp_path):
    train = write_split(tmp_path / "train.csv", ["1.wav", "2.wav"], ["s1", "s2"])
    dev = write_split(tmp_path / "dev.csv", ["3.wav", "1.wav"], ["s3", "s1"])
    table = pool_table([train, dev])
    assert list(table["file"]) == ["1.wav", "2.wav", "3.wav"]
    assert list(table["speaker"]) == ["s1", "s2", "s3"]
    assert list(table[WARMUP_TARGET]) == ["a", "b", "a"]
    assert list(table.columns) == ["file", "speaker", WARMUP_TARGET]  # no labels


def test_pool_table_keeps_segments(tmp_path):
    path = tmp_path / "seg.csv"
    pd.DataFrame(
        {
            "file": ["1.wav", "1.wav"],
            "start": ["0 days", "0 days 00:00:01"],
            "end": ["0 days 00:00:01", "0 days 00:00:02"],
            "speaker": ["s1", "s1"],
        }
    ).to_csv(path, index=False)
    table = pool_table([path])
    assert len(table) == 2  # two segments of one file are two samples
    assert list(table.columns)[:3] == ["file", "start", "end"]


def test_warmup_ini_is_valid_and_never_reuses(tmp_path):
    text = warmup_ini(
        "os", tmp_path / "pool.csv", tmp_path / "probe.csv", Path("/audio"), tmp_path
    )
    cfg = parse_text(text)
    assert validate_ini(cfg, load_key_schema()) == []
    assert cfg["DATA"]["databases"] == "['pool', 'probe']"
    assert cfg["DATA"]["pool.split_strategy"] == "train"
    assert cfg["DATA"]["probe.split_strategy"] == "test"
    assert cfg["DATA"]["no_reuse"] == "True"
    assert cfg["FEATS"]["type"] == "['os']"
    assert cfg["FEATS"]["no_reuse"] == "True"
    assert cfg["FEATS"]["store_format"] == "csv"
    assert cfg["DATA"]["target"] == WARMUP_TARGET


def test_check_table_finds_missing_files_and_extra_rows(tmp_path):
    pool = pd.DataFrame({"file": ["1.wav", "2.wav"]})
    table = tmp_path / "t.csv"
    pd.DataFrame({"file": [sample_path(Path("/a"), "1.wav")] * 2}).to_csv(table)
    problems = check_table(table, pool, Path("/a"))
    assert problems[0].startswith("t.csv: 1 of 2 pool files have no features")
    assert len(problems) == 1  # 2 rows for 2 samples: the count alone is fine
    pd.DataFrame(
        {"file": [sample_path(Path("/a"), f) for f in ["1.wav", "2.wav"]] * 2}
    ).to_csv(table)
    assert check_table(table, pool, Path("/a")) == ["t.csv: 4 rows for 2 pool samples"]


# --- warm_up with the fake Nkululeko --------------------------------------------


@pytest.fixture
def splits(tmp_path):
    """Two small split CSVs: 4 pool files."""
    train = write_split(tmp_path / "train.csv", ["1.wav", "2.wav"], ["s1", "s2"])
    dev = write_split(tmp_path / "dev.csv", ["3.wav", "4.wav"], ["s3", "s4"])
    return [train, dev]


def test_warm_up_writes_one_table_per_type_and_a_record(tmp_path, splits):
    cache = tmp_path / "cache"
    tables = warm_up(
        ["praat", "os"],
        splits,
        Path("/audio"),
        cache,
        timeout_s=30,
        env=fake_env("warmup"),
        command=FAKE,
    )
    assert tables == {"praat": cache / "praat.csv", "os": cache / "os.csv"}
    table = pd.read_csv(tables["os"])
    assert list(table["file"]) == [f"/audio/{i}.wav" for i in (1, 2, 3, 4)]
    record = json.loads((cache / "warmup.json").read_text())
    assert record["os"]["rows"] == 4
    assert record["os"]["sha256"] == sha256_file(tables["os"])
    assert record["os"]["threads"]["OMP_NUM_THREADS"] == "1"
    assert (cache / "warmup" / "warmup_praat.ini").is_file()


def test_warm_up_refuses_a_table_with_a_missing_file(tmp_path, splits):
    with pytest.raises(WarmupError, match="1 of 4 pool files have no features"):
        warm_up(
            ["os"],
            splits,
            Path("/audio"),
            tmp_path / "cache",
            timeout_s=30,
            env=fake_env("warmup_drop_row"),
            command=FAKE,
        )
    assert not (tmp_path / "cache" / "os.csv").exists()


def test_warm_up_reports_a_failed_run(tmp_path, splits):
    with pytest.raises(WarmupError, match="os: crash"):
        warm_up(
            ["os"],
            splits,
            Path("/audio"),
            tmp_path / "cache",
            timeout_s=30,
            env=fake_env("crash"),
            command=FAKE,
        )


def test_warm_up_needs_two_samples(tmp_path):
    one = write_split(tmp_path / "one.csv", ["1.wav"], ["s1"])
    with pytest.raises(WarmupError, match="at least 2 needed"):
        warm_up(["os"], [one], Path("/a"), tmp_path / "c", timeout_s=30)


# --- The compiler's import mode -------------------------------------------------


@pytest.fixture(scope="module")
def registry():
    """The real registry (CSV files only; no audio is read)."""
    return load_registry(REPO / "data")


@pytest.fixture(scope="module")
def dementianet(registry, tmp_path_factory):
    """DementiaNet compiled once without tables: its split files and audio folder."""
    out = tmp_path_factory.mktemp("plain")
    form = load_form(EXAMPLES / "dementianet_form.yaml")
    study = compile_study(form, registry, out, "final", [0, 1])
    info = registry.get("dementianet")
    audio = (info.folder / info.meta.audio_path).resolve()
    return study.split_paths, audio


def write_table(path: Path, csvs: list[Path], audio: Path, drop: int = 0) -> Path:
    """A feature table with one row per file of these split CSVs."""
    files = []
    for csv in csvs:
        files += [sample_path(audio, f) for f in pd.read_csv(csv)["file"]]
    files = list(dict.fromkeys(files))[drop:]
    pd.DataFrame(
        {"file": files, "start": "0 days", "end": "0 days 00:00:01", "f1": 0.0}
    ).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def pool_tables(dementianet, tmp_path_factory):
    """Praat and os tables of the pool (train + dev), never the test set."""
    paths, audio = dementianet
    folder = tmp_path_factory.mktemp("tables")
    pool = [paths["seed0_train"], paths["seed0_dev"]]
    return {
        "praat": write_table(folder / "praat.csv", pool, audio),
        "os": write_table(folder / "os.csv", pool, audio),
    }


def example():
    return load_form(EXAMPLES / "dementianet_form.yaml")


def test_import_mode_golden_ini(registry, pool_tables, tmp_path):
    """The import lines, reviewed once in golden/dementianet_search_import_seed0.ini.

    The tables live outside the output folder, so their folder is replaced
    by <TABLES>.
    """
    form = example()
    study = compile_study(
        form, registry, tmp_path, "search", [0], feature_tables=pool_tables
    )
    path = tmp_path / "ini" / f"search_{form_hash(form)[:8]}_seed0.ini"
    text = path.read_text(encoding="utf-8")
    text = text.replace(str(tmp_path.resolve()), "<OUT>").replace(str(REPO), "<REPO>")
    text = text.replace(str(pool_tables["praat"].parent.resolve()), "<TABLES>")
    expected = GOLDEN / "dementianet_search_import_seed0.ini"
    if os.environ.get("AUTOSTUDY_UPDATE_GOLDEN") == "1":
        expected.write_text(text, encoding="utf-8")
    assert text == expected.read_text(encoding="utf-8")
    assert validate_ini(parse_text(path.read_text()), load_key_schema()) == []
    assert study.split_hashes["features_praat"] == sha256_file(pool_tables["praat"])
    assert "features_os" not in study.split_hashes  # only the form's types
    assert any("imported from" in note for note in study.notes)


def test_two_feature_types_import_two_tables_in_form_order(
    registry, pool_tables, tmp_path
):
    form = example()
    form.features.feature_types = ["os", "praat"]
    study = compile_study(
        form, registry, tmp_path, "search", [0], feature_tables=pool_tables
    )
    cfg = parse_text(study.ini_paths[0].read_text())
    assert cfg["FEATS"]["type"] == "['import']"
    assert cfg["FEATS"]["import_file"] == repr(
        [str(pool_tables["os"]), str(pool_tables["praat"])]
    )
    assert cfg["FEATS"]["import_files_append"] == "False"


def test_without_tables_nothing_changes(registry, tmp_path):
    study = compile_study(example(), registry, tmp_path, "search", [0])
    cfg = parse_text(study.ini_paths[0].read_text())
    assert cfg["FEATS"]["type"] == "['praat']"
    assert "import_file" not in cfg["FEATS"]
    assert not any(key.startswith("features_") for key in study.split_hashes)


def test_a_missing_table_is_refused(registry, pool_tables, tmp_path):
    with pytest.raises(CompileError, match="no warm-up table for 'praat'"):
        compile_study(
            example(),
            registry,
            tmp_path,
            "search",
            [0],
            feature_tables={"os": pool_tables["os"]},
        )


def test_a_table_missing_a_file_is_refused(registry, dementianet, tmp_path):
    paths, audio = dementianet
    short = write_table(
        tmp_path / "praat.csv", [paths["seed0_train"], paths["seed0_dev"]], audio, 1
    )
    with pytest.raises(CompileError, match="has no row for 1 files"):
        compile_study(
            example(),
            registry,
            tmp_path / "out",
            "search",
            [0],
            feature_tables={"praat": short},
        )


def test_a_search_table_with_test_files_is_refused(registry, dementianet, tmp_path):
    """S3: the test audio stays untouched until the lock is released."""
    paths, audio = dementianet
    full = write_table(
        tmp_path / "praat.csv",
        [paths["seed0_train"], paths["seed0_dev"], paths["test"]],
        audio,
    )
    with pytest.raises(CompileError, match="test-set files; a search table"):
        compile_study(
            example(),
            registry,
            tmp_path / "out",
            "search",
            [0],
            feature_tables={"praat": full},
        )


def test_final_mode_needs_and_accepts_the_test_files(registry, dementianet, tmp_path):
    paths, audio = dementianet
    pool_only = write_table(
        tmp_path / "pool.csv", [paths["seed0_train"], paths["seed0_dev"]], audio
    )
    with pytest.raises(CompileError, match="has no row for"):
        compile_study(
            example(),
            registry,
            tmp_path / "a",
            "final",
            [0],
            feature_tables={"praat": pool_only},
        )
    full = write_table(
        tmp_path / "full.csv",
        [paths["seed0_train"], paths["seed0_dev"], paths["test"]],
        audio,
    )
    study = compile_study(
        example(),
        registry,
        tmp_path / "b",
        "final",
        [0],
        feature_tables={"praat": full},
    )
    assert parse_text(study.ini_paths[0].read_text())["FEATS"]["type"] == "['import']"


# --- The real Nkululeko: imported equals extracted -------------------------------


def tiny_dataset(data_dir: Path) -> None:
    """A registered dataset over the 8 shipped files in data/test/audio.

    One speaker per file, labels a and b alternating. The audio is copied
    (3 MB), because the registry reads audio relative to the dataset folder.
    """
    folder = data_dir / "tiny"
    shutil.copytree(REPO / "data" / "test" / "audio", folder / "audio")
    descr = {"name": "tiny", "description": "x", "access": "public", "license": "MIT"}
    (folder / "descr.yml").write_text(yaml.safe_dump(descr))
    meta = {
        "label_column": "label",
        "labels": ["a", "b"],
        "speaker_column": "speaker",
        "official_split": None,
        "full_csv": "all.csv",
        "audio_path": "audio/",
        "notes": [],
    }
    (folder / "autostudy.yml").write_text(yaml.safe_dump(meta))
    files = sorted(p.name for p in (folder / "audio").glob("*.wav"))
    pd.DataFrame(
        {
            "file": files,
            "label": ["a" if i % 2 == 0 else "b" for i in range(len(files))],
            "speaker": [f"p{i}" for i in range(len(files))],
        }
    ).to_csv(folder / "all.csv", index=False)


def tiny_form() -> StudyForm:
    """The example form pointed at the tiny dataset: os features, xgb."""
    data = example().model_dump(mode="python")
    data["data"].update(
        dataset="tiny", target="label", labels=["a", "b"], positive_label="a"
    )
    data["split"].update(
        split_mode="speaker_resample",
        official_split=None,
        test_share=0.25,
        dev_share=0.34,
    )
    data["features"].update(feature_types=["os"], scale="standard")
    return StudyForm.model_validate(data)


@pytest.mark.slow
def test_imported_features_give_the_same_result_as_extracted(tmp_path):
    """Real Nkululeko, no GPU: extract vs. warm-up + import, same predictions."""
    tiny_dataset(tmp_path / "data")
    registry = load_registry(tmp_path / "data")
    form = tiny_form()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    plain = compile_study(form, registry, tmp_path / "plain", "search", [0])
    pool = [plain.split_paths["seed0_train"], plain.split_paths["seed0_dev"]]
    audio = (tmp_path / "data" / "tiny" / "audio").resolve()
    tables = warm_up(["os"], pool, audio, tmp_path / "cache", timeout_s=240, env=env)
    imported = compile_study(
        form, registry, tmp_path / "imported", "search", [0], feature_tables=tables
    )

    a = run_ini(plain.ini_paths[0], timeout_s=240, positive="a", env=env)
    b = run_ini(imported.ini_paths[0], timeout_s=240, positive="a", env=env)
    assert a.status == "ok", a.log_path.read_text()[-2000:]
    assert b.status == "ok", b.log_path.read_text()[-2000:]
    assert len(pd.read_csv(tables["os"])) == 6  # the 6 pool files, no test file
    # json.dumps writes NaN as NaN, so two NaN metrics compare equal here.
    assert json.dumps(a.metrics, sort_keys=True, default=str) == json.dumps(
        b.metrics, sort_keys=True, default=str
    )
    preds_a = pd.read_csv(a.preds_path)["predictions"]
    preds_b = pd.read_csv(b.preds_path)["predictions"]
    assert list(preds_a) == list(preds_b)

    # The training features themselves: same rows, same order, same columns,
    # and the same float32 values (Nkululeko stores os as float32; the
    # imported CSV comes back as float64 holding the same numbers).
    def store(study, name: str) -> pd.DataFrame:
        exp = parse_text(study.ini_paths[0].read_text())["EXP"]["name"]
        return pd.read_pickle(
            Path(study.ini_paths[0]).parents[1] / "nkulu" / exp / "store" / name
        )

    for name in ("feats_train.pkl", "feats_test.pkl"):
        x, y = store(plain, name), store(imported, name)
        assert list(x.index) == list(y.index)
        assert list(x.columns) == list(y.columns)
        assert np.array_equal(
            x.values.astype("float32"), y.values.astype("float32"), equal_nan=True
        )
