"""Tests for nkululeko/autostudy/manifest.py (F8: manifest, attempt log, test lock)."""

import json
from dataclasses import dataclass, fields
from pathlib import Path

import pytest

from nkululeko.autostudy import manifest as manifest_module
from nkululeko.autostudy.compiler import compile_study
from nkululeko.autostudy.form import load_form
from nkululeko.autostudy.manifest import (
    ATTEMPT_STATUSES,
    ATTEMPTS_FILE,
    LLM_CALL_KEYS,
    Attempt,
    Manifest,
)
from nkululeko.autostudy.manifest import TestLockError as LockError
from nkululeko.autostudy.manifest import append_jsonl, read_attempts
from nkululeko.autostudy.registry import load_registry

# TestLockError is imported as LockError: pytest would otherwise try to
# collect it as a test class, because its name starts with "Test".

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "autostudy" / "dementianet_form.yaml"


@pytest.fixture
def fixed_versions(monkeypatch):
    """Make the recorded versions independent of the machine."""
    monkeypatch.setattr(manifest_module, "package_versions", lambda: {"numpy": "1"})
    monkeypatch.setattr(manifest_module, "nkululeko_commit", lambda: "abc123")


@pytest.fixture(scope="module")
def studies(tmp_path_factory):
    """The DementiaNet example compiled for search and final, in one folder."""
    out = tmp_path_factory.mktemp("study")
    registry = load_registry(REPO / "data")
    form = load_form(EXAMPLE)
    search = compile_study(form, registry, out, "search", [0, 1, 2])
    final = compile_study(form, registry, out, "final", [0, 1])
    return out, search, final


@pytest.fixture
def manifest(studies, fixed_versions, tmp_path):
    """A fresh manifest for the compiled study, saved in tmp_path."""
    out, search, final = studies
    made = Manifest.create(out, search, [0, 1, 2])
    made.path = tmp_path / "manifest.json"
    made.add_inis(final.ini_paths)
    return made


def test_create_records_versions_hashes_and_inis(manifest, studies):
    out, search, final = studies
    assert manifest.nkululeko_commit == "abc123"
    assert manifest.packages == {"numpy": "1"}
    assert manifest.split_hashes == search.split_hashes
    assert manifest.test_path_hash == search.test_path_hash
    assert set(manifest.ini_hashes) == {p.name for p in search.ini_paths} | {
        p.name for p in final.ini_paths
    }
    assert manifest.seeds == [0, 1, 2]
    assert not manifest.test_lock_released and manifest.test_access == 0


def test_save_and_load_round_trip(manifest):
    manifest.save()
    again = Manifest.load(manifest.path)
    assert again == manifest
    assert not manifest.path.with_suffix(".json.tmp").exists()


def test_search_inis_pass_the_lock(manifest, studies):
    out, search, final = studies
    for ini in search.ini_paths:
        manifest.before_run(ini.read_text())
    assert manifest.test_access == 0


def test_closed_lock_refuses_a_test_ini(manifest, studies):
    out, search, final = studies
    with pytest.raises(LockError, match="lock is closed"):
        manifest.before_run(final.ini_paths[0].read_text())
    assert manifest.test_access == 0


def test_open_lock_counts_every_test_run(manifest, studies):
    out, search, final = studies
    manifest.release_test_lock(20)
    for _ in range(10):
        for ini in final.ini_paths:  # 2 INIs x 10 = 20 runs
            manifest.before_run(ini.read_text())
    assert manifest.test_access == 20
    assert manifest.check_test_access() == []
    assert Manifest.load(manifest.path).test_access == 20  # saved at once


def test_lock_is_released_only_once(manifest):
    manifest.release_test_lock(20)
    with pytest.raises(LockError, match="already released"):
        manifest.release_test_lock(20)


def test_check_test_access_reports_a_mismatch(manifest, studies):
    out, search, final = studies
    manifest.release_test_lock(30)  # 20 final + 10 null expected
    for ini in final.ini_paths:
        manifest.before_run(ini.read_text())
    assert manifest.check_test_access() == [
        "2 runs used the test set, but 30 were expected (S3)"
    ]


def test_llm_calls_keep_only_safe_fields(manifest):
    secret = "sk-THIS-MUST-NEVER-BE-STORED"

    @dataclass
    class Call:
        server: str
        model: str
        api_key: str

    manifest.add_llm_calls(
        [
            {"server": "http://localhost:8000/v1", "model": "qwen", "api_key": secret},
            Call("https://api.example.com/v1", "m", secret),
        ]
    )
    manifest.save()
    text = manifest.path.read_text()
    assert secret not in text
    assert manifest.llm_calls[0]["server"] == "http://localhost:8000/v1"
    assert set(manifest.llm_calls[1]) == set(LLM_CALL_KEYS)


# --- Attempt log ----------------------------------------------------------------


def make_attempt(number: int) -> Attempt:
    """A search attempt with validation metrics."""
    return Attempt(
        id=number,
        time="2026-12-09T00:00:00+00:00",
        form_hash="872feeb7",
        change="balancing: none -> smote",
        rationale="classes are unbalanced",
        proposer="coordinate",
        seeds=[0, 1, 2],
        status="ok",
        metrics={"uar": 0.61, "acc": 0.6},
        wall_s=12.5,
        ini_paths=["ini/a.ini"],
        log_paths=["ini/a.log"],
        threads={"OMP_NUM_THREADS": "1"},
        dimension="balancing",
        value="smote",
        side_effects=[],
        seed_metrics=[{"uar": 0.6}, {"uar": 0.62}, {"uar": 0.61}],
        kept=True,
        parent_key="aa11",
        form_key="bb22",
        error=None,
    )


def test_attempts_round_trip(tmp_path):
    path = tmp_path / ATTEMPTS_FILE
    assert read_attempts(path) == []
    for number in (1, 2, 3):
        append_jsonl(path, make_attempt(number))
    attempts = read_attempts(path)
    assert [a.id for a in attempts] == [1, 2, 3]
    assert attempts[0] == make_attempt(1)
    assert len(path.read_text().splitlines()) == 3


def test_append_jsonl_accepts_dicts(tmp_path):
    path = tmp_path / "final.jsonl"
    append_jsonl(path, {"seed": 0, "metrics": {"uar": 0.7}, "ini": Path("x.ini")})
    assert json.loads(path.read_text()) == {
        "ini": "x.ini",
        "metrics": {"uar": 0.7},
        "seed": 0,
    }


def test_attempt_has_no_field_for_test_scores():
    """The proposer reads attempts; it must never see a test score."""
    names = {f.name for f in fields(Attempt)}
    assert not any("test" in name for name in names)
    # The F5 fields are there, and covered by the check above.
    assert {"seed_metrics", "kept", "form_key", "error"} <= names


def test_attempt_statuses_are_fixed():
    assert ATTEMPT_STATUSES == (
        "ok",
        "refused",
        "inconclusive_budget",
        "crash",
        "config_error",
        "duplicate",
    )
