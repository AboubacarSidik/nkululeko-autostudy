"""Tests for nkululeko/autostudy/known_traps.py (F6x) and its use in validate_ini."""

import configparser

import pytest

from nkululeko.autostudy.known_traps import KNOWN_TRAPS, check_traps
from nkululeko.autostudy.validate import load_key_schema, validate_ini

BALANCING = (
    "EXP.balancing crashes Nkululeko (Util has no balance_data); "
    "use [FEATS] balancing = smote instead"
)
SAVE_TEST = (
    "save_test is written relative to the folder Nkululeko is started from; "
    "use an absolute path"
)


def cfg_of(text: str) -> configparser.ConfigParser:
    """Parse INI text."""
    cfg = configparser.ConfigParser()
    cfg.read_string(text)
    return cfg


@pytest.mark.parametrize("value", ["True", "smote", "False"])
def test_any_exp_balancing_is_a_trap(value):
    issues = check_traps(cfg_of(f"[EXP]\nbalancing = {value}\n"))
    assert [(i.section, i.key, i.kind, i.message) for i in issues] == [
        ("EXP", "balancing", "known_trap", BALANCING)
    ]


def test_relative_save_test_is_a_trap():
    issues = check_traps(cfg_of("[EXP]\nsave_test = preds/x.csv\n"))
    assert [(i.key, i.message) for i in issues] == [("save_test", SAVE_TEST)]


def test_absolute_save_test_is_fine():
    assert check_traps(cfg_of("[EXP]\nsave_test = /abs/preds/x.csv\n")) == []


def test_an_ini_without_the_keys_is_fine():
    assert check_traps(cfg_of("[EXP]\nname = x\n[FEATS]\nbalancing = smote\n")) == []


def test_validate_ini_reports_traps():
    issues = validate_ini(cfg_of("[EXP]\nbalancing = True\n"), load_key_schema())
    assert [str(i) for i in issues] == [f"[EXP] balancing: {BALANCING}"]


def test_every_trap_names_a_real_nkululeko_key():
    """A typo in KNOWN_TRAPS would make its rule silently dead."""
    schema = load_key_schema()
    for section, key, _, _ in KNOWN_TRAPS:
        assert key in schema.keys[section], f"{section}.{key}"
