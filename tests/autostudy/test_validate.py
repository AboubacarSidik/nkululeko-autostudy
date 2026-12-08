"""Tests for nkululeko/autostudy/validate.py (F4b: INI key and value validator)."""

import ast
import configparser
import json
from pathlib import Path

import pytest

from nkululeko.autostudy import validate, validate_values
from nkululeko.autostudy.validate import (
    KeySchemaError,
    load_key_schema,
    validate_ini,
)
from nkululeko.balance import DataBalancer

REPO = Path(__file__).resolve().parents[2]

# A small INI like the ones the compiler will write: no issues expected.
GOOD_INI = """
[EXP]
root = ./results
name = exp_test
runs = 1
epochs = 1
save = True
sample_selection = train
[DATA]
databases = ['train', 'dev', 'test']
train = ./data/dementianet/dementianet_train.csv
train.type = csv
train.absolute_path = False
train.split_strategy = train
dev = ./data/dementianet/dementianet_val.csv
dev.type = csv
dev.absolute_path = False
dev.split_strategy = train
test = ./data/dementianet/dementianet_test.csv
test.type = csv
test.absolute_path = False
test.split_strategy = test
target = dementia
labels = ['dementia', 'nodementia']
[FEATS]
type = ['praat', 'wav2vec2-large-robust-ft-swbd-300h']
scale = speaker
balancing = smote
[MODEL]
type = xgb
"""


@pytest.fixture(scope="module")
def schema():
    """The key inventory shipped with Nkululeko."""
    return load_key_schema()


def parse(text: str) -> configparser.ConfigParser:
    """Read INI text the way Nkululeko does (a plain ConfigParser)."""
    cfg = configparser.ConfigParser()
    cfg.read_string(text)
    return cfg


def issues_for(text: str, schema) -> list[str]:
    """Validate INI text; return the issues as strings."""
    return [str(issue) for issue in validate_ini(parse(text), schema)]


def edited(old: str, new: str) -> str:
    """GOOD_INI with one line replaced (the old line must occur exactly once)."""
    assert GOOD_INI.count(old) == 1, old
    return GOOD_INI.replace(old, new)


# --- the schema --------------------------------------------------------------


def test_schema_loads(schema):
    assert "name" in schema.keys["EXP"]
    assert "split_strategy" in schema.dataset_keys
    assert schema.open_sections == {"FLAGS", "OPTIM"}


def test_missing_or_broken_schema_is_an_error(tmp_path):
    with pytest.raises(KeySchemaError):
        load_key_schema(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"sections": {}}), encoding="utf-8")
    with pytest.raises(KeySchemaError):
        load_key_schema(broken)


# --- whole files ----------------------------------------------------------------


def test_good_ini_has_no_issues(schema):
    assert issues_for(GOOD_INI, schema) == []


def test_shipped_dementia_inis(schema):
    """Both shipped recipes set a sample_selection key that Nkululeko ignores."""
    dementianet = configparser.ConfigParser()
    dementianet.read(REPO / "data" / "dementianet" / "exp.ini")
    assert [str(i) for i in validate_ini(dementianet, schema)] == [
        "[EXPL] sample_selection: unknown key"
    ]
    dementiabank = configparser.ConfigParser()
    dementiabank.read(REPO / "data" / "dementiabank" / "exp.ini")
    assert [str(i) for i in validate_ini(dementiabank, schema)] == [
        "[RESAMPLE] sample_selection: unknown key"
    ]


def test_every_inventory_key_is_accepted(schema):
    """The validator and the inventory agree: no known key is reported."""
    cfg = configparser.ConfigParser()
    for section, keys in schema.keys.items():
        cfg[section] = {key: "x" for key in keys}
    cfg["DATA"]["databases"] = "['db']"
    for key in schema.dataset_keys:
        if "*" not in key:
            cfg["DATA"][f"db.{key}"] = "x"
    assert validate.check_keys(cfg, schema) == []


# --- unknown sections and keys ------------------------------------------------


def test_misspelled_key_with_hint(schema):
    assert issues_for(edited("scale = speaker", "scael = speaker"), schema) == [
        "[FEATS] scael: unknown key (did you mean scale?)"
    ]


def test_unknown_section_with_hint(schema):
    assert issues_for(edited("[MODEL]", "[MODLE]"), schema) == [
        "[MODLE] : unknown section (did you mean MODEL?)"
    ]


def test_key_in_wrong_section(schema):
    text = edited(
        "sample_selection = train", "sample_selection = train\nrandom_seed = 3"
    )
    assert issues_for(text, schema) == [
        "[EXP] random_seed: unknown key (did you mean random_state?)"
    ]


def test_unknown_key_for_a_database(schema):
    text = edited("test.type = csv", "test.type = csv\ntest.testsplit = 30")
    assert issues_for(text, schema) == [
        "[DATA] test.testsplit: unknown key for database 'test'"
    ]


def test_key_for_database_not_listed(schema):
    text = edited(
        "databases = ['train', 'dev', 'test']", "databases = ['train', 'dev']"
    )
    issues = issues_for(text, schema)
    # test, test.type, test.absolute_path, test.split_strategy
    assert (
        "[DATA] test: database 'test' is not listed in "
        "DATA.databases, tests or trains" in issues
    )
    assert (
        "[DATA] test.split_strategy: database 'test' is not listed in "
        "DATA.databases, tests or trains" in issues
    )
    assert len(issues) == 4


def test_tuning_params_keys_are_allowed(schema):
    text = edited(
        "type = xgb", "type = xgb\ntuning_params = ['max_depth']\nmax_depth = [3, 6]"
    )
    assert issues_for(text, schema) == []


def test_open_sections_accept_any_key(schema):
    text = GOOD_INI + "[OPTIM]\nanything = 1\n[FLAGS]\nwhatever = ['a']\n"
    assert issues_for(text, schema) == []


def test_default_section_is_reported(schema):
    text = "[DEFAULT]\nfoo = 1\n" + GOOD_INI
    issues = validate_ini(parse(text), schema)
    assert [(i.section, i.key, i.kind) for i in issues] == [
        ("DEFAULT", "foo", "unknown_section")
    ]


# --- values ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "old, new, expected_start",
    [
        ("type = xgb", "type = svmm", "[MODEL] type: 'svmm' is not one of"),
        ("type = ['praat',", "type = ['praat', 'wav2vec3',", "[FEATS] type: unknown feature type(s) ['wav2vec3']"),
        ("type = ['praat', 'wav2vec2-large-robust-ft-swbd-300h']", "type = praat", "[FEATS] type: 'praat' is not a Python list"),
        ("scale = speaker", "scale = False", "[FEATS] scale: 'False' is not one of"),
        ("balancing = smote", "balancing = magic", "[FEATS] balancing: 'magic' is not a balancing method"),
        ("save = True", "save = true", "[EXP] save: 'true' must be True or False"),
        ("runs = 1", "runs = 0", "[EXP] runs: '0' is not a whole number greater than 0"),
        ("sample_selection = train", "sample_selection = some", "[EXP] sample_selection: 'some' is not one of"),
        ("databases = ['train', 'dev', 'test']", "databases = train", "[DATA] databases: 'train' is not a Python list"),
        ("test.split_strategy = test", "test.split_strategy = train_test", "[DATA] test.split_strategy: 'train_test' is not one of"),
        ("test.type = csv", "test.type = excel", "[DATA] test.type: 'excel' is not one of"),
        ("test.absolute_path = False", "test.absolute_path = no", "[DATA] test.absolute_path: 'no' must be True or False"),
    ],
)  # fmt: skip
def test_bad_values(schema, old, new, expected_start):
    issues = issues_for(edited(old, new), schema)
    assert len(issues) == 1, issues
    assert issues[0].startswith(expected_start), issues[0]


@pytest.mark.parametrize("value", ["SMOTE", "False", "none", "ros"])
def test_good_balancing_values(schema, value):
    assert issues_for(edited("balancing = smote", f"balancing = {value}"), schema) == []


def test_split_strategy_may_list_test_speakers(schema):
    text = edited("test.split_strategy = test", "test.split_strategy = ['s1', 's2']")
    assert issues_for(text, schema) == []


def test_bool_kind_from_inventory(schema):
    text = GOOD_INI + "[RNN]\nbidirectional = Ture\n"
    assert issues_for(text, schema) == [
        "[RNN] bidirectional: 'Ture' is not a boolean (use True or False)"
    ]


# --- the allowed-value lists match the Nkululeko code ---------------------------


def strings_compared_in(path: Path, function: str, variable: str) -> list[str]:
    """Collect the strings a function compares a variable with.

    Finds `variable == "x"`, `variable in ("x", "y")` and
    `variable.startswith(("x", ...))` (returned as "prefix:x").
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            for item in ast.walk(node):
                if (
                    isinstance(item, ast.Compare)
                    and isinstance(item.left, ast.Name)
                    and item.left.id == variable
                ):
                    target = item.comparators[0]
                    if isinstance(item.ops[0], ast.Eq):
                        found.append(target.value)
                    elif isinstance(item.ops[0], ast.In):
                        found.extend(element.value for element in target.elts)
                if (
                    isinstance(item, ast.Call)
                    and isinstance(item.func, ast.Attribute)
                    and item.func.attr == "startswith"
                    and isinstance(item.func.value, ast.Name)
                    and item.func.value.id == variable
                ):
                    found.extend("prefix:" + e.value for e in item.args[0].elts)
    return found


NKULULEKO = REPO / "nkululeko"


def test_model_types_match_modelrunner():
    found = strings_compared_in(
        NKULULEKO / "modelrunner.py", "_select_model", "model_type"
    )
    assert set(validate_values.MODEL_TYPES) == set(found)


def test_feature_types_match_feature_extractor():
    found = strings_compared_in(
        NKULULEKO / "feature_extractor.py", "_get_feat_extractor_class", "feats_type"
    )
    prefixes = {f[len("prefix:") :] for f in found if f.startswith("prefix:")}
    names = {f for f in found if not f.startswith("prefix:")}
    assert set(validate_values.FEATURE_TYPES) == names
    assert set(validate_values.FEATURE_TYPE_PREFIXES) == prefixes


def test_scalers_match_scaler():
    found = strings_compared_in(NKULULEKO / "scaler.py", "__init__", "scaler_type")
    assert set(validate_values.SCALERS) == set(found)


def test_split_strategies_match_dataset():
    path = NKULULEKO / "data" / "dataset.py"
    found = set(strings_compared_in(path, "split", "split_strategy"))
    found |= set(strings_compared_in(path, "split_3", "split_strategy"))
    assert set(validate_values.SPLIT_STRATEGIES) == found


def test_dataset_types_match_experiment():
    found = strings_compared_in(NKULULEKO / "experiment.py", "load_datasets", "ds_type")
    assert set(validate_values.DATASET_TYPES) == set(found)


def test_sample_selections_match_datasplitter():
    found = strings_compared_in(
        NKULULEKO / "data" / "datasplitter.py",
        "get_sample_selection",
        "sample_selection",
    )
    # "dev" comes from resample.py, which accepts it in addition.
    assert set(validate_values.SAMPLE_SELECTIONS) == set(found) | {"dev"}


def test_balancing_methods_match_balance():
    supported = DataBalancer().get_supported_methods()
    methods = {m for group in supported.values() for m in group}
    form_methods = set(validate_values.BALANCING_METHODS) - {"none"}
    assert form_methods == methods
