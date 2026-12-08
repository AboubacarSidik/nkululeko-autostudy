"""Allowed values for the INI keys the autostudy compiler writes (F4).

The value half of the INI validator: the lists of allowed values, one check
function per kind of value, and the tables that say which check applies to
which key. Key checks (unknown sections and keys) are in validate.py,
which calls value_problem for every key it reads.

Every check takes the value as written in the INI file and returns an error
message, or None if the value is fine.
"""

import ast
from typing import Callable

from nkululeko.autostudy.form import BALANCING_METHODS

# --- Allowed values ------------------------------------------------------------
# Each list is copied from the Nkululeko code named in its comment. Tests read
# that code with the ast module and fail if a list drifts from it.

# nkululeko/modelrunner.py, ModelRunner._select_model
MODEL_TYPES = (
    "svm", "svr", "xgb", "xgr", "bayes", "finetune", "gmm", "knn", "knn_reg",
    "lin_reg", "tree", "tree_reg", "cnn", "mlp", "mlp_reg", "adm", "aasist",
    "lstm", "lstm_reg",
)  # fmt: skip

# nkululeko/feature_extractor.py, FeatureExtractor._get_feat_extractor_class
FEATURE_TYPES = (
    "os", "spectra", "trill", "mld", "xbow", "audmodel", "audwav2vec2",
    "auddim", "agender", "agender_agender", "snr", "mos", "squim", "clap",
    "praat", "voicesauce", "import", "sptk", "lfcc", "cqcc",
)  # fmt: skip
# Feature families chosen by prefix, e.g. "wav2vec2-large-robust".
FEATURE_TYPE_PREFIXES = (
    "bert", "wav2vec2", "hubert", "wavlm", "spkrec", "whisper", "ast",
    "emotion2vec",
)  # fmt: skip

# nkululeko/scaler.py, Scaler.__init__. Leaving the key out means "no scaling";
# "False" is not accepted (Nkululeko stops with "unknown scaler: False").
SCALERS = (
    "standard", "robust", "minmax", "maxabs", "normalizer", "powertransformer",
    "quantiletransformer", "speaker", "bins",
)  # fmt: skip

# nkululeko/modelrunner.py, ModelRunner._feature_balancing_method: these mean "off".
BALANCING_OFF = ("", "false", "none")

# nkululeko/data/datasplitter.py (all, train, test) and resample.py (dev).
SAMPLE_SELECTIONS = ("all", "train", "test", "dev")

# nkululeko/data/dataset.py, Dataset.split and Dataset.split_3. A Python list
# of test speakers is also accepted.
SPLIT_STRATEGIES = (
    "database", "train", "test", "dev", "specified", "balanced",
    "speaker_split", "speakers_stated", "random", "column",
)  # fmt: skip

# nkululeko/experiment.py, Experiment.load_datasets
DATASET_TYPES = ("audformat", "csv")

# What nkululeko/utils/util.py, Util.config_val_bool understands. Anything
# else silently counts as False there, so we reject it.
BOOL_WORDS = ("true", "false", "1", "0", "yes", "no")


# --- Value checks: each returns an error message, or None if the value is fine --


def parse_literal(value: str):
    """Parse a Python literal such as "['os', 'praat']"; None if it is not one."""
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None


def _one_of(value: str, allowed: tuple[str, ...]) -> str | None:
    """Accept only one of the allowed words."""
    if value in allowed:
        return None
    return f"'{value}' is not one of: {', '.join(allowed)}"


def check_bool(value: str) -> str | None:
    """Accept only words that Nkululeko reads as a boolean."""
    if value.strip().lower() in BOOL_WORDS:
        return None
    return f"'{value}' is not a boolean (use True or False)"


def check_python_bool(value: str) -> str | None:
    """Accept only True or False, spelled exactly like that.

    For keys Nkululeko reads with eval() or ast.literal_eval(): there "true"
    is a NameError or ValueError, not a boolean.
    """
    if value.strip() in ("True", "False"):
        return None
    return (
        f"'{value}' must be True or False (exactly; Nkululeko evaluates it as Python)"
    )


def check_list(value: str) -> str | None:
    """Accept only a Python list or tuple literal."""
    if isinstance(parse_literal(value), (list, tuple)):
        return None
    return f"'{value}' is not a Python list, e.g. ['a', 'b']"


def check_string_list(value: str) -> str | None:
    """Accept only a Python list of strings."""
    parsed = parse_literal(value)
    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
        return None
    return f"'{value}' is not a Python list of strings, e.g. ['a', 'b']"


def check_model_type(value: str) -> str | None:
    """Accept only a model type Nkululeko knows."""
    return _one_of(value, MODEL_TYPES)


def check_feature_types(value: str) -> str | None:
    """Accept only a list of feature types Nkululeko knows."""
    problem = check_string_list(value)
    if problem:
        return problem
    unknown = [
        name
        for name in parse_literal(value)
        if name not in FEATURE_TYPES and not name.startswith(FEATURE_TYPE_PREFIXES)
    ]
    if unknown:
        return f"unknown feature type(s) {unknown}"
    return None


def check_scale(value: str) -> str | None:
    """Accept only a scaler name."""
    return _one_of(value, SCALERS)


def check_balancing(value: str) -> str | None:
    """Accept a DataBalancer method (any case) or a word meaning "off"."""
    word = value.strip().lower()
    if word in BALANCING_OFF or word in BALANCING_METHODS:
        return None
    return f"'{value}' is not a balancing method or False"


def check_sample_selection(value: str) -> str | None:
    """Accept only all, train, test or dev."""
    return _one_of(value, SAMPLE_SELECTIONS)


def check_positive_int(value: str) -> str | None:
    """Accept only a whole number greater than 0."""
    if value.strip().isdigit() and int(value) > 0:
        return None
    return f"'{value}' is not a whole number greater than 0"


def check_split_strategy(value: str) -> str | None:
    """Accept a split strategy name or a Python list of test speakers."""
    value = value.strip("'\"")  # config_val_data strips quotes too
    if value in SPLIT_STRATEGIES or isinstance(parse_literal(value), list):
        return None
    return f"'{value}' is not one of: {', '.join(SPLIT_STRATEGIES)} (or a list of test speakers)"


def check_dataset_type(value: str) -> str | None:
    """Accept only audformat or csv."""
    return _one_of(value.strip("'\""), DATASET_TYPES)


# Value rules for the keys the autostudy compiler writes. Other keys are only
# checked by kind (bool or list) as recorded in the inventory.
VALUE_RULES: dict[tuple[str, str], Callable[[str], str | None]] = {
    ("MODEL", "type"): check_model_type,
    ("MODEL", "tuning_params"): check_string_list,
    ("FEATS", "type"): check_feature_types,
    ("FEATS", "scale"): check_scale,
    ("FEATS", "balancing"): check_balancing,
    ("EXP", "sample_selection"): check_sample_selection,
    ("EXP", "save"): check_python_bool,  # modelrunner.py: ast.literal_eval
    ("EXP", "runs"): check_positive_int,
    ("EXP", "epochs"): check_positive_int,
    ("DATA", "databases"): check_string_list,
    ("DATA", "tests"): check_string_list,
    ("DATA", "trains"): check_string_list,
}
DATASET_VALUE_RULES: dict[str, Callable[[str], str | None]] = {
    "split_strategy": check_split_strategy,
    "type": check_dataset_type,
    "absolute_path": check_python_bool,  # dataset_csv.py: eval()
}
KIND_RULES: dict[str, Callable[[str], str | None]] = {
    "bool": check_bool,
    "list": check_list,
}


def value_problem(
    section: str, key: str, value: str, kind: str, databases: set[str]
) -> str | None:
    """Check one value; return an error message, or None if it is fine.

    The rule is chosen in this order: an explicit rule for the key
    (VALUE_RULES), then the kind recorded in the key inventory (KIND_RULES),
    then, for DATA.<db>.<key>, the per-database rule (DATASET_VALUE_RULES).
    """
    rule = VALUE_RULES.get((section, key))
    if rule is None:
        rule = KIND_RULES.get(kind)
    if rule is None and section == "DATA":
        name, dot, rest = key.partition(".")
        if name in databases and dot:
            rule = DATASET_VALUE_RULES.get(rest)
    return rule(value) if rule else None
