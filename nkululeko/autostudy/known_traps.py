"""INI settings that Nkululeko accepts but that go wrong (F6x).

Each entry in KNOWN_TRAPS is one Nkululeko problem, found while building
autostudy and logged in docs/autostudy/BACKLOG.md. The validator (F4)
reports a matching setting as an error. When Nkululeko fixes a problem
upstream, delete its entry here.
"""

import configparser
from pathlib import Path


def always(value: str) -> bool:
    """Any value trips the rule."""
    return True


def is_relative_path(value: str) -> bool:
    """True if the value is not an absolute path."""
    return not Path(value.strip().strip("'\"")).is_absolute()


# (section, key, trips when, message)
KNOWN_TRAPS = (
    # modelrunner.py:342 calls self.util.balance_data, which Util does not have.
    (
        "EXP",
        "balancing",
        always,
        "EXP.balancing crashes Nkululeko (Util has no balance_data); "
        "use [FEATS] balancing = smote instead",
    ),
    # testing_predictor.py:58/75/84 write the file with df.to_csv(name).
    (
        "EXP",
        "save_test",
        is_relative_path,
        "save_test is written relative to the folder Nkululeko is started "
        "from; use an absolute path",
    ),
)


def check_traps(cfg: configparser.ConfigParser) -> list:
    """One Issue (kind "known_trap") per KNOWN_TRAPS entry the INI trips."""
    from nkululeko.autostudy.validate import Issue  # here: validate imports us

    issues = []
    for section, key, trips, message in KNOWN_TRAPS:
        if cfg.has_option(section, key) and trips(cfg[section][key]):
            issues.append(Issue(section, key, "known_trap", message))
    return issues
