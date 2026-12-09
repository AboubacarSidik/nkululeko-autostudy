"""The text of compiled INI files, the checks on it, and divergences.md (F3).

``ini_lines`` renders one INI as plain text in a fixed key order, so the same
form always gives the same bytes; ``ConfigParser.write`` is not used because
it drops comments, and every line a safeguard forces carries one. Before an
INI is saved, ``check_ini`` runs the key and value validator (F4) and the
never-write check, and ``check_test_lock`` makes sure a search INI does not
name the test file (S3). ``compiler.py`` decides what goes into each INI.
"""

import configparser
from pathlib import Path
from typing import Literal

from nkululeko.autostudy.form import StudyForm
from nkululeko.autostudy.rules import CompileError, Divergence, never_written
from nkululeko.autostudy.validate import KeySchema, validate_ini

Mode = Literal["search", "final", "null"]

# Models that read MODEL.random_seed (nkululeko/models/: model_mlp.py,
# model_mlp_regression.py, model_adm.py, model_aasist.py, and rnn_core.py
# for lstm and lstm_reg). XGB, SVM and the other scikit-learn models fix
# their own random_state, so for them only the split changes per seed.
SEEDED_MODELS = ("mlp", "mlp_reg", "adm", "aasist", "lstm", "lstm_reg")


# --- INI text -----------------------------------------------------------------


def _database_lines(name: str, csv: Path, audio: Path, strategy: str) -> list[str]:
    """The DATA lines of one database (a CSV file)."""
    return [
        f"{name} = {csv}",
        f"{name}.type = csv",
        f"{name}.absolute_path = False",
        f"{name}.audio_path = {audio}/",
        f"{name}.split_strategy = {strategy}",
    ]


def ini_lines(
    form: StudyForm,
    files: dict[str, Path],
    audio: Path,
    mode: Mode,
    seed: int,
    exp_name: str,
    out_dir: Path,
    feature_tables: list[Path] | None = None,
) -> list[str]:
    """Render one INI as text lines, in a fixed order.

    ``files`` maps "train" and "eval" to CSV paths: eval is the dev file in
    search mode and the test file otherwise. Lines a safeguard forces carry a
    comment saying which one. ``feature_tables``, one per feature type in
    the form's order, switch the features to import mode (F5w).
    """
    eval_db = "dev" if mode == "search" else "test"
    lines = [
        "[EXP]",
        f"root = {out_dir / 'nkulu'}/",
        f"name = {exp_name}",
        "runs = 1",
        "; autostudy: predictions for the runner (F6)",
        f"save_test = {out_dir / 'preds' / exp_name}.csv",
        "; autostudy: forced by S6 (feature ranking and selection on training data only)",
        "sample_selection = train",
        "",
        "[DATA]",
        f"databases = ['train', '{eval_db}']",
        "; autostudy: never reuse a cached split (seeds must differ)",
        "no_reuse = True",
    ]
    if mode == "null":
        lines.append("; autostudy: S5, null run: training labels shuffled by speaker")
    lines += _database_lines("train", files["train"], audio, "train")
    if mode == "search":
        lines.append(
            "; autostudy: S3, search evaluates on dev; the test file is not used"
        )
    lines += _database_lines(eval_db, files["eval"], audio, "test")
    lines += [
        f"target = {form.data.target}",
        f"labels = {form.data.labels!r}",
        "",
        "[FEATS]",
    ]
    if feature_tables is None:
        lines.append(f"type = {form.features.feature_types!r}")
    else:
        tables = [str(path) for path in feature_tables]
        lines += [
            "; autostudy: F5w, features of "
            f"{form.features.feature_types!r} imported from the warm-up tables",
            "type = ['import']",
            f"import_file = {tables!r}",
            "import_files_append = False",
        ]
    if form.features.feature_subset is not None:
        lines.append(f"features = {form.features.feature_subset!r}")
    if form.features.scale is not None:
        lines.append(f"scale = {form.features.scale}")
    if form.balancing != "none":
        lines.append("; autostudy: R5, Nkululeko balances training data only")
        lines.append(f"balancing = {form.balancing}")
    lines += ["", "[MODEL]", f"type = {form.model.model_type}"]
    for key, value in form.model.model_params.items():
        lines.append(f"{key} = {value}")
    if mode != "search" and form.model.model_type in SEEDED_MODELS:
        lines.append("; autostudy: S4, one model initialisation per seed")
        lines.append(f"random_seed = {seed}")
    return lines


def check_ini(text: str, schema: KeySchema) -> None:
    """Raise CompileError unless the INI passes F4 and the never-write check."""
    cfg = configparser.ConfigParser()
    cfg.read_string(text)
    problems = [str(issue) for issue in validate_ini(cfg, schema)]
    problems += [f"must never be written: {line}" for line in never_written(cfg)]
    if problems:
        raise CompileError(problems)


def check_test_lock(text: str, test_names: list[str]) -> None:
    """S3: raise CompileError if a search INI names a test file."""
    found = [name for name in test_names if name in text]
    if found:
        raise CompileError([f"search INI references the test file: {found} (S3)"])


# --- Output files -------------------------------------------------------------


def write_divergences(
    divergences: list[Divergence], notes: list[str], path: Path
) -> None:
    """Write divergences.md: one table row per divergence, then the notes."""
    lines = [
        "# Divergences",
        "",
        "Where the compiled study differs from what was asked, and why.",
        "",
        "| Rule | Requested | Applied | Reason |",
        "|---|---|---|---|",
    ]
    for d in divergences:
        lines.append(f"| {d.rule} | {d.requested} | {d.applied} | {d.reason} |")
    if not divergences:
        lines.append("| – | – | – | none |")
    lines += ["", "## Notes", ""]
    lines += [f"- {note}" for note in notes] or ["None."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
