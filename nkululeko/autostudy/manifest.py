"""The audit trail of a study: manifest.json, attempts.jsonl, final.jsonl (F8).

``manifest.json`` records what is needed to rerun and check a study:
software versions, the hash of every split file and INI, the seeds, the LLM
settings (never an API key), and the **test lock** (S3): whether the test
set has been released, how many test runs were expected, and how many INIs
that use the test file have been run.

``before_run`` must be called before running any INI. It refuses an INI that
uses the test file while the lock is closed, and counts it when the lock is
open. At the end, ``check_test_access`` compares the count with the expected
number of final and null runs.

Search attempts go to ``attempts.jsonl`` and final and null runs to
``final.jsonl``. An ``Attempt`` has no field for a test score, and the
proposer only ever reads ``attempts.jsonl``.
"""

import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import nkululeko
from nkululeko.autostudy.splits import sha256_file

MANIFEST_FILE = "manifest.json"
ATTEMPTS_FILE = "attempts.jsonl"
FINAL_FILE = "final.jsonl"

# Packages whose versions can change a result.
PACKAGES = ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "pydantic")

# What is kept of one LLM call. Anything else in a call, e.g. a key that
# slipped into a header, is dropped. (Plain dicts until F2a adds LLMCall.)
LLM_CALL_KEYS = (
    "server",
    "model",
    "revision",
    "time",
    "tokens_in",
    "tokens_out",
    "request_sha256",
)


class TestLockError(Exception):
    """An INI that uses the test set was about to run while the lock was
    closed, or the lock was released twice (S3)."""


def now() -> str:
    """The current time in UTC, ISO 8601, to the second."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def package_versions() -> dict[str, str | None]:
    """Installed versions of PACKAGES (None if one is not installed)."""
    found = {}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def nkululeko_commit() -> str | None:
    """The git commit of the installed Nkululeko, or None if it is not a checkout."""
    folder = Path(nkululeko.__file__).parent
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


@dataclass
class Manifest:
    """Everything needed to rerun and check one study (manifest.json)."""

    path: Path
    created: str
    nkululeko_version: str
    nkululeko_commit: str | None
    python: str
    packages: dict[str, str | None]
    seeds: list[int]
    split_hashes: dict[str, str]
    test_path: str
    test_path_hash: str
    ini_hashes: dict[str, str] = field(default_factory=dict)
    llm_calls: list[dict] = field(default_factory=list)
    test_lock_released: bool = False
    expected_test_runs: int | None = None
    test_access: int = 0

    @classmethod
    def create(cls, out_dir: Path, compiled, seeds: list[int]) -> "Manifest":
        """A new manifest for a compiled study (CompiledStudy from F3)."""
        manifest = cls(
            path=Path(out_dir) / MANIFEST_FILE,
            created=now(),
            nkululeko_version=version("nkululeko"),
            nkululeko_commit=nkululeko_commit(),
            python=platform.python_version(),
            packages=package_versions(),
            seeds=list(seeds),
            split_hashes=dict(compiled.split_hashes),
            test_path=str(compiled.split_paths["test"]),
            test_path_hash=compiled.test_path_hash,
        )
        manifest.add_inis(compiled.ini_paths)
        return manifest

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        """Read a manifest.json."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(path=Path(path), **data)

    def save(self) -> None:
        """Write manifest.json atomically: a temporary file, then a rename.

        A crash while writing then leaves the old file, never half a file.
        """
        data = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "path"}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def add_inis(self, ini_paths: list[Path]) -> None:
        """Record the SHA-256 of INI files, by file name."""
        for ini in ini_paths:
            self.ini_hashes[Path(ini).name] = sha256_file(ini)

    def add_llm_calls(self, calls: list) -> None:
        """Record LLM calls: only the LLM_CALL_KEYS fields, never a key."""
        for call in calls:
            data = call if isinstance(call, dict) else asdict(call)
            self.llm_calls.append({key: data.get(key) for key in LLM_CALL_KEYS})

    # --- The test lock (S3) ----------------------------------------------------

    def uses_test(self, ini_text: str) -> bool:
        """True if an INI names the study's test file."""
        return self.test_path in ini_text

    def release_test_lock(self, expected_runs: int) -> None:
        """Open the lock once, for the expected number of final and null runs."""
        if self.test_lock_released:
            raise TestLockError("the test lock was already released (S3)")
        self.test_lock_released = True
        self.expected_test_runs = expected_runs
        self.save()

    def before_run(self, ini_text: str) -> None:
        """Call before running an INI: refuse or count a use of the test set.

        The count is saved at once, so it survives a crash of the run.
        """
        if not self.uses_test(ini_text):
            return
        if not self.test_lock_released:
            raise TestLockError(
                "this INI uses the test set, but the test lock is closed (S3)"
            )
        self.test_access += 1
        self.save()

    def check_test_access(self) -> list[str]:
        """Problems with the test lock at the end of a study (empty: none)."""
        if not self.test_lock_released:
            if self.test_access:
                return [f"{self.test_access} test runs without a released lock"]
            return []
        if self.test_access != self.expected_test_runs:
            return [
                f"{self.test_access} runs used the test set, "
                f"but {self.expected_test_runs} were expected (S3)"
            ]
        return []


# --- Attempt log --------------------------------------------------------------


# The values of Attempt.status (F5):
# - ok: all search seeds ran;
# - refused: the change could not be applied or compiled (reason in error);
# - inconclusive_budget: a seed hit the per-run time limit;
# - crash, config_error: a seed failed (RunResult.status);
# - duplicate: the change gives a form that was already tried; not run.
ATTEMPT_STATUSES = (
    "ok",
    "refused",
    "inconclusive_budget",
    "crash",
    "config_error",
    "duplicate",
)


@dataclass
class Attempt:
    """One search attempt (attempts.jsonl). Validation scores only."""

    id: int
    time: str
    # form_hash covers the whole form and names the INIs (compiler.form_hash);
    # form_key leaves out study and search, so equal experiments share it.
    form_hash: str
    change: str  # readable, e.g. "balancing: none -> smote"
    rationale: str
    proposer: str
    seeds: list[int]
    status: str  # one of ATTEMPT_STATUSES
    metrics: dict  # validation (dev) metrics, mean over the search seeds
    wall_s: float
    ini_paths: list[str]
    log_paths: list[str]
    threads: dict  # the thread variables of its runs (RunResult.threads)
    dimension: str | None  # the structured change (None for the baseline)
    value: str | int | float | bool | None
    side_effects: list[str]  # declared coupled resets (space.apply_change)
    seed_metrics: list[dict]  # validation metrics per search seed ([] if not run)
    kept: bool  # whether this change became the current configuration
    parent_key: str | None  # form_key it started from (None for the baseline)
    form_key: str | None  # form_key it produced (None if refused before a form)
    error: str | None  # why it was refused or failed


def append_jsonl(path: Path, record) -> None:
    """Append one record (a dict or a dataclass) as a JSON line, and flush it.

    os.fsync asks the operating system to write it to disk now, so a crash
    loses at most the line being written.
    """
    data = record if isinstance(record, dict) else asdict(record)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(data, sort_keys=True, default=str) + "\n")
        file.flush()
        os.fsync(file.fileno())


def read_attempts(path: Path) -> list[Attempt]:
    """Read attempts.jsonl (an empty list if it does not exist yet)."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Attempt(**json.loads(line)) for line in lines if line.strip()]
