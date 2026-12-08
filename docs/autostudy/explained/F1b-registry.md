# F1b: dataset registry

## What it does, in plain words

A study prompt says "use DementiaNet", but not where its CSV files are, which column holds the label, which holds the speaker, or whether the dataset comes with an official train/val/test split. The **dataset registry** supplies these facts. It also catches a form that names a dataset we don't have, a wrong column or a label that doesn't exist, before anything runs. It sits between the study form (F1a) and the compiler (F3): the compiler will ask the registry where the files are.

The registry needs no audio. It reads only YAML files and CSV files that are in the repository.

## Files

- `nkululeko/autostudy/registry.py`: the registry classes, `load_registry`, `csv_paths`, `check_dataset_files` and `check_form`.
- `data/dementianet/autostudy.yml`, `data/dementiabank/autostudy.yml`: autostudy's metadata for the two dementia datasets (new files).
- `.gitignore`: one new exception, `!data/*/autostudy.yml`. Upstream ignores everything in `data/*/` except `descr.yml`, so without it git would silently ignore these files.
- `tests/autostudy/test_registry.py`: 24 tests.
- `nkululeko/autostudy/form.py`: one rename. The helper `_problems_from` is now the public `validation_problems`, because the registry uses it too.
- `docs/autostudy/BACKLOG.md`: the DementiaNet speaker overlap (see "Open questions").

## How it works, function by function

### Where the facts come from

Each dataset folder in `data/` already has a `descr.yml`, written for Nkululeko's dataset list:

```yaml
name: dementianet
target: audio for dementia screening
description: hundred of public figure audio samples with a confirmed dementia diagnosis
access: public
license: MIT
```

It can't do the job alone: `target` is free text, not a column name, and there are no file names, speaker column or labels. So each dataset we use gets a second file, `autostudy.yml`:

```yaml
label_column: dementia
labels: [dementia, nodementia]
speaker_column: speaker
official_split:
  train: dementianet_train.csv
  dev: dementianet_val.csv
  test: dementianet_test.csv
full_csv: null
audio_path: ./
notes:
  - "Official split: 18 of the 23 val speakers are also in train ..."
```

- `official_split`: the dataset's own split files, or `null` if it has none.
- `full_csv`: one CSV that holds all the data, or `null`. At least one of `official_split` and `full_csv` must be given, so that there is always a way to the data.
- `audio_path`: where the audio is, relative to the dataset folder. It has the same meaning as Nkululeko's `DATA.<db>.audio_path`.
- `notes`: facts a person should know, such as the DementiaNet speaker overlap. The report (F7) can show them later.

Only folders that have an `autostudy.yml` are registered. Right now that is `dementianet` and `dementiabank`. SVD, EATD and MODMA come with F9.

### `DatasetMeta`

A pydantic model for `autostudy.yml`, with the same strict settings as the form (`STRICT`, imported from `form.py`): unknown fields and silent type changes are errors. It reuses the form's `OfficialSplit` class, so the form and the registry describe a split in exactly the same shape. That lets `check_form` compare them with a plain `!=`.

```python
@model_validator(mode="after")
def check_labels_and_files(self) -> "DatasetMeta":
    problems = []
    if len(set(self.labels)) != len(self.labels):
        problems.append("labels must not repeat")
    if self.official_split is None and self.full_csv is None:
        problems.append("official_split and full_csv cannot both be null")
```

`set(self.labels)` removes duplicates. If the set is shorter than the list, a label was repeated.

### `DatasetInfo` and `Registry`

```python
@dataclass(frozen=True)
class DatasetInfo:
    name: str
    folder: Path
    description: str
    access: str
    license: str
    meta: DatasetMeta
```

`DatasetInfo` joins the two files for one dataset. `frozen=True` means its fields can't be changed after it is made, so no code can quietly edit what the registry says.

`Registry` holds a dict from name to `DatasetInfo`:
- `names()` returns the sorted names.
- `get(name)` returns one entry, or raises `UnknownDatasetError` with the message `unknown dataset 'svd'; known datasets: dementiabank, dementianet`.

### `load_registry(data_dir=None) -> Registry`

```python
for meta_path in sorted(data_dir.glob("*/autostudy.yml")):
    try:
        info = _load_entry(meta_path.parent)
        datasets[info.name] = info
    except RegistryError as error:
        problems.extend(error.problems)
if problems:
    raise RegistryError(problems)
```

1. `data_dir.glob("*/autostudy.yml")` finds every file called `autostudy.yml` exactly one folder below `data/`. `sorted` makes the order the same on every machine.
2. Each folder is read by `_load_entry`. If an entry is broken, its problems are collected and the loop **goes on**, so that one run reports every broken entry, not just the first.
3. At the end, any problem stops the load with one `RegistryError`. A half-loaded registry is never returned.

With no `data_dir`, it uses the `data/` folder of the source checkout (`default_data_dir()`: two folders up from `registry.py`). That works with `pip install -e .`, our setup. If the folder isn't there, the error says to pass `data_dir`.

An empty registry is also an error, because it almost certainly means a wrong folder.

### `_load_entry(folder) -> DatasetInfo`

It reads one folder and collects all its problems:
- `descr.yml` missing;
- `name`, `description`, `access` or `license` missing or not text;
- the `name` in `descr.yml` different from the folder name (the registry uses the folder name, and the two must agree);
- every problem in `autostudy.yml`, prefixed with the file, e.g. `typo/autostudy.yml: speeker_column: Extra inputs are not permitted`.

### `csv_paths(info) -> dict[str, Path]`

It maps each CSV's role to its absolute path, e.g. `{"train": ..., "dev": ..., "test": ..., "full": ...}`. DementiaNet has no `full`. The compiler (F3) will use this to find the files.

### `check_dataset_files(info) -> list[str]`

It reads the CSVs and compares them with `autostudy.yml`. For each file it reports:
- the file doesn't exist;
- the label or speaker column is missing;
- rows without a label;
- labels in the data that `autostudy.yml` doesn't declare;
- rows without a speaker ID (empty or only spaces).

```python
empty = speakers.isna() | (speakers.astype(str).str.strip() == "")
```

`isna()` is True where the cell is empty (pandas reads an empty cell as "not a number", `NaN`). `str.strip()` removes spaces, so a cell holding only spaces counts as empty too. `|` means "or", element by element.

After all files, it reports declared labels that appear in **none** of them. It checks this across all files, not per file, because a small validation file may by chance lack a class, and that is not an error in the metadata.

It does **not** check whether speakers overlap between train, val and test. That is S1's job, in `splits.py`, and it runs every time the compiler builds a split.

### `check_form(form, registry) -> list[str]`

It checks a form (already valid by F1a's rules) against the registry. Each problem starts with the form field it concerns:
- `data:`: `data.dataset` or one of `data.extra_datasets` is unknown;
- `data.extra_datasets:`: it repeats the main dataset;
- `data.dataset:` / `data.extra_datasets:`: `data.target` or `data.speaker_column` differs from that dataset's columns;
- `data.labels:`: a label the dataset doesn't have;
- `split.split_mode:`: `official` was asked for, but the dataset has no official split;
- `split.official_split:`: the file names differ from the registry's;
- `data.filters:`: a filter column that is not in the CSV header. Only the header is read (`nrows=0`).

If the main dataset is unknown, it stops after the dataset checks, because the other checks need that dataset's facts.

### Why the `check_` functions return lists instead of raising

The compiler will collect problems from three places: the form, the registry and later the INI validator (F4). Then it shows them all at once. If each check raised an exception, the user would fix one problem, run again, and only then see the next. A returned empty list means "no problems".

## Python ideas used

- **`@dataclass`.** It writes the boring parts of a class for you: `__init__`, a readable printout and `==`. `@dataclass(frozen=True)` also forbids changing fields afterwards.
- **Why a dataclass here and pydantic for `DatasetMeta`?** Pydantic checks data that comes from outside (a YAML file a person wrote). `DatasetInfo` is built by our own code from data that pydantic has already checked, so a plain dataclass is enough.
- **Inheriting from an exception.** `class UnknownDatasetError(RegistryError)` makes an unknown dataset a special kind of registry error. Code can catch `RegistryError` to handle both, or `UnknownDatasetError` for only this case.
- **`Path.glob("*/autostudy.yml")`.** It finds files matching a pattern; `*` matches any one folder name.
- **`pd.read_csv(path, nrows=0)`.** It reads only the header row: the column names, no data.
- **Set operations.** `found - set(meta.labels)` gives the labels in the data that are not declared. `labels_found |= found` adds the found labels to a running set.
- **`[form.data.dataset, *form.data.extra_datasets]`.** `*` unpacks the list, so this is one list holding the main dataset followed by the extra ones.
- **pytest `match=`.** `pytest.raises(RegistryError, match="labels must not repeat")` checks both that the error is raised and that its message contains that text.

## Design choices

- **A second file per dataset, not a change to `descr.yml`.** `descr.yml` belongs to upstream Nkululeko and feeds its dataset README. Adding our fields there would change upstream files for every dataset.
- **Only DementiaNet and DementiaBank for now.** Each entry was checked by hand against the CSVs. A wrong entry would silently produce wrong splits, so we add datasets one by one (F9).
- **The DementiaBank `extra_*` CSVs are not registered.** They are enhanced copies of the same recordings: the same 292 speakers, each in the same split, and 551 of the 552 recordings. Combining them with the main split would put the same people in train and test. The note in `autostudy.yml` says so.
- **The registry records the DementiaNet overlap but doesn't fix it.** Fixing splits is S1 and F3's job (agreed 8 December). The registry describes the data as it is.
- **Whole CSVs are read in `check_dataset_files`.** These files are small (at most 553 rows), and the label and speaker checks need every row.
- **`.gitignore` exception rather than `git add -f`.** Force-adding would work once, but a future `autostudy.yml` (e.g. SVD) could again be silently ignored. The exception mirrors the existing one for `descr.yml`.

## How to try it yourself

Run these from the repository root, in bash, with the `nkulu` environment active.

**1. Run the tests.**

```bash
python -m pytest tests/autostudy/ -v
```

- `python -m pytest` runs pytest with the environment's Python.
- `tests/autostudy/` runs only the autostudy tests (form and registry).
- `-v` prints one line per test.

Expected: 74 lines ending in `PASSED`, then `74 passed`. Of those, 24 are in `test_registry.py`.

**2. Load the registry and look at one dataset.**

```bash
python -c "from nkululeko.autostudy.registry import load_registry; r = load_registry(); print(r.names()); print(r.get('dementianet').meta.notes[0])"
```

- `load_registry()` with no argument reads this checkout's `data/` folder.
- `r.names()` lists the registered datasets.
- `r.get('dementianet').meta.notes[0]` prints DementiaNet's first note.

Expected:
```
['dementiabank', 'dementianet']
Official split: 18 of the 23 val speakers are also in train (checked 8 Dec 2026). process_database.py splits files, not speakers. S1 fails on this split; the compiler keeps test and re-splits train+val by speaker. See docs/autostudy/BACKLOG.md.
```

**3. Check the CSV files of both datasets.**

```bash
python -c "from nkululeko.autostudy.registry import load_registry, check_dataset_files; r = load_registry(); print({n: check_dataset_files(r.get(n)) for n in r.names()})"
```

- `{n: ... for n in r.names()}` builds a dict with one entry per dataset (a "dict comprehension").

Expected: `{'dementiabank': [], 'dementianet': []}`. An empty list means no problems.

**4. Check a form against the registry, with a mistake.**

```bash
python -c "
from nkululeko.autostudy.form import load_form
from nkululeko.autostudy.registry import load_registry, check_form
form = load_form('examples/autostudy/dementianet_form.yaml')
form.data.labels = ['dementia', 'control']
print(check_form(form, load_registry()))
"
```

- The example form is valid. The code then changes the labels to ones DementiaNet doesn't use (`control` is DementiaBank's label).

Expected:
```
["data.labels: ['control'] not in dementianet's labels ['dementia', 'nodementia']"]
```

## What the tests check

**Loading**
- `test_real_entries_load`: both real entries load with the right speaker column and access.
- `test_default_data_dir_is_the_checkout`: `load_registry()` with no argument finds the same datasets.
- `test_unknown_name_lists_known_names`: `get("svd")` fails and lists the known names.
- `test_every_broken_entry_is_reported_together`: five fake folders (one good, four broken in different ways) give one error naming each broken folder, and not the good one.
- `test_repeated_labels_are_rejected`: `[sick, sick]` fails.
- `test_missing_or_empty_data_folder`: a missing folder and a folder with no entries both fail.

**CSV files**
- `test_csv_paths_exist_for_real_datasets`: every path is absolute and exists; DementiaNet has train/dev/test, DementiaBank also has full.
- `test_real_dataset_files_pass`: both real datasets have no file problems.
- `test_fake_dataset_passes`, plus five tests that each break one thing: a missing column, an undeclared label, a declared label never found, empty speaker IDs (one `None`, one space) and a missing file.

**Form against registry**
- `test_example_form_passes`: the F1a example form has no problems.
- Seven tests that each break one thing: an unknown dataset, an unknown extra dataset, an extra repeating the main one, a wrong target, a wrong speaker column, a wrong label and a wrong official file name.
- `test_official_split_on_dataset_without_one`: an official split on a fake dataset that has only `full_csv` gives exactly that one problem.
- `test_unknown_filter_column_in_form`: a filter on a missing column is reported once per CSV.

**Not tested yet**
- Speaker overlap between splits: S1 (`splits.py`).
- Whether `audio_path` points to real audio: no audio is downloaded yet, and F1b must not need it. The runner (F6) will need it.
- An installed (non-editable) package, where `data/` is missing: `default_data_dir` then gives a clear error, but PR-G will need a better answer.

## Open questions

1. **The DementiaNet speaker overlap** is recorded and logged in `docs/autostudy/BACKLOG.md`, with the agreed handling: S1 fails, and F3 keeps test locked and re-splits train+val by speaker, stratified by label. Nothing more to decide now.
2. **`.gitignore` change.** It's one line in an upstream file. When PR-G goes upstream, the maintainers should agree to it. Until then it lives only on `autostudy`.
3. **The audio location** for DementiaNet is still to come (not downloaded yet). When it is, we'll symlink it into `data/dementianet/` and add the link to `.git/info/exclude`.
