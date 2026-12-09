# F5w: feature warm-up and the compiler's import mode

## What it does, in plain words

The search loop (F5b) will run 3 seeds per attempt and up to 40 attempts,
and every run would extract the same features from the same audio again.
This branch extracts each feature type **once**, before the search, into
one table: the **warm-up**. The compiler can then write INIs that
**import** that table instead of extracting
(`FEATS.type = ['import']`).

The warm-up covers the **pool** files only (train + dev of every seed). The
test audio is not touched until the test lock is released (F5d). A real
Nkululeko test shows that importing gives the same features, in the same
order, and the same predictions as extracting.

## Files

- `nkululeko/autostudy/cache.py` (new): `pool_table`, `warmup_ini`, `warm_up`, `check_table`, `check_feature_tables`, `sample_path`, `WarmupError`.
- `nkululeko/autostudy/compiler.py`: `compile_study(..., feature_tables=None)` and the helper `_import_tables`.
- `nkululeko/autostudy/ini_text.py`: `ini_lines(..., feature_tables=None)` writes the import lines.
- `nkululeko/autostudy/manifest.py`: the comment on `form_hash` vs `form_key` you asked for.
- `tests/autostudy/test_cache.py` (new), `tests/autostudy/fake_nkululeko.py` (two new modes), `tests/autostudy/golden/dementianet_search_import_seed0.ini` (new).

## How it works, function by function

### First: what Nkululeko does (checked in the code and by running it)

- **Features are extracted per database, not per split.** `Datasplitter.extract_feats` calls `extract_feats_for_datasets`. That calls `Dataset.extract_features` once for each database in `DATA.databases`, on all its rows, with the store name `<database>_<type>`. Then it hands each split its own rows (`util.filter_filepath`). The F5 design said "per split"; this was the correction found while verifying the warm-up INI.
- **The store file** is `<root><name>/store/<database>_<type>_all.<format>`. `_all` is the "designation"; `FEATS.store_format = csv` makes it a CSV.
- **A store file is reused whenever it exists**, unless `FEATS.no_reuse` is set (`should_reuse_file`, `utils/dataframe.py`).
- **The import** (`feats_import.py`) reads the table with `audformat.utils.read_csv`. It keeps only the rows whose (file, start, end) index is in the database's own data.
- **A sample with no feature row isn't an error.** Nkululeko warns and drops the sample from the labels too (`datasplitter.py`, "train feats … != train labels"). So a table must cover every file: the compiler checks this.

### `warmup_ini(feature_type, pool_csv, probe_csv, audio, out_dir) -> str`

Nkululeko has no "extract only" command, so the warm-up is a normal
Nkululeko run that does little besides extracting.

The first INI I tried had one database split by Nkululeko's own
`speaker_split`. It **failed** on `data/test`: the random 20% test part got
one sample, so only one class was left. Relying on a random split is
fragile in any case.

The INI that works has two databases:

```ini
[DATA]
databases = ['pool', 'probe']
no_reuse = True
pool = .../pool.csv
pool.split_strategy = train
probe = .../probe.csv
probe.split_strategy = test
target = warmup_label
labels = ['a', 'b']

[FEATS]
type = ['os']
no_reuse = True
store_format = csv

[MODEL]
type = knn
```

- **`pool`** is every pool file, all used as training data. Its store file `pool_os_all.csv` is the table we want.
- **`probe`** is the first two pool files, used as a test set only so that the run finishes normally. Those two files are extracted a second time, a negligible cost.
- **The label is a dummy**, `a`, `b`, `a`, … (`warmup_label`). Features don't depend on labels, and the throwaway knn model is never used. The real labels aren't in the warm-up files at all.
- **`no_reuse = True` twice:** `DATA.no_reuse` for the split cache (as F6x), and `FEATS.no_reuse`, so an old store file in a reused cache folder is never taken as is.
- **`store_format = csv`**, because the import reads CSV.
- The INI passes F4's validator (tested).

### `pool_table(split_csvs) -> DataFrame`

This reads the split CSVs and keeps each sample once, in the order it first
appears. It keeps three things:
- `file` (and `start` and `end` if present);
- `speaker`, which the runner reads from the predictions;
- the dummy label.

### `warm_up(feature_types, split_csvs, audio, cache_dir, timeout_s, env=None, command=None) -> dict[str, Path]`

1. Writes `pool.csv` and `probe.csv` into `<cache_dir>/warmup/`. A pool with fewer than 2 samples is refused.
2. For each feature type, it writes the INI and runs it with `run_ini` (F6). That gives the timeout, the thread limits (F6x) and the log file. Any status other than `ok` raises `WarmupError` with the log path.
3. It finds `pool_<type>_all.csv` and checks it with `check_table`: every pool file must have a row, and there must be exactly one row per pool sample.
4. It copies the table to `<cache_dir>/<type>.csv`.
5. It writes `warmup.json`, with each table's SHA-256, row count, wall time and threads. This is the warm-up time reported separately from the 300 s (Decision 2).

`env` lets F5d or the loop choose a GPU for SSL features. `command` is the
fake Nkululeko in tests, as in `run_ini`.

### `sample_path(audio, file)`

```python
return os.path.join(f"{audio}/", file)
```

This is exactly how Nkululeko builds a sample's path for
`absolute_path = False` (`data/dataset_csv.py`: `os.path.join(root, audio_path, x)`).
Because `audio_path` is absolute, `os.path.join` drops `root`. The compiler
writes `audio_path = <audio>/`, so the checks compare the same strings
Nkululeko will use.

### The compiler's import mode

`compile_study(form, registry, out_dir, mode, seeds, feature_tables=None)`:
without tables, nothing changes; the existing golden INIs are unchanged.
With tables, `_import_tables` does three things before any INI is written:
- it lists the split files this compile uses (train plus dev in search mode, train plus test otherwise);
- it calls `check_feature_tables`;
- it adds a note per table to `divergences.md`.

`check_feature_tables` reports three kinds of problems, all collected
before raising `CompileError`:
1. **a feature type of the form has no table**: no silent fallback to extraction;
2. **a file the INIs use has no row in a table**: otherwise Nkululeko would quietly drop the sample;
3. **in search mode, a table holds a test-set file**: S3, the test audio stays untouched until the release.

Each table's hash goes into `split_hashes` as `features_<type>`, so
`Manifest.create` records it. `ini_lines` then writes:

```ini
[FEATS]
; autostudy: F5w, features of ['praat'] imported from the warm-up tables
type = ['import']
import_file = ['<TABLES>/praat.csv']
import_files_append = False
scale = speaker
```

- `import_files_append = False` joins several tables **column-wise**, in the form's type order. That is what `['praat', 'os']` means when extracting.
- `features` (a subset), `scale` and `balancing` stay as they are, because they work on imported features the same way.

## Python ideas used

- **`shutil.copyfile(a, b)`**: copies a file's bytes.
- **`dict.fromkeys(items)`** (in a test): a quick way to drop duplicates while keeping the order, because dictionary keys are unique and keep insertion order.
- **Set operations** `a - b` (in `a`, not in `b`) and `a & b` (in both): used to find missing files and test files.
- **`pd.read_csv(path, usecols=["file"])`**: reads one column only. A ComParE table would have 6,373 columns, so this saves time.
- **An environment variable for the fake**: the warm-up INI has no `[TEST]` section, so `FAKE_NKULULEKO_BEHAVE` tells the fake what to do. `run_ini` passes the environment to the child process.

## Design choices

- **The two-database warm-up rather than `speaker_split`:** deterministic, needs no labels, and works for any pool of at least 2 samples.
- **Run through `run_ini`:** the warm-up gets the same timeout, thread limits and log handling as every other run.
- **Coverage checked by file path, not (file, start, end).** The split CSVs don't have the durations, which Nkululeko reads from the audio, so `end` can't be compared at compile time. The row-count check in `warm_up` and the real-Nkululeko test cover that part. For segmented datasets (none yet) this check would be weaker; see open questions.
- **The table check refuses rather than repairs.** A missing row is an error, never a quietly smaller dataset.

## How to try it yourself

The fast tests (fake Nkululeko, real DementiaNet CSVs, no audio):

```bash
pytest tests/autostudy/test_cache.py -m "not slow" -v
```

- `-m "not slow"` skips tests marked `slow`, the ones that start the real Nkululeko.
- `-v` prints one line per test.
- Expect `15 passed, 1 deselected`, in about 12 seconds.

The real-Nkululeko equivalence test:

```bash
pytest tests/autostudy/test_cache.py -m slow -v
```

- `-m slow` runs only the slow test.
- It copies the 8 WAV files of `data/test/audio` (3 MB) into a temporary registered dataset. It compiles a search INI, warms up `os` features for the 6 pool files, compiles again with the table, and runs both INIs.
- Expect `1 passed`, in about 50 seconds, with no GPU.

The whole autostudy suite:

```bash
pytest tests/autostudy/
```

Expect `311 passed`, in about 2 minutes. This includes the slow tests.

## What the tests check

`test_cache.py`, fast:
- `test_pool_table_joins_splits_once_with_a_dummy_label`: union, order, speakers kept, dummy labels, no real label column.
- `test_pool_table_keeps_segments`: two segments of one file stay two samples.
- `test_warmup_ini_is_valid_and_never_reuses`: passes F4; both `no_reuse`; CSV store; pool = train, probe = test.
- `test_check_table_finds_missing_files_and_extra_rows`.
- `test_warm_up_writes_one_table_per_type_and_a_record`: two types, the tables, `warmup.json` (hash, rows, threads), the INI is kept.
- `test_warm_up_refuses_a_table_with_a_missing_file`: no table is written.
- `test_warm_up_reports_a_failed_run`, `test_warm_up_needs_two_samples`.
- `test_import_mode_golden_ini`: the reviewed INI (`golden/dementianet_search_import_seed0.ini`); passes F4; the table hash is in `split_hashes`; the note.
- `test_two_feature_types_import_two_tables_in_form_order`.
- `test_without_tables_nothing_changes`.
- `test_a_missing_table_is_refused`, `test_a_table_missing_a_file_is_refused`.
- `test_a_search_table_with_test_files_is_refused` (S3).
- `test_final_mode_needs_and_accepts_the_test_files`.

`test_cache.py`, slow: `test_imported_features_give_the_same_result_as_extracted`
checks four things:
- both runs are `ok`;
- the table has the 6 pool files (no test file);
- the metrics and predictions are identical;
- the stored training and test feature matrices have the same rows in the same order, the same columns, and the same values.

**Not tested yet:**
- SSL features (WavLM) in the warm-up: they need a model download and a GPU;
- a segmented dataset;
- the loop actually using the tables. That is F5b.

## Open questions

1. **float32 vs float64.** Nkululeko keeps `os` features as float32. The imported CSV comes back as float64 holding **exactly the same numbers**, which the slow test checks after a float32 cast. Scaling and the model then compute in float64 instead of float32. In the test, predictions and metrics were identical. In principle a near-tie could differ in the last bits; I don't think this needs action, but you should know.
2. **The two probe files are extracted twice** in each warm-up (once as `pool`, once as `probe`). For an SSL model that is 2 extra files, which is negligible.
3. **Segmented datasets** (start/end in the split CSVs) would be covered only by the row count, not by file and segment. None of our datasets is segmented; I'd extend the check when one is.
