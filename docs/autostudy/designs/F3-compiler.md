# Design F3: rule-based compiler with refusal rules (`compiler.py`, `rules.py`)

Status: design for review (8 December 2026). No code yet.

## What and why

The compiler turns a `StudyForm` and the registry into INI files that
`python -m nkululeko.nkululeko --config` runs unchanged, for three modes:
- `search`: train on train, evaluate on dev; the test file is never referenced;
- `final`: train on train, evaluate on the locked test set, one INI per seed;
- `null`: as final, with shuffled training labels (S5).

Before writing anything it applies rules R1–R9. A leaky request is
corrected and recorded as a `Divergence` (requested, applied, rule,
reason); a request it cannot honour stops it with a clear error. Every INI
is written as deterministic text and must pass `validate_ini` (F4) before
it is saved, so the same form always gives the same bytes and can be
checked against golden files.

## Already in Nkululeko?

No. Nkululeko's only input is the INI file. `flags` and `nkuluflag` only
expand parameter lists into INIs (plan §3, F1/F3), and nothing checks
leaky settings: 30 shipped INIs use `split_strategy = random`, 49 use
`sample_selection = all`. We reuse Nkululeko's CSV loader exactly as the
shipped dementia recipes do (`split_strategy = train` / `test`).

## Files

- `nkululeko/autostudy/rules.py` (new): `Divergence`, `CompileError`, rules R1–R9, forbidden keys.
- `nkululeko/autostudy/compiler.py` (new): `compile_study`, `CompiledStudy`, INI rendering, `divergences.md`.
- `tests/autostudy/test_rules.py`, `tests/autostudy/test_compiler.py` (new).
- `tests/autostudy/golden/` (new): reviewed expected INIs for the DementiaNet and DementiaBank examples.
- `examples/autostudy/dementiabank_form.yaml` (new; a second golden case with a clean official split).
- `docs/autostudy/explained/F3a-rules.md`, `F3b-compiler.md` (new).

## `rules.py`: functions and classes

| Name | Inputs → output | What it does |
|---|---|---|
| `Divergence` (frozen dataclass) | `rule: str`, `requested: str`, `applied: str`, `reason: str` | One place where the compiled study differs from the request. `rule` is `R1`…`R9` or `S1`…`S8`. |
| `CompileError(Exception)` | problems → – | Stops compilation. Lists every problem, so a user sees all of them at once. |
| `RuleResult` (dataclass) | `form: StudyForm`, `divergences: list[Divergence]`, `problems: list[str]`, `notes: list[str]` | The output of applying the rules. `form` is the corrected copy; the original is never changed. |
| `r1_speaker_split(form)` | form → `RuleResult` | `split_mode = random` → `speaker_resample` with the same shares; logged. An official split that fails S1 is handled after loading the data (see `compile_study` step 3) and logged under `S1`. |
| `r2_choose_on_validation(form)` | form → `RuleResult` | `choose_on = test` → `validation`; logged. |
| `r3_mean_ci(form)` | form → `RuleResult` | `report = best_seed` → `mean_ci`; logged. |
| `r4_train_only_selection(form)` | form → `RuleResult` | `sample_selection = all` → `train` (also S6); logged. |
| `r5_balance_train_only(form)` | form → `RuleResult` | The form can only ask for training-data balancing, so this rule normally logs nothing. The rule exists so the guarantee is written down: the compiler writes only `FEATS.balancing`, which Nkululeko applies to training data only (`modelrunner.py:603`), and never `EXP.balancing` (see forbidden keys). |
| `r6_twenty_seeds(form)` | form → `RuleResult` | `seeds < 20` → 20; logged. |
| `r7_speaker_ids(form, tables)` | form, loaded tables → `RuleResult` | Missing or empty speaker IDs (`splits.check_speaker_ids`) → a problem; stop and ask. No fallback. |
| `r8_supported(form)` | form → `RuleResult` | Unknown model type, feature type, scaler or balancing value (checked with F4's lists) → a problem. `features.selection` is not null → a problem until F10 exists (Decision 4). Non-null `preprocessing` → a problem (Decision 5). Model params that switch off a safeguard (`FORBIDDEN_MODEL_PARAMS`) → a problem naming S2. |
| `r9_power(n_test_speakers)` | count → list of notes | Fewer than `MIN_TEST_SPEAKERS` → an "under-powered" note for the report. Never a refusal. |
| `apply_rules(form) -> RuleResult` | form → result | Runs R1–R6 and R8 in a fixed order and joins their results. R7 and R9 need the data, so the compiler calls them after loading. |
| `FORBIDDEN_MODEL_PARAMS` | tuple | `tuning_params`, `k_fold_cross`, `loso`, `logo`, `random_seed`. These use ungrouped folds (S2, F12) or are set only by the compiler. |
| `NEVER_WRITE` | tuple | `EXP.balancing`: a no-op in Nkululeko (`balance.py:242`). `[EXPL]`/`[RESAMPLE]`/`[PLOT]`/`[SEGMENT] sample_selection`: ignored (F4 findings). `split_strategy = random`, `speaker_split`, `balanced`: Nkululeko's own unasserted splits. A test checks that no compiled INI contains any of them. |
| `MIN_TEST_SPEAKERS` | int | Proposed 30 (Decision 6). |

About 190 lines of code.

## `compiler.py`: functions and classes

| Name | Inputs → output | What it does |
|---|---|---|
| `CompiledStudy` (dataclass) | `ini_paths: list[Path]`, `split_paths: dict[str, Path]`, `split_hashes: dict[str, str]`, `test_path_hash: str`, `divergences: list[Divergence]`, `notes: list[str]` | As in §5.3, plus `notes` for R9 and mixed-label speakers. |
| `compile_study(form, registry, out_dir, mode, seeds) -> CompiledStudy` | §5.3 interface | The steps below. |
| `build_splits(form, info, seeds) -> (dict[int, SplitSet], list[Divergence])` | form, registry entry, seeds → one split per seed | Calls `splits.py`: official, resplit or locked-test plus per-seed train/dev, following the S1S4 design. Logs an `S1` divergence when the official split had to be re-split. |
| `ini_lines(form, split_files, mode, seed, exp_name, null_perm=None) -> list[str]` | → INI text lines | Renders one INI as plain text in a fixed key order. Forced lines get a comment such as `; autostudy: forced by S6 (selection on training data only)`. Text rendering (not `ConfigParser.write`) is used because `ConfigParser` cannot write comments. |
| `exp_name(form, mode, seed, perm) -> str` | → name | `<mode>_<form hash 8>_seed<k>[_perm<i>]`. **Unique per INI** (see "Caches" below). |
| `form_hash(form) -> str` | form → hex | SHA-256 of the canonical JSON of the corrected form. Same form, same hash. Lets the loop (F5) compile changed forms without new arguments. |
| `check_ini(text, schema) -> None` | INI text → – | Parses the text with `ConfigParser`, runs `validate_ini`, and raises `CompileError` on any issue. Never writes an INI that fails. |
| `check_test_lock(text, test_paths) -> None` | search INI text → – | **S3.** Raises if the text contains the test CSV path, its file name, or the dataset's official test file name. |
| `write_divergences(divs, notes, path) -> None` | → `divergences.md` | A readable table: rule, requested, applied, reason. |

About 290 lines of code.

### `compile_study` step by step

1. `apply_rules(form)`. Stop on problems (R8).
2. Load the dataset tables (`splits.load_official_parts` or the full CSV). Run R7; stop on problems.
3. `build_splits` for the given seeds. The test part is built **once** and written to `splits/test.csv`; its hash is `test_path_hash`.
4. Run R9 on the number of test speakers.
5. For each seed (and each permutation in `null` mode), render the INI, then:
   - `check_ini`;
   - in `search` mode, also `check_test_lock`;
   - write the file to `ini/search_<hash>_seed<k>.ini`, `ini/final_seed<k>.ini` or `ini/null_<i>.ini`.
6. Write `divergences.md` and return `CompiledStudy`.

### What a compiled search INI looks like (DementiaNet, seed 0)

```ini
[EXP]
root = /abs/runs/e1/nkulu/
name = search_3fa2c1d0_seed0
runs = 1
save_test = preds.csv
; autostudy: forced by S6 (feature selection on training data only)
sample_selection = train

[DATA]
databases = ['train', 'dev']
train = /abs/runs/e1/splits/seed0_train.csv
train.type = csv
train.absolute_path = False
train.audio_path = /abs/data/dementianet/
train.split_strategy = train
dev = /abs/runs/e1/splits/seed0_dev.csv
dev.type = csv
dev.absolute_path = False
dev.audio_path = /abs/data/dementianet/
; autostudy: dev is Nkululeko's evaluation set during search (S3: no test file)
dev.split_strategy = test
target = dementia
labels = ['dementia', 'nodementia']

[FEATS]
type = ['praat']
scale = speaker

[MODEL]
type = xgb
```

- **Why `audio_path` is absolute.** The split CSVs keep the source rows
  unchanged (relative file names). Nkululeko builds each audio path as
  `os.path.join(<csv folder>, audio_path, file)` (`dataset_csv.py:75`), and
  an absolute `audio_path` replaces the CSV folder.
- **`final` mode** uses `databases = ['train', 'test']`, and `test` points
  to `splits/test.csv`.
- **`null` mode** is final mode with a train CSV whose labels were shuffled
  by `stats.shuffle_labels` (F11), saved as `splits/null<i>_train.csv`.

### Caches: why every INI gets its own `EXP.name`

Nkululeko stores its train/dev/test split and the extracted features
under `<EXP.root>/<EXP.name>/store/`, and reuses them on the next run with
the same name. The split cache only checks the CSV file times
(`datasplitter.py`, `should_reuse_split`). Two INIs with the same name and
different splits could therefore silently reuse the old split, which
breaks S1/S4 without any error.

A unique name per INI prevents this. The cost is that each run extracts
its features again; see Decision 1.

## Tests

- **`test_rules.py`.** One test per rule:
  - a form that triggers it gives the right corrected field and one `Divergence` with the right rule;
  - a form that does not trigger it gives no divergence.

  R7 is tested with a table missing speaker IDs, R8 with an unknown model and with `selection` set, and R9 with 25 vs. 59 test speakers.
- **`test_compiler.py`:**
  - **Golden files.** The DementiaNet and DementiaBank example forms compile to INIs byte-identical to `tests/autostudy/golden/*.ini` (output paths replaced by a placeholder). A golden file is updated only by explicit review.
  - **Every compiled INI passes `validate_ini`,** in all three modes and for both examples.
  - **Test lock (S3).** No search INI contains the test path or file name. Checked as text over every INI the test suite compiles.
  - **S6.** Every INI has `EXP.sample_selection = train`, and none contains anything in `NEVER_WRITE`.
  - **DementiaNet.**
    - `divergences.md` has an `S1` row saying 18 speakers overlapped.
    - `splits/test.csv` has exactly the rows of the official test CSV.
    - Train and dev are speaker-disjoint.
  - **Determinism.** Compiling twice gives identical bytes and hashes. Different seeds give different train/dev hashes and the same test hash.
  - **Unique names.** `EXP.name` is unique across all INIs of a study.
  - **Leaky form** (random split, choose_on test, best_seed, 5 seeds, sample_selection all): one divergence each for R1, R2, R3, R4 and R6.
  - **Null mode.** The train labels are a permutation of the original ones, at speaker level; the test file is unchanged.

All tests use the real CSVs (no audio is read) and `tmp_path`.

## Size and branches

About 480 lines of code, so two branches:
- **`feat/F3a-rules`:** `rules.py` and its tests (about 190 lines). Depends only on F1a and F4b.
- **`feat/F3b-compiler`:** `compiler.py`, golden files and the second example form (about 290 lines). Depends on F3a and S1S4, and on F11's `shuffle_labels` for null mode.

  If F11 is not merged yet, F3b ships `search` and `final` first and adds `null` in a small follow-up. That's why I propose building F11 before F3b.

## Depends on

F1a and F1b (merged), F4b (merged), S1S4 (`splits.py`), F11
(`shuffle_labels`, null mode only).

## Decisions for abou

1. **Feature extraction cost vs. unique experiment names.** A unique `EXP.name` per INI is needed for correctness (Caches, above), but then every run extracts features again. That is fine for Praat on DementiaNet (275 files) but would blow the 300 s budget for wav2vec-type features. Options:
   - (a) Unique names now, and accept re-extraction. Simple and correct.
   - (b) A warm-up run per feature type that extracts features once for the pool (and once for test, in final mode) into a CSV. Every INI then uses `FEATS.type = ['import']` with `FEATS.import_file`. Nkululeko's importer keeps only the rows of each split (`feats_import.py`), so one table serves every split.

   *Recommendation:* (a) in F3b, (b) as its own small branch before F5. (b) needs a 10-minute check first that Nkululeko's store CSV can be fed back through `import` unchanged. It also makes the INIs less like the author's, so the golden files would show both forms.
2. **Final training set: train only, or train + dev?**
   - The plan says "train (+ validation, if the form says so)", but the form has no such field.
   - With XGB/SVM's fixed `random_state=42`, train + dev would be the **same data for all 20 seeds** (only the train/dev boundary moves), so all 20 final runs would be identical.
   - *Recommendation:* train only, so each seed's split changes the result as S4 intends. Logged as a note. A form field could come later if you want the other option.
3. **Seeding ANN models.** *Recommendation:* for `mlp`/`cnn` set `MODEL.random_seed = <seed>` in final and null INIs. With `runs = 1`, Nkululeko's "random_seed forces runs=1" warning does not apply. For XGB/SVM nothing is set: the split is the only source of variation (noted in `divergences.md`).
4. **`features.selection` before F10 exists.** *Recommendation:* stop with "unsupported until F10" rather than drop it silently. The dementia paper needs it, so F10 stays planned.
5. **`preprocessing.resample_hz` and `segment`.** These are separate Nkululeko modules (`nkululeko.resample`, `nkululeko.segment`), not keys of the experiment INI. *Recommendation:* R8 refuses non-null values for now. Both example forms have them null.
6. **R9 threshold.** *Recommendation:* `MIN_TEST_SPEAKERS = 30` at compile time, as a note only. The report (F7) adds S8's CI half-width > 0.10 flag. DementiaNet (25 test speakers) would be flagged; DementiaBank (59) would not.
7. **Speaker column name.** Nkululeko expects a column called `speaker`. *Recommendation:* if the form names another column, the split CSVs rename it to `speaker` (noted in `divergences.md`). Both dementia datasets already use `speaker`.
8. **INI written as text.** *Recommendation:* render the text by hand in a fixed order (with comments), then parse it with `ConfigParser` for validation. `ConfigParser.write` would drop the `; autostudy: forced by …` comments the plan asks for.
9. **Golden-file paths.** INIs contain absolute paths. *Recommendation:* the golden test replaces `out_dir` and the repo path with `<OUT>` and `<REPO>` before comparing.
10. **Interface.** `CompiledStudy` gets one extra field, `notes`, which §5.3 does not have. *Recommendation:* add it. The alternative is to put notes into `divergences` with a pseudo-rule, which would mix two kinds of entry.

## Open for later

- **Final training set (Decision 2, approved for now: train only).** The author recipes train their final models on train + dev (e.g. `data/dementianet/exp.ini` lists train and dev with `split_strategy = train`). Training on train only uses less data, so it can bias our reproductions of the published results downward. A form field (e.g. `evaluation.final_train_on: train | train+dev`) may be added before the experiments start. Not added now.


## Changes during build: F3a (9 December 2026)

- **`never_written(cfg) -> list[str]`** turns the `NEVER_WRITE` list into a check that the compiler (F3b) and the tests can call on any parsed INI. Each entry is `(section, key pattern, value or None)`. The list also forbids `EXP.sample_selection = all` and the speaker-blind fold keys `MODEL.tuning_params`, `k_fold_cross`, `loso` and `logo`, so no rule can be bypassed by writing a key directly.
- **R8 also refuses `data.extra_datasets`** (non-empty). F3b compiles one dataset per study, and the safe answer to a request the compiler can't honour is to stop, not to drop the extra datasets silently. This was not in the design; it is the conservative choice under "no silent defaults".
- **`MIN_SEEDS = 20`** is a named constant next to `MIN_TEST_SPEAKERS = 30`.
- **`FORM_RULES`** is a tuple of the form-only rules in their fixed order (R1, R2, R3, R4, R5, R6, R8). `apply_rules` runs them so that each rule sees the previous rule's corrected form.
- **Size.** `rules.py` is 317 lines, of which about 170 are code; the rest is docstrings, the commented `NEVER_WRITE` table and divergence texts.

## Changes during build: F3b (9 December 2026)

- **INI text in its own module, `ini_text.py` (140 lines).** It holds `ini_lines`, `check_ini`, `check_test_lock`, `write_divergences` and `SEEDED_MODELS`. This keeps `compiler.py` (270 lines) under the 300-line guideline; it decides *what* goes into each INI, and `ini_text.py` decides *how* it is written.
- **`EXP.save_test` is an absolute path** (`<out>/preds/<exp name>.csv`). Nkululeko's `TestPredictor` writes that file with `df.to_csv(name)`, relative to the current folder, not to the experiment's results folder (`testing_predictor.py`). An absolute path makes the location independent of where the runner starts Nkululeko.
- **`EXP.root` and all CSV paths are absolute** for the same reason. The golden files replace the output folder with `<OUT>` and the repository with `<REPO>` (Decision 9).
- **Null-mode names.** INI files are `null_<i>.ini`, `EXP.name` is `null_<hash>_seed<i>`, and the shuffled training CSV is `splits/null<i>_train.csv`. Permutation i uses the split of seed i (design: S1S4 Decision 3). The shuffled CSV's hash is in `split_hashes` as `null<i>_train`. A comment line `; autostudy: S5, null run: training labels shuffled by speaker` marks the INI.
- **R7 runs on the tables as loaded,** before the speaker column is renamed, so its message names the form's column. `SplitError` and `SpeakerOverlapError` from `splits.py` become `CompileError`, so callers only need to catch one exception.
- **An official test set that shares speakers with train or dev is refused** (`CompileError`, S1). Re-splitting train/dev cannot fix that, and changing the official test set is not allowed.
- **`speaker_resample` without a `full_csv`** pools the official train, dev and test CSVs, then carves the test set once (`TEST_SEED = 0`).
- **`registry.check_form`** is called on the corrected form, so wrong columns or labels are reported together with the R8 problems.
- **Golden files** are updated only with `AUTOSTUDY_UPDATE_GOLDEN=1 pytest tests/autostudy/test_compiler.py -k golden`, followed by a review of the diff.
- **`divergences.md` is rewritten on every `compile_study` call** for the same output folder. The search, final and null compiles of one form give the same divergences, because the rules and the S1 decision do not depend on the mode.
