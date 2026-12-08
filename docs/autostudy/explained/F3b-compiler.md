# F3b: the compiler (`compiler.py`, `ini_text.py`)

## What it does, in plain words

The compiler turns a study form into INI files that Nkululeko runs
unchanged, with `python -m nkululeko.nkululeko --config <file>`. It works
in three modes:
- **search:** train on train, evaluate on dev, one INI per search seed. The test file is never named.
- **final:** train on train, evaluate on the locked test set, one INI per seed.
- **null:** like final, but with the training speakers' labels shuffled (S5), one INI per permutation.

Before writing anything, it applies the rules R1–R9 (F3a) and builds
speaker-disjoint splits (S1/S4). Every INI is checked by the validator (F4)
and the never-write check before it is saved, and `divergences.md` lists
every place where the study differs from what was asked.

## Files

- `nkululeko/autostudy/compiler.py`: `compile_study`, `CompiledStudy`, `form_hash`, `build_splits`.
- `nkululeko/autostudy/ini_text.py`: `ini_lines` (the INI text), `check_ini`, `check_test_lock`, `write_divergences`, `SEEDED_MODELS`.
- `examples/autostudy/dementiabank_form.yaml`: a second example form (DementiaBank, the author's 15 Praat features, XGB).
- `tests/autostudy/test_compiler.py`: 28 tests.
- `tests/autostudy/golden/*.ini`: 5 reviewed INI files.

## How it works, function by function

### `compile_study(form, registry, out_dir, mode, seeds) -> CompiledStudy`

The steps, in order:

1. **Rules.** `apply_rules(form)` gives the corrected form and the divergences. `registry.check_form` checks columns and labels against the dataset. Any problem → `CompileError` listing all of them, and nothing is written.
2. **Data.** `_load_tables` reads the dataset's CSVs (as text, with filters), runs R7 on them (every row needs a speaker ID), and renames the speaker column to `speaker` if the form names another one. Nkululeko expects `speaker`.
3. **Splits.** `build_splits` gives one split per seed:
   - **Official split** (`_official_splits`). If the official train and dev share speakers (DementiaNet: 18), every seed re-splits train+dev and an `S1` divergence is recorded. If the split is clean (DementiaBank), seed 0 is the official split and seeds 1+ re-split. If the *test* set shares speakers, the compiler stops: that cannot be fixed without changing the official test set.
   - **No official split** (`_resampled_splits`). The test set is carved once (`TEST_SEED = 0`), then each seed splits the rest.
4. **R9.** A note if the test set has fewer than 30 speakers.
5. **Write splits.** `splits/seed<k>_train.csv`, `splits/seed<k>_dev.csv` and one `splits/test.csv`, each with its SHA-256.
6. **One INI per seed.** Render the text, check it, and (search only) check the test lock, then write `ini/search_<hash>_seed<k>.ini`, `ini/final_seed<k>.ini` or `ini/null_<k>.ini`. In null mode, the training CSV is first replaced by a copy with shuffled labels (`stats.shuffle_labels`), saved as `splits/null<k>_train.csv`.
7. **`divergences.md`** and the returned `CompiledStudy`: the INI paths, split paths and hashes, the test file's hash, the divergences and the notes.

### What an INI looks like

A DementiaNet final INI (from `tests/autostudy/golden/dementianet_final_seed0.ini`):

```ini
[EXP]
root = <OUT>/nkulu/
name = final_872feeb7_seed0
runs = 1
; autostudy: predictions for the runner (F6)
save_test = <OUT>/preds/final_872feeb7_seed0.csv
; autostudy: forced by S6 (feature ranking and selection on training data only)
sample_selection = train

[DATA]
databases = ['train', 'test']
train = <OUT>/splits/seed0_train.csv
train.type = csv
train.absolute_path = False
train.audio_path = <REPO>/data/dementianet/
train.split_strategy = train
test = <OUT>/splits/test.csv
...
```

- **`name` is unique per INI:** mode, the first 8 characters of `form_hash` (a SHA-256 of the corrected form), and the seed. Nkululeko keeps its split and features under `<root>/<name>/store/` and reuses them for the next run with the same name, checking only file times. Two INIs with the same name and different splits could therefore silently reuse the wrong split. A unique name rules that out.
- **`save_test` is an absolute path.** Nkululeko writes that file relative to the folder it was started in (`testing_predictor.py`), so an absolute path makes the runner's job (F6) independent of that folder.
- **`audio_path` is absolute.** The split CSVs keep the original relative file names. Nkululeko joins `<csv folder>`, `audio_path` and the file name, and an absolute `audio_path` replaces the CSV folder.
- **Comments.** Lines forced by a safeguard carry a `; autostudy: ...` comment. A search INI has `dev.split_strategy = test` with the comment "S3, search evaluates on dev; the test file is not used".

### `ini_text.py`

- **`ini_lines(form, files, audio, mode, seed, exp_name, out_dir)`** returns the INI as a list of lines, in a fixed order. Each optional part is written only when the form asks for it: `features` (a feature subset), `scale`, `balancing` (not for `none`), and `model_params`. `random_seed` is written in final and null modes for the six models that read it (`SEEDED_MODELS`); XGB and SVM fix their own random state, so for them only the split changes per seed.
- **`check_ini(text, schema)`** parses the text with `ConfigParser`, runs `validate_ini` (F4) and `never_written` (F3a), and raises `CompileError` on anything found.
- **`check_test_lock(text, test_names)`** (S3) raises if a search INI contains the test CSV's path, its file name `test.csv`, or the dataset's official test file name.
- **`write_divergences(divergences, notes, path)`** writes a Markdown table (rule, requested, applied, reason) and the notes.

## Python ideas used

- **`Path.resolve()`** turns a relative path into an absolute one, which every path in the INI is.
- **`str.format` on a template.** In the golden tests, `"search_{h}_seed0.ini".format(h=...)` fills in the form's hash.
- **`!r` in f-strings.** `f"labels = {form.data.labels!r}"` writes the Python representation, `['dementia', 'nodementia']`, which is exactly what Nkululeko reads back with `ast.literal_eval`.
- **Golden files (snapshot tests).** The test compiles a known form and compares the text with a reviewed file, byte for byte. A change to the output is visible as a diff in review. To accept an intended change: `AUTOSTUDY_UPDATE_GOLDEN=1 pytest tests/autostudy/test_compiler.py -k golden`, then read `git diff tests/autostudy/golden/`.
- **`tmp_path_factory`** (pytest) makes temporary folders for a module-scoped fixture, so the two example forms are compiled once and shared by many tests.

## Design choices

- **Text, not `ConfigParser.write`** (Decision 8): the comments survive, and the order is fixed.
- **Two modules.** `compiler.py` decides *what* goes into each INI; `ini_text.py` decides *how* it is written. That kept both under 300 lines.
- **Every safety check runs on the written text,** not only on the form: the validator, never-write and the test lock. A future bug in the rendering can't quietly produce a leaky INI.
- **Final trains on train only** (Decision 2, approved for now). The author recipes train on train + dev, so our reproductions may come out a little lower; see "Open for later" in the design.

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
python -m pytest tests/autostudy/test_compiler.py -v
```

Expected: `28 passed`.

Compile the DementiaNet example yourself:

```bash
python -c "
from pathlib import Path
from nkululeko.autostudy.form import load_form
from nkululeko.autostudy.registry import load_registry
from nkululeko.autostudy.compiler import compile_study
study = compile_study(load_form('examples/autostudy/dementianet_form.yaml'),
                      load_registry(), Path('/tmp/try_f3'), 'search', [0, 1, 2])
print([p.name for p in study.ini_paths])
print(study.notes)
"
cat /tmp/try_f3/divergences.md
cat /tmp/try_f3/ini/search_*_seed0.ini
```

- `compile_study(..., 'search', [0, 1, 2])` writes three search INIs into `/tmp/try_f3`.
- `cat` shows a file.

Expected:
- three file names `search_872feeb7_seed0.ini` … `seed2.ini`;
- the note "under-powered: the test set has 25 speakers";
- a divergence table with one `S1` row ("the official train and dev share 18 speakers");
- a search INI whose databases are `train` and `dev`, with no `test` anywhere.

Running such an INI needs the DementiaNet audio, which is not downloaded yet; the runner (F6) has a test that runs a compiled-style INI on Nkululeko's small test set.

## What the tests check

- **Golden files** (5): DementiaNet search seed 0, final seed 0 and null 0; DementiaBank search seed 0 (the official split) and final seed 1 (a re-split).
- **For both examples in all three modes:**
  - every INI passes `validate_ini`;
  - every INI has `EXP.sample_selection = train` and nothing from `NEVER_WRITE`;
  - every search INI is free of `test.csv`, the official test file name and the test path;
  - final and null INIs use the locked test file;
  - all experiment names are unique.
- **DementiaNet:**
  - one `S1` divergence with "18" and "23 dev speakers", also in `divergences.md`;
  - `test.csv` equals the official test CSV;
  - every seed is speaker-disjoint;
  - the under-powered note.
- **DementiaBank:** seed 0 train and dev equal the official CSVs, with no divergence.
- **Determinism:** compiling twice gives the same hashes and the same text. Seeds give different train/dev files and the same test file.
- **Null mode:** the INI uses the shuffled file; every speaker keeps one label; the speakers per label are unchanged; the labels really differ.
- **Leaky form:** divergences R1, R2, R3, R4, R6, each a row in `divergences.md`.
- **Refused form:** two problems are listed together, and nothing is written.
- **R7:** a fake dataset with empty speaker IDs stops compilation.
- **Speaker column:** `spk` is renamed to `speaker`, with a note; the test set has 4 of 20 speakers.
- **Model seeds:** `random_seed` appears for MLP in final mode only, never for XGB. A cross-check confirms each model in `SEEDED_MODELS` really reads `random_seed` in Nkululeko's code.
- **Not tested here:** running a compiled INI with Nkululeko. That needs audio or imported features, and is the runner's integration test (F6).

## Open questions

1. **Final training data.** Train only for now (approved). A form field for train + dev may be added before the experiments; see "Open for later" in the design.
2. **Feature extraction per run.** Unique experiment names mean each run extracts its features again (Decision 1). The planned follow-up is a warm-up extraction with `FEATS.type = ['import']`.
