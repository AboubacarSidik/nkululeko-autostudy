# Design S1/S4: speaker-disjoint splits and seeds (`splits.py`)

Status: design for review (8 December 2026). No code yet.

## What and why

The compiler (F3) needs train, dev and test tables in which no speaker
appears in two parts (S1), and a fixed rule for how a seed changes the
split (S4). `splits.py` builds those tables from the dataset CSVs, checks
them with an assertion every time (official splits included), and writes
them to disk with their SHA-256 hashes. The DementiaNet official split
fails S1 (18 of its 23 val speakers are also in train; see
`BACKLOG.md`), so as agreed we keep the official test set as it is,
merge train and val, and split them again by speaker, stratified by
label. The compiler records that as a divergence.

## Already in Nkululeko?

Partly, but nothing we can reuse as is. `Dataset.split_speakers` and
`split_speakers_3` (`nkululeko/data/dataset.py:733`, `:766`) draw speakers
with `random.sample`. That has three limits for us:
- it is not stratified by label;
- it takes no seed argument (it uses the global `random` state);
- it never asserts that the parts are disjoint.

Nothing in `nkululeko/` checks speaker overlap between parts. Searching
for "overlap" and "disjoint" finds only a comment. We use scikit-learn's
`train_test_split` on the list of speakers; scikit-learn is already a
Nkululeko dependency.

## Files

- `nkululeko/autostudy/splits.py` (new).
- `tests/autostudy/test_splits.py` (new).
- `requirements-test.txt`: add `hypothesis` (planned in §5.6; a separate commit, as with F1a).
- `docs/autostudy/explained/S1S4-splits.md` (new).

## Functions and classes

All functions take and return pandas DataFrames. Only `write_split` and
`load_official_parts` touch the disk. The speaker column is always
passed in by name.

| Name | Inputs → output | What it does |
|---|---|---|
| `SpeakerOverlapError(Exception)` | problems → – | Raised by S1. The message names both parts, the number of shared speakers and up to 10 of their IDs. |
| `SplitError(Exception)` | problems → – | Any other reason a split cannot be built: missing or empty speaker IDs (R7), too few speakers, a class missing from a part. |
| `SplitSet` (frozen dataclass) | `train`, `dev`, `test: DataFrame`, `seed: int`, `source: str` | One complete split. `source` says how it was made: `"official"`, `"official_test+resplit"` or `"resampled"`. |
| `check_speaker_ids(df, speaker_col) -> list[str]` | table, column → problems | Reports a missing column, empty or NaN IDs and their row count. An empty list means OK. Used for R7. |
| `shared_speakers(parts, speaker_col) -> dict[tuple[str, str], set]` | `{"train": df, ...}` → overlaps | For every pair of parts, the speakers both contain. The divergence text uses it to say how many speakers overlapped. |
| `assert_speaker_disjoint(parts, speaker_col) -> None` | parts → – | **S1.** Raises `SpeakerOverlapError` if any pair shares a speaker. Called by every function below that returns a split, and again by the compiler just before it writes the CSVs. |
| `speaker_labels(df, speaker_col, label_col) -> pd.Series` | table → one label per speaker | The label each speaker is stratified by. If a speaker has more than one label, it uses the most frequent one (ties: alphabetically first) and records the speaker in `mixed` (see Decisions). |
| `split_by_speaker(df, speaker_col, label_col, n_held, seed) -> (rest, held)` | table, number of speakers to hold out, seed → two tables | Draws `n_held` speakers, stratified by speaker label, with `train_test_split(speakers, test_size=n_held, stratify=labels, random_state=seed)`. Raises `SplitError` if a class has too few speakers to stratify. |
| `held_count(n_speakers, share) -> int` | count, share → count | `round(share * n_speakers)`, at least 1, and leaving at least 1 behind. Raises `SplitError` otherwise. |
| `official_split(parts, speaker_col) -> SplitSet` | official train, dev and test tables → split | Keeps the official split unchanged and asserts S1. Raises `SpeakerOverlapError` if it fails. |
| `resplit_train_dev(train, dev, test, speaker_col, label_col, seed) -> SplitSet` | official tables → split | The DementiaNet case. Keeps `test`, pools train and dev, and holds out as many dev speakers as the official dev had distinct speakers (see Decisions). Asserts S1. |
| `lock_test(df, speaker_col, label_col, test_share, test_seed) -> (pool, test)` | full table → pool and test | For `speaker_resample` studies (no official split). Carves the test speakers **once** per study (see Decision 1). Asserts S1. |
| `seed_split(pool, test, speaker_col, label_col, n_dev, seed) -> SplitSet` | pool, locked test, dev size, seed → split | **S4.** One seed's train and dev split from the pool, with test unchanged. Asserts S1. |
| `search_seeds(n=3) -> list[int]`, `final_seeds(n) -> list[int]` | count → seeds | The seed lists (see Decision 3). Fixed, readable and recorded in the manifest. |
| `load_official_parts(info, filters) -> dict[str, DataFrame]` | registry entry, form filters → tables | Reads the CSVs named in `autostudy.yml` (via `registry.csv_paths`) and applies `form.data.filters` (keep rows whose column value is listed). |
| `sha256_file(path) -> str` | path → hex digest | Hash for the manifest. |
| `write_split(split, out_dir, speaker_col) -> dict[str, tuple[Path, str]]` | split → `{part: (path, sha256)}` | Asserts S1 again, then writes `splits/seed<k>_train.csv`, `splits/seed<k>_dev.csv` and `splits/test.csv` (the test file is written once; see the F3 design) with rows exactly as in the source CSVs. |

About 230 lines of code.

## How the seed changes the split (S4)

- **Official split that passes S1** (DementiaBank). Is search seed 0 the
  official split as is, or does every seed re-split train and dev? See
  Decision 2.
- **Official split that fails S1** (DementiaNet). Every seed re-splits the
  pooled train and dev by speaker. Test stays the official test.
- **`speaker_resample`** (no official split). Test is carved once per
  study with `test_seed`. Every seed re-splits the rest into train and dev.
- **Model initialisation.** XGB and SVM hard-code `random_state=42`
  (`model_xgb.py:41`, `model_svm.py:27`). For them, the seed changes only
  the split. For ANN models the compiler can also set `MODEL.random_seed`.
  See the F3 design.

## Tests (`tests/autostudy/test_splits.py`)

All tests use small synthetic tables built in the test (6–40 speakers),
with no audio.
- `assert_speaker_disjoint`:
  - passes on disjoint parts;
  - raises on one shared speaker, and the message names both parts and the speaker;
  - checks all three pairs (train–dev, train–test, dev–test).
- `check_speaker_ids` reports a missing column, NaN IDs and empty strings.
- `split_by_speaker`:
  - keeps every row;
  - no speaker is on both sides;
  - the label shares are close to the input's;
  - the same seed gives the same split;
  - a different seed gives a different split.
- `held_count`: rounding, the minimum of 1, and an error when nothing would be left.
- `official_split`:
  - passes on a disjoint split;
  - raises on an overlapping one;
  - **the real DementiaNet CSVs raise `SpeakerOverlapError` naming 18 shared train–dev speakers.** The CSVs are in the repo; no audio is needed.
- `resplit_train_dev`:
  - test rows are byte-identical to the input test;
  - the dev speaker count equals the official dev's distinct count;
  - S1 holds.
- `lock_test`: the test speakers are the same for every pool seed.
- `seed_split` with seeds 0–19 never changes the test set.
- **Property-based (`hypothesis`):** for random tables, seeds and shares, every part is speaker-disjoint and no row is lost or duplicated.
- `write_split`:
  - the files round-trip;
  - the hashes match `sha256_file`;
  - writing twice gives the same bytes.

## Size and branches

About 230 lines of code plus about 200 lines of tests, so one branch:
`feat/S1S4-splits`.

## Depends on

F1a (`StudyForm` filters) and F1b (`DatasetInfo`, `csv_paths`), both
merged.

## Decisions for abou

1. **Test set in `speaker_resample` studies.**
   - The plan (S4) says each seed changes "the whole speaker-disjoint split".
   - But the loop searches on seeds 0–2. If final seed 7 then drew a new test set, it could contain speakers the search already trained and chose on. That leaks the search into the final result.
   - *Recommendation:* carve the test set once per study (`test_seed = 0`, recorded in the manifest) and let seeds re-split only train and dev. I'd also update S4 in the plan to say so.
2. **Search seed 0 on a clean official split (DementiaBank).** (a) Every seed re-splits train+dev, the same rule for all datasets; or (b) seed 0 uses the official train/dev as is, and seeds 1+ re-split. *Recommendation:* (b). Seed 0 then matches the dataset's own protocol, which helps the regression check against `data/dementiabank/exp.ini` (§5.6).
3. **Seed values.** Search seeds `[0, 1, 2]`, final seeds `0..19`, null permutations `0..9`. Final seeds 0–2 then reuse the search splits, which is harmless: the final run never looks at dev. *Recommendation:* keep these simple values. The alternative is separate ranges, e.g. search 100–102.
4. **Dev size for the DementiaNet re-split.** The form has `dev_share = null` in official mode.
   - *Recommendation:* hold out as many speakers as the official dev had distinct speakers (23 of 116 pooled speakers, about 20%). The number then comes from the data, not from a constant I picked, and the divergence states it.
   - The alternative is to make the form's `dev_share` required here.
5. **Speakers with more than one label.** Possible in other datasets, not in DementiaNet or DementiaBank (checked: 0 such speakers). *Recommendation:* stratify by the speaker's majority label and list the mixed speakers in the divergence notes. Don't stop.
6. **Too few speakers to stratify** (e.g. a class with 1 speaker). *Recommendation:* stop with `SplitError`. Don't fall back to an unstratified split silently.
7. **New test dependency `hypothesis`.** *Recommendation:* yes, as planned in §5.6, in `requirements-test.txt` only, in its own commit.

## Changes during build (9 December 2026)

Small changes to the approved design. None changes the behaviour abou approved.

- **`speaker_labels` returns only the labels.** The list of speakers with more than one label is a separate function, `mixed_label_speakers(df, speaker_col, label_col)`. One function, one job, and the compiler can call the second only when it writes the notes.
- **`official_split(parts, speaker_col)` takes no seed.** An official split is always seed 0 (Decision 2). Seeds 1 and up on a clean official split use `resplit_train_dev`.
- **`seed_split` has a `source` argument.** The default is `"resampled"`; `resplit_train_dev` passes `"official_test+resplit"`. That's how one function serves both cases.
- **New small public helpers:**
  - `apply_filters(df, filters)`, used by `load_official_parts`, and testable on its own;
  - `permutation_seeds(n=10)` for the null runs, next to `search_seeds` and `final_seeds` (the values approved in Decision 3).
- **CSVs are read as text** (`dtype=str`, `keep_default_na=False`), so `write_split` writes every value back exactly as it was read. For example, an empty cell stays empty instead of becoming `NaN`.
- **The hypothesis test accepts a refusal.** For random tables that are too small to stratify, `lock_test` or `seed_split` raises `SplitError`, which is correct (Decision 6). The test then checks that the error is one of the two "too few speakers" messages. Measured on 300 random cases, 88% are split and checked, and 12% are refused.

## Proposed wording for the plan (S4)

Not applied to `RESEARCH_PLAN.md` (abou updates the plan separately):

> **S4.** Multiple seeds: 20 for final results. The test set is fixed once per study: the official test set, or, without an official split, a speaker-disjoint test set carved once with a recorded seed. Each seed re-splits the remaining speakers into train and validation (speaker-disjoint, stratified by label); on a clean official split, seed 0 is the official train/validation split. Each seed also sets the model initialisation where the model allows it. Results are reported as mean, SD and 95% t-interval, never the best seed.
