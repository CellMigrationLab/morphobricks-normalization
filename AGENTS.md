# AGENTS.md — MorphoBricks normalization brick

Guidance for AI coding agents (and humans) working on
[CellMigrationLab/morphobricks-normalization](https://github.com/CellMigrationLab/morphobricks-normalization).
Read it, and the documents below, before changing anything.

| File | What it fixes |
|---|---|
| `docs/advanced/contract.md` | Rules other bricks rely on: methods and formulas, interface, scopes and repeat groups, image types, the statistics file, intensity checks, parameter columns, validation |
| `docs/developer/plan.md` | The owner's decisions N1–N73 (§12) and what is still to be measured (§13) |
| `docs/usage.md` | Install and first use |
| `CHANGELOG.md` | Release notes and migration notes |

## 1. What the brick is

One importable library (`morphobricks_normalization`) with the normalization methods for
fluorescence and RGB images, the statistics they need, the intensity checks, and the reader
and writer of the statistics file (N2, N33). It is called by:

- **morphobricks-preprocessing**, which walks the experiment folder, asks the image type,
  the biological-repeat pairing and confirmation, writes the statistics file with this
  library's functions and shows its intensity checks;
- **CellPatcher**, which normalizes patches with this library.

Development install and tests, from a clone:

```bash
python -m pip install -e ".[dev]"
```

```bash
python tools/check.py
```

### Where things are

One module per job in `src/morphobricks_normalization/`; the first line of each module's
docstring says its job. Where to start:

| Job | Modules |
|---|---|
| Plane histograms, bins, robust range | `histogram`, `dtypes`, `ranges`; helpers `integer_bins`, `integer_representatives`, `bin_centres`, `bin_reachability`, `radix_selection`, `tail_moments`, `integrity` |
| Rows, channel IDs and `plane_histograms.parquet` | `records`, `channels`, `table_format`, `parquet_io`, `table_rows`, `content_digest` |
| Pooling | `pooling`, `count_merge`, `weighted_ranks`, `sums` |
| Settings, scopes and requests | `settings`, `defaults.toml`, `scope_words`, `scopes`, `normalization_request` |
| Fitting and applying | `fitting`, `parameters`, `parameter_checks`, `normalization`, `rgb`, `float_text` |
| Summaries and intensity checks | `summaries`, `checks`, `check_texts`, `intensity_settings`, `repeat_comparison`, `stable_spread`, `issues` |
| Stain presets and optical density | `stain`, `stain_presets`, `optical_density`, `scalar_inputs` |
| Shared by every brick | `regions` (`check_region`), `contracts` (`refuse_resolver_version`) |
| Time series | `time_series` |

Never edit these copies; change their source in MorphoBricks-Spec and vendor again:

- `src/morphobricks_normalization/_brick_settings.py` (`_brick_settings.PIN`; excluded from Ruff);
- `tools/gates/` (`tools/gates.PIN`) and `tools/changelog.py` (`tools/changelog.PIN`);
- `tests/spec_fixtures/` and `tests/spec_plane_histograms_v6/` (the golden tables, `PIN.toml`).

Tests use simulated planes (`tests/simulation.py`); `tests/data` holds recorded outputs, each
written by a `tests/*_cases.py` module or a tool. Tools, each described in its docstring:

| Tool | Use |
|---|---|
| `tools/check.py` | The release gate: Ruff format, pytest, the code standards and the ADR 0014 gates; `--rules` runs only the last two (CI). `tools/code_rules_baseline.json` only shrinks: never add or raise an entry |
| `tools/dump_outputs.py`, `tools/compare_dumps.py` | Show that a change leaves every output bit-identical, or which fields moved |
| `tools/intensity_ledger.py`, `tools/rank_fit_before_after.py` | Compare the intensity checks, or the fits, of two versions |
| `tools/bench.py` | Seeded timings; compare base and change on one machine. A speed-up counts only with identical `dump_outputs` digests (#60) |
| `tools/pyarrow_gate.py` | The ADR 0008 round trip between two `pyarrow` versions (CI job `pyarrow-gate`) |
| `tools/api_surface_scan.py` | What the calling bricks import, the source of `tests/test_brick_api_surface.py` |
| `tools/gates_register.toml` | The homes of this brick's canonical math, constants and primitives (G3, G4, G6) |
| `tools/figures/readme_figure.py` | Makes the README figure (needs the JUMP images) |

## 2. Rules of the repository

**Changelog.** A PR adds `changelog.d/<branch-or-PR>.<added|changed|fixed|removed>.md`, never edits CHANGELOG.md; the release PR runs `tools/changelog.py assemble VERSION DATE` (`changelog.d/README.md`).

1. **Pure library.** No widgets, notebooks, command line or folder walking. Functions
   receive pixel arrays, statistics and settings, and return statistics, parameters and
   arrays. Intensity checks return tables and warnings; the calling bricks display them.
2. **Never modify source data.** `apply` returns a new array. Never apply a transformation
   the user did not choose.
3. **Every algorithm once.** Reuse one implementation across image types, scopes and
   statistics sources (files or pixels), so that the same inputs always give the same
   numbers. StarDist's RGB normalization is implemented here in NumPy; CSBDeep is used only
   as an optional check in tests (N33).
4. **Only meaningful choices.** A method the image type does not allow, or a scope the
   statistics do not support, is refused with a message naming an allowed alternative
   (contract §5, §9).
5. **Plain-language errors.** Every error and warning says what happened, which images,
   groups or patches are affected, and what to do, in the style of the other MorphoBricks
   bricks. The library never prints: errors are exceptions, warnings are returned to the
   caller. Technical details belong in the caller's log.
6. **Contract first.** File formats, column names, method names and defaults are fixed in
   `docs/advanced/contract.md`. Changing a file format needs a new `schema_version`; changing any
   other rule needs the owner's approval, recorded in plan §12. Provisional defaults (plan
   §13) are marked as such and change only after measurement.
7. **Parameters as numbers.** Parameters are numeric columns, never JSON; only the
   method's columns are written; settings are stored once per run (N21, N23).
   `from_columns(to_columns(p))` must equal `p` exactly.
8. **Dependencies.** Required: `numpy` and `pyarrow>=18` (the statistics file is Parquet since
   schema version 6, Spec ADR 0008 PQ8; no upper bound, the release gate below), and
   `pyarrow` is imported only inside the functions that read or write the table, so
   `import morphobricks_normalization` never loads it (a test checks this). The optional extra
   `histology` (scikit-image) is imported lazily by `stain.py` alone (N67). No GPU,
   deep-learning, widget or file-format dependency beyond what the statistics file needs.
   **Release gate (ADR 0008):** before every release, the golden-table tests
   (`tests/test_plane_histograms_v6.py`) and a cross-version round trip
   (`tools/pyarrow_gate.py`) run under the floor (the latest `pyarrow` 18.x) and the latest
   `pyarrow` (CI job `pyarrow-gate`); the release notes name both versions.

9. **One core, one route (Spec ADR 0014).** The gates of `tools/gates/` run in
   `tools/check.py` and in CI (job `gates`: G1 on the test report, G2 against the base branch).
   A new formula, edge rule or scientific constant goes into `tools/gates_register.toml`, with
   its home, before it is used anywhere else. The gates' baseline (`tools/gates_baseline.json`, empty) only shrinks: lower it with
   `python tools/gates/gates.py --lower-baseline`, never raise it without the owner's decision.
   **What the gates cover here:** normalization ships only its Python API (no command line, no
   entry point, no notebook), so G9's wrapper and notebook checks and G10's route rows have
   nothing to check; G3-G8 apply. `optical_density.FLOOR` and `ranges.DEFAULT_MIN_CENTRAL_BINS`
   are registered with `scan_value = false` (owner decision: their values, 1
   and 100, are too common for G6's literal scan). G6 does not scan tuple constants: the percentile
   default `(1.0, 99.8)` is written once, as `ranges.DEFAULT_PERCENTILE`, which `settings` imports
   and `ranges.CENTRAL_PERCENTILES` names.

## 3. How we work

1. **Read first:** the plan, the contract and the modules you touch.
2. **Ask before deciding.** Decisions N1–N73 are final (those marked withdrawn in plan §12 no longer apply); do not re-open them. A choice the
   plan and the contract leave open, and any change of product behaviour or file format,
   is the owner's: ask with 2–4 options, the recommended one first.
3. **Outputs stay bit-identical** unless a change says otherwise. `tests/test_fit_goldens.py` keeps the fitted
   parameters of simulated planes equal to the numbers stored in `tests/data`.
4. **Tests** use simulated data generated in the tests; real data only as an optional
   check. Each formula is tested against a direct implementation.
5. **Style** as in morphobricks-preprocessing: Python 3.11+ (MorphoBricks decision D01), `ruff` (line length 100,
   NumPy docstrings), small modules with one job each, comments that explain why.
6. **Done means** `python tools/check.py` passes (Ruff's findings go through the shrink-only
   baseline, so plain `ruff check .` still lists the baselined debt) and the docs are updated. Report honestly what was verified and what was not.
7. **One milestone per branch and PR** against `main`. Do the task asked; list unrelated
   problems as follow-ups.
