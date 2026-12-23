# NeuroForge — a local experiment compiler for TRIBE v2

NeuroForge turns already-computed brain-encoding predictions into reproducible, time-aligned experimental contrasts. It audits event timing, compiles sparse contrast coefficients, reads each distinct prediction input once, and produces a provenance-linked result bundle. It also compares predicted ROI signals against an explicitly supplied cohort mean, rather than silently evaluating a group prediction against single-subject recordings.

**Status:** functional research-tool MVP, not a medical, diagnostic, engagement, emotion, or cognition measurement product. All bundled CSVs are synthetic illustrative numbers, not outputs from TRIBE v2. The core was executed with Python 3.12.16. Actual end-to-end TRIBE inference was not run in this environment (no PyTorch, model weights, authorized gated extractors, or GPU). The NumPy export and DataFrame ablation integration primitives were exercised with test arrays and frames.

## Quick start (no core dependencies)

From the fork root, use Python 3.11 or newer; no pip installation or network needed for the core:

```sh
python -m neuroforge --help
python -m neuroforge audit neuroforge/examples/events.csv --duration 4
python -m neuroforge plan neuroforge/examples/experiment.json
python -m neuroforge run neuroforge/examples/experiment.json results-demo
python -m unittest discover -s neuroforge/tests -v
python -m neuroforge.benchmark
```

`results-demo/contrasts.csv` contains one row per time/ROI/contrast; `report.json` includes descriptive min/mean/max, ordered SHA-256 input identities, plan ID and output digest. Do not reuse an existing output path. A failed run does not publish a partial bundle. Local paths may not escape the manifest's directory (including symlinks), and JSON duplicate keys, invalid numbers, non-increasing times, mismatched regions, and missing timepoints are rejected. Audit flags duplicates and events outside the declared stimulus duration, but is not a complete BIDS validator. A successful audit is not proof of correct alignment.

## Define a controlled experiment

A manifest has schema version 1, a descriptive model/checkpoint identity, `space`, `units`, `time_reference`, a mapping of named conditions to UTF-8 CSVs, and a mapping of contrasts to condition weights. A condition may also include `events` and `duration` (both are required together). All paths are relative to the manifest. Every prediction CSV must have `time` as its first column and identical ordered ROI columns. Times are compared as exact decimal seconds. Explicitly preprocess and align the conditions before feeding them to NeuroForge; it neither interpolates nor guesses TR timing or hemodynamic lag.

```
                     audio_video - audio_only
                     audio_video - video_only
interaction =       audio_video - audio_only - video_only + matched_control
```

Weights must sum to zero (within floating-point tolerance). If several named conditions contain identical bytes, their contrast coefficients coalesce: identical inputs cancel exactly when signed coefficients cancel. The matched control above is conceptual; actual control design, identical durations, trial order, counterbalancing, ROI coordinates, model revisions and units are the researcher's responsibility. An interaction is a model contrast, not evidence of causality in human brains. `model`, `space`, `units`, `time_reference` are user declarations, not inferred from files.

## Work with real TRIBE v2 outputs (optional)

Install the upstream package using the fork's README, obtain permission for gated feature models, and use only trusted model configs/checkpoints (the upstream loader uses unsafe YAML). This project does not install or invoke upstream automatically. For a controlled event-level ablation:

```python
from tribev2 import TribeModel
from neuroforge.tribe import ablate_events
import numpy as np

model = TribeModel.from_pretrained("facebook/tribev2", cache_folder="./cache")
events = model.get_events_dataframe(video_path="stimulus.mp4")
# Export and audit events with the actual stimulus duration before prediction;
# #85 reports incorrect duplicated/shifted timestamps for long audio clips.
events.to_csv("events.csv", index=False)
# Use the documented audit CLI, inspect findings, and rectify any issues first.
# Do not assume this baseline is a valid design without that check.
for name, condition in [("full", events), ("no_audio", ablate_events(events, "audio"))]:
    model.remove_empty_segments = False
    predictions, segments = model.predict(events=condition)
    np.save(name + ".npy", predictions, allow_pickle=False)
    # Independently derive and verify each row's true timestamp from segments.
    # Retain segment/lag provenance; no implicit index-to-time conversion here.
```

`ablate_events` preserves DataFrame dtypes and index. Audio ablation also removes derived transcript events; language ablation leaves acoustic speech; video ablation removes Video/Image rows. Such interventions probe model behavior and may be out-of-distribution. They are not physical editing workflows or causal human experiments. Some model versions may not accept a particular missing-modality combination; check the actual model output. Separately prepared, carefully controlled media variants are an alternative. Do not treat the synthetic examples or unverified region labels as real measured effects.

Create a one-column `times.csv` from verified prediction-row times and a `regions.json` mapping each ROI name to vertex indices in the exact output space, for example `{"example_roi":[0,1,2]}` (illustrative indices only). Then run:

```sh
python -m neuroforge export full.npy times.csv regions.json full.csv
```

This requires NumPy, uses memory-mapped NPY without pickle, validates real finite values and valid unique indices, and creates a CSV of ROI means. The command returns input and output hashes. Use the same mapping and independently validated time reference for all conditions. Preserve model/checkpoint/config/source and export provenance alongside the manifest; the core cannot reconstruct a checkpoint identity from ROI CSVs. Cortex and subcortex have distinct coordinate spaces; analyze them separately unless you define a verified mapping.

For measured-data validation (subjects need consent and appropriate data-use permissions):

```sh
python -m neuroforge validate predicted.csv subject_01.csv subject_02.csv
```

This computes ROI Pearson correlations against the time-aligned mean of the supplied subjects. Constant series report null. It requires unique input paths and at least 2 recordings, aligned to the same time grid and ROI schema. It does not apply fMRIPrep, noise-ceiling normalization, cross-validation, significance tests or reproduce the paper's voxel-level metric. The user must guarantee that the recordings represent the identical experimental condition and independent subjects.

## Design and reproducibility

- `core.py`: strict manifest compiler, event audit, fused streaming contrast algebra, cohort evaluation, provenance and temporary result publication.
- `tribe.py`: optional NumPy bridge and event ablation; no automatic downloads.
- `__main__.py`: five CLI workflows.
- `tests/`: unit/integration and adversarial-input tests, runnable without pytest (optional tests skip if NumPy/pandas are absent).
- `benchmark.py`: equivalent synthetic workload, one contrast pass at a time vs fused multi-contrast pass, alternate run ordering, verified equal checksums, median times, traced Python allocations. Includes input rehashes; excludes plan compilation, output writes, model loading/inference. The reported CSV pass count excludes hashing passes.

Core requires only Python's standard library; no database or web server. The streaming engine's working memory is independent of row count (but scales with source/contrast/ROI count and audit memory scales with word-event count). A plan identifies validated metadata, condition file hashes, optional event audit, contrast mapping and engine schema/version; two versions of a model incorrectly labeled with the same name are not automatically detected. Inputs are local, and integrity checks do not protect against malicious concurrent filesystem alteration followed by restoration. Keep source files read-only during runs; do not concurrently write to the same output directory. The current implementation does not cache finished results across multiple executions or perform neural inference itself.

## License and provenance

This branch is derived from `facebookresearch/tribev2` at upstream commit `af58661791a351a448a489042a28f6c37e1c14b7`. The upstream `LICENSE` (CC BY-NC 4.0) and attribution are retained. Treat the extension as non-commercial research under the same terms; no separate commercial rights or rights to third-party data/models are granted. Cite the upstream TRIBE v2 paper: <https://arxiv.org/abs/2605.04326>. No upstream pull request has been submitted.
