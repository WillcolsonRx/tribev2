# NeuroForge — innovation assessment and evidence

## Scope and selection

The supplied task was interpreted as the individual repository from the preceding discussion (`facebookresearch/tribev2`), not every repository in Meta's GitHub organization. Destination: `WillcolsonRx/tribev2`; dedicated branch `neuroforge/experiment-engine`. The accessible upstream recursive tree contained Python model, experiment, data, plotting and study modules, a notebook, docs and packaging (no releases returned by the GitHub releases API). The main branch matched the existing public fork at `af58661791a351a448a489042a28f6c37e1c14b7`. Previous investigation reviewed 49 issue records and 30 pull request records, and the relevant code: `demo_utils.py`, `eventstransforms.py`, `model.py`, `main.py`, `pl_module.py`, `utils_fmri.py`, `plotting/subcortical.py`, and configuration/README/demo. No claim of exhaustive global GitHub review is made.

TRIBE v2 provides modality-specific feature projectors, a fusion/temporal encoder, optional low-rank/subject heads, an event DataFrame interface and a reusable inference wrapper. Its pretrained release supplies group-level estimates. The subcortical checkpoint has since been made available: <https://huggingface.co/facebook/tribev2-subcortical>. Cortex and subcortex must not be pooled as though coordinate spaces were identical. BrainVista (MIT source, no shipped weights), CEBRA (recording-driven, Apache license for recent versions with patent caveat), MindEyeV2 (fMRI-to-image, subject scans), and Brain-Score (benchmark framework) were considered in the prior turn. They offer different primitives; TRIBE's inference API and event metadata offer the most direct substrate for the selected workflow. Commercial rights were not established.

## Evidence of unmet needs

- [#15](https://github.com/facebookresearch/tribev2/issues/15): reproducibility and test dataset preprocessing.
- [#78](https://github.com/facebookresearch/tribev2/issues/78): the reporter eventually reproduced the paper's group score after averaging the targets appropriately; still requests test study loaders. This was a user-side evaluation mistake, not a checkpoint-performance issue.
- [#85](https://github.com/facebookresearch/tribev2/issues/85) and [PR #87](https://github.com/facebookresearch/tribev2/pull/87): long audio events and word timestamps; fix proposed upstream, not merged in the examined tree.
- [#70](https://github.com/facebookresearch/tribev2/issues/70): difficulty translating outputs into a meaningful interpretation; avoid unvalidated engagement, memory, emotion scores.
- [#62](https://github.com/facebookresearch/tribev2/issues/62), [#83](https://github.com/facebookresearch/tribev2/issues/83): individual variation, limited released subject heads.
- [#28](https://github.com/facebookresearch/tribev2/issues/28): out-of-memory reports. [#25](https://github.com/facebookresearch/tribev2/issues/25): downstream resource burden and commercial licensing request, not permission.
- [PR #21](https://github.com/facebookresearch/tribev2/pull/21) already proposes stimulus search/RSA; [PR #55](https://github.com/facebookresearch/tribev2/pull/55) feature attribution; [PR #80](https://github.com/facebookresearch/tribev2/pull/80) Streamlit inference visualization; [#73](https://github.com/facebookresearch/tribev2/issues/73) coherence auditing. These are overlap, not inventions of this branch.

## Ten materially distinct candidates

Ratings (H/M/L) are qualitative judgment of usefulness, implementation feasibility with available resources, and differentiation; no validated market measurements. Value, capability density, dependency load, user accessibility, maintainability and extensibility were considered. All use TRIBE primitives unless another source is listed. Existing equivalents listed are conceptual, not exhaustive novelty searches.

| Candidate | Mechanism and user goal | Alternatives / source | Resource/feasibility | Value/feasibility/differentiation |
|---|---|---|---|---|
| **1. Counterfactual experiment compiler** | Sparse signed contrast algebra over synchronized model outputs; one pass, reproducible experiment bundles | TRIBE events/predict + compiler common-subexpression elimination; Nilearn contrast concepts | CPU, standard library; optional NumPy import | H/H/H |
| 2. Event integrity gate | Detect ghost and duplicate timestamps before costly compute | TRIBE transforms; BIDS events/validation | CPU; event metadata | H/H/M |
| 3. Group-response benchmark harness | Align measured cohort datasets, reduce subjects before scoring | TRIBE evaluation; Brain-Score | CPU postprocessing; requires measured data for scientific performance | H/M/M |
| 4. Feature-level modality attribution | Explain output sensitivity with occlusion/integrated gradients | TRIBE fusion, existing PR #55 | GPU, model/extractor access; validation | H/M/L (overlap) |
| 5. Inverse stimulus design | Optimize candidate stimulus selection against prescribed ROI contrasts | TRIBE forward map; closed-loop experiment design, optimization literature | Repeated inference; substantial GPU time | H/L/H |
| 6. Neural similarity indexing | Search content by predicted representational geometry | TRIBE embeddings; PR #21, vector search/RSA | Compute inventory then CPU/vector index | M/M/L |
| 7. Cross-domain AV coherence testing | Event-stream perturbation to test a multimodal model's robustness; audit media pipelines | TRIBE timestamps, #73; AV sync QA tooling | Model plus curated test cases; possible non-neural baseline | M/M/M |
| 8. Lightweight inference regression fingerprint | Compare model changes across fixed stimuli; detect erroneous drift by content-addressed outputs | TRIBE output arrays; snapshot tests, ML experiment trackers | CPU comparisons, optional periodic GPU | H/H/M |
| 9. Cortical/subcortical study explorer | Parallel region-space comparisons with the separate released weights | TRIBE cortical/subcortical code and new checkpoint; Nilearn | GPU and atlas mappings; separate spaces | H/M/M |
| 10. Subject calibration research | Fit participant-specific low-rank readout on consented measurement | TRIBE subject layers; BrainVista/CEBRA related research | Recruitment or licensed recordings, training GPU, rigorous held-out tests | H/L/H |

The selected concept combines the mutually reinforcing event integrity gate and cohort-aware evaluation with the compiler. Unlike a collection of dashboards, a single algebraic streaming engine makes arbitrary declared linear contrasts (including difference-of-differences), deterministic cancellation of duplicates, and descriptive summaries emerge from one primitive. This generalizes beyond neuroscience to aligned multi-condition time-series measurements, with explicit declarations of space and units. It is not a claim of mathematical novelty: linear contrasts and content addressing are established concepts.

## Adversarial review and adjudication

- Innovation architect: invert the model-query workflow into controlled experiment contracts and reusable contrasts rather than map display; future inverse search is not part of the MVP.
- Computational optimizer: compile sparse coefficients, coalesce identical input digests, fuse all contrast computations over a shared row stream; avoid heavy orchestration/database dependencies and preserve explicit alignment.
- Critical engineer: fail closed for invalid CSV, nonfinite values, shape/ROI/time mismatch, out-of-bounds or duplicate word events, changed source hashes, path escapes, and invalid ROI indices. No pickle loading; no network or credential handling in core. Output publication uses temporary sibling directory then rename; keep inputs immutable and avoid concurrent same-target operations.
- Product strategist: choose local research tool over another web visualizer or unvalidated attention score; reproducible offline operation addresses cost and trust. No market demand quantified.
- Technical adjudicator: use a thin additive package to preserve fork provenance and upstream API; avoid changing upstream training, dependency pins or inference logic. Use external precomputed outputs and explicit timestamp verification rather than fake model runs. Current UI is CLI, not decorative mockups.

## Equivalent mechanisms and differentiation

BIDS defines event metadata and onsets: <https://bids-specification.readthedocs.io/en/stable/modality-agnostic-files/events.html>. DataLad captures provenance and replays commands: <https://docs.datalad.org/en/maint/design/provenance_capture.html>. Snakemake hashes dependencies for between-workflow caching: <https://snakemake.readthedocs.io/en/stable/executing/caching.html>. Nilearn provides fMRI analysis and contrast primitives: <https://nilearn.github.io/>. Unlike a general workflow framework, NeuroForge restricts the contract to explicit aligned prediction streams, sparse contrasts and digest-verified results, and uses no framework dependency. It complements, not replaces, those tools. No patent or comprehensive prior-art opinion is presented.

## Verified implementation and performance

Core `plan`, `audit`, `run`, `validate`, and optional `export` commands; DataFrame ablation utility for upstream event input; example with four synthetic conditions, three contrasts, and one audited timeline. `validate` uses an explicitly supplied subject cohort mean with online covariance, not individual-vs-group confusion. Sixteen executed unittest cases cover exact expected contrasts, timing mismatch/duplicates/out-of-bounds, malformed inputs, nonfinite values, hash determinism, input mutation, ROI order, cancellation, atomic output, cohort mean, safe NPY export and non-mutating ablation. See `benchmark_result.json` for actual synthetic run data and `python -m neuroforge.benchmark` to rerun. The benchmark compares one fused stream to repeated independently evaluated contrast streams on the same files, verifying equal checksums. It does not compare inference latency or accuracy to TRIBE itself, train a neural model, prove GPU savings, or show process RSS. Fused parsing reduces CSV scans by construction; timing and allocation peaks are measured separately.

## Limits and next steps

No GPU/PyTorch, model weights or gated feature-extractor access were available in the execution environment. Thus the official checkpoint was not run, and the example is explicitly synthetic. The actual upstream API remains optional; verify on local authorized compute, audit real event timelines and lag, and test actual held-out cohorts before claiming neuroscience validity. The project does not automatically generate physical stimuli, estimate biological uncertainty, implement inverse optimization, support BIDS comprehensively, or validate coordinate-space/model provenance beyond supplied declarations and hashes. Real model benchmark, reproducible preprocessing, atlas alignment and independent study replication are required next. Subject-specific calibration needs lawful data access and robust empirical validation. CC BY-NC 4.0 licensing stays intact; no paid deployment is authorized. No unsolicited PR sent upstream.
