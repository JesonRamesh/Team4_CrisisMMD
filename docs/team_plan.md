# Delivery status and group work

The one-device rerun of Parts A, B and C1 completed on 12 December 2026. The saved-result audit covers 55 final records and 182 prediction files. All 18 selected checkpoints passed local file and strict-restoration checks. The new checkpoint Drive handoff and final report/video assembly remain open.

**Examiner review:** the expanded C1 search and indicator probe are complete. See [examiner_review.md](examiner_review.md) for the evidence and remaining handoff tasks.

| Brief section | Marks | Status |
|---|---|---|
| Part A | 30 | Done |
| Part B | 25 | Done |
| Part C (we chose C1, missing modalities) | 15 | Done: masks, three models, nine final runs, ablation and condition figures |
| Evaluation and error analysis | 15 | Audited metrics/predictions; case notes and report figures available for report assembly |
| Reproducibility | 10 | Tooling, pinned CPU environment, saved-result audit and 18 checkpoint checks delivered; execution scope recorded explicitly |
| Communication (video) | 5 | At the end: WP5 |
| Environmental impact section | assessed in the report | Done: [environmental_impact.md](environmental_impact.md) covers all 140 runs (both final rounds), Tables 1 and 2, scaling and mitigation, close to the suggested 500–800 words |

## Order

1. Implementation and repository integration are complete for Parts A/B/C1, WP3 and the figure deliverables of WP4.
2. Assemble the final report/video from the retained numerical tables, figures, case notes and environmental analysis.
3. Before submission, confirm the marker can access the external data/cache/checkpoint downloads and record any further model execution under fresh agreed IDs.

## WP1: Part C, C1 missing modalities

Brief: use Part A's official splits. Compare simple fusion with gated fusion or modality dropout, plus an ablation. Test complete inputs and 25%/50% missing images or text. Use identical fixed masks, zero missing representations and supply availability indicators. Tune on validation conditions; report macro-F1 for each condition.

**Default design** (change only by team agreement, before final runs):

- Task `informative`, Part A splits, TextCNN fusion (cheapest of the two Part A fusion variants; state this in the report).
- **Hypothesis:** training with modality dropout makes fusion more robust to missing inputs without a meaningful loss on complete inputs.
- **Baseline:** simple fusion (Part A architecture) with availability indicators, trained on complete inputs.
- **Improved:** the same model trained with modality dropout (each training example loses image or text with rate `p`, never both).
- **Ablation:** modality dropout without availability indicators.
- `p` is chosen from a small grid on validation conditions (exploratory runs, logged). Final runs: 3 models × seeds 0/1/2.
- **Conditions:** `complete`, `image25`, `image50`, `text25`, `text50`. Masks are nested: the 25% missing set is a subset of the 50% missing set. Scores need not decrease monotonically for every seed.
- **Model selection:** checkpoint chosen by mean validation macro-F1 over the five conditions, patience 3. Test conditions are used only for final evaluation.

**Shared interface** (agree on this before writing code):

```text
masks/c1_masks.json        committed; {split: {condition: {"image": [0/1 per row], "text": [0/1 per row]}}} for dev and test
batch["image_avail"]       float [B], 1 = available
batch["text_avail"]        float [B]
model                      zeroes a missing modality's encoder output, concatenates the two indicators (unless ablated), then classifies
evaluate_conditions(model, split, masks) -> {condition: compute_metrics(...)}
```

Outputs follow the existing layout: `results/C/informative/<model>/seed<k>/metrics.json`, with one `compute_metrics` block per condition, plus predictions per condition, a summary table of macro-F1 per condition (mean ± std) and one figure.

| Package | Owner | Work |
|---|---|---|
| **WP1-a** masks and evaluation | Ashraya | **Done (2026-12-01)**, branch `feature/part-c-masks`: seeded mask generator, `masks/c1_masks.json`, `evaluate_conditions`, mean-over-conditions selection hook for `train_model`, per-condition aggregation and figure. Usage in the README section "Part C1: masks and evaluation harness". |
| **WP1-b** models and runner | Eric | **Done and integrated:** indicator/zeroing logic, modality dropout, ablation, `src/run_missing.py`, validation search, nine final runs and selected checkpoint handoff. Merged into main by Ted. |

## WP2: Environmental impact (owner: Jeson)

- **WP2a, before any Part C run:** record whether each run's energy was measured by CodeCarbon or estimated by the fallback, plus the CodeCarbon version and component energies, in `env_tracker_meta.jsonl`. `env_tracker.csv` keeps its agreed columns.
- **WP2b, `src/env_report.py`:**
  - Table 1 by stage and Table 2 by model.
  - Wasted-compute ratio, F1/kWh, F1/kgCO₂e, marginal carbon cost against the majority baseline.
  - 10× and 100× scaling with fixed, data-dependent and experiment-dependent parts separated.
  - Uncertainty ranges, including the 768 W outlier (`B-hum-fusion-textcnn-s0-final-01`).
  - Matplotlib graphs to presentation standard.
  - Reruns (e.g. `A-inf-textcnn-s0-dbg-02`) explained in the report text.
- **Status (2026-12-13):** delivered for the 140-run ledger, including the superseded first round, the hardware comparison, the measured unlogged analysis scripts and storage in the scaling table.

## WP3: Reproducibility (owner: Ted)

Delivered in `main` from `feature/reproducibility-report-figures`: [guide](reproducibility.md), pinned reference dependencies, input fingerprints, saved-prediction audit, checkpoint restoration/evaluation entry, isolated 55-command full-run plan and code/results packaging. All 18 selected checkpoint hashes and strict-restoration checks are recorded. Fresh CPU environment artifact checks are distinguished from any checkpoint inference or retraining. See [marking evidence](marking_evidence.md) for the submission requirements and group-report items.

- **One full-run script:** a cross-platform `scripts/reproduce.py` with exact CPU commands for Parts A, B and C.
- **Pinned versions:** `requirements-lock.txt` and the Python version.
- **README:**
  - a hardware table (Apple M4 Pro CPU; RTX 5060, 4060 and 5070 laptop GPUs)
  - configurations and seeds
  - checkpoint download location
  - a citations and licences section: CrisisMMD CC BY-NC-SA 4.0, torchvision ResNet18 weights, Ofli et al. and the author code, CodeCarbon, the AI-use statement
- **Clean-clone test** on CPU (adds debug rows to the tracker; agree before running).
- **Submission bundle** without raw images, the cache or checkpoints. Tidy the README at code freeze.

## WP4: Report figures and checks (owner: Ted)

Report figures are implemented in `src/report_figures.py`: seven PDF/PNG figures with source CSVs, fingerprints and English captions. See the [catalogue](report_figures.md). These use saved results and retain the three-seed statistics and validation-based selection rules.

- **`src/report_figures.py`:**
  - Part A model comparison (macro-F1 ± std, accuracy against published values)
  - Part B per-class F1, plain against weighted
  - rare-class correct counts
  - Part A complementarity
- **Check the four Part B error-analysis images** in `data_image/`. Done 2026-12-10: second inspection by Jeson, one correction (case 1 shows an inflatable pool, not a boat), recorded in `report_notes.md`.
- **Training time:** the team decides whether to re-time final runs on one machine or to report times with their hardware.

## WP5: Video and report (everyone, after code freeze)

8–10 minute video covering design, comparisons, imbalance, Part C, limitations and each member's contribution. Report notes are in [report_notes.md](report_notes.md).

## Owner note

The original plan gave WP1-b to Ted and WP3/WP4 to Eric. In practice they swapped: Eric built and ran C1, and Ted built the reproducibility tooling and report figures. The tables above follow the Git history; use this split in the contribution statement and the video.

## Rules that still apply

- **Confirm before running:** say a run will write to `env_tracker.csv` and get agreement first.
- **Fresh experiment IDs:** use a new ID for every run and never delete a row.
- **Git:** merge feature branches into main locally.
- **Training data only:** fit any weights or vocabulary on training data only.
