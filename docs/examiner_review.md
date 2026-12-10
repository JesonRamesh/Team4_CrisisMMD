# Examiner-style review (2026-12-10)

We checked the code and results against every line of the brief and the environmental guidance, looking for the weaknesses a marker could pick on. This file lists each one, the evidence we added, and what is still open. **Everyone should read it before recording the video.**

Deliverables (brief, "Submission and assessment"):
- code
- README
- CSV/JSON results with predictions, learning curves and confusion matrices
- an 8–10 minute video
- citations and licences

The brief does not ask for a written report, so we follow the deliverables. The environmental guidance asks for a section titled "Environmental Impact of Model Development", which lives in [environmental_impact.md](environmental_impact.md).

## Status

| # | Weakness a marker could spot | Evidence now in the repo | Status |
|---|---|---|---|
| 1 | Part C/B/A differences were only described, never tested | `src/significance.py` → `results/stats/bootstrap_tests.csv`: paired bootstrap (5,000 resamples) on saved test predictions. No training, no tracker rows. | **Done** |
| 2 | Part B error-analysis images were described by one person only | Second, independent check of all four JPGs; case 1 corrected (an inflatable pool, not a boat). See `report_notes.md`, Part B errors. | **Done** |
| 3 | README had no citations, licences or AI-use statement | New README section "Citations, licences and AI use" | **Done**; each member must confirm the AI-use wording against Moodle |
| 4 | `team_plan.md` owners did not match who did the work | WP1-b → Eric, WP3/WP4 → Ted, with a note | **Done** |
| 5 | No home for the required environmental section | `docs/environmental_impact.md`: six subsections, guidance Tables 1 and 2, scaling, uncertainty, mitigation | **Done** (Jeson) |
| 6 | C1 dropout rate chosen at the edge of the grid (0.50 of 0.15/0.30/0.50), with one seed | Wider grid with 3 seeds, on Eric's RTX 4060 | **Open: Eric** |
| 7 | C1 ablation explanation (indicators add nothing because zeroing already signals missingness) was untested | Indicator probe on the C1 checkpoints | **Open: Eric** |
| 8 | `A-inf-textcnn-s0-dbg-02` repeats `-dbg-01` exactly; the reason is not recorded | One line in `report_notes.md` | **Open: Ashraya** |
| 9 | Training time and energy come from five machines | Stated next to every time and energy comparison; within-machine comparisons used where possible | Accepted limitation; say it in the video |

## What the bootstrap shows

Each interval is the 95% CI of the seed-averaged macro-F1 difference (B minus A). It covers test-set sampling for our three trained runs, not variation from training more seeds.

| Comparison | ΔF1 | 95% CI | Seeds where B wins |
|---|---:|---|---:|
| A: fusion (TextCNN) vs image-only | +0.050 | +0.032 to +0.067 | 3/3 |
| A: fusion (TextCNN) vs TextCNN | +0.067 | +0.049 to +0.085 | 3/3 |
| A: fusion BiLSTM vs fusion TextCNN | +0.003 | −0.006 to +0.012 | 1/3 |
| B: weighted vs CE, fusion TextCNN | +0.051 | +0.002 to +0.093 | 2/3 |
| B: weighted vs CE, fusion BiLSTM | +0.029 | +0.004 to +0.055 | 2/3 |
| B: weighted vs CE, image-only | +0.036 | −0.001 to +0.070 | 3/3 |
| B: weighted vs CE, TextCNN / BiLSTM | +0.026 / +0.017 | both include 0 | 2/3 |
| C: dropout vs baseline, image 50% missing | +0.010 | +0.000 to +0.020 | 2/3 |
| C: dropout vs baseline, complete | −0.002 | −0.010 to +0.006 | 1/3 |
| C: dropout vs baseline, text 50% missing | −0.004 | −0.013 to +0.005 | 0/3 |
| C: no indicators vs dropout, all conditions | +0.001 to +0.005 | all include 0 | – |

**How to say it in the video:**
- **Part A:** fusion beats both single modalities clearly. The BiLSTM swap makes no measurable difference.
- **Part B:** weighting helps both fusion models beyond sampling noise. For the single-modality models the gain is consistent in direction but not conclusive.
- **Part C:**
  - Modality dropout gives a small gain only when images are missing, at no measurable cost on complete inputs.
  - Removing the indicators changes nothing measurable.
  - That is partial support for the hypothesis, backed by a test rather than eyeballed means. The brief gives full extension credit for a well-justified negative or partial result.

## Message for Eric (items 6 and 7)

> Hi Eric, two Part C follow-ups to close the gaps a marker could spot. Please run both on your RTX 4060 so they match your existing C1 runs. Pull main first; the logger now samples power every second.
>
> **1. Wider dropout-rate search, 9 exploratory runs (about 2 minutes total).** Right now p = 0.50 is the top of our grid and only seed 0 was searched. Please run p = 0.70 on seed 0, and the full grid (0.15, 0.30, 0.50, 0.70) on seeds 1 and 2:
>
> ```
> python -m src.run_missing --model fusion_moddrop --modality-dropout 0.70 --seed 0 --run-type exploratory --exp-id C-inf-fusion-moddrop-s0-exp-04
> python -m src.run_missing --model fusion_moddrop --modality-dropout 0.15 --seed 1 --run-type exploratory --exp-id C-inf-fusion-moddrop-s1-exp-01
> python -m src.run_missing --model fusion_moddrop --modality-dropout 0.30 --seed 1 --run-type exploratory --exp-id C-inf-fusion-moddrop-s1-exp-02
> python -m src.run_missing --model fusion_moddrop --modality-dropout 0.50 --seed 1 --run-type exploratory --exp-id C-inf-fusion-moddrop-s1-exp-03
> python -m src.run_missing --model fusion_moddrop --modality-dropout 0.70 --seed 1 --run-type exploratory --exp-id C-inf-fusion-moddrop-s1-exp-04
> python -m src.run_missing --model fusion_moddrop --modality-dropout 0.15 --seed 2 --run-type exploratory --exp-id C-inf-fusion-moddrop-s2-exp-01
> python -m src.run_missing --model fusion_moddrop --modality-dropout 0.30 --seed 2 --run-type exploratory --exp-id C-inf-fusion-moddrop-s2-exp-02
> python -m src.run_missing --model fusion_moddrop --modality-dropout 0.50 --seed 2 --run-type exploratory --exp-id C-inf-fusion-moddrop-s2-exp-03
> python -m src.run_missing --model fusion_moddrop --modality-dropout 0.70 --seed 2 --run-type exploratory --exp-id C-inf-fusion-moddrop-s2-exp-04
> ```
>
> **Decision rule, agreed before running:** pick the p with the highest mean validation score (mean macro-F1 over the five conditions) across seeds 0, 1 and 2, using validation only, never test.
> - If it is still 0.50, the existing finals stand.
> - If not, rerun `fusion_moddrop` and `fusion_moddrop_noind` for seeds 0/1/2 at the new p, with IDs ending `-final-02`. Re-aggregate with `python -m src.aggregate_c1`. Keep the old rows; never delete tracker rows.
>
> Please add a small table (`results/C/informative/p_search.csv`: seed, p, selected epoch, mean validation score, per-condition validation scores) and update the C1 tuning paragraph in `docs/report_notes.md`.
>
> **2. Indicator probe (inference only, no training).** It tests why the no-indicator ablation did not do worse. Our explanation: missing inputs are zeroed, so the model can already tell from the zero vector that a modality is missing, and the indicators add nothing.
> - Take the six final checkpoints that use indicators (`fusion` and `fusion_moddrop`, seeds 0/1/2).
> - For each of the four missing conditions, on both dev and test, run the model twice:
>   - (a) with the correct availability indicators
>   - (b) with both indicators forced to 1, keeping the zeroed inputs
> - Report the macro-F1 for (a) and (b), their difference, and the percentage of predictions that stay the same.
>
> How to read it:
> - (a) ≈ (b), with nearly all predictions unchanged: the models ignore the indicators. That supports the explanation and justifies the ablation result.
> - A large drop under (b): the models do use the indicators, and we have to explain the ablation differently.
>
> Save it as `results/C/informative/indicator_probe.csv`. Wrap each checkpoint's evaluation in one `EnvRun` with `cache_checkpoint_used` starting `"evaluation; "`, so `src.env_report` counts it under Evaluation. Post the IDs in the group chat before running, per our tracker rule.
>
> When both are done, push to a feature branch and merge into main locally as usual. I will rerun `src.env_report` and `src.significance` and update the environmental section. Thanks!

## Message for Ashraya (item 8)

> Hi Ashraya, quick one: `A-inf-textcnn-s0-dbg-02` has exactly the same epochs and validation F1 as `-dbg-01`. Could you add one line to `docs/report_notes.md` saying why it was rerun (for example, a re-check after a code change), so the environmental section can explain it? Thanks!

## Before submission (everyone)

1. Confirm the AI-use paragraph in the README against the Moodle policy, and add your own tool use.
2. Check that the marker can open the checkpoints folder on Drive.
3. Run `python scripts/build_submission.py`. Raw images, the feature cache and checkpoints must not be in the bundle.
4. Video, 8–10 minutes: design, comparisons, imbalance, Part C (with the bootstrap result), limitations including mixed hardware, and each member's contribution as listed in `team_plan.md`.
