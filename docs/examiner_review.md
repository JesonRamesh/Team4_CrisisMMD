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
| 6 | C1 dropout rate chosen at the edge of the grid (0.50 of 0.15/0.30/0.50), with one seed | [Four probabilities across three seeds](../results/C/informative/p_search.csv) on Eric's RTX 4060. The validation mean selected `p=0.50` again (0.8246 macro-F1). | **Done** (Eric) |
| 7 | C1 ablation explanation (indicators add nothing because zeroing already signals missingness) was untested | [Indicator probe](../results/C/informative/indicator_probe.csv) on six `-final-02` checkpoints. Test predictions agreed on 99.54–100% of examples when both indicators were forced to available. | **Done** (Eric) |
| 8 | `A-inf-textcnn-s0-dbg-02` repeats `-dbg-01` exactly; the reason is not recorded | Planned determinism check (same code, seed and GPU; identical per-epoch history). Recorded in `report_notes.md` (Environmental impact) and `environmental_impact.md` (Computational activity, Reruns) | **Done** (Ashraya) |
| 9 | Training time and energy come from four laptops | The 55 `-final-02` runs completed on Eric's laptop. The [audit](../results/repro/audit.json) passed for all 182 prediction CSVs. Both rounds remain in the 140-run ledger. | **Rerun done**. Environmental section, notes and video section 6 updated to the 140-run ledger (Ashraya, 2026-12-13). Part A/B notes and the Part A cases were updated on 2026-12-15. The Drive handoff is pending. |

## What the bootstrap shows

Values are for the one-device rerun (`results/stats/bootstrap_tests.csv`). Each interval is the 95% CI of the seed-averaged macro-F1 difference (B minus A). It covers test-set sampling for our three trained runs, not variation from training more seeds.

| Comparison | ΔF1 | 95% CI | Seeds where B wins |
|---|---:|---|---:|
| A: fusion (TextCNN) vs image-only | +0.052 | +0.035 to +0.070 | 3/3 |
| A: fusion (TextCNN) vs TextCNN | +0.063 | +0.046 to +0.081 | 3/3 |
| A: image-only vs TextCNN | +0.011 | −0.015 to +0.037 | 3/3 |
| A: fusion BiLSTM vs fusion TextCNN | +0.003 | −0.006 to +0.012 | 1/3 |
| B: weighted vs CE, fusion TextCNN | +0.108 | +0.048 to +0.152 | 3/3 |
| B: weighted vs CE, fusion BiLSTM | +0.043 | +0.016 to +0.069 | 3/3 |
| B: weighted vs CE, image-only | +0.041 | +0.001 to +0.079 | 3/3 |
| B: weighted vs CE, TextCNN / BiLSTM | −0.004 / +0.011 | both include 0 | 2/3 |
| C: dropout vs baseline, image 50% missing | +0.010 | +0.000 to +0.020 | 2/3 |
| C: dropout vs baseline, complete | −0.002 | −0.010 to +0.006 | 1/3 |
| C: dropout vs baseline, text 50% missing | −0.004 | −0.013 to +0.005 | 0/3 |
| C: no indicators vs dropout, all conditions | +0.001 to +0.004 | all include 0 | – |

**How to say it in the video:**
- **Part A:** fusion beats both single modalities clearly. The BiLSTM swap makes no measurable difference.
- **Part B:** weighting helps image-only and both fusion models beyond sampling noise (image-only only just). It makes no measurable difference for the text-only models.
- **Part C:**
  - Modality dropout gives a small gain only when half the images are missing, at no measurable cost on complete inputs.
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

## One-device rerun

**Decision (2026-12-10):** all final training is rerun on one machine, so that training time and energy compare directly across models. The current results (trained on four laptops) are kept in Git history and in the tracker. The rerun becomes the reported result set.

**Device:** Eric's Windows laptop with an RTX 4060 Laptop GPU. The deterministic majority baseline runs on the same laptop's CPU.

### What gets rerun

`scripts/reproduce.py` already plans all 55 final runs with the agreed settings:
- **Part A:** the majority baseline, then image-only, TextCNN, BiLSTM and both fusion models, each for seeds 0, 1 and 2.
- **Part B:** the five architectures, each with plain CE and weighted CE, for seeds 0, 1 and 2.
- **Part C1:** baseline, dropout and ablation for seeds 0, 1 and 2.

All new IDs end in `-final-02`. Not rerun:
- **The ResNet18 feature cache.** It is a frozen, checksummed input, not training, and every run must keep using the same features.
- **Debug runs.**

### Steps

**1. The C1 dropout-rate search first (item 6), on the chosen device.**
- The search decides `p`, and `reproduce.py` currently fixes `p = 0.5`.
- If the decision rule picks a different `p`, Ted adds a `--c1-p` option to `scripts/reproduce.py` (it currently hard-codes `"0.5"`) before step 3.
- With a single device, the search runs on that device too. If that device is not Eric's, the search IDs stay as in the message above.

**2. Set up the device.**

```powershell
git checkout main
git pull
python -m src.repro_audit --preflight      # official splits, feature cache and mask hashes must pass
```

- Use the pinned environment (`requirements-lock.txt`, see `docs/reproducibility.md`).
- Don't train anything else on the machine during the rerun, so the energy readings stay clean.

**3. Print the plan and agree the IDs.** Replace `cuda` with `cpu` if the agreed device is a CPU.

```powershell
python scripts/reproduce.py --device cuda --suffix 02 --output-root reproductions/one-device-02 --plan-json reproductions/one-device-02-plan.json
python -c "import json; p=json.load(open('reproductions/one-device-02-plan.json')); json.dump([r['experiment_id'] for r in p['runs']], open('reproductions/one-device-02-ids.json','w'), indent=1)"
```

Post `one-device-02-ids.json` (55 IDs) in the group chat and wait for agreement. Our tracker rule applies.

**4. Run it.**

```powershell
python scripts/reproduce.py --device cuda --suffix 02 --output-root reproductions/one-device-02 --execute --approved-ids reproductions/one-device-02-ids.json
```

- **What it does:** writes new checkpoints, results, figures and a separate `env_tracker.csv` under `reproductions/one-device-02/`, then aggregates each part.
- **On failure:** it stops on the first failed run. That run's tracker row is kept. Rerun the remaining runs with a new suffix (`03`); never reuse an ID.

**5. Add the new runs to the main ledger.** Append only, so the original 70 rows stay.

```powershell
Get-Content reproductions/one-device-02/env_tracker.csv | Select-Object -Skip 1 | Add-Content env_tracker.csv
Get-Content reproductions/one-device-02/env_tracker_meta.jsonl | Add-Content env_tracker_meta.jsonl
```

**6. Promote the new results.**
- Tag the old state first, so the first-round results stay easy to find.
- Then replace the result folders and the generated figures.

```powershell
git tag results-five-machines
git push origin results-five-machines
Copy-Item -Recurse -Force reproductions/one-device-02/results/A, reproductions/one-device-02/results/B, reproductions/one-device-02/results/C results/
Copy-Item -Force reproductions/one-device-02/figures/*.png figures/
```

**7. Rebuild and check everything.** No new training here.

```powershell
python -m src.repro_audit
python -m src.report_figures
python -m src.significance
python -m src.env_report --ci-range 150 300
```

`repro_audit` must report `"passed": true` before anything is merged. The audit and `configs/` will reference `-final-02` IDs, so update `configs/checkpoints.json` for the new selected checkpoints.

**8. Redo the work that depends on specific runs.** The median-validation seed and the predictions can change, so:

| What | Owner | File |
|---|---|---|
| Upload the 18 new selected checkpoints to Drive, then `python -m src.verify_checkpoints` | Ted | `configs/checkpoints.json`, `results/repro/` |
| Six Part A fusion help/fail cases: check they still hold, or pick new ones from the new median runs | Ted | `results/A/informative/fusion_error_analysis.md` |
| Four Part B errors: check they still hold, or pick and inspect new ones (look at the JPGs). **Done** (2026-12-13): cases 1–2 hold; cases 3–4 replaced by rerun errors with the same failure types; second JPG check of the two new cases pending | Ashraya | `docs/report_notes.md` |
| Indicator probe (item 7) on the new C1 checkpoints | Eric | `results/C/informative/indicator_probe.csv` |
| Environmental section: the `-01` finals stay in the boundary as a superseded first round; report the rerun as a planned replication for hardware control and include its energy. **Done** (Ashraya, with Jeson's agreement, 2026-12-13) | Jeson | `docs/environmental_impact.md`, `src/env_report.py` |
| All numbers in the notes and the video script (search for the old values, and the ⚠ lines). Environmental parts done | Everyone | `docs/report_notes.md`, `docs/video_script.md` |
| README hardware statement: one device for all finals; the earlier runs are listed for transparency | Ted | `README.md`, `docs/reproducibility.md` |

**9. Commit.**
- Do this on a feature branch and merge locally as usual.
- Commit the merged `env_tracker.csv` and meta, the new `results/` and `figures/`, and the updated `configs/` and docs.
- `reproductions/` is git-ignored, so the raw rerun folder stays local. Checkpoints go to Drive, not Git.

**Expected cost:** 55 runs. On the original GPUs a final run took 5–20 s, so the rerun should take minutes and add roughly the same energy as the first round of finals (about 20 Wh). We report that energy honestly as the cost of a hardware-controlled comparison.

## Message for Ashraya (item 8)

> Hi Ashraya, quick one: `A-inf-textcnn-s0-dbg-02` has exactly the same epochs and validation F1 as `-dbg-01`. Could you add one line to `docs/report_notes.md` saying why it was rerun (for example, a re-check after a code change), so the environmental section can explain it? Thanks!

## Before submission (everyone)

1. Confirm the AI-use paragraph in the README against the Moodle policy, and add your own tool use.
2. Check that the marker can open the checkpoints folder on Drive.
3. Run `python scripts/build_submission.py`. Raw images, the feature cache and checkpoints must not be in the bundle.
4. Video, 8–10 minutes: design, comparisons, imbalance, Part C (with the bootstrap result), limitations including mixed hardware, and each member's contribution as listed in `team_plan.md`.
