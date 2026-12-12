# Environmental Impact of Model Development

The narrative and numeric tables below document the original 70-run round. The regenerated [stage totals](../results/env/stage_summary.csv) include both rounds, the expanded C1 search and the indicator evaluation. The [per-model table](../results/env/model_summary.csv) matches the one-device final result IDs. Use these regenerated tables and the [sensitivity summary](../results/env/summary.json) when updating the final report narrative.

This section follows the coursework's *Environmental Impact Reporting Guidance* (Sections 7 and 8). The original ledger and tables are available in the [`results-five-machines` snapshot](https://github.com/JesonRamesh/Team4_CrisisMMD/tree/results-five-machines). To rebuild the current tables from the complete ledger, run:

```bash
python -m src.env_report --ci-range 150 300
```

## 1. Boundary and method

**Included:** every computational run by the group, from the first debug run to the final results. That is 70 logged runs:
- all debug, exploratory and final runs for Parts A, B and C1
- evaluation, which runs inside each training process
- the ResNet18 feature cache, because we generated it ourselves

**Excluded:**
- dataset download
- embodied carbon of our laptops, plus monitors, lighting and commuting
- report and video work
- lightweight scripts that train or run no model: plotting, aggregation, the saved-result audit and the bootstrap tests in `src.significance`

These scripts take seconds of CPU time and are not logged. We state the exclusion rather than assume their energy is zero. All figures are operational emissions only, not a life-cycle assessment.

**Method:**
- Each run is wrapped in `EnvRun` (`src/env_logger.py`), which starts and stops a CodeCarbon 3.3.2 `OfflineEmissionsTracker` (`tracking_mode="process"`) around that run only.
- From 2026-11-29 the tracker samples power every 1 s; the default is 15 s. The 13 C1 runs were measured this way.
- `env_tracker_meta.jsonl` records the method for each run. The 57 earlier rows predate the metadata log. Checking them against the fallback formula shows that all 57 came from CodeCarbon, not the estimate.
- **Carbon intensity:** 207.05 gCO₂e/kWh, the UK annual average from the DESNZ 2024 conversion factors. This is an annual average, not time-specific, so we report a 150–300 gCO₂e/kWh sensitivity range.
- **Emissions:** C = E × I / 1000.

**Hardware:** five machines (Apple M4 Pro CPU, an AMD CPU, and RTX 4060, 5060 and 5070 laptop GPUs). Absolute energy is therefore not comparable across models trained on different machines. Table 2 flags every such comparison.

## 2. Computational activity

| Run type | Runs |
|---|---:|
| Final | 56 |
| Debug | 11 |
| Exploratory (C1 dropout-rate search) | 3 |
| Failed | 0 |
| **Total** | **70** |

- **Epochs and runtime:** 539 completed epochs and 843.4 s of runtime.
- **Early stopping:** 65 runs stopped early with patience 3; 5 completed their budget.
- **Repeated run:** `A-inf-textcnn-s0-dbg-02` repeated `-dbg-01` with an identical result (same epochs and validation F1). It was a planned determinism check before the final runs: same code, seed and GPU, confirming that seeded training reproduces exactly (6.6 s, 0.15 Wh; see `report_notes.md`). No final run was repeated.

## 3. Energy and emissions results

**Table 1. Computational impact by workflow stage**

| Stage | Runs | Runtime (s) | Energy (Wh) | Emissions (gCO₂e) | Share | Notes |
|---|---:|---:|---:|---:|---:|---|
| Development | 9 | 49.8 | 4.83 | 1.00 | 14.9% | 9 debug |
| Final training | 46 | 377.7 | 19.66 | 4.07 | 60.6% | 11 models |
| Evaluation | 0 | 0.0 | 0.00 | 0.00 | 0.0% | included in final training rows (each run trains and evaluates in one process) |
| Part C extension | 13 | 126.8 | 4.11 | 0.85 | 12.7% | 3 models |
| Artefact production | 2 | 289.1 | 3.86 | 0.80 | 11.9% | ResNet18 feature cache |
| **Total** | 70 | 843.4 | 32.46 | 6.72 | 100.0% |  |

[First-round energy by stage](https://github.com/JesonRamesh/Team4_CrisisMMD/blob/results-five-machines/figures/env_energy_by_stage.png).

**Totals and largest contributor:**
- **Total:** 32.46 Wh (0.0325 kWh) and 6.72 gCO₂e.
- **Largest contributor:** final training, at 60.6%.
- **Second-largest single item:** the feature cache, at 3.8 Wh. It is one 274 s CPU pass over all images.

**Uncertainty:**
- **Implausible readings.** Four Part B runs have readings that imply 446–3,009 W, which is impossible for a laptop. They make up about 39% of the logged energy.
  - Likely cause: the old 15 s sampling interval combined with runs of only 5–11 s.
  - These runs stay in the logged total because we never delete or change records.
- **Adjusted range.** We replace each outlier with the median power of the same model on the same hardware. That puts total energy at 21.5–32.5 Wh.
- **Emissions range.** Combining that energy range with 150–300 gCO₂e/kWh gives 3.2–9.7 gCO₂e.

[First-round power by hardware](https://github.com/JesonRamesh/Team4_CrisisMMD/blob/results-five-machines/figures/env_power_by_hardware.png).

## 4. Relationship with model performance

**Table 2. Model performance and environmental cost**

| Part | Model | Seeds | Macro-F1 | Wh / run | gCO₂e (all seeds) | F1 / kWh | Marginal gCO₂e per F1 point | Hardware | Interpretation |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| A | Majority | 1 | 0.402 | 0.015 | 0.003 | 27,028 | baseline | AMD CPU | dominated by image-only (different hardware) |
| A | TextCNN | 3 | 0.790 | 0.136 | 0.085 | 5,790 | 0.0006 | RTX 5060 | dominated by image-only (different hardware) |
| A | BiLSTM | 3 | 0.792 | 0.192 | 0.119 | 4,124 | 0.0009 | RTX 5060 | dominated by fusion TextCNN (different hardware) |
| A | Image-only | 3 | 0.807 | 0.006 | 0.004 | 138,823 | cheaper than baseline | M4 Pro CPU | not dominated |
| A | Fusion (TextCNN) | 3 | 0.857 | 0.160 | 0.100 | 5,346 | 0.0007 | RTX 4060 | not dominated |
| A | Fusion (BiLSTM) | 3 | 0.860 | 0.242 | 0.150 | 3,553 | 0.0010 | RTX 4060 | not dominated |
| B | TextCNN | 3 | 0.546 | 2.193 | 1.362 | 249 | – | RTX 5060 | dominated; 2 outlier runs |
| B | TextCNN weighted | 3 | 0.572 | 0.499 | 0.310 | 1,146 | – | RTX 5060 | dominated (different hardware) |
| B | BiLSTM | 3 | 0.564 | 0.648 | 0.403 | 870 | – | RTX 5060 | dominated (different hardware) |
| B | BiLSTM weighted | 3 | 0.581 | 0.497 | 0.309 | 1,167 | – | RTX 5060 | dominated (different hardware) |
| B | Image-only | 3 | 0.581 | 0.004 | 0.003 | 143,495 | baseline | M4 Pro CPU | not dominated |
| B | Image-only weighted | 3 | 0.616 | 0.006 | 0.004 | 103,856 | 0.0001 | M4 Pro CPU | not dominated |
| B | Fusion (TextCNN) | 3 | 0.668 | 0.799 | 0.496 | 836 | 0.0189 | RTX 5070 | dominated by weighted fusion; 1 outlier run |
| B | Fusion (TextCNN) weighted | 3 | 0.719 | 0.267 | 0.166 | 2,696 | 0.0039 | RTX 5070 | not dominated |
| B | Fusion (BiLSTM) | 3 | 0.659 | 0.459 | 0.285 | 1,434 | 0.0121 | RTX 5070 | dominated by weighted TextCNN fusion |
| B | Fusion (BiLSTM) weighted | 3 | 0.688 | 0.439 | 0.273 | 1,567 | 0.0084 | RTX 5070 | dominated by weighted TextCNN fusion |
| C | C1 baseline fusion | 3 | 0.829 | 0.363 | 0.226 | 2,282 | – | RTX 4060 | F1 within bootstrap noise of the other two |
| C | C1 modality dropout | 3 | 0.829 | 0.340 | 0.211 | 2,440 | – | RTX 4060 | F1 within bootstrap noise of the other two |
| C | C1 ablation (no indicators) | 3 | 0.831 | 0.334 | 0.208 | 2,488 | – | RTX 4060 | F1 within bootstrap noise of the other two |

How to read Table 2:
- **Macro-F1** is the mean test macro-F1. For Part C it is the mean over the five missing-modality conditions.
- **Marginal cost** is measured against the majority baseline in Part A and image-only (CE) in Part B. It is shown only where the gain is at least 0.5 F1 points.
- **"Dominated"** means another model in the same part reaches higher macro-F1 for less energy.

[First-round macro-F1 against energy](https://github.com/JesonRamesh/Team4_CrisisMMD/blob/results-five-machines/figures/env_f1_vs_energy.png).

**Interpretation:**
- **Image-only is the cheapest useful model by a wide margin.** It reaches about 104,000–143,000 F1/kWh, compared with 250–5,800 for the GPU text and fusion models. This is because it trains a small head on cached features.
- **Fusion is worth its extra compute.** In Part A it adds 5.0 F1 points over image-only; the bootstrap 95% CI is +3.2 to +6.7 (`results/stats/bootstrap_tests.csv`). In Part B, weighted TextCNN fusion adds 10.3 points over weighted image-only for about 0.26 Wh more per run.
- **Some extra compute bought nothing.**
  - In Part A, swapping TextCNN for BiLSTM in fusion uses 51% more energy per run for +0.3 F1 points (CI −0.6 to +1.2), so the swap is not worth it.
  - In C1, the three variants cost the same within 10%, and their mean F1 differs by less than the bootstrap noise.
- **Hardware caveat.** Rankings across machines mix model cost with hardware, so we compare energy mainly within one machine: Part A fusion on the RTX 4060, Part B fusion on the RTX 5070, C1 on the RTX 4060.

## 5. Scaling analysis

**Model:** E_new = fixed + s × data-dependent, where s = N_new / N_current. The three components:
- **Fixed cost:** environment start-up, model loading and evaluation set-up. We estimate it as one majority-baseline run, 0.015 Wh per run, and do not scale it.
- **Data-dependent cost:** training epochs and feature extraction, which scale linearly with s.
- **Experiment-dependent cost:** the number of runs (seeds × configurations). It scales with R, not with data size.

The scenarios below keep the same 68 runs and the same epochs per run. The two cache runs are counted as data-dependent feature extraction.

| Scenario | Dataset | Runs | Fixed (Wh) | Data-dependent (Wh) | Energy (kWh) | Emissions (kgCO₂e) | Assumptions |
|---|---|---:|---:|---:|---:|---:|---|
| Measured | 1× | 68 | 1.01 | 31.4 | 0.0325 | 0.0067 | actual logged runs |
| Medium scale | 10× | 68 | 1.01 | 314.5 | 0.3155 | 0.0653 | training and feature extraction ×10; epochs and runs unchanged |
| Large scale | 100× | 68 | 1.01 | 3,144.7 | 3.1457 | 0.6513 | training and feature extraction ×100; epochs and runs unchanged |

[First-round scaling figure](https://github.com/JesonRamesh/Team4_CrisisMMD/blob/results-five-machines/figures/env_scaling.png).

**Caveats on these scenarios:**
- **Fixed cost is negligible.** It is 1.0 Wh, so at this scale nearly everything grows with the data.
- **Epochs may not stay constant.** With 10× more data, early stopping may trigger after fewer epochs. That makes these estimates an upper bound on training, unless the hyperparameter search also grows.
- **Search breadth multiplies cost.** Search cost grows as E ∝ N × H × S × K (examples × epochs × seeds × configurations).
  - Example: at 100× data, doubling the configurations and keeping three seeds gives about 6.3 kWh and 1.3 kgCO₂e.
  - Larger data and wider searches multiply each other, so the search budget should be fixed before scaling the data.

## 6. Mitigation and reflection

1. **Shared frozen-feature cache (largest reduction).**
   - **What we did:** ResNet18 features were computed once (3.8 Wh) and reused by 45 image and fusion runs.
   - **What it saved:** re-encoding each run's split images on the same CPU would have cost about 101 Wh, roughly 3× our entire logged footprint. This estimate scales the measured cache run by each task's share of the images.
   - **Validity:** the cache is frozen and checksummed, so every run sees identical features.
2. **Early stopping and validation-only selection.**
   - 65 of 70 runs stopped before the 20-epoch budget.
   - The 68 training runs averaged 7.9 epochs, about 60% fewer than running every one for the full 20 epochs.
   - This doesn't weaken the comparison, because selection uses validation macro-F1 only.
3. **Debug before final.**
   - Short debug runs (14.9% of energy) checked each pipeline before its finals. There were 0 failed runs, and the wasted-compute ratio is 0.
   - All seeds and ablations were kept. Cutting them would lower the footprint but weaken the study.
4. **What we would change: measurement quality.**
   - We would use 1 s sampling from the first run, which we added only after the Part B outliers.
   - We would run all finals on one machine, so per-model energy and training time are directly comparable.

**Which design decision gave the largest reduction while keeping the experiments reliable?** The shared, frozen ResNet18 feature cache. It avoided about three times our total measured energy, and it made the image input identical across every model, seed and part.
