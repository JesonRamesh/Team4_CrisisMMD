# Environmental Impact of Model Development

This section follows the coursework's *Environmental Impact Reporting Guidance* (Sections 7 and 8). Every number comes from `env_tracker.csv` through `python -m src.env_report --ci-range 150 300`, which writes [`results/env/`](../results/env/) and `figures/env_*.png` and adds no ledger rows.

## 1. Boundary and method

**Included:** all 140 logged runs for Parts A, B and C1, including the ResNet18 feature cache. That covers both final rounds: the four-laptop first round and the one-device (RTX 4060) replication behind the reported results. All runs used the full splits, except the 128-image cache debug run.

**Excluded:** dataset download, embodied carbon, and report and video work. Seven analysis scripts that train no model were measured once (0.50 Wh, 1% of the total) and are [reported separately](../results/env/unlogged_analysis.csv).

**Method:**
- CodeCarbon 3.3.2 (process mode) tracks each run separately through `EnvRun`. No run used the fallback formula; the 57 rows from before the metadata log do not match it.
- The readings are only partly direct measurements. GPU power is read from the driver, RAM is a constant 10 W, and CPU power is modelled from load where no hardware counter is available (as on the Apple M4 Pro). The CPU method per machine was not logged.
- C = E × I, with I = 207.05 gCO₂e/kWh, the UK annual average (DESNZ 2024). Because it is not time-specific, we also report 150–300 gCO₂e/kWh.

## 2. Computational activity

| Run type | Runs | Breakdown |
|---|---:|---|
| Final | 111 | 55 first-round (superseded), 55 one-device replication (reported), 1 feature cache |
| Exploratory | 18 | 12 C1 dropout-rate search, 6 C1 indicator probes |
| Debug | 11 | 9 Part A/B pipeline checks, 1 C1, 1 feature cache |
| Failed | 0 | |
| **Total** | **140** | |

- **Activity:** 1,082 epochs and 1,356 s of runtime; 128 runs stopped early.
- **Reruns** (reasons in `results/env/runs.csv`):
  - The 55 `-final-02` runs repeat each `-final-01` run on one device, to remove hardware as a confound.
  - `A-inf-textcnn-s0-dbg-02` was a planned determinism check.

## 3. Energy and emissions results

**Table 1. Computational impact by workflow stage**

| Stage | Runs | Runtime (s) | Energy (Wh) | Emissions (gCO₂e) | Share | Notes |
|---|---:|---:|---:|---:|---:|---|
| Development | 9 | 49.8 | 4.83 | 1.00 | 9.9% | 9 debug |
| Final training | 92 | 704.8 | 29.63 | 6.14 | 60.9% | 46 superseded (19.66 Wh) + 46 reported (9.97 Wh) |
| Evaluation | 6 | 7.7 | 0.28 | 0.06 | 0.6% | indicator probes; in-run evaluation is counted with its training run |
| Part C extension | 31 | 304.9 | 10.02 | 2.08 | 20.6% | 9 superseded (3.11 Wh) + 9 reported finals, 12 search, 1 debug |
| Artefact production | 2 | 289.1 | 3.86 | 0.80 | 7.9% | ResNet18 feature cache (CPU) |
| **Total** | **140** | **1,356.3** | **48.62** | **10.07** | **100%** | 22.77 Wh superseded |

![Energy by workflow stage](../figures/env_energy_by_stage.png)

**Totals and largest contributor:**
- **Total:** 48.62 Wh and 10.07 gCO₂e.
- **By model family:** text-only 21.4 Wh, Part A/B fusion 11.9, C1 fusion 10.3, feature cache 3.9, image-only 1.1.
- **Largest stage:** final training (60.9%). Two-thirds of it is the superseded first round.
- **Largest avoidable item:** that round cost 22.77 Wh across stages, 47% of the total. The planned study alone needed 25.85 Wh.

**Uncertainty:**
- **Outliers.** Four early Part B runs imply 446–3,009 W, impossible for a laptop ([power by hardware](../figures/env_power_by_hardware.png)). The likely cause is 15 s sampling on 5–11 s runs. They total 12.0 Wh and are kept unedited.
- **Range.** Replacing the outliers with the median power of the same model and hardware gives 37.7–48.6 Wh. At 150–300 gCO₂e/kWh, that is 5.7–14.6 gCO₂e.
- **Repeatability.** Models rerun on the same GPU model differed by only 1–7%.

## 4. Relationship with model performance

**Table 2. Model performance and environmental cost** (reported one-device runs: RTX 4060 laptop; majority baseline on an Intel CPU)

| Part | Model | Seeds | Macro-F1 (± sd) | Wh / run (± sd) | mgCO₂e / run | F1 / kWh | F1 / kgCO₂e | Marginal mgCO₂e per F1 point | Interpretation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | Majority | 1 | 0.402 | 0.005 | 1.0 | 80,055 | 386,645 | baseline | reference only |
| A | TextCNN | 3 | 0.794 ± 0.004 | 0.173 ± 0.030 | 35.9 | 4,578 | 22,109 | 0.89 | dominated by fusion (TextCNN) |
| A | BiLSTM | 3 | 0.792 ± 0.007 | 0.213 ± 0.024 | 44.1 | 3,718 | 17,957 | 1.10 | dominated by fusion (TextCNN) |
| A | Image-only | 3 | 0.804 ± 0.005 | 0.109 ± 0.032 | 22.6 | 7,357 | 35,531 | 0.54 | cheapest learned model |
| A | Fusion (TextCNN) | 3 | 0.857 ± 0.008 | 0.170 ± 0.047 | 35.2 | 5,041 | 24,348 | 0.75 | not dominated; best trade-off |
| A | Fusion (BiLSTM) | 3 | 0.860 ± 0.006 | 0.250 ± 0.083 | 51.8 | 3,438 | 16,607 | 1.11 | +0.3 F1 for 47% more energy |
| B | TextCNN | 3 | 0.574 ± 0.007 | 0.290 ± 0.014 | 60.1 | 1,975 | 9,538 | – | no gain over image-only; dominated |
| B | TextCNN weighted | 3 | 0.569 ± 0.017 | 0.211 ± 0.045 | 43.6 | 2,701 | 13,043 | – | no gain over image-only; dominated |
| B | BiLSTM | 3 | 0.572 ± 0.019 | 0.308 ± 0.048 | 63.7 | 1,857 | 8,968 | – | no gain over image-only; dominated |
| B | BiLSTM weighted | 3 | 0.582 ± 0.011 | 0.290 ± 0.039 | 60.0 | 2,010 | 9,707 | – | no gain over image-only; dominated |
| B | Image-only | 3 | 0.588 ± 0.003 | 0.132 ± 0.034 | 27.3 | 4,456 | 21,520 | baseline | dominated by weighted image-only |
| B | Image-only weighted | 3 | 0.629 ± 0.013 | 0.112 ± 0.015 | 23.3 | 5,597 | 27,030 | cheaper and better | not dominated |
| B | Fusion (TextCNN) | 3 | 0.633 ± 0.006 | 0.196 ± 0.045 | 40.6 | 3,229 | 15,597 | 2.96 | not dominated |
| B | Fusion (TextCNN) weighted | 3 | 0.740 ± 0.026 | 0.218 ± 0.006 | 45.1 | 3,399 | 16,419 | 1.17 | best F1; not dominated |
| B | Fusion (BiLSTM) | 3 | 0.658 ± 0.026 | 0.330 ± 0.046 | 68.4 | 1,994 | 9,630 | 5.85 | dominated by weighted fusion (TextCNN) |
| B | Fusion (BiLSTM) weighted | 3 | 0.702 ± 0.028 | 0.320 ± 0.073 | 66.2 | 2,195 | 10,599 | 3.42 | dominated by weighted fusion (TextCNN) |
| C | C1 baseline fusion | 3 | 0.829 ± 0.002 | 0.340 ± 0.072 | 70.3 | 2,441 | 11,789 | baseline | statistical tie |
| C | C1 modality dropout | 3 | 0.829 ± 0.006 | 0.336 ± 0.067 | 69.6 | 2,467 | 11,915 | – | statistical tie |
| C | C1 dropout, no indicators | 3 | 0.831 ± 0.011 | 0.322 ± 0.085 | 66.7 | 2,581 | 12,467 | – | statistical tie |

C1 macro-F1 averages the five missing-modality conditions. Marginal cost is shown only for gains of at least 0.5 points. *Dominated* means another model in the same part is no more expensive and no worse.

![Macro-F1 against energy per run](../figures/env_f1_vs_energy.png)

![Energy per run, first round vs one device](../figures/env_rounds_hardware.png)

**Interpretation:**
- **Part A: fusion earns its compute.** It adds 5.2 F1 points over image-only (95% CI +3.5 to +7.0) for 0.06 Wh more per run. Swapping TextCNN for BiLSTM inside fusion costs 47% more energy for +0.3 points (CI −0.6 to +1.2).
- **Part B: weighting is almost free.** The class-weighted loss adds 10.8 points to TextCNN fusion (CI +4.8 to +15.2) for 0.02 Wh more. No text-only model beats image-only.
- **C1: no meaningful difference.** The three variants are within seed noise on both F1 and energy. The extension gave robustness evidence, not accuracy.
- **Hardware rivals architecture.** Image-only used 19–33× more energy on the RTX 4060 than on an M4 Pro CPU, because GPU baseline draw dominates a 2–5 s job. Text models differed by 0.8–2.4× across GPUs. The CPU ratio is indicative, because CodeCarbon models the M4 Pro's CPU power.

## 5. Scaling analysis

**Model:** E_new = F·R_new + s·E_features + s·(H_new/H)·(R_new/R)·E_training, where s = N_new / N_current.

We scale the **planned single round** (85 runs, 25.85 Wh), so the superseded round is not projected. The components:
- **Fixed:** 0.005 Wh per run, taken from the majority run (no training). Not scaled with data.
- **Data-dependent:** feature extraction (3.86 Wh), which scales with s.
- **Training:** 21.58 Wh, which scales with s, H and R.
- **Storage:** features, masks and predictions scale with s; checkpoints scale with the number of configurations.

| Scenario | Dataset | Runs | Fixed (Wh) | Feature extraction (Wh) | Training (Wh) | Energy (kWh) | Emissions (kgCO₂e) [150–300 g/kWh] | Storage (MB) | Assumptions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Measured | 1× | 140 | 0.69 | 3.9 | 44.1 | 0.0486 | 0.0101 [0.0073–0.0146] | 132 | actual ledger, both final rounds |
| Planned single round | 1× | 85 | 0.42 | 3.9 | 21.6 | 0.0259 | 0.0054 [0.0039–0.0078] | 132 | superseded round removed; scaling baseline |
| Medium scale | 10× | 85 | 0.42 | 38.6 | 215.8 | 0.2548 | 0.0528 [0.0382–0.0764] | 696 | same runs, epochs and hardware |
| Large scale | 100× | 85 | 0.42 | 386.0 | 2,157.6 | 2.5441 | 0.5268 [0.3816–0.7632] | 6,336 | same runs, epochs and hardware |
| Large scale, 2× configurations | 100× | 168 | 0.83 | 386.0 | 4,315.3 | 4.7021 | 0.9736 [0.7053–1.4106] | 8,956 | configurations K doubled; features extracted once |

![Projected energy for larger datasets](../figures/env_scaling.png)

**Caveats:**
- **Hardware.** Hardware is assumed unchanged, so feature extraction stays on the CPU (386 Wh at 100×).
- **Epochs.** Constant epochs are likely an upper bound, since early stopping often triggers sooner on more data.
- **Search breadth.** Search grows as N·H·S·K. Doubling configurations at 100× brings energy to 4.70 kWh, so fix the search budget before growing the data.

## 6. Mitigation and reflection

1. **Shared frozen-feature cache (taken).** Computed once (3.86 Wh) and reused by 90 runs. Re-encoding images per run would have cost about 204 Wh, 4.2× the whole ledger.
2. **Early stopping on validation macro-F1 (taken).** Runs averaged 8.3 of 20 epochs, with no test-set selection.
3. **Debug before final (taken).** Debug runs used 11% of training energy, and no run failed. The wasted-compute ratio is therefore 0.
4. **Fix the hardware before the first final round (taken late).** The one-device rerun was needed for valid comparisons. Planning it from the start would have saved 22.77 Wh (15.4 Wh without outliers), about half our footprint. 1 s sampling from day one would have prevented the outliers.
5. **Run tiny heads on CPU (should take).** Image-only runs used 19–33× less energy there.

**Which design decision gave the largest reduction while keeping the experiments reliable?** The frozen feature cache. It saved about four times our measured footprint and kept image inputs identical across every model, seed and part. Our largest avoidable cost was a process choice: fixing the hardware late.
