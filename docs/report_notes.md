# Report notes

Points to address when writing the report. Numbers are test-set mean ± sample std over seeds 0/1/2 unless stated.

The Part A and Part B prose below records the original five-machine round; the environmental notes are updated to the 140-run ledger (2026-12-13). For the final report, use the regenerated [Part A results](../results/A/informative/summary.csv), [Part B results](../results/B/humanitarian/summary.csv), [bootstrap comparison](../results/stats/bootstrap_tests.csv) and [environmental summary](../results/env/summary.json). Recheck the original qualitative examples against the newly selected predictions before using them.

## Part A — status (verified 2026-11-22)

All required Part A outputs exist and were recomputed from `results/A/informative/*/predictions_*.csv`; every reported accuracy and macro-F1 matches.

| Requirement | Location |
|---|---|
| Majority, text-only, image-only, fusion (TextCNN and BiLSTM swap) | `results/A/informative/<model>/` |
| Macro-F1, accuracy, informative precision/recall, params, training time | `results/A/informative/summary.csv`, `runs.csv` |
| Confusion matrices (median-validation run) | `figures/A_informative_*_cm_test_median.png` |
| Six fusion help/fail cases | `results/A/informative/fusion_error_analysis.md` |
| Selected checkpoints | Filenames in `README.md`; verify availability in Team Drive `checkpoints/` |

| Model | Macro-F1 | Accuracy | Params | Published acc. |
|---|---|---|---|---|
| Majority | 0.402 | 67.1% | 0 | – |
| TextCNN | 0.790 ± 0.007 | 81.8% | 994k | 80.8% |
| BiLSTM | 0.792 ± 0.007 | 82.0% | 1.18M | – |
| Image-only | 0.807 ± 0.007 | 82.9% | 132k | 83.3% |
| Fusion TextCNN | 0.857 ± 0.008 | 87.6% | 1.20M | 84.4% |
| Fusion BiLSTM | 0.860 ± 0.006 | 87.5% | 1.38M | 84.4% |

Median-validation seeds: TextCNN 2; all other learned models 0.

## Points to explain

1. **Training time was measured on three machines.** Image-only: Apple M4 Pro CPU. Text-only: RTX 5060 Laptop GPU. Fusion: RTX 4060 Laptop GPU. State the hardware next to every time, or re-time all runs on one machine (this adds tracker rows).
2. **Fusion projects image features before concatenation.** 512-d ResNet18 features pass through the shared `ImageEncoder` (Linear 512→256, ReLU, Dropout) and are concatenated with the 300-d text vector (556-d), then Linear 128 → classes. The brief says "concatenate image and text features, then use a small MLP"; describe the projection as a design choice.
3. **Fusion exceeds the published result** (87.5% vs 84.4%) despite smaller encoders (ResNet18 vs VGG16, random-init embeddings vs pretrained word vectors). Discuss differences in preprocessing, training budget and model selection (validation macro-F1, patience 3) rather than claiming a better architecture. Compare literature values by accuracy only.
4. **Image-only beats text-only** (0.807 vs 0.790/0.792), consistent with Ofli et al. (83.3% image vs 80.8% text).
5. **Modalities are complementary.** Image-only seed 0 vs TextCNN seed 2 on 1,534 test tweets: both correct 1,058; only image 225; only text 194; both wrong 57.
6. **TextCNN vs BiLSTM inside fusion** differ by 0.003 macro-F1, within one standard deviation.
7. **Fusion is not a vote.** Fusion BiLSTM s0 is correct when both single models are wrong in 9 test cases, and wrong when both are correct in 27; it still wins overall on cases where the branches disagree.
8. **Image-only confusion matrix (seed 0):** informative 913/1,030 correct (P 0.872, R 0.886); not_informative 370/504 (P 0.760, R 0.734).
9. **Feature cache:** `features/resnet18_imagenet1k_v1.pt`, 18,082 images, frozen ResNet18 IMAGENET1K_V1 in eval mode, built once in 274 s (0.0038 kWh). Every image-based run reuses it.

## Part B

Class counts (train / dev / test): affected_individuals 71 / 9 / 9; infrastructure_and_utility_damage 612 / 80 / 81; rescue_volunteering_or_donation_effort 912 / 149 / 126; other_relevant_information 1,279 / 239 / 235; not_humanitarian 3,252 / 521 / 504. The largest class is 46× the smallest in training.

### Image-only, ordinary cross-entropy (complete)

Runs `B-hum-image-s{0,1,2}-final-01`, CPU (Apple M4 Pro), 132,613 params, ~0.4 s training. Median-validation seed 2 (checkpoint `B-hum-image-s2-final-01.pt`, figure `figures/B_humanitarian_image_only_cm_test_median.png`).

| Metric | Test |
|---|---|
| Macro-F1 | 0.581 ± 0.005 |
| Weighted-F1 | 0.761 ± 0.002 |
| Accuracy | 77.1% ± 0.1 (published VGG16: 76.8%) |

| Class | F1 | Correct per seed (s0, s1, s2) / support |
|---|---|---|
| affected_individuals | 0.000 ± 0.000 | 0, 0, 0 / 9 |
| infrastructure_and_utility_damage | 0.754 ± 0.021 | 65, 70, 63 / 81 |
| rescue_volunteering_or_donation_effort | 0.547 ± 0.024 | 59, 57, 55 / 126 |
| other_relevant_information | 0.783 ± 0.006 | 182, 175, 175 / 235 |
| not_humanitarian | 0.818 ± 0.002 | 431, 434, 442 / 504 |

Points to explain:

1. **The rare class is never predicted.** affected_individuals is 0/9 in every seed; seed 2 sends 7 of them to rescue_volunteering and 2 to not_humanitarian. The model never outputs this class, so the gap between weighted-F1 (0.76) and macro-F1 (0.58) is mostly this class at F1 = 0.
2. **Errors collapse toward not_humanitarian.** In seed 2, 60/126 rescue_volunteering and 56/235 other_relevant images are predicted not_humanitarian. Rescue/donation is often a graphic, poster or group photo with little visual disaster content.
3. **Infrastructure damage is the easiest humanitarian class from pixels** (F1 0.75 from 612 training examples), consistent with damage being visually distinctive.
4. **The rare class has signal, but the class prior wins.** Using the seed-2 checkpoint, true affected_individuals images get a mean P(affected) of 0.077 on test, against 0.005 for other images (about 15×). Yet it is never the top class: on training data the model predicts it for only 1 of 71 images. This motivates the imbalance intervention instead of a different architecture.
5. **Accuracy matches the published image model** (77.1% vs 76.8%) while macro-F1 shows the imbalance problem that accuracy hides.

### Image-only, class-weighted cross-entropy (complete)

Team decision: one imbalance intervention for every Part B model, class-weighted cross-entropy with balanced weights `n / (C * n_c)` from training labels (`src/train.py: class_weights`). Part B training weights: affected 17.26, infrastructure 2.00, rescue 1.34, other_relevant 0.96, not_humanitarian 0.38. Everything else is unchanged from the CE runs (architecture, optimiser, budget, seeds, selection rule).

Runs `B-hum-image-w-s{0,1,2}-final-01`; median-validation seed 2 (checkpoint `B-hum-image-w-s2-final-01.pt`, figure `figures/B_humanitarian_image_only_weighted_cm_test_median.png`).

| Metric | CE | Weighted |
|---|---|---|
| Macro-F1 | 0.581 ± 0.005 | **0.617 ± 0.002** |
| Weighted-F1 | **0.761 ± 0.002** | 0.731 ± 0.003 |
| Accuracy | **77.1%** | 71.9% |
| Validation macro-F1 | 0.577 ± 0.010 | 0.581 ± 0.005 |

| Class (test support) | CE F1 / correct per seed | Weighted F1 / correct per seed |
|---|---|---|
| affected_individuals (9) | 0.000 / 0, 0, 0 | 0.232 / 8, 7, 5 |
| infrastructure_and_utility_damage (81) | 0.754 / 65, 70, 63 | 0.744 / 71, 72, 65 |
| rescue_volunteering_or_donation_effort (126) | 0.547 / 59, 57, 55 | 0.574 / 70, 75, 82 |
| other_relevant_information (235) | 0.783 / 182, 175, 175 | 0.776 / 175, 182, 189 |
| not_humanitarian (504) | 0.818 / 431, 434, 442 | 0.757 / 361, 348, 350 |

Points to explain (common vs rare trade-off):

1. **Weighting trades accuracy for macro-F1.** Macro-F1 +0.036, accuracy −5.2 points, weighted-F1 −0.03. The gain comes from the rare and mid-sized classes; the cost is mostly not_humanitarian recall (0.86 → 0.70).
2. **The rare class is now found but over-predicted.** affected_individuals recall 0.74 (5–8 of 9 correct) but precision 0.14: in seed 2, 33 images are predicted affected, 5 of them correctly; 18 of the false positives are not_humanitarian. F1 0.23 is still low.
3. **Validation and test disagree on the rare class.** Only 2–4 of 9 affected images are correct on validation but 5–8 of 9 on test. With 9 examples per split, one image moves recall by 11 points. Report counts, not just F1, and treat the rare-class numbers as high variance.
4. **Validation macro-F1 barely moves** (0.577 → 0.581) while test macro-F1 improves by 0.036. Do not over-claim; the improvement is consistent across seeds (std 0.002) but partly driven by 9 test images.

### Fusion, ordinary versus class-weighted cross-entropy (complete 2026-11-23)

All 12 final runs use the official 6,126 / 998 / 955 agreed-label splits, the same shared ResNet18 cache, training-only vocabulary (5,266 tokens), Adam at 1e-3, batch size 64, at most 20 epochs and patience 3. Weighted loss is the only change within each text-encoder pair; its five weights are 17.2563, 2.0020, 1.3434, 0.9579 and 0.3768, calculated from training labels only. The image branch and fusion classifier remain fixed between ordinary and weighted runs. All runs used a local NVIDIA GeForce RTX 5070 Laptop GPU. Training time cannot be directly compared with the teammates' different machines.

| Fusion model | Test macro-F1 | Test weighted-F1 | Test accuracy | affected correct by seed (/9) | Median-validation seed; best epoch |
|---|---:|---:|---:|---|---|
| TextCNN, ordinary | 0.6678 ± 0.0511 | 0.8192 ± 0.0016 | 0.8234 ± 0.0022 | 3, 0, 0 | 0; epoch 6 |
| TextCNN, weighted | **0.7185 ± 0.0048** | 0.8164 ± 0.0092 | 0.8157 ± 0.0100 | 4, 3, 4 | 0; epoch 8 |
| BiLSTM, ordinary | 0.6587 ± 0.0331 | 0.7985 ± 0.0116 | 0.8010 ± 0.0121 | 2, 3, 0 | 1; epoch 6 |
| BiLSTM, weighted | 0.6881 ± 0.0304 | 0.8109 ± 0.0082 | 0.8101 ± 0.0100 | 2, 3, 3 | 2; epoch 5 |

Mean test per-class F1 over three seeds:

| Model | affected | infrastructure | rescue/donation | other relevant | not humanitarian |
|---|---:|---:|---:|---:|---:|
| Fusion TextCNN | 0.133 | 0.805 | 0.732 | 0.808 | 0.861 |
| Fusion TextCNN, weighted | 0.391 | 0.793 | 0.754 | 0.807 | 0.848 |
| Fusion BiLSTM | 0.204 | 0.741 | 0.723 | 0.781 | 0.846 |
| Fusion BiLSTM, weighted | 0.269 | 0.791 | 0.729 | 0.804 | 0.847 |

Weighting improves TextCNN fusion macro-F1 by 0.0508 and reduces its seed standard deviation from 0.0511 to 0.0048. Average accuracy drops by 0.77 percentage points, and the common `not_humanitarian` F1 drops by 0.013. Weighted BiLSTM fusion improves both macro-F1 (+0.0294) and accuracy (+0.91 points); do not describe every intervention as an accuracy cost. The nine affected test examples make rare-class conclusions sensitive to single cases. Fusion TextCNN's 82.3% ordinary accuracy and 81.6% weighted accuracy can be compared to the published 78.4% fusion accuracy, with different encoders and preprocessing stated; macro-F1 must remain separate from published accuracy.

Four concrete errors from the median-validation **weighted TextCNN fusion seed 0** of the one-device rerun (`B-hum-fusion-textcnn-w-s0-final-02`, epoch 6). The ordinary-loss fusion comparison and the separately trained weighted text-only and image-only models below also use seed 0 on the *same official test pairs*. This is a same-seed comparison: ordinary fusion's median-validation seed is now 1. Predictions and probabilities were rechecked against the official TSV and the `-final-02` prediction CSVs on 2026-12-13. Each proposed cause is an interpretation of the evidence, not a measured attention weight or proof of which modality dominated.

**Rerun check (2026-12-13).** Cases 1 and 2 still fail in the rerun with the same pattern. The first-round cases 3 and 4 no longer fail:
- the dog photo after the wildfire (`919600201538658310_0`) is now correct under weighted fusion
- the Humvee food delivery (`921565262238887937_0`) is now correct under weighted fusion, and wrong under ordinary fusion

They are replaced below by two rerun errors with the same failure types. Individual errors are therefore not stable across reruns of the same seed on different hardware: treat them as illustrations, not systematic findings.

Images: cases 1 and 2 were described from a teammate's manual inspection and re-checked independently on 2026-12-10 (one correction in case 1). Cases 3 and 4 were inspected once on 2026-12-13, and a second check is pending.

1. **Harvey flood, `904568770982764545_0` (true: `affected_individuals`).** The tweet says “flood victims”. The image shows about ten people wading waist-deep through floodwater in a residential street, pushing an inflatable paddling pool, with submerged cars behind them (the first inspection said "boat"; the second check found no boat). This is visual evidence compatible with people affected by the disaster.
   - Weighted text-only predicts `rescue_volunteering_or_donation_effort`, and weighted image-only correctly predicts `affected_individuals` (0.668).
   - Weighted fusion predicts `rescue_volunteering_or_donation_effort` with probability 0.992, and ordinary fusion makes the same error.
   - A group moving people or belongings through water could resemble rescue activity. The single-model contrast only establishes that a useful image-only signal did not produce the correct fused decision.
2. **Puerto Rico children, `921867940882014208_0` (true: `affected_individuals`).** The tweet describes children unable to attend school. The image is a news-interview frame of a teenage boy (microphone in shot) in front of a house with a damaged corrugated roof, scattered debris and stripped trees on the hillside.
   - Weighted text-only predicts `rescue_volunteering_or_donation_effort`.
   - Weighted image-only and weighted fusion predict `not_humanitarian` (fusion probability 0.791), as does ordinary fusion.
   - Both separately trained single-modality models miss the rare label. This may reflect difficulty connecting indirect effects on people and background damage to `affected_individuals`.
3. **Iran–Iraq earthquake reaction, `930143820443873280_0` (true: `not_humanitarian`; text and image annotations agree).** The tweet is a headline, “Twitter erupts after Iran-Iraq earthquake”. The image is a screenshot of another user's tweet ("Just survived an earthquake. Building violently shaking. Ran from 19th floor…"): white background, text only, no scene.
   - Ordinary fusion correctly predicts `not_humanitarian` (0.962), and so does weighted image-only, though weakly (0.436).
   - Weighted text-only predicts `affected_individuals` (0.848), and weighted fusion switches to that wrong label (0.807).
   - The frozen ResNet18 cannot read the screenshot's words, so the rare-class signal is consistent with the text branch plus the loss weight of 17.3 on `affected_individuals`. This is the precision cost of weighting: this run predicts `affected_individuals` 6 times, and this is one of its 2 false positives (4/9 recall, 0.667 precision).
   - A reader of the screenshot might argue for `affected_individuals`. We keep the official label.
4. **FIU donations notice, `909417096026759168_0` (true: `not_humanitarian`; text and image annotations agree).** The tweet says FIU “is not a drop-off site for donations” and links to how to help (#Irma). The image is a stylised university graphic: the FIU panther mascot logo overlaid on a motion-blurred photo of students walking along a covered campus walkway, with no disaster, damage or donation content.
   - Weighted text-only (0.575), weighted image-only (0.453) and ordinary fusion (0.634) all correctly predict `not_humanitarian`.
   - Each of them puts its second-highest probability on `rescue_volunteering_or_donation_effort` (0.297, 0.403 and 0.297).
   - Weighted fusion predicts `rescue_volunteering_or_donation_effort` with probability 0.922: a confident fused-decision failure even though both separately trained modalities are right.
   - A plausible reading: two weak rescue cues (“donations”, “how to help”, and a crowd scene) combine, while the weighted loss down-weights `not_humanitarian` (0.38). This does not identify the internal mechanism, and the negation in “not a drop-off site” is easy for an n-gram encoder to miss.

The four median-validation test confusion matrices are in `figures/B_humanitarian_fusion_*_cm_test_median.png`, with per-class precision, recall, F1 and correct counts in each `metrics.json`. The source images remain outside Git under the dataset's `data_image/` paths.

Each selected checkpoint is the best epoch of its model's median-validation seed in the rerun: `B-hum-fusion-textcnn-s1-final-02.pt`, `B-hum-fusion-textcnn-w-s0-final-02.pt`, `B-hum-fusion-bilstm-s0-final-02.pt` and `B-hum-fusion-bilstm-w-s2-final-02.pt` ([manifest](../configs/checkpoints.json)). Transfer to the team Drive is pending; these binaries stay out of Git. The first-round `-final-01` checkpoints on Drive are superseded.

**Environmental reporting caveat.** These 12 runs have unique rows in `env_tracker.csv`; `EnvRun` requested CodeCarbon 3.3.2 in `tracking_mode="process"`, and the ledger uses 207.05 gCO₂e/kWh. The first ordinary TextCNN fusion run (`B-hum-fusion-textcnn-s0-final-01`) records 0.00204856 kWh in 9.6 s, equivalent to **768 W** averaged over the logged runtime. The next two ordinary TextCNN runs imply 114 W and 107 W, respectively. The first value is an outlier, not evidence that this model or seed inherently requires seven times the power.

**Why the exact cause is unknown.** [CodeCarbon's configuration](https://docs.codecarbon.io/latest/how-to/configuration/) gives a default 15 s measurement interval, longer than this 9.6 s run; its [accuracy guidance](https://docs.codecarbon.io/latest/explanation/accuracy/) warns that short or spiky runs can be sensitive to sampling and startup. In process mode, [GPU power remains device-wide](https://docs.codecarbon.io/3.3/explanation/methodology/), so unrelated GPU activity is another possible contributor. `EnvRun` saves only the total energy, not CPU/GPU/RAM components, backend, sampling trace or whether its own backup estimate was used. Its runtime clock starts after `tracker.start()` and stops before `tracker.stop()`, so the energy and logged-runtime windows may differ. With the *current default* backup settings (`GPU_POWER_W=0`), a 9.6 s estimate would be only about 0.000094 kWh, suggesting that the logged outlier came from CodeCarbon if those settings were unchanged; historical settings and component readings were not retained, so this cannot be proven. Neither startup, GPU sharing nor a tracker/counter error can be singled out as the cause.

Keep the original row. For a **sensitivity illustration only**, applying the mean implied power of the next two ordinary TextCNN runs to 9.6 s gives about 0.000295 kWh, versus the recorded 0.002049 kWh. The 12 fusion runs total 0.005892 kWh as logged, or 0.004138 kWh in this illustrative replacement scenario (about 30% lower). Do not substitute the scenario value into `env_tracker.csv` or present it as a measurement. State the uncertainty before using this run in group totals or efficiency ratios; the backup's default 0 W GPU assumption would also underestimate any GPU run that fell back to that method.

## Environmental impact (WP2, `python -m src.env_report --ci-range 150 300`)

Figures: `figures/env_energy_by_stage.png`, `env_energy_by_model.png`, `env_f1_vs_energy.png`, `env_rounds_hardware.png`, `env_scaling.png`, `env_power_by_hardware.png`. Tables in `results/env/`. The written section is [environmental_impact.md](environmental_impact.md). Numbers below cover all 140 logged runs: both final rounds, the C1 search and indicator probes, and the feature cache.

- **Activity:** 140 runs (111 final, 18 exploratory, 11 debug, 0 failed), 1,082 completed epochs and 1,356.3 s total runtime. 128 runs stopped early.
- **Energy:** 48.62 Wh logged, 10.07 gCO₂e at 207.05 gCO₂e/kWh (UK DESNZ 2024 annual average).
- **By stage:** final training 60.9%, Part C 20.6%, development 9.9%, feature cache 7.9%, evaluation (indicator probes) 0.6%.
- **Superseded first round:** the 55 `-final-01` runs (46 A/B, 9 C1) cost 22.77 Wh, 47% of the total. The 55 `-final-02` runs are a planned one-device replication for hardware control. Without the first round, the planned study costs 25.85 Wh.
- **Measurement:** all 140 values come from CodeCarbon. 83 rows have metadata (1 s sampling); the 57 earlier rows fail the fallback-formula check, so they were measured too.
- **Four measurement outliers** (all early Part B runs): `B-hum-textcnn-s0-final-01` 3,009 W; `B-hum-textcnn-w-s0-dbg-01` 2,160 W; `B-hum-fusion-textcnn-s0-final-01` 768 W; `B-hum-textcnn-s1-final-01` 446 W. They total 12.0 Wh and remain in the logged total. Substituting median power for the same model and hardware gives **37.71–48.62 Wh** and **5.66–14.59 gCO₂e** at 150–300 gCO₂e/kWh.
- **Measurement window:** the tracker window is longer than the logged runtime (smoke test: 0.81 s against 0.1 s), which inflates very short runs. This is a plausible contributor to the outliers.
- **Repeatability:** the five models that ran on the same RTX 4060 in both rounds used 1–7% different energy. The same text models on different GPUs differed 0.8–2.4×.
- **Wasted-compute ratio:** 0 (no failed runs, all exploratory runs logged). Debug runs are 11.1% of training energy.
- **Why `A-inf-textcnn-s0-dbg-02` was rerun (Ashraya):** a deliberate determinism check, not an accidental repeat. Before any final run, TextCNN seed 0 was rerun with unchanged code on the same RTX 5060 laptop GPU, to confirm that `set_seed` with deterministic cuDNN reproduces training exactly. Its full per-epoch history (training loss, validation loss, validation macro-F1 and accuracy) matched `-dbg-01` exactly, which is our evidence that seeded runs repeat on one machine. Cost: 6.6 s, 0.15 Wh.
- **Performance vs cost (one-device round):** A fusion (TextCNN) adds 5.2 F1 points over image-only for 0.06 Wh more per run; fusion BiLSTM costs 47% more for +0.3 points. B weighted TextCNN fusion has the best F1 (0.740) at 0.218 Wh and dominates all text-only and BiLSTM models. The C1 variants tie on both F1 and energy. Image-only used 19–33× less energy on the M4 Pro CPU (first round) than on the RTX 4060.
- **Scaling** (planned single round, fixed cost = majority run 0.005 Wh per run): 10× ≈ 0.255 kWh / 53 gCO₂e; 100× ≈ 2.54 kWh / 0.53 kgCO₂e; 100× with 2× configurations ≈ 4.70 kWh / 0.97 kgCO₂e. Storage grows from 132 MB to 0.7 GB and 6.3 GB.
- **Unlogged analysis scripts:** measured once with CodeCarbon (0.50 Wh, 31.9 s, AMD CPU) in `results/env/unlogged_analysis.csv`, outside the ledger.
- **Mitigation taken:** the shared ResNet18 cache (3.86 Wh once, reused by 90 runs; about 204 Wh avoided), early stopping (8.3 of 20 epochs on average), debug runs before finals, checkpoint reuse, one-device finals (taken late).
- **Mitigation to propose:** fix the hardware and 1 s sampling before the first final run; run tiny heads (image-only, majority) on CPU.

## Part C1 — missing modalities

The experiment tests whether modality dropout improves TextCNN fusion under missing inputs while retaining its performance on complete inputs. We use the official Part A splits and the same fixed masks across all models and seeds. The baseline trains on complete inputs with availability indicators. The improved model changes training by dropping one modality at random with probability `p`. The ablation uses the improved model's dropout rate and removes the two indicators. All models zero the encoder outputs of missing modalities.

### Validation-only tuning

We compared four modality-dropout probabilities across seeds 0, 1 and 2 on Eric's RTX 4060 laptop. The expanded search reused the original three seed-0 runs and added nine exploratory runs in the locked Python 3.13.5 CUDA environment. We selected the checkpoint for each run by mean validation macro-F1 over the five fixed conditions, then averaged that score across seeds for each probability. [Per-run scores and selected epochs](../results/C/informative/p_search.csv).

| Dropout probability | Seed 0 | Seed 1 | Seed 2 | Mean validation macro-F1 |
|---:|---:|---:|---:|---:|
| 0.15 | 0.8070 | 0.8228 | 0.8149 | 0.8149 |
| 0.30 | 0.8124 | 0.8337 | 0.8157 | 0.8206 |
| 0.50 | 0.8260 | 0.8263 | 0.8216 | **0.8246** |
| 0.70 | 0.8087 | 0.8250 | 0.8193 | 0.8177 |

`p=0.50` had the highest mean validation score in this grid. It is the rate used by both dropout variants in the final comparison below.

### Final comparison

Test macro-F1 is reported as mean ± sample standard deviation across seeds 0, 1 and 2. The last column averages the five conditions within each seed before aggregating across seeds.

| Model | Complete | Image 25% | Image 50% | Text 25% | Text 50% | Mean over conditions |
|---|---:|---:|---:|---:|---:|---:|
| Simple fusion | 0.8553 ± 0.0024 | 0.8304 ± 0.0037 | 0.8064 ± 0.0018 | 0.8339 ± 0.0006 | 0.8186 ± 0.0016 | 0.8289 ± 0.0016 |
| Modality dropout | 0.8531 ± 0.0076 | 0.8333 ± 0.0078 | 0.8165 ± 0.0119 | 0.8288 ± 0.0038 | 0.8148 ± 0.0044 | 0.8293 ± 0.0058 |
| Dropout without indicators | 0.8537 ± 0.0152 | 0.8377 ± 0.0124 | 0.8177 ± 0.0095 | 0.8299 ± 0.0137 | 0.8172 ± 0.0064 | 0.8313 ± 0.0108 |

Compared with simple fusion, modality dropout with indicators gains 0.0101 macro-F1 at 50% image missing and loses 0.0038 at 50% text missing. The complete-input mean changes by −0.0022. This gives partial support for the hypothesis, with the clearest gain when images are missing. The indicator ablation has a slightly higher average test score and higher variation across seeds. With three seeds and one fixed mask per condition, these differences are small. A paired bootstrap on the saved test predictions (`python -m src.significance`, 5,000 resamples) gives dropout minus baseline at image50 of +0.010 (95% CI +0.000 to +0.020). The CIs for complete (−0.002, CI −0.010 to +0.006) and text50 (−0.004, CI −0.013 to +0.005) include zero. Every no-indicator-minus-dropout CI includes zero. The CIs cover test-set sampling, not training-seed variation. The ablation does not consistently reduce performance, so the experiment does not establish a benefit from the explicit indicators.

The baseline saw both availability indicators fixed at 1 during training. Predictions when an indicator switches to 0 reflect behaviour outside those training conditions, even though the missing representation is correctly zeroed. The baseline versus dropout comparison tests exposure to that joint change in representations and indicators during training.

The [per-seed table](../results/C/informative/runs.csv), [summary](../results/C/informative/summary.csv), [robustness figure](../figures/C_informative_macro_f1_by_condition.png) and [five-condition predictions and metrics](../results/C/informative/) describe the `-final-02` runs on Eric's RTX 4060 laptop. The tracker includes both rounds, the expanded tuning grid and the evaluation probes.

Each confusion-matrix figure shows the five test conditions for the seed selected by median five-condition validation macro-F1. All three selected runs use seed 0. [Simple fusion](../figures/C_informative_fusion_cm_test_median.png), [modality dropout](../figures/C_informative_fusion_moddrop_cm_test_median.png), [dropout without indicators](../figures/C_informative_fusion_moddrop_noind_cm_test_median.png).

### Indicator probe

We evaluated the six new checkpoints that use indicators under each missing condition on dev and test. We changed the two classifier inputs to `1` while keeping the actual missing representations at zero. On the test set, agreement ranged from 99.54% to 100% across all examples and from 98.44% to 100% among the masked examples. The test macro-F1 change ranged from −0.0019 to +0.0010. This supports the interpretation that the learned decisions rely little on the explicit indicators under the tested conditions. The probe varies only the indicators, so it cannot establish which properties of the remaining representations explain those decisions. [All 48 comparisons](../results/C/informative/indicator_probe.csv).

### Checkpoint handoff

The selected `-final-02` C1 files use the best epoch of each variant's median-validation seed, which is seed 0 for all three variants. Filenames and SHA-256 values are in the [checkpoint manifest](../configs/checkpoints.json). All three passed strict local restoration. The new files are ready for transfer to the team Drive.
