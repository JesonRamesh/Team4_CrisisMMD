# Coursework requirements and evidence map

This map was prepared on 7 December 2026 from the supplied *CrisisMMD Deep Learning Coursework* brief (Description 1) and *Environmental Impact Reporting Guidance* (Description 2). They are the authority for the requirements below. The evidence column identifies where a reviewer can inspect the implementation or output; it does not promise a mark or replace the final report/video.

## Actual coursework allocation

| Assessment criterion | CW marks | Evidence to make visible | Project evidence and remaining review |
|---|---:|---|---|
| Part A: binary models and architecture comparison | 30 | Majority, text-only, image-only and simple fusion; swap the fusion text encoder while keeping the image branch/classifier fixed. Report macro-F1, accuracy, informative precision/recall, confusion matrix, trainable parameters and training time. | `src/baseline.py`, `src/run_text.py`, `src/run_image.py`, `src/run_fusion.py`, shared `src/models/`; `results/A/informative/`, `figures/A_informative_*`. The architecture comparison and literature accuracy reference belong in the report, with hardware next to time measurements. |
| Part B: five-class models and imbalance analysis | 25 | Text/image/fusion; ordinary CE versus an imbalance intervention; training-only weights; fixed fusion architecture/budget; macro-F1, weighted-F1, accuracy, per-class scores and confusion matrices. | CE/weighted runs in `results/B/humanitarian/`, shared `src/train.py` loss weights, `src/run_*` settings and existing B figures. Show common/rare-class trade-offs and `affected_individuals` correct/9, not F1 alone. |
| Part C: hypothesis, controls and ablation | 15 | For C1: Part A official splits; baseline, improved model and controlled ablation; complete, 25%/50% missing image/text; identical masks; missing representations zeroed; availability indicators; validation-condition tuning. | `src/models/missing.py`, `src/run_missing.py`, `src/masks.py`, `src/missing.py`, `masks/c1_masks.json`, `results/C/informative/`, C1 notes. Report the mixed result honestly: the proposed change need not win to satisfy the experimental-design requirement. |
| Evaluation and error analysis | 15 | Training-only preprocessing; validation-based settings/checkpoints with patience 3; final test use; seeds 0/1/2 with mean/SD; all-class macro-F1; predictions/probabilities; median-validation confusion matrices; six A cases and at least four B errors. | `src/text.py`, `src/train.py`, `src/metrics.py`, `src/aggregate.py`, `src/aggregate_c1.py`; per-example CSVs; `results/A/informative/fusion_error_analysis.md`; `docs/report_notes.md`. Image observations in the B notes are attributed to teammate inspection; keep that provenance and avoid unsupported causal explanations. |
| Reproducibility | 10 | Code/dependencies; data preparation; exact CPU/full commands; configurations, seeds and hardware; selected checkpoint per compulsory task or download location; outputs sufficient for an independent reviewer to trace results. | README; `requirements.txt` and verification environment files supplied with this work; `configs/reproduction.json`; `scripts/reproduce.py`; `src/repro_audit.py`; `src/evaluate_checkpoint.py`; results and figure source data. Saved-artifact verification is distinct from checkpoint inference and a clean CPU retraining test. The current verification status must be stated accurately. |
| Communication and contributions | 5 | An 8–10 minute group video covering design, comparisons, imbalance, extension, limitations and each member's contribution. | `docs/team_plan.md` records responsibilities; [report figure documentation](report_figures.md) provides usable figures/captions. The final video and member contribution statement need group confirmation; code/plots alone do not complete this criterion. |
| **Total** | **100** | Parts A and B compulsory; Part C optional for its 15 marks. | The brief provides no further numbered breakdown inside the 10 reproducibility marks. Do not invent one. |

The same artifact can support several criteria, but that does not create extra marks outside the published allocation. Figures support the experimental argument; they should not replace the required numerical tables or error discussion.

## Dataset, model and evaluation controls

| Brief requirement | Implementation/evidence | What a reviewer should verify |
|---|---|---|
| Official agreed-label CrisisMMD v2.0 splits | `src/data.py`, README preparation, reproduction preflight | Part A counts 9,601/1,573/1,534; Part B 6,126/998/955. Preserve membership and use identical examples across compared models. Do not substitute the larger all-label JSON splits. |
| String IDs and aligned cached features | `load_split`, `align_image_features`, prediction CSVs | `tweet_id`/`image_id` remain strings and each prediction row matches the official split. Declare any consistent image exclusions; silent model-specific drops would invalidate comparison. |
| Frozen pretrained ResNet18 and shared 512-d cache | `src/cache_features.py`, README cache SHA-256 | Reuse the team cache; verify its checksum. Do not regenerate it merely to reproduce the reported models. |
| Training-only text vocabulary and loss weights | `src/text.py`, model runners, `class_weights` in `src/train.py` | Vocabulary is fitted on train only; B weights come from train labels; embedding dimension 128 and token limit 64 are recorded. |
| Comparable model budgets and fresh task training | Runner settings and per-run `metrics.json` | Adam, batch size 64, up to 20 epochs; patience 3. The task's vocabulary/model are built afresh; early-stopped epoch counts may differ within the common budget. |
| Model selection uses validation only | `src/train.py`; C1 `condition_selector` | The selected epoch corresponds to the best validation score. C1 uses the mean across all five validation conditions. Test values do not choose epoch, dropout probability, seed or error-analysis representative. |
| Three final seeds and clearly defined statistics | `results/*/*/runs.csv`, summaries and report source data | Learned-model comparisons use seeds 0/1/2; sample SD is labelled. A deterministic majority baseline is not a three-seed learned model. |
| Identical C1 masks and zero missing representations | Committed masks/hash, `condition_tensors`, `MissingFusionClassifier`, C1 tests | Row order is checked; image/text availability is supplied; encoder outputs are masked after encoding. Random training modality dropout stops in evaluation mode. |
| Fair published comparison | Brief literature values, report figure source data and captions | Compare literature values by accuracy only: binary text/image/fusion 80.8/83.3/84.4%; five-class 70.4/76.8/78.4%. Explain VGG16 versus ResNet18 and pretrained versus random word embeddings. Do not label literature values as our runs. |

## Reproducibility evidence levels and known boundaries

1. **Saved-artifact audit and figure rebuild:** checks the consistency of retained predictions, metrics, configurations, summaries and plots. It can be performed without loading weights or training a model. The audit report is evidence for this level only.
2. **Selected-checkpoint inference:** requires the original `.pt` file, correct vocabulary/settings and verified data/cache. It must record the actual machine, environment, checkpoint hash and resulting comparison. Upload confirmation is useful, but is not local inference evidence.
3. **Fresh CPU reproduction:** requires a clean environment and new approved experiment IDs, follows the documented full-run plan and records runtime, energy and resulting metrics separately. A printed plan or import/synthetic test is not proof that this run has been completed.

On 8 December 2026 the supplied Drive-download ZIP contained all 18 selected A/B/C1 checkpoint files. Every file's SHA-256, paired final-run metadata and strict state restoration were checked; the nine previously known hashes agreed. `configs/checkpoints.json` and `results/repro/checkpoint_inventory.json` now record all 18 selections. These are file/restoration checks without forward passes; independent inference and fresh training remain separate verification levels. Confirm that the marker can access the external Drive folder before submission.

Do not reconstruct missing historical environment details by labelling a present-day dependency snapshot as their original lock file. Record the environment used for the actual verification and retain the hardware already stored with historical runs. Equal seeds do not imply bitwise equality across operating systems, PyTorch versions or CPU/GPU backends; see the [reference practices](reference_practices.md).

## Environmental guidance: separate suggested internal rubric

Description 2 supplies the following **suggested allocation within environmental-impact assessment**. These percentages are not additional CW marks and do not change the 100-mark table above.

| Environmental criterion | Suggested internal weight | Evidence and interpretation |
|---|---:|---|
| Completeness and reproducibility | 25% | `env_tracker.csv`, `env_tracker_meta.jsonl`, documented boundary, hardware, method/version, units, exclusions and any reconstructed measurements. |
| Correct calculations | 25% | `src/env_report.py`, `results/env/`: kWh, carbon-intensity conversion to kgCO2e, group/stage/model totals, central estimates and uncertainty. Preserve flagged original measurements. |
| Interpretation | 20% | Identify main contributors and relate absolute impact to performance. Explain different hardware and energy outliers before comparing efficiency ratios. |
| Scaling analysis | 20% | Measured 1× and justified 10×/100× scenarios separating fixed, data-dependent and experiment-dependent components. Do not multiply every cost blindly by dataset size. |
| Mitigation reflection | 10% | Explain at least two feasible measures, such as shared cache reuse, retained predictions/checkpoints, early stopping and checking configurations before full runs, while retaining required seeds and ablations. |

The required report section is titled **Environmental Impact of Model Development**; the suggested length is 500–800 words excluding tables/references. It should cover boundary/method, activity, energy/emissions, performance relationship, scaling and mitigation/reflection. The guidance also requests Matplotlib graphs, stage/model tables and the underlying experiment log.

The reporting boundary includes development, final training, evaluation, Part C and computationally material artifact production. Ordinary plotting commands in this repository do not automatically append experiment rows. That behaviour must not be interpreted as proof of zero energy or complete accounting of every rebuild. Declare whether material verification/rebuild activity is included and how it was measured or excluded; keep any newly measured model runs under distinct IDs.

## Final group review before submission

- Confirm the report uses the current audit and generated figures rather than stale plan-status text. `docs/team_plan.md` is a coordination document, not proof that an experiment passed.
- Download and checksum the required selected checkpoints; record which checkpoint evaluations and clean CPU runs were actually performed.
- Check the six Part A cases and four Part B errors in the report, including both text and visual evidence and the rare-class sample size.
- Include figures with readable captions, source data, complete metrics and a rebuild command; keep literature references distinct from the team's results.
- Preserve all formal run records, explain reruns/outliers, and finish the environmental narrative rather than submitting tables alone.
- Cite reused code, pretrained models and papers, preserve relevant licences, state the module's required AI-use disclosure and confirm it against Moodle.
- Submit code/results without the raw image archive; provide external data/cache/checkpoint preparation and download instructions. Confirm the 8–10 minute video and contribution statement with the group.
