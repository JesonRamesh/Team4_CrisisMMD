# Report figures

Build all seven figures from saved results with `python -m src.report_figures`. This command does not load checkpoints, train a model or run inference. Each figure is exported as a vector PDF and a 450 dpi PNG. Source CSVs, input SHA-256 values, output hashes and complete English captions are in [results/report](../results/report/). The plotting code reads per-run metrics and predictions rather than copying values from a hand-edited report table.

| Figure | Question answered | Suggested placement |
|---|---|---|
| [01 Part A](../figures/report/01_part_a_comparison.pdf) | How do single modalities and fusion compare, and how do the reported accuracies differ from the published reference? | Main Part A comparison |
| [02 Part B weighting](../figures/report/02_part_b_weighting.pdf) | Which architectures gain macro-F1 from weighting, and which class/accuracy scores are traded off? | Main imbalance analysis |
| [03 Rare class](../figures/report/03_part_b_rare_class.pdf) | How small is the affected_individuals test sample, and how many examples does each seed classify correctly? | Main B or appendix; retain exact counts in report |
| [04 Complementarity](../figures/report/04_part_a_complementarity.pdf) | When the unimodal models disagree or both fail, how often does fusion succeed? | Part A error-analysis support |
| [05 C1 robustness](../figures/report/05_c1_robustness.pdf) | How do the baseline, dropout and ablation behave under identical missing-modality conditions? | Main C1 comparison |
| [06 B confusion matrices](../figures/report/06_part_b_confusion.pdf) | Which class confusions change under weighting in representative TextCNN fusion runs? | Main B or appendix |
| [07 Published accuracy](../figures/report/07_published_accuracy.pdf) | How do the project's binary and five-class accuracies compare with the literature values supplied in the brief? | Literature comparison; appendix if space is limited |

Use the [generated English captions](../results/report/captions.md) when inserting the figures. Prefer PDF in LaTeX and PNG in Word if vector import is unavailable. The design width is about 183 mm; inspect the final placed figure at its actual size. Do not crop away axis labels, legends, the error-bar definition or the rare-class sample size. The full class names are in `src/config.py`; shortened figure labels retain the same class order.

## Statistical interpretation

- Unless a caption states otherwise, error bars show **mean ± sample standard deviation over seeds 0, 1 and 2**, with `ddof=1`. They are not confidence intervals and do not establish significance. The majority baseline is deterministic and has one saved result.
- Part B changes are paired by seed label and architecture. They are not paired independent test samples and do not imply that the two training trajectories are otherwise identical.
- The nine rare-class examples recur across seeds. Three correct counts must not be described as performance on 27 independent examples.
- Complementarity conditions are defined separately for each seed from its text/image predictions; source CSVs retain each group's size and outcomes. This figure supplements the six qualitative Part A cases; it does not replace them.
- Confusion matrices use each loss variant's median-validation run. Counts and row-normalized percentages share one colour scale. The seed is selected without consulting test scores.
- Published reference accuracies come from the brief's Ofli et al. (2020) comparison. Their pretrained word vectors and VGG16 differ from our embeddings and frozen ResNet18 features. Do not treat those hollow diamonds as additional seeds or a controlled comparison.
- C1's positive image-missing result does not extend to all text-missing conditions. Keep the ablation and its variation visible even when it has a higher mean.

## Style and provenance

The style follows the [Nature figure guide](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/) and the figure-plus-source-code approach of [Rougier et al. (2014)](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833): readable sans-serif labels, restrained colours, vector text, explicit uncertainty and captions that define the comparison. [Research notes](reference_practices.md) distinguish journal guidance, paper examples and software repositories.

Environmental plots are in `figures/env_*.png` and are rebuilt by `python -m src.env_report --ci-range 150 300`. The per-model plots use the one-device `-final-02` round. The stage plot hatches the superseded five-machine round, and `env_rounds_hardware.png` compares the two rounds model by model. Four first-round measurement outliers remain in the totals; see [environmental_impact.md](environmental_impact.md) for the uncertainty range.
