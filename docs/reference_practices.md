# Research references for reproducibility and report figures

Sources were inspected on 7 December 2026. This is a selected review of relevant research repositories and primary publication guidance, not an exhaustive survey of GitHub. GitHub stars describe adoption and visibility; they do not certify experimental quality. We adapt the practices below to the coursework's small PyTorch models and shared feature cache.

## Reproducibility practices observed in research code

The star counts are snapshots from the retrieval date. Code links use inspected commit revisions so readers can distinguish the observed implementation from future changes.

| Repository | Stars on retrieval date | Observed practice | Application here |
|---|---:|---|---|
| [pytorch/examples](https://github.com/pytorch/examples) | 24,116 | The [ImageNet example](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/imagenet/main.py) exposes device, seed, checkpoint and evaluation settings and configures deterministic cuDNN behaviour when a seed is set. | Expose CPU commands and seeds, preserve checkpoint settings, and report the actual execution environment. A seed is one part of the protocol rather than proof of identical results across machines. |
| [facebookresearch/mae](https://github.com/facebookresearch/mae) | 8,362 | [FINETUNE.md](https://github.com/facebookresearch/mae/blob/efb2a8062c206524e35e47d04501ed4f544c0ae8/FINETUNE.md) links checkpoints, gives evaluation commands and reference output, and discusses differences between implementations/hardware. | Provide selected checkpoint locations and expected metrics next to executable commands. Document acceptable numerical variation and the evidence actually tested. |
| [openai/CLIP](https://github.com/openai/CLIP) | 34,706 | The [model loader](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py) verifies downloaded model SHA-256 and returns preprocessing with the model. | Verify the shared feature-cache checksum and selected checkpoint identities. Preserve vocabulary, label order and preprocessing with weights rather than reconstructing them from test data. |
| [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | 13,605 | The [configuration utilities](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/utils/config.py) combine configuration sources, record effective configuration and log seed/Git information. | Save the effective experiment plan and environment information with a reproduction output. Tie results to code, settings, inputs and masks. |
| [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) | 37,326 | The [training guide](https://github.com/huggingface/pytorch-image-models/blob/1fe0e65de3e52ecf83cd4bcc997d2c3abd9232cc/hfdocs/source/training_script.mdx) documents reusable configuration and a separate output location for an experiment. | Use a fresh reproduction directory and new experiment IDs; preserve the submitted historical results and environmental ledger. |

These repositories do not all provide the same dependency-locking strategy. We should not describe them as universally hermetic or copy their large distributed-training stacks. A compact project benefits most from explicit configuration, input integrity, checkpoint evaluation, expected outputs and clear verification evidence.

[PyTorch's reproducibility guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html) explains that identical seeds do not guarantee identical results across releases, platforms or CPU/GPU execution. Our documentation therefore distinguishes an environment observed during verification from the historical environments of the original runs. A newly recorded package snapshot must not be presented as the exact environment used for all earlier experiments.

## Three kinds of evidence

| Evidence | What it establishes | What it does not establish |
|---|---|---|
| Audit and rebuild from saved predictions/metrics | Submitted predictions, metrics, summaries and figures agree; identifiers and mask provenance can be checked. | That a fresh model produces those predictions, or that the original training is reproducible on a clean CPU installation. |
| Inference from a selected checkpoint | Available weights, saved vocabulary/settings and supplied inputs produce the documented final metrics on the tested machine. | Reproduction of the training trajectory or all three final seeds. |
| Fresh training from the documented plan | The entire training/validation/selection procedure runs in the new environment; comparison with historical results can be recorded. | Bitwise identity across hardware or software versions, unless separately demonstrated. |

The first level is inexpensive and should be available before new model execution. `src/repro_audit.py` checks saved artifacts; `src/evaluate_checkpoint.py` supports the second level; `scripts/reproduce.py` prints a full run plan and executes only a specifically approved experiment list. The effective reproduction plan is kept in `configs/reproduction.json`. The README describes the actual commands and current verification status.

## Figure guidance and paper examples

Journal production rules and research examples serve different purposes. The following are direct sources, not claims that all selected works are journal articles or that citation counts rank their scientific validity.

| Source | Observed lesson | Adaptation to this report |
|---|---|---|
| [Nature Research: preparing figures](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/) | Label axes and units, use accessible colours and standard fonts, remove decorative elements and export editable vector artwork. | Standard sans-serif text, readable labels, a consistent model palette, PDF with embedded Type 42 fonts and a PNG preview. |
| [Nature Research: building and exporting panels](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/) | Arrange panels coherently, preserve legibility at final size and make colour distinctions accessible. | Compact panels labelled a/b/c, aligned comparison axes and redundant marker/line distinctions. The report's final page size determines font size; Nature's production dimensions are examples rather than coursework requirements. |
| [Rougier, Droettboom and Bourne (2014), PLOS Computational Biology](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833) | Design for a scientific message and medium; provide explanatory captions and avoid misleading presentation. | Each report figure answers a specific evaluation question. Captions define datasets, seeds, statistics, selection rules and limitations. |
| [Code for that figure-design paper](https://github.com/rougier/ten-rules) | The paper provides Matplotlib scripts for individual figures and shared supporting code. | Keep the plot generator, source data and captions beside the exported report figures. This is a relevant paper-linked example, not a high-star model repository. |
| [Radford et al. (2021), CLIP, ICML](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf), especially figures 5 and 7 | Comparisons are organised around evaluation conditions and a clearly defined robustness question. | Separate complete-input performance from robustness under missing inputs; distinguish our measurements from literature reference values. |
| [Oquab et al. (2024), DINOv2, TMLR](https://arxiv.org/pdf/2304.07193), especially figure 2 | Small multiples maintain visual identities across several evaluation settings. | Use matching image-missing/text-missing panels for C1 and a stable model order in A/B comparisons. |
| [Krzywinski and Altman (2013), Nature Methods: Error bars](https://www.nature.com/articles/nmeth.2659) | Error-bar interpretation depends on the statistic being displayed. | Label the three-seed summaries as mean ± sample standard deviation. Do not call these bars confidence intervals or infer significance from overlap alone. |

The paper-linked examples inform the presentation structure; their data, graphical assets and scientific claims are not reused. Existing model and data citations remain necessary. See [report figure documentation](report_figures.md) for the generated figures, their source data and captions.

## Statistical and visual decisions for this coursework

- Show the three seed values where space permits, alongside the mean and sample SD (`ddof=1`). The deterministic majority baseline is a single result, not three independent observations.
- Keep the published Ofli et al. accuracies separate from our runs. They use different encoders/preprocessing and do not provide our macro-F1 measurements.
- In Part B, report rare-class F1 together with the number correct out of nine test examples. The class-weighted intervention can improve macro-F1 while reducing accuracy or common-class performance.
- For C1, use the same fixed masks for every model and seed, and retain neutral titles. The observed improvements vary by missing modality; the ablation is not consistently worse.
- Select confusion-matrix runs using validation scores, then keep a fixed class order and comparable colour scale. Any row normalisation must be identified; retain raw counts or provide them in source data.
- Training time and energy were collected on different machines. Display the hardware and recorded measurement limitations before comparing cost. Outlier sensitivity scenarios are not replacement measurements.
- Export source data and machine-readable provenance with the figures. Rebuilding a plot from saved results is artifact reproduction, not new model evaluation or fresh training evidence.
