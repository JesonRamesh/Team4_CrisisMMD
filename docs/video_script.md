# Video script (target 9 minutes)

Brief: an 8–10 minute group video covering design, comparisons, imbalance, the extension, limitations and each member's contribution. The plan below is about 1,350 spoken words, roughly 9 minutes at a normal pace. Each speaker presents the work they did, which covers the contribution requirement naturally. The final slide repeats it explicitly.

The Part A and Part B sections below still use first-round numbers; section 6 (environmental impact) is updated to the 140-run ledger. Before recording, refresh the others from the one-device results, the [paired bootstrap table](../results/stats/bootstrap_tests.csv) and the [environmental summary](../results/env/summary.json). Format: **± means mean ± standard deviation over seeds 0, 1 and 2.**

| # | Section | Speaker | Time | Slide / visual |
|---|---|---|---|---|
| 1 | Introduction and task | Jeson | 0:00–0:45 | Title; one example tweet + image pair |
| 2 | Data and shared design | Ashraya | 0:45–2:00 | Split table; pipeline diagram |
| 3 | Part A results | Jeson, Ted | 2:00–3:45 | `figures/report/01_part_a_comparison.png`; two fusion cases |
| 4 | Part B and imbalance | Ashraya, Ted | 3:45–5:45 | `02_part_b_weighting.png`, `03_part_b_rare_class.png`, one error example |
| 5 | Part C1 missing modalities | Eric | 5:45–7:30 | `05_c1_robustness.png`; bootstrap table |
| 6 | Environmental impact | Jeson | 7:30–8:30 | `figures/env_energy_by_stage.png`, `env_rounds_hardware.png` |
| 7 | Reproducibility, limitations, contributions | Ted, all | 8:30–9:30 | README screenshot; contributions slide |

---

## 1. Introduction (Jeson, 45 s)

> During disasters, people post thousands of tweets with images. Responders need to know quickly which posts are useful and what kind of help they describe. We built and compared models that classify these posts using the text, the image, or both, on the CrisisMMD dataset.
>
> We completed both compulsory tasks: Part A, whether a post is informative, and Part B, five humanitarian categories. We also completed research extension C1: how well fusion models cope when the image or the text is missing.

## 2. Data and shared design (Ashraya, 75 s)

> We used CrisisMMD version 2 with the official agreed-label splits: 9,601 training, 1,573 validation and 1,534 test pairs for Part A, and 6,126, 998 and 955 for Part B. Every model sees exactly the same examples.
>
> To keep the comparison fair, every model shares one design:
> - **Images:** an ImageNet-pretrained ResNet18, frozen, with its 512-dimensional features cached once and reused by every run.
> - **Text:** 128-dimensional embeddings with either a TextCNN or a one-layer BiLSTM. The vocabulary is built from training data only, with a 64-token limit.
> - **Fusion:** the text and image vectors are concatenated, followed by a small MLP.
>
> All models train with Adam, batch size 64 and at most 20 epochs. We keep the epoch with the best validation macro-F1, with early-stopping patience 3. The test set is only touched once, for final evaluation. Every learned model is trained with seeds 0, 1 and 2, and we report mean and standard deviation. Confusion matrices come from the run with the median validation score, chosen before looking at test results.

**Visual:** split table; a simple diagram of text encoder + image encoder → concatenate → MLP.

## 3. Part A: informative vs not informative (Jeson, then Ted, 105 s)

**Jeson:**
> The majority-class baseline gets 0.40 macro-F1, so it is useless here. The text models reach about 0.79: TextCNN 0.790 and BiLSTM 0.792. The image-only model reaches 0.807 with just 132,000 trainable parameters, roughly an eighth of a text model, because the heavy lifting is done by the frozen ResNet features.

**Ted:**
> Fusion is the clear winner. TextCNN fusion reaches 0.857 ± 0.008, and a paired bootstrap on the test set puts its gain over image-only at 5 points, with a 95% interval of 3.2 to 6.7 points. Swapping the fusion text encoder for a BiLSTM, with the image branch and classifier unchanged, gives 0.860. That difference is not significant, and BiLSTM fusion costs more parameters and about half as much energy again.
>
> Against the published results of Ofli et al., we compare accuracy only, as the brief asks: our fusion reaches 87.6% against their 84.4%. Their setup differs (VGG16 and pretrained word vectors), so this is context, not a controlled comparison.
>
> Fusion does not just vote between the two branches. In one case, a seismogram image with an earthquake link, both single models said informative, but fusion correctly said not informative: the combination looks like general science content. It can also go wrong. For a tweet about birds displaced by wildfire smoke, both single models were right, but fusion rejected it, probably because it is an unusual kind of disaster information. We documented six such cases.

**Visual:** `01_part_a_comparison.png`, then the two case images side by side with the three predictions.

## 4. Part B: five classes and imbalance (Ashraya, then Ted, 120 s)

**Ashraya:**
> Part B is much harder because the classes are very imbalanced. The affected_individuals class has only nine test examples. With ordinary cross-entropy, our models almost never predict it: TextCNN fusion gets none of the nine right, in any seed.
>
> Our intervention is class-weighted cross-entropy. The weights are n over C times n_c, computed from training labels only, so affected_individuals gets a weight of about 17 and not_humanitarian about 0.38. Everything else stays fixed: same architecture, same budget, same seeds.

**Ted:**
> Weighting raises macro-F1 for every architecture. The best model, weighted TextCNN fusion, goes from 0.668 to 0.719. It also becomes much more stable: the seed standard deviation drops from 0.051 to 0.005. The bootstrap confirms the gain for both fusion models. For the single-modality models the gain points the same way but is not conclusive.
>
> There is a trade-off. Accuracy and weighted-F1 barely move or fall slightly, because the common classes lose a little. On the rare class, weighted fusion gets 3.7 of 9 right on average instead of 1. Image-only weighted gets 6.7 of 9, but at the cost of accuracy on the common classes. With only nine examples, one prediction changes recall by 11 points, so we report counts, not just F1.
>
> One error shows the risk. A Florida university tweets that it is not a drop-off site for donations, with a campus photo under its mascot logo. Text-only and image-only both correctly say not humanitarian, but weighted fusion says rescue and donation with 92% confidence. Even when both branches agree, the fused decision can fail.

**Visual:** `02_part_b_weighting.png`; `03_part_b_rare_class.png`; the FIU image (`909417096026759168_0`) with the four predictions.

## 5. Part C1: missing modalities (Eric, 105 s)

> In real feeds, images fail to load and some posts have no useful text. Our hypothesis: training fusion with modality dropout makes it more robust to missing inputs without hurting complete inputs.
>
> We used the Part A splits and three models:
> - the simple fusion baseline with availability indicators
> - the same model trained with modality dropout, where each training example loses either its image or its text with probability p
> - an ablation without the availability indicators
>
> We tested five conditions: complete inputs, and 25% or 50% of images or texts missing. The masks are fixed and identical for every model and seed. Missing representations are set to zero. We compared four dropout probabilities across three seeds and selected p = 0.50 by validation macro-F1.
>
> Results:
> - **Images missing:** dropout helps when half the images are missing, 0.817 against 0.806. The bootstrap interval is just above zero.
> - **Complete inputs:** no measurable cost, 0.853 against 0.855.
> - **Text missing:** slightly worse, but within noise.
>
> So the hypothesis is partly supported: dropout helps when images are missing, at no cost on complete inputs.
>
> In the ablation, removing the indicators had no clear effect on macro-F1. In a follow-up probe, we kept the missing representations at zero and forced both indicators to "available". More than 99.5% of test predictions stayed the same, which suggests the trained models relied little on those indicators in these conditions.
>
> The limitations: three seeds and one mask per condition, so these are small effects that we report with confidence intervals, not as general robustness claims.

**Visual:** `05_c1_robustness.png`; a small table of the image50/complete/text50 differences with CIs.

## 6. Environmental impact (Jeson, 60 s)

> We logged every run with CodeCarbon, 140 in total: debug, exploratory, final, the C1 indicator probes and the feature cache. No runs failed.
>
> In total we used 48.6 watt-hours, about 10 grams of CO2-equivalent at the UK average carbon intensity. Final training is the largest stage at 61%, but nearly half of our total, 22.8 watt-hours, is the first round of finals on five machines. We replaced it with a planned rerun on one laptop so that energy and training time compare fairly across models. In hindsight, fixing the hardware first would have halved our footprint.
>
> Four early Part B readings imply up to 3,000 watts on a laptop, most likely from 15-second sampling on very short runs. We kept them and report a range of 38 to 49 watt-hours.
>
> The best efficiency decision was the shared frozen feature cache: 3.9 watt-hours once, reused by 90 runs, avoiding about 200 watt-hours of re-encoding, four times our whole footprint.
>
> Scaling one planned round, 10 times more data costs about a quarter of a kilowatt-hour, and 100 times about 2.5 kilowatt-hours, or 4.7 if we also doubled the configurations searched.

**Visual:** `env_energy_by_stage.png` (superseded round hatched), then `env_rounds_hardware.png`.

## 7. Reproducibility, limitations and contributions (Ted, then everyone, 60 s)

**Ted:**
> Everything is reproducible from the README:
> - pinned dependencies
> - the exact CPU command for every run in `scripts/reproduce.py`
> - checksummed masks and features
> - per-example predictions and probabilities
> - the 18 selected checkpoints on Drive with their hashes
>
> An audit script recomputes every metric from the saved predictions.
>
> The main limitations:
> - only three seeds
> - only nine rare-class test examples
> - the first round of finals ran on five different machines; we reran every final on one laptop for the reported results, which cost extra energy that we report
> - a frozen image encoder and learned rather than pretrained word embeddings

**Contributions slide; each person says their own line:**
> **Jeson:** I set up the shared environment and repository, built the image-only models for Parts A and B and the class-weighted loss, and did the environmental logging and analysis.
>
> **Ashraya:** I built the majority baseline, the text models, the shared training, metrics and aggregation code, and the C1 masks and evaluation harness.
>
> **Ted:** I built the fusion models for Parts A and B, the reproducibility tooling and report figures, and integrated the final code.
>
> **Eric:** I built and ran the C1 missing-modality models, the dropout-rate search and the final C1 experiments.

## Recording checklist

- **Timing:** do a timed read-through; cut words, not content, if it runs past 9:30.
- **Slides:** show figures from `figures/report/`, not raw tables.
- **⚠ lines:** update them after Eric's search and probe.
- **Contributions:** keep them consistent with `docs/team_plan.md`.
