# CrisisMMD video script

**Target duration:** 9:45, within the 8–10 minute window. Treat the timings as recording targets and rehearse once with pauses and speaker changes. The video uses the 25 numbered static screens. The quoted paragraphs are the English narration. Speaker names, timings and screen numbers are recording cues.

Results come from the final one-device runs. Reported means and standard deviations use seeds 0, 1 and 2. See [the paired bootstrap results](../results/stats/bootstrap_tests.csv) for confidence intervals.

| # | Section | Speaker | Time | Screens |
|---|---|---|---|---|
| 1 | Introduction | Jeson | 0:00–0:20 | 01 |
| 2 | Data and model design | Ashraya | 0:20–1:10 | 02–03 |
| 3 | Part A: informativeness | Jeson, then Ted | 1:10–3:05 | 04–08 |
| 4 | Part B: humanitarian classification | Ashraya, Ted, Ashraya, Ted | 3:05–5:45 | 09–15 |
| 5 | Part C1: missing modalities | Eric | 5:45–7:40 | 16–20 |
| 6 | Environmental impact | Jeson | 7:40–8:30 | 21–22 |
| 7 | Reproducibility, limitations and contributions | Ted, then all | 8:30–9:45 | 23–25 |

## 1. Introduction (Jeson, 20 s)

> A disaster post can convey different information through its text and image. In this example, the image shows boxes on a vehicle, and the text explains that food is being delivered. We use CrisisMMD to study when these two sources help a classifier and what happens when one is missing.

**Visual:** Screen 01 shows the aid-delivery photograph.

## 2. Data and model design (Ashraya, 50 s)

> Part A asks whether a post is informative. Part B assigns it to one of five humanitarian categories. For each task, every model uses the same official splits. We train on the training set, use validation to select checkpoints and settings, and report the final comparison on the test set.
>
> The image models reuse features from a frozen ResNet18. For text, we compare a TextCNN with a BiLSTM. The fusion models concatenate the text and projected image vectors before passing them to a small classifier. We use the same training budget for the learned models and run each configuration with three seeds.

**Visual:** Screens 02–03 show the official splits and shared architecture.

## 3. Part A: informativeness (Jeson, then Ted, 1 min 55 s)

**Jeson · Screen 04 · 1:10–1:35 (25 s)**
> The majority baseline scores 0.402 macro-F1, and the text models reach about 0.79. The image-only model reaches 0.804. Combining text and image raises the score to about 0.86 with either text encoder, suggesting that the two inputs contribute complementary information.

**Ted · Screens 05–08 · 1:35–3:05 (90 s)**
> TextCNN fusion gains 5.2 macro-F1 points over image-only, with a 95 percent interval of 3.5 to 7.0 points. Switching to BiLSTM adds only 0.3 points, and the interval includes zero. The BiLSTM variant also uses 47 percent more energy per run on the same laptop.
>
> In one seed, exactly one of the two single models is correct on 385 test pairs. Fusion gets most of those pairs right. It also recovers eight examples that both single models miss.
>
> Two examples from the BiLSTM fusion model show both sides. For the earthquake event page, fusion matches the dataset label while both single models classify the post as informative. For the story about birds displaced by wildfire smoke, the two single models are correct and fusion misses it.
>
> Our ordinary fusion reaches 87.6 percent accuracy in Part A and 81.5 percent in Part B. The published comparison provides context because it uses different encoders and preprocessing.

**Visual:** Scores and energy costs, overlap of correct predictions, two Part A cases, and published accuracy.

## 4. Part B: humanitarian classification (Ashraya and Ted, 2 min 40 s)

**Ashraya · Screen 09 · 3:05–3:25 (20 s)**
> Part B has just nine test examples of affected individuals. The training data is also imbalanced, so we use class-weighted cross-entropy to give rarer classes more influence. Within each model family, we compare it with ordinary cross-entropy using the same architecture, training budget and seeds.

**Ted · Screens 10–12 · 3:25–4:35 (70 s)**
> TextCNN fusion gains the most from weighting. Its mean macro-F1 rises from 0.633 to 0.740. Both fusion models improve, with paired confidence intervals above zero. The effect varies by model. Text-only TextCNN falls slightly, from 0.574 to 0.569.
>
> TextCNN fusion improves in all three runs, but by different amounts. Its standard deviation increases from 0.006 to 0.026. The biggest class-level gain is for affected individuals, with smaller gains for damage and rescue. Weighted image-only also improves on the rare class but loses F1 on the largest class.

**Ashraya · Screens 13–14 · 4:35–5:20 (45 s)**
> Ordinary TextCNN fusion gets none of the nine affected-individual examples right in any run. With weighting, the counts rise to four, four and five, or 4.3 on average. Weighted image-only averages 7.7, with more false positives and lower overall accuracy than ordinary image-only. With only nine examples, one prediction moves recall by about eleven percentage points.
>
> The confusion matrices show where the errors go. Before weighting, most affected-individual examples are classified as rescue or not humanitarian. After weighting, TextCNN fusion assigns nearly half of them to the correct class.

**Ted · Screen 15 · 5:20–5:45 (25 s)**
> The FIU notice is one case where weighting changes the decision in the wrong direction. The post says the university is not a donation drop-off site, and the image shows the campus. At seed zero, both weighted single models and ordinary fusion classify it correctly. Weighted fusion assigns 92 percent probability to rescue or donation. The donation wording may contribute to that error.

**Visual:** Class counts, weighting by model, seed spread, per-class F1, rare-class counts, confusion matrices and the FIU notice.

## 5. Part C1: missing modalities (Eric, 1 min 55 s)

> For the extension, we compare simple fusion, fusion with modality dropout, and dropout without availability indicators. We test complete inputs and cases where 25 or 50 percent of the images or text are missing. All models use the same fixed masks, and we set missing representations to zero after encoding.
>
> We compare four dropout rates on validation. A rate of 0.5 gives the best average across the five conditions. During training, dropout removes either the image or the text on roughly half the examples.
>
> The strongest result is when half the images are missing. Macro-F1 improves from 0.806 to 0.817. For complete inputs the scores are close, and with missing text the dropout model scores slightly lower.
>
> At 50 percent missing images, the estimated gain is about one F1 point and the 95 percent interval runs from 0.03 to 1.99 points. The intervals for complete inputs and missing text include zero. These intervals describe test-set uncertainty for the models we trained.
>
> We also force both availability indicators on while keeping missing features at zero. More than 99.5 percent of predictions stay the same, suggesting that the indicators had little effect in these conditions.

**Visual:** Screens 16–20 show the masks, validation search, test scores, confidence intervals and indicator check.

## 6. Environmental impact (Jeson, 50 s)

> The 140 logged runs account for 48.6 watt-hours and roughly ten grams of carbon dioxide equivalent. The total includes both the original runs and the one-device replication. Four early readings were unusually high. Adjusting them in a sensitivity analysis gives an estimate of about 38 watt-hours.
>
> We computed the image features once and reused them in 90 runs. We estimate that this avoided about 204 watt-hours of repeated encoding. Under the same assumptions about the planned runs and hardware, scaling to ten times the data would use about a quarter of a kilowatt-hour.

**Visual:** Screens 21–22 show the energy breakdown, feature-cache reuse and scaling estimate.

## 7. Reproducibility, limitations and contributions (Ted, then all, 1 min 15 s)

**Ted · Screens 23–24 · 8:30–9:15 (45 s)**
> The repository contains the configurations, commands and saved predictions behind the results. Our audit covers 55 final records and 182 prediction files. We also verified the hashes and restored all 18 selected checkpoints. The saved predictions can be used to check the metrics and rebuild the figures.
>
> The smaller effects should be read in light of three seeds, nine rare-class examples and one fixed mask per missing-input condition. The clearest results are the benefit of combining modalities in Part A and the gain from weighting TextCNN fusion in Part B.

**Jeson · Screen 25 · 9:15–9:22 (7 s)**
> I set up shared resources, built the image-only models and weighted loss, and analysed environmental impact.

**Ashraya · Screen 25 · 9:22–9:29 (7 s)**
> I built the baselines, text models, shared training and metrics, and the C1 masks and evaluation.

**Ted · Screen 25 · 9:29–9:38 (9 s)**
> I built the fusion models for Parts A and B, prepared the reproducibility tools and figures, and integrated the code.

**Eric · Screen 25 · 9:38–9:45 (7 s)**
> I built the missing-modality models, tuned the dropout rate, and reran all final experiments on one laptop.
