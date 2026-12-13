"""Rebuild report figures from committed metrics/predictions; no model execution.

    python -m src.report_figures

Exports vector PDF, 450 dpi PNG, source-data CSV and a provenance manifest.
Error bars are sample SD over the three recorded seeds, never confidence intervals.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

NAMES = {"majority": "Majority", "image_only": "Image only", "textcnn": "TextCNN",
         "bilstm": "BiLSTM", "fusion_textcnn": "Fusion (TextCNN)",
         "fusion_bilstm": "Fusion (BiLSTM)", "fusion": "Simple fusion",
         "fusion_moddrop": "Modality dropout", "fusion_moddrop_noind": "Without indicators"}
ORDER_A = ["majority", "image_only", "textcnn", "bilstm", "fusion_textcnn", "fusion_bilstm"]
ORDER_B = ["image_only", "textcnn", "bilstm", "fusion_textcnn", "fusion_bilstm"]
CLASSES = config.LABELS["humanitarian"]
SHORT_CLASSES = ["Affected\nindividuals", "Infrastructure\ndamage", "Rescue /\ndonation", "Other relevant\ninformation", "Not\nhumanitarian"]
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#0072B2", "#D55E00", "#009E73", "#8B5A9F", "#707070"
COLORS = dict(zip(ORDER_A, [GRAY, GREEN, BLUE, "#56B4E9", ORANGE, PURPLE]))
CONDITIONS = ["complete", "image25", "image50", "text25", "text50"]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6,
                         "savefig.facecolor": "white"})


def panel(ax, letter, title):
    ax.set_title(title, loc="left", pad=10)
    ax.text(-0.10, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=11)


class Report:
    def __init__(self, results: Path, figures: Path, sources: Path):
        self.results, self.figures, self.sources = results, figures, sources
        self.inputs, self.manifest = {}, []
        self.figures.mkdir(parents=True, exist_ok=True)
        self.sources.mkdir(parents=True, exist_ok=True)

    def read_json(self, path):
        self.inputs[path.relative_to(config.ROOT).as_posix() if path.is_relative_to(config.ROOT) else str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())

    def read_predictions(self, path):
        self.inputs[path.relative_to(config.ROOT).as_posix() if path.is_relative_to(config.ROOT) else str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path, dtype=str, keep_default_na=False)

    def runs(self, part, task, model):
        base = self.results / part / task / model
        files = sorted(base.glob("seed*/metrics.json")) if model != "majority" else [base / "metrics.json"]
        runs = [self.read_json(p) for p in files]
        if model != "majority" and sorted(r["seed"] for r in runs) != [0, 1, 2]:
            raise ValueError(f"{part}/{model}: expected exactly seeds 0, 1, 2")
        return runs

    def save(self, name, fig, rows, caption):
        csv = self.sources / f"{name}.csv"
        pd.DataFrame(rows).to_csv(csv, index=False, float_format="%.10g")
        for ext in ("pdf", "png"):
            metadata = {"Creator": "Team4 CrisisMMD", "CreationDate": None, "ModDate": None} if ext == "pdf" else None
            fig.savefig(self.figures / f"{name}.{ext}", dpi=450, bbox_inches="tight", pad_inches=0.04, metadata=metadata)
        plt.close(fig)
        self.manifest.append({"figure": name, "caption": caption,
                              "source_data": csv.relative_to(config.ROOT).as_posix() if csv.is_relative_to(config.ROOT) else str(csv),
                              "inputs_sha256": dict(sorted(self.inputs.items())),
                              "outputs": {ext: hashlib.sha256((self.figures / f"{name}.{ext}").read_bytes()).hexdigest()
                                          for ext in ("pdf", "png")}})
        self.inputs = {}

    def part_a(self):
        rows = []
        fig, axes = plt.subplots(1, 2, figsize=(7.20, 3.30), sharey=True, layout="constrained")
        # Literature accuracy is kept distinct: Ofli et al. use pretrained text vectors and VGG16.
        literature = {"textcnn": 0.808, "image_only": 0.833, "fusion_textcnn": 0.844}
        for y, model in enumerate(ORDER_A):
            runs = self.runs("A", "informative", model)
            for metric, ax in zip(("macro_f1", "accuracy"), axes):
                values = np.array([r["test"][metric] for r in runs])
                sd = values.std(ddof=1) if len(values) == 3 else 0
                ax.scatter(values, y + np.linspace(-0.10, 0.10, len(values)), s=12, color=COLORS[model], alpha=0.45, zorder=3)
                ax.errorbar(values.mean(), y, xerr=sd, fmt="o", ms=4.5, color=COLORS[model], capsize=3, zorder=4)
                for run, value in zip(runs, values):
                    rows.append({"model": model, "seed": run.get("seed"), "metric": metric,
                                 "value": value, "source": "coursework test"})
                if metric == "accuracy" and model in literature:
                    ax.plot(literature[model], y + 0.22, marker="D", mfc="white", mec=GRAY, ms=4, ls="none")
                    rows.append({"model": model, "seed": None, "metric": metric, "value": literature[model],
                                 "source": "Ofli et al. 2020 (brief; different architectures)"})
        for ax, label, letter in zip(axes, ("Macro-F1", "Accuracy"), ("a", "b")):
            ax.set(xlim=(0.35, 0.92), xlabel=f"Test {label.lower()}", yticks=range(len(ORDER_A)),
                   yticklabels=[NAMES[m] for m in ORDER_A])
            panel(ax, letter, label)
            ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        axes[0].invert_yaxis()
        axes[1].plot([], [], "D", mfc="white", mec=GRAY, ms=4, label="Published accuracy (different models)")
        axes[1].legend(loc="lower left", bbox_to_anchor=(-0.05, -0.29), frameon=False)
        self.save("01_part_a_comparison", fig, rows,
                  "Part A test performance on 1,534 official examples. Solid dots and error bars show mean ± sample SD over seeds 0/1/2; small dots show individual seeds. Majority is deterministic (one result). Hollow diamonds show accuracy values quoted in the brief from Ofli et al. (2020); that work uses pretrained text vectors and VGG16, whereas this project uses learned embeddings and frozen ResNet18 features. Literature values are not macro-F1 and are not a controlled architecture comparison.")

    def part_b(self):
        rows, deltas = [], []
        fig, axes = plt.subplots(1, 2, figsize=(7.20, 3.75), gridspec_kw={"width_ratios": [1, 1.55]}, layout="constrained")
        ax, heat = axes
        for y, model in enumerate(ORDER_B):
            ce, weighted = self.runs("B", "humanitarian", model), self.runs("B", "humanitarian", model + "_weighted")
            ce = sorted(ce, key=lambda r: r["seed"]); weighted = sorted(weighted, key=lambda r: r["seed"])
            for metric, offset, color, marker in (("macro_f1", -0.12, BLUE, "o"), ("accuracy", 0.12, ORANGE, "s")):
                changes = np.array([b["test"][metric] - a["test"][metric] for a, b in zip(ce, weighted)])
                ax.errorbar(changes.mean(), y + offset, xerr=changes.std(ddof=1), color=color, fmt=marker, ms=4, capsize=2,
                            label={"macro_f1": "Macro-F1", "accuracy": "Accuracy"}[metric] if y == 0 else None)
                for seed, value in enumerate(changes):
                    rows.append({"model": model, "seed": seed, "metric": metric, "weighted_minus_ce": value})
            class_changes = []
            for label in CLASSES:
                values = [b["test"]["per_class"][label]["f1"] - a["test"]["per_class"][label]["f1"] for a, b in zip(ce, weighted)]
                class_changes.append(np.mean(values))
                for seed, value in enumerate(values):
                    rows.append({"model": model, "seed": seed, "metric": f"f1_{label}", "weighted_minus_ce": value})
            deltas.append(class_changes)
        ax.axvline(0, color=GRAY, lw=0.7)
        ax.set(yticks=range(5), yticklabels=[NAMES[m] for m in ORDER_B], xlabel="Weighted − ordinary CE", xlim=(-0.06, 0.09))
        ax.invert_yaxis(); ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.legend(loc="lower left", bbox_to_anchor=(-0.1, -0.35), frameon=False)
        panel(ax, "a", "Overall trade-off")
        bound = max(0.01, np.max(np.abs(deltas)))
        im = heat.imshow(deltas, cmap="BrBG", norm=TwoSlopeNorm(0, -bound, bound), aspect="auto")
        for i in range(5):
            for j in range(5):
                v = deltas[i][j]
                heat.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=7,
                          color="white" if abs(v) > bound * 0.6 else "#202020")
        heat.set(xticks=range(5), xticklabels=SHORT_CLASSES, yticks=range(5), yticklabels=[])
        heat.tick_params(axis="x", length=0, labelsize=6.5)
        panel(heat, "b", "Change in per-class F1")
        fig.colorbar(im, ax=heat, location="bottom", shrink=0.65, pad=0.08, label="Mean weighted − ordinary CE")
        self.save("02_part_b_weighting", fig, rows,
                  "Part B class weighting compared with ordinary cross-entropy on the same architecture and budget. Panel a shows seed-paired differences (weighted minus CE), mean ± sample SD across three seeds, for test macro-F1 and accuracy. Panel b shows mean differences in class F1. Seeds pair the random-seed labels, not identical learned checkpoints. Positive values favour weighting; a gain in macro-F1 can coexist with a loss in accuracy or a common-class score. Test n=955; affected_individuals has only nine examples.")

    def rare_class(self):
        rows = []
        fig, axes = plt.subplots(1, 2, figsize=(7.20, 3.20), gridspec_kw={"width_ratios": [1, 1.5]}, layout="constrained")
        sample = self.runs("B", "humanitarian", "fusion_textcnn")[0]
        supports = [sample["test"]["per_class"][c]["support"] for c in CLASSES]
        axes[0].barh(range(5), supports, color=[ORANGE] + ["#c7c7c7"] * 4, height=0.6)
        for i, n in enumerate(supports):
            axes[0].text(n + 12, i, str(n), va="center", fontsize=7)
            rows.append({"kind": "test_support", "class": CLASSES[i], "count": n})
        axes[0].set(yticks=range(5), yticklabels=[s.replace("\n", " ") for s in SHORT_CLASSES], xlim=(0, 590), xlabel="Test examples")
        axes[0].invert_yaxis(); panel(axes[0], "a", "Class support")
        ax = axes[1]
        for i, model in enumerate(ORDER_B):
            ordinary = sorted(self.runs("B", "humanitarian", model), key=lambda r: r["seed"])
            weighted = sorted(self.runs("B", "humanitarian", model + "_weighted"), key=lambda r: r["seed"])
            for seed, (a, b) in enumerate(zip(ordinary, weighted)):
                x = i + (seed - 1) * 0.16
                ca, cb = [r["test"]["per_class"]["affected_individuals"]["correct"] for r in (a, b)]
                ax.plot([x - 0.035, x + 0.035], [ca, cb], color="#b0b0b0", lw=0.7)
                ax.scatter(x - 0.035, ca, color=BLUE, marker="o", s=19, zorder=3)
                ax.scatter(x + 0.035, cb, color=ORANGE, marker="s", s=19, zorder=3)
                for loss, count in (("ce", ca), ("weighted", cb)):
                    rows.append({"kind": "correct", "model": model, "seed": seed, "loss": loss, "count": count, "support": 9})
        ax.scatter([], [], color=BLUE, marker="o", s=19, label="Ordinary CE")
        ax.scatter([], [], color=ORANGE, marker="s", s=19, label="Weighted CE")
        ax.set(xticks=range(5), xticklabels=["Image", "TextCNN", "BiLSTM", "Fusion\nTextCNN", "Fusion\nBiLSTM"],
               yticks=range(10), ylim=(-0.5, 9.5), ylabel="Affected individuals correctly classified / 9")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6); panel(ax, "b", "Rare-class outcomes by seed")
        ax.legend(loc="upper center", frameon=False, ncol=2)
        self.save("03_part_b_rare_class", fig, rows,
                  "Part B test imbalance and affected_individuals outcomes. Panel a gives exact class supports. Panel b retains each seed's integer number correct out of the same nine rare-class examples; three horizontal offsets within each architecture denote seeds 0/1/2, and lines connect that seed's CE/weighted results. The dots are three runs, not 27 independent examples. Small counts and seed variation limit conclusions about rare-class improvements.")

    def complementarity(self):
        groups = ["Both correct", "Text only\ncorrect", "Image only\ncorrect", "Neither correct"]
        rows, means, counts = [], [], []
        for encoder in ("textcnn", "bilstm"):
            records = []
            for seed in (0, 1, 2):
                base = self.results / "A" / "informative"
                text = self.read_predictions(base / encoder / f"seed{seed}" / "predictions_test.csv")
                image = self.read_predictions(base / "image_only" / f"seed{seed}" / "predictions_test.csv")
                fusion = self.read_predictions(base / f"fusion_{encoder}" / f"seed{seed}" / "predictions_test.csv")
                for other in (image, fusion):
                    if not text[["image_id", "tweet_id", "label"]].equals(other[["image_id", "tweet_id", "label"]]):
                        raise ValueError("Complementarity predictions have different examples/order")
                tc, ic, fc = [(d["pred"] == d["label"]).to_numpy() for d in (text, image, fusion)]
                membership = [tc & ic, tc & ~ic, ~tc & ic, ~tc & ~ic]
                for group, selected in enumerate(membership):
                    n = int(selected.sum())
                    if not n: raise ValueError("Cannot estimate an empty complementarity subgroup")
                    row = {"encoder": encoder, "seed": seed, "group": groups[group].replace("\n", " "),
                           "n": n, "fusion_correct": int(fc[selected].sum()), "fusion_accuracy": float(fc[selected].mean())}
                    rows.append(row); records.append(row)
            frame = pd.DataFrame(records)
            means.append([frame[frame.group == g.replace("\n", " ")].fusion_accuracy.mean() for g in groups])
            counts.append([frame[frame.group == g.replace("\n", " ")].n.mean() for g in groups])
        fig, ax = plt.subplots(figsize=(7.20, 2.65), layout="constrained")
        im = ax.imshow(means, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for i in range(2):
            for j in range(4):
                ax.text(j, i, f"{means[i][j]:.1%}\nmean n={counts[i][j]:.1f}", ha="center", va="center",
                        color="white" if means[i][j] > 0.6 else "#202020", fontsize=8)
        ax.set(xticks=range(4), xticklabels=groups, yticks=range(2), yticklabels=["Fusion (TextCNN)", "Fusion (BiLSTM)"])
        panel(ax, "a", "Fusion accuracy conditional on unimodal correctness")
        fig.colorbar(im, ax=ax, shrink=0.8, label="Mean conditional accuracy")
        self.save("04_part_a_complementarity", fig, rows,
                  "Part A fusion complementarity on the official test set. For each seed, examples are grouped by the correctness of its text-only and image-only predictions; the corresponding fusion run is then scored within each group. Cells give the mean of three conditional accuracies and the mean group size per seed. Membership can change between seeds and the same test examples recur, so these values are descriptive, not independent repeated samples. All prediction files are matched by string tweet/image IDs and labels. This quantitative view complements, but does not replace, the six required qualitative examples.")

    def robustness(self):
        rows = []
        fig, axes = plt.subplots(1, 2, figsize=(7.20, 3.0), sharey=True, layout="constrained")
        models = ["fusion", "fusion_moddrop", "fusion_moddrop_noind"]
        for model, color, marker in zip(models, (BLUE, ORANGE, GREEN), ("o", "s", "^")):
            runs = self.runs("C", "informative", model)
            for ax, modality in zip(axes, ("image", "text")):
                cs = ["complete", f"{modality}25", f"{modality}50"]
                values = np.array([[r["test"][c]["macro_f1"] for c in cs] for r in runs])
                ax.errorbar([0, 25, 50], values.mean(0), yerr=values.std(0, ddof=1), color=color, marker=marker,
                            ms=4, lw=1.2, capsize=3, label=NAMES[model])
            for r in runs:
                for c in CONDITIONS:
                    rows.append({"model": model, "seed": r["seed"], "condition": c,
                                 "test_macro_f1": r["test"][c]["macro_f1"], "mask_sha256": r["mask_sha256"]})
        if len({r["mask_sha256"] for r in rows}) != 1: raise ValueError("C1 masks differ")
        for ax, letter, title in zip(axes, ("a", "b"), ("Images missing", "Text missing")):
            panel(ax, letter, title); ax.set(xticks=[0, 25, 50], xlim=(-4, 54), xlabel="Examples with modality missing (%)", ylim=(0.78, 0.89))
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        axes[0].set_ylabel("Test macro-F1")
        axes[1].legend(loc="lower left", frameon=False, fontsize=6.5)
        self.save("05_c1_robustness", fig, rows,
                  "C1 test macro-F1 under complete inputs and fixed 25%/50% missing-image or missing-text conditions. Error bars are mean ± sample SD across seeds 0/1/2. All variants share the same official examples and committed masks; missing encoder representations are zeroed. Modality dropout p=0.50 was selected on validation conditions only. Dropout improves the mean at image50 but lowers it at text50; the ablation is not consistently worse. Three seeds and one fixed mask per condition do not establish statistical significance or general robustness.")

    def confusion(self):
        rows = []
        fig, axes = plt.subplots(1, 2, figsize=(7.20, 3.65), sharey=True, layout="constrained")
        for ax, model, letter, title in zip(axes, ("fusion_textcnn", "fusion_textcnn_weighted"), ("a", "b"), ("Ordinary CE", "Weighted CE")):
            runs = self.runs("B", "humanitarian", model)
            median = sorted(r["val_macro_f1"] for r in runs)[1]
            chosen = min((r for r in runs if r["val_macro_f1"] == median), key=lambda r: r["seed"])
            cm = np.asarray(chosen["test"]["confusion_matrix"])
            normalized = cm / cm.sum(1, keepdims=True)
            im = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, f"{cm[i,j]}\n{normalized[i,j]:.0%}", ha="center", va="center", fontsize=6,
                            color="white" if normalized[i,j] > 0.6 else "#202020")
                    rows.append({"model": model, "seed": chosen["seed"], "true_class": CLASSES[i],
                                 "predicted_class": CLASSES[j], "count": int(cm[i,j]), "row_fraction": normalized[i,j]})
            ax.set(xticks=range(5), xticklabels=["Affected", "Damage", "Rescue", "Other", "Not hum."],
                   yticks=range(5), yticklabels=["Affected (n=9)", "Damage (n=81)", "Rescue (n=126)", "Other (n=235)", "Not hum. (n=504)"], xlabel="Predicted class")
            ax.tick_params(axis="x", rotation=45)
            panel(ax, letter, f"{title} (seed {chosen['seed']})")
        axes[0].set_ylabel("True class")
        fig.colorbar(im, ax=axes, shrink=0.7, label="Fraction within true class")
        self.save("06_part_b_confusion", fig, rows,
                  "Part B TextCNN fusion confusion matrices, ordinary and weighted CE. Each loss uses the run with median validation macro-F1 (ties: lowest seed), selected without test scores. Both panels use the same true/predicted class order and colour scale. Colour and percentages are row-normalized to reveal recall; integer annotations retain the actual counts, particularly for the nine affected_individuals examples. The representative runs illustrate errors and are not substitutes for the three-seed aggregate.")

    def published_accuracy(self):
        rows = []
        fig, axes = plt.subplots(1, 2, figsize=(7.20, 2.45), sharey=True, layout="constrained")
        models = ["textcnn", "image_only", "fusion_textcnn"]
        for ax, part, task, published, letter in zip(axes, ("A", "B"), ("informative", "humanitarian"),
                                                    ([0.808, 0.833, 0.844], [0.704, 0.768, 0.784]), ("a", "b")):
            for i, (model, reference) in enumerate(zip(models, published)):
                runs = self.runs(part, task, model)
                values = np.array([r["test"]["accuracy"] for r in runs])
                ax.errorbar(values.mean(), i - 0.10, xerr=values.std(ddof=1), fmt="o", color=BLUE, ms=4,
                            capsize=3, label="This project (ordinary CE)" if i == 0 else None)
                ax.plot(reference, i + 0.15, "D", mfc="white", mec=GRAY, ms=4,
                        label="Ofli et al. (2020)" if i == 0 else None)
                for run, value in zip(runs, values):
                    rows.append({"part": part, "model_family": model, "seed": run["seed"],
                                 "accuracy": value, "source": "coursework, ordinary CE"})
                rows.append({"part": part, "model_family": model, "seed": None, "accuracy": reference,
                             "source": "Ofli et al. 2020, brief reference values"})
            ax.set(yticks=range(3), yticklabels=["Text CNN", "Image", "Text + image"],
                   xlabel="Test accuracy", xlim=(0.65, 0.92), ylim=(2.5, -0.5))
            ax.grid(axis="x", color="#e6e6e6", lw=0.6)
            panel(ax, letter, f"Part {part}: {'binary' if part == 'A' else 'five classes'}")
        axes[1].legend(loc="lower left", bbox_to_anchor=(-0.08, -0.43), frameon=False)
        self.save("07_published_accuracy", fig, rows,
                  "Accuracy comparison requested by the brief for Parts A and B. Filled circles show this project's ordinary-CE TextCNN, image-only and TextCNN-fusion test accuracies (mean ± sample SD, three seeds). Hollow diamonds are the brief's published reference values from Ofli et al. (2020). The published models use pretrained word vectors and VGG16; ours use learned embeddings and a frozen ResNet18 cache. These are literature context, not matched architectures, additional seeds, or proof that one architectural change caused a difference. Macro-F1 is reported separately.")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    p.add_argument("--figures-dir", type=Path, default=config.FIGURES_DIR / "report")
    p.add_argument("--source-dir", type=Path, default=config.RESULTS_DIR / "report")
    args = p.parse_args()
    style()
    report = Report(args.results_dir, args.figures_dir, args.source_dir)
    for method in (report.part_a, report.part_b, report.rare_class, report.complementarity, report.robustness, report.confusion, report.published_accuracy):
        method()
    (args.source_dir / "figure_manifest.json").write_text(json.dumps({"schema_version": 1,
        "command": "python -m src.report_figures", "statistics": "mean ± sample SD over seeds 0, 1, 2",
        "figures": report.manifest}, indent=2), encoding="utf-8")
    captions = "# Report figure captions\n\nGenerated by `python -m src.report_figures`.\n\n"
    for entry in report.manifest:
        captions += f"## {entry['figure']}\n\n{entry['caption']}\n\n"
    (args.source_dir / "captions.md").write_text(captions.rstrip() + "\n", encoding="utf-8")
    print(f"Created {len(report.manifest)} figures: PDF + PNG; source CSVs and hashes in {args.source_dir}")


if __name__ == "__main__":
    main()
