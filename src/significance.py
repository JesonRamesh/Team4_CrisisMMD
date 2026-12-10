"""Paired bootstrap tests on the saved test predictions (no training, no tracker rows).

For each comparison, the test examples are resampled with replacement and both models are scored on the same
resample for every seed. The statistic is the seed-averaged macro-F1 difference (model B minus model A), so the
interval reflects test-set sampling uncertainty for the three trained runs we have. It does not cover the
variation from training more seeds; the per-seed differences are reported next to it for that.

    python -m src.significance
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config

N_BOOT = 5000
BOOT_SEED = 2026
OUT = config.RESULTS_DIR / "stats" / "bootstrap_tests.csv"

# (question, part, task, model A (reference), model B, prediction file suffix)
COMPARISONS = [
    ("A: fusion vs best unimodal", "A", "informative", "image_only", "fusion_textcnn", ""),
    ("A: fusion vs text-only", "A", "informative", "textcnn", "fusion_textcnn", ""),
    ("A: image-only vs text-only", "A", "informative", "textcnn", "image_only", ""),
    ("A: encoder swap in fusion", "A", "informative", "fusion_textcnn", "fusion_bilstm", ""),
    *[(f"B: weighted vs CE ({m})", "B", "humanitarian", m, f"{m}_weighted", "")
      for m in ["textcnn", "bilstm", "image_only", "fusion_textcnn", "fusion_bilstm"]],
    *[(f"C: dropout vs baseline ({c})", "C", "informative", "fusion", "fusion_moddrop", f"_{c}")
      for c in ["complete", "image25", "image50", "text25", "text50"]],
    *[(f"C: no indicators vs dropout ({c})", "C", "informative", "fusion_moddrop", "fusion_moddrop_noind", f"_{c}")
      for c in ["complete", "image25", "image50", "text25", "text50"]],
]


def load(part, task, model, seed, suffix):
    path = config.RESULTS_DIR / part / task / model / f"seed{seed}" / f"predictions_test{suffix}.csv"
    df = pd.read_csv(path, dtype={"tweet_id": str, "image_id": str})
    return df


def macro_f1(weights, codes, num_classes):
    """Macro-F1 for every bootstrap row at once. weights: [B, n] resample counts, codes: true * C + pred."""
    onehot = np.zeros((len(codes), num_classes * num_classes))
    onehot[np.arange(len(codes)), codes] = 1
    cm = (weights @ onehot).reshape(-1, num_classes, num_classes)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    denom = cm.sum(axis=1) + cm.sum(axis=2)  # (tp + fn) + (tp + fp)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1.mean(axis=1)


def main():
    rng = np.random.default_rng(BOOT_SEED)
    weights, rows = {}, []
    for question, part, task, model_a, model_b, suffix in COMPARISONS:
        labels = config.LABELS[task]
        index = {name: i for i, name in enumerate(labels)}
        k = len(labels)
        diffs, boot = [], []
        for seed in config.SEEDS:
            a, b = load(part, task, model_a, seed, suffix), load(part, task, model_b, seed, suffix)
            if not (a.image_id.equals(b.image_id) and a.label.equals(b.label)):
                raise ValueError(f"{question}: prediction files are not aligned for seed {seed}")
            n = len(a)
            if (part, task) not in weights:  # one set of resamples per test set, shared by all comparisons
                draws = rng.integers(0, n, size=(N_BOOT, n))
                weights[(part, task)] = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(float)
            w = weights[(part, task)]
            true = a.label.map(index).to_numpy()
            codes_a = true * k + a.pred.map(index).to_numpy()
            codes_b = true * k + b.pred.map(index).to_numpy()
            ones = np.ones((1, n))
            diffs.append(macro_f1(ones, codes_b, k)[0] - macro_f1(ones, codes_a, k)[0])
            boot.append(macro_f1(w, codes_b, k) - macro_f1(w, codes_a, k))
        boot = np.mean(boot, axis=0)
        observed = float(np.mean(diffs))
        low, high = np.percentile(boot, [2.5, 97.5])
        p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
        rows.append({
            "comparison": question, "part": part, "model_a": model_a, "model_b": model_b,
            "condition": suffix.lstrip("_") or "test",
            "delta_macro_f1": observed, "ci95_low": low, "ci95_high": high, "p_two_sided": p,
            "ci_excludes_zero": bool(low > 0 or high < 0),
            "seeds_b_better": int(sum(d > 0 for d in diffs)),
            "delta_seed0": diffs[0], "delta_seed1": diffs[1], "delta_seed2": diffs[2],
        })
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 160, "display.max_colwidth", 40):
        print(out[["comparison", "delta_macro_f1", "ci95_low", "ci95_high", "p_two_sided", "seeds_b_better"]]
              .round(4).to_string(index=False))
    print(f"\n{N_BOOT} paired resamples (seed {BOOT_SEED}) -> {Path(OUT).relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
