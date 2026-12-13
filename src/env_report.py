"""Environmental impact summary for the report, built from env_tracker.csv.

    python -m src.env_report
    python -m src.env_report --ci-range 150 300   # optional carbon-intensity sensitivity (gCO2e/kWh)

Writes results/env/ (stage_summary.csv, model_summary.csv, round_comparison.csv, scaling.csv, runs.csv,
summary.json) and figures/env_*.png. Reads only logged data, so it adds no tracker rows. Re-run after new runs.

Two rounds of final runs are in the ledger: the first (`-final-01`, five machines) is superseded by a planned
one-device replication (`-final-02`, RTX 4060 laptop) that produced the reported results. Both stay inside the
reporting boundary. Per-model results use the reported round; scaled scenarios model one planned round.
"""

import argparse
import json
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src import config  # noqa: E402
from src.env_logger import meta_path_for  # noqa: E402

OUT_DIR = config.RESULTS_DIR / "env"
STAGES = ["Development", "Final training", "Evaluation", "Part C extension", "Artefact production"]
BASELINES = {"A": "majority", "B": "image_only", "C": "fusion"}  # reference model for marginal carbon cost
SCALES = (1, 10, 100)
SEARCH_RATIO = 2  # illustrative wider search (configurations x2) for the experiment-dependent scenario
UNLOGGED_ANALYSIS = OUT_DIR / "unlogged_analysis.csv"  # measured once, outside the ledger (see that file)
CACHE_IMAGES = 18082
RERUN_REASONS = {"A-inf-textcnn-s0-dbg-02": "planned determinism check (same code, seed and GPU as -dbg-01)"}

VIOLET, PEACH, LIGHT, DARKER, GRAY, COBALT, CYAN, MAUVE = (
    "#403BE3", "#D292FF", "#CBCBF3", "#B6B2EF", "#9B9B9B", "#3341A4", "#2B9CE8", "#C16DA9")
PART_COLORS = {"A": VIOLET, "B": PEACH, "C": CYAN, "shared": GRAY}


def short_device(device: str) -> str:
    gpu = re.search(r"GeForce (RTX \d+)( Laptop)?", device)
    if gpu:
        return f"{gpu.group(1)}{' Laptop' if gpu.group(2) else ''} GPU"
    if "Apple" in device:
        return re.search(r"(Apple M\d[\w ]*?) x", device).group(1) + " CPU"
    if "AuthenticAMD" in device:
        return "AMD CPU"
    if "GenuineIntel" in device:
        return "Intel CPU"
    return device.split("|")[0].strip()


def stage(row) -> str:
    if str(row.cache_checkpoint_used).startswith("evaluation; "):
        return "Evaluation"
    if row.part == "C":
        return "Part C extension"
    if row.part == "shared":
        return "Artefact production"
    return "Final training" if row.run_type == "final" else "Development"


def energy_method(row, meta: dict) -> str:
    """Logged method if available; older rows are inferred by checking them against the fallback formula."""
    if row.experiment_id in meta:
        return meta[row.experiment_id]["method"]
    ram = re.search(r"(\d+) GB RAM", row.device)
    watts = config.CPU_POWER_W * config.CPU_UTIL + config.RAM_POWER_W_PER_GB * (float(ram.group(1)) if ram else 0)
    implied_runtime = row.energy_kwh * 3.6e6 / (watts * config.PUE)
    if abs(implied_runtime - row.runtime_s) <= 0.051 + 0.01 * row.runtime_s:
        return "estimate (inferred)"
    return "codecarbon (inferred)"


def load_runs(outlier_w: float) -> pd.DataFrame:
    df = pd.read_csv(config.ENV_TRACKER, dtype={"experiment_id": str, "seed": str})
    meta_file = meta_path_for(config.ENV_TRACKER)
    meta = {}
    if meta_file.exists():
        for line in meta_file.read_text().splitlines():
            if line.strip():
                m = json.loads(line)
                meta[m["experiment_id"]] = m
    df["stage"] = df.apply(stage, axis=1)
    df["hardware"] = df.device.map(short_device)
    df["method"] = df.apply(energy_method, axis=1, meta=meta)
    # CodeCarbon's own measured duration where logged, since its window is longer than our runtime
    duration = df.experiment_id.map(lambda i: meta.get(i, {}).get("tracker_duration_s")).astype(float)
    df["implied_power_w"] = df.energy_kwh * 3.6e6 / duration.fillna(df.runtime_s).clip(lower=0.1)
    df["outlier"] = df.implied_power_w > outlier_w

    # sensitivity only: outliers replaced by the median power of the same model on the same hardware
    ok = df[~df.outlier]
    typical = ok.groupby(["model", "hardware"]).implied_power_w.median()
    fallback = ok.groupby("hardware").implied_power_w.median()

    def adjusted(row):
        if not row.outlier:
            return row.energy_kwh
        power = typical.get((row.model, row.hardware), fallback.get(row.hardware, np.nan))
        return row.runtime_s * power / 3.6e6

    df["energy_kwh_adjusted"] = df.apply(adjusted, axis=1)

    # final-run round and the guidance's "reason for rerun" field (derived; the tracker keeps its agreed columns)
    is_final = (df.run_type == "final") & df.part.isin(["A", "B", "C"])
    df["round"] = np.select([is_final & df.experiment_id.str.endswith("-final-01"),
                             is_final & df.experiment_id.str.endswith("-final-02")],
                            ["superseded (five machines)", "reported (one device)"], default="")
    df["rerun_reason"] = df.experiment_id.map(RERUN_REASONS).fillna("")
    df.loc[df["round"].str.startswith("reported"), "rerun_reason"] = (
        "planned replication on one device (hardware control); replaces the -final-01 run")
    df["dataset_fraction"] = 1.0
    feat_debug = (df.part == "shared") & (df.run_type == "debug")
    df.loc[feat_debug, "dataset_fraction"] = df.loc[feat_debug, "examples_processed"] / CACHE_IMAGES
    return df


def stage_table(df: pd.DataFrame) -> pd.DataFrame:
    total = df.energy_kwh.sum()
    rows = []
    for s in STAGES:
        g = df[df.stage == s]
        old = g[g["round"].str.startswith("superseded")]
        new = g[g["round"].str.startswith("reported")]
        if s == "Development":
            note = ", ".join(f"{n} {t}" for t, n in g.run_type.value_counts().items())
        elif s == "Evaluation":
            note = (f"{len(g)} inference-only indicator-probe runs; evaluation inside each training run "
                    "is counted with that run")
        elif s == "Artefact production":
            note = "ResNet18 feature cache (1 debug, 1 final); checkpoint and prediction saving is inside each run"
        elif s == "Final training":
            note = f"{len(old)} superseded first-round runs (five machines) + {len(new)} reported one-device runs"
        else:
            search = g[g.run_type == "exploratory"]
            note = (f"{len(old)} superseded + {len(new)} reported finals, {len(search)} dropout-rate search, "
                    f"{(g.run_type == 'debug').sum()} debug")
        rows.append({"stage": s, "runs": len(g), "runtime_s": g.runtime_s.sum(), "energy_kwh": g.energy_kwh.sum(),
                     "emissions_kgco2e": g.emissions_kgco2e.sum(),
                     "share": g.energy_kwh.sum() / total if total else 0,
                     "superseded_runs": len(old), "superseded_energy_kwh": old.energy_kwh.sum(), "notes": note})
    old = df[df["round"].str.startswith("superseded")]
    rows.append({"stage": "Total", "runs": len(df), "runtime_s": df.runtime_s.sum(), "energy_kwh": total,
                 "emissions_kgco2e": df.emissions_kgco2e.sum(), "share": 1.0, "superseded_runs": len(old),
                 "superseded_energy_kwh": old.energy_kwh.sum(), "notes": ""})
    return pd.DataFrame(rows)


def round_table(df: pd.DataFrame) -> pd.DataFrame:
    """Same model and seeds in both rounds: energy per run on the original machine vs the one device."""
    f = df[df["round"] != ""]
    rows = []
    for (part, task, model), g in f.groupby(["part", "task", "model"]):
        old, new = g[g["round"].str.startswith("superseded")], g[g["round"].str.startswith("reported")]
        if len(old) and len(new):
            rows.append({"part": part, "task": task, "model": model,
                         "first_round_hardware": ", ".join(sorted(old.hardware.unique())),
                         "first_round_kwh_per_run": old.energy_kwh.mean(), "first_round_outliers": int(old.outlier.sum()),
                         "one_device_hardware": ", ".join(sorted(new.hardware.unique())),
                         "one_device_kwh_per_run": new.energy_kwh.mean(),
                         "ratio_first_to_one_device": old.energy_kwh.mean() / new.energy_kwh.mean(),
                         "same_hardware": set(old.hardware) == set(new.hardware)})
    return pd.DataFrame(rows)


def cache_avoided_kwh(df: pd.DataFrame) -> float:
    """Energy the shared feature cache saved: each run that reused it would otherwise re-encode its task's images.

    Uses the measured cache run (energy per image on the same CPU) times the images in that task's three splits.
    """
    from src.data import load_split
    cache = df[(df.part == "shared") & (df.run_type == "final")]
    if cache.empty:
        return float("nan")
    per_image = cache.energy_kwh.sum() / CACHE_IMAGES
    try:
        images = {t: sum(len(load_split(t, s)) for s in config.SPLITS) for t in config.TASKS}
    except FileNotFoundError:  # splits not downloaded on this machine
        return float("nan")
    users = df[df.cache_checkpoint_used.fillna("").str.contains("feature cache")]
    return float(sum(per_image * images[t] for t in users.task))


def unlogged_analysis() -> dict:
    if not UNLOGGED_ANALYSIS.exists():
        return {}
    u = pd.read_csv(UNLOGGED_ANALYSIS)
    return {"scripts": len(u), "runtime_s": float(u.runtime_s.sum()), "energy_kwh": float(u.energy_kwh.sum()),
            "hardware": ", ".join(sorted(u.hardware.unique()))}


def load_f1() -> dict:
    """Read test macro-F1 across seeds, averaging over the five conditions for C1."""
    f1 = {}
    for path in config.RESULTS_DIR.glob("*/*/summary.csv"):
        part, task = path.parent.parent.name, path.parent.name
        s = pd.read_csv(path)
        score_col = "test_macro_f1_mean_conditions_mean" if part == "C" else "test_macro_f1_mean"
        std_col = score_col.removesuffix("_mean") + "_std"
        if score_col in s:
            for _, r in s.iterrows():
                f1[(part, task, r.model)] = (r[score_col], r.get(std_col, np.nan))
    return f1


def reported_final_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Match per-model energy to the run IDs behind the reported F1 scores."""
    ids = set()
    for part, task in (("A", "informative"), ("B", "humanitarian"), ("C", "informative")):
        path = config.RESULTS_DIR / part / task / "runs.csv"
        ids.update(pd.read_csv(path, usecols=["experiment_id"], dtype=str).experiment_id)
    final = df[(df.run_type == "final") & df.experiment_id.isin(ids)]
    if len(final) != len(ids) or set(final.experiment_id) != ids:
        raise ValueError("Reported run IDs must each appear once as a final run in the energy ledger")
    return final


def model_table(final: pd.DataFrame) -> pd.DataFrame:
    f1 = load_f1()
    rows = []
    for (part, task, model), g in final.groupby(["part", "task", "model"]):
        e, c = g.energy_kwh.mean(), g.emissions_kgco2e.mean()
        score, score_std = f1.get((part, task, model), (np.nan, np.nan))
        rows.append({"part": part, "task": task, "model": model, "seeds": len(g),
                     "hardware": ", ".join(sorted(g.hardware.unique())), "outlier_runs": int(g.outlier.sum()),
                     "test_macro_f1": score, "test_macro_f1_std": score_std, "energy_kwh_per_run": e,
                     "energy_kwh_per_run_std": g.energy_kwh.std(ddof=1) if len(g) > 1 else 0.0,
                     "energy_kwh_per_run_adjusted": g.energy_kwh_adjusted.mean(), "emissions_kgco2e_per_run": c,
                     "energy_kwh_total": g.energy_kwh.sum(), "emissions_kgco2e_total": g.emissions_kgco2e.sum(),
                     "f1_per_kwh": score / e, "f1_per_kgco2e": score / c})
    t = pd.DataFrame(rows)

    t["marginal_gco2e_per_f1_point"] = np.nan
    t["interpretation"] = ""
    for (part, task), g in t.groupby(["part", "task"]):
        base = g[g.model == BASELINES.get(part, "")]
        for i, r in g.iterrows():
            notes = []
            if len(base) and r.model != base.iloc[0].model:
                gain = (r.test_macro_f1 - base.iloc[0].test_macro_f1) * 100
                extra = r.emissions_kgco2e_per_run - base.iloc[0].emissions_kgco2e_per_run
                if gain >= 0.5 and extra <= 0:  # a negative ratio would read as a cost
                    notes.append(f"better and cheaper than {base.iloc[0].model}")
                elif gain >= 0.5:  # smaller gains make the ratio meaningless
                    t.loc[i, "marginal_gco2e_per_f1_point"] = extra * 1000 / gain
                else:
                    notes.append(f"no gain of 0.5+ F1 points over {base.iloc[0].model}")
            # dominated = another model in the same task is no more expensive and no worse, and better in one
            better = g[(g.energy_kwh_per_run <= r.energy_kwh_per_run) & (g.test_macro_f1 >= r.test_macro_f1)
                       & ((g.energy_kwh_per_run < r.energy_kwh_per_run) | (g.test_macro_f1 > r.test_macro_f1))]
            if len(better):
                b = better.sort_values("test_macro_f1", ascending=False).iloc[0]
                notes.append(f"environmentally dominated by {b.model}"
                             + (" (different hardware)" if b.hardware != r.hardware else ""))
            else:
                notes.append("not dominated")
            if r.outlier_runs:
                notes.append(f"{r.outlier_runs} outlier run(s) in energy")
            t.loc[i, "interpretation"] = "; ".join(notes)
    return t


def storage_mb() -> dict:
    """Retained artefacts in MB. The feature cache is not in git, so its size is computed from its shape."""
    feats = (config.IMAGE_FEATURES.stat().st_size if config.IMAGE_FEATURES.exists()
             else CACHE_IMAGES * 512 * 4)  # 512-d float32 ResNet18 vector per image
    preds = sum(p.stat().st_size for p in config.RESULTS_DIR.glob("[ABC]/*/*/seed*/predictions_*.csv"))
    manifest = config.ROOT / "configs" / "checkpoints.json"
    ckpts = sum(c.get("bytes", 0) for c in json.loads(manifest.read_text())["checkpoints"]) if manifest.exists() else 0
    masks = sum(p.stat().st_size for p in (config.ROOT / "masks").glob("*.json"))
    return {k: v / 1e6 for k, v in
            {"features": feats, "predictions": preds, "checkpoints": ckpts, "masks": masks}.items()}


def scaling_table(df: pd.DataFrame, fixed_per_run: float, epoch_ratio: float, run_ratio: float,
                  ci_range=None) -> pd.DataFrame:
    """Measured row = the full ledger. Scaled rows start from one planned round (superseded finals removed).

    fixed: per-run startup, not scaled with data (x runs only)
    feature extraction: data-dependent, done once per dataset (x s)
    training: data- and experiment-dependent (x s x H x R)
    storage: features and masks x s; predictions x s x R; checkpoints x R (one median model per configuration)
    """
    ci = config.CARBON_INTENSITY_G_PER_KWH
    store = storage_mb()
    features = df[df.part == "shared"].energy_kwh.sum()
    every = df[df.part.isin(["A", "B", "C"])]
    planned = every[~every["round"].str.startswith("superseded")]

    def row(scenario, s, train, h, r, assumptions):
        fixed = fixed_per_run * len(train) * r
        training = (train.energy_kwh.sum() - fixed_per_run * len(train)) * s * h * r
        e = fixed + features * s + training
        out = {"scenario": scenario, "dataset": f"{s}x", "runs": round(len(train) * r) + 2,
               "fixed_kwh": fixed, "feature_extraction_kwh": features * s, "training_kwh": training,
               "energy_kwh": e, "emissions_kgco2e": e * ci / 1000}
        if ci_range:
            out["emissions_low_kgco2e"], out["emissions_high_kgco2e"] = (e * c / 1000 for c in sorted(ci_range))
        out["storage_mb"] = (store["features"] * s + store["masks"] * s + store["predictions"] * s * r
                             + store["checkpoints"] * r)
        out["assumptions"] = assumptions
        return out

    same = f"epochs x{epoch_ratio:g}, runs x{run_ratio:g}, same hardware (RTX 4060 laptop for finals)"
    rows = [row("Measured", 1, every, 1, 1, "actual ledger: both final rounds, all debug/exploratory runs"),
            row("Planned single round", 1, planned, 1, 1,
                "ledger minus the superseded five-machine round; baseline for scaling"),
            row("Medium scale", 10, planned, epoch_ratio, run_ratio,
                f"training and feature extraction x10; {same}; fixed {fixed_per_run:.1e} kWh/run not scaled"),
            row("Large scale", 100, planned, epoch_ratio, run_ratio,
                f"training and feature extraction x100; {same}; fixed {fixed_per_run:.1e} kWh/run not scaled"),
            row(f"Large scale, {SEARCH_RATIO}x configurations", 100, planned, epoch_ratio, run_ratio * SEARCH_RATIO,
                f"as large scale with {SEARCH_RATIO}x model configurations (K); features still extracted once")]
    return pd.DataFrame(rows)


def style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color="#111111", pad=12)
    ax.set_xlabel(xlabel, color="#333333")
    ax.set_ylabel(ylabel, color="#333333")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors="#333333")
    ax.grid(axis="x" if ax.get_xlabel() else "y", color="#E5E4F4", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str, rect=(0, 0, 1, 1)) -> None:
    config.FIGURES_DIR.mkdir(exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(config.FIGURES_DIR / name, dpi=200, facecolor="white")
    plt.close(fig)


def plot_stages(stages: pd.DataFrame) -> None:
    s = stages[(stages.stage != "Total")].iloc[::-1]
    kept = (s.energy_kwh - s.superseded_energy_kwh) * 1000
    old = s.superseded_energy_kwh * 1000
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.barh(s.stage, kept, color=VIOLET, height=0.6, label="Runs behind the reported results")
    ax.barh(s.stage, old, left=kept, color=LIGHT, edgecolor=VIOLET, linewidth=0.6, hatch="///", height=0.6,
            label="Superseded first round (five machines)")
    for y, (e, share, n) in enumerate(zip(s.energy_kwh * 1000, s.share, s.runs)):
        label = f"{e:.2f} Wh  ({share:.0%}, {n} runs)" if n else "no separate runs"
        ax.text(e, y, "  " + label, va="center", fontsize=9, color="#333333")
    ax.set_xlim(0, s.energy_kwh.max() * 1000 * 1.5)
    style(ax, "Energy by workflow stage", "Energy (Wh)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "env_energy_by_stage.png")


def plot_rounds(rounds: pd.DataFrame) -> None:
    """Dumbbell: same model and seeds, first round (various machines) vs the one-device rerun."""
    t = rounds.sort_values(["part", "one_device_kwh_per_run"]).reset_index(drop=True)
    height = 0.34 * len(t) + 1.9
    fig, ax = plt.subplots(figsize=(9, height))
    y = np.arange(len(t))
    for i, r in t.iterrows():
        ax.plot([r.first_round_kwh_per_run * 1000, r.one_device_kwh_per_run * 1000], [i, i], color=GRAY,
                linewidth=1, zorder=1)
    ax.scatter(t.first_round_kwh_per_run * 1000, y, s=42, color=PEACH, edgecolor=COBALT, linewidth=0.6, zorder=3,
               label="First round (machine as labelled)")
    ax.scatter(t.one_device_kwh_per_run * 1000, y, s=42, color=VIOLET, zorder=3,
               label="One-device rerun (RTX 4060 laptop; majority on CPU)")
    lo = min(t.first_round_kwh_per_run.min(), t.one_device_kwh_per_run.min()) * 1000
    hi = max(t.first_round_kwh_per_run.max(), t.one_device_kwh_per_run.max()) * 1000
    side = ax.get_yaxis_transform()  # x in axes units, y in data units
    ax.text(1.03, -1, "First-round machine", transform=side, fontsize=8, fontweight="bold", color="#333333",
            va="center")
    for i, r in t.iterrows():
        flag = f" ({r.first_round_outliers} outlier{'s' if r.first_round_outliers > 1 else ''})" \
            if r.first_round_outliers else ""
        ax.text(1.03, i, f"{r.first_round_hardware}{flag}", transform=side, va="center", fontsize=7.5,
                color=MAUVE if r.first_round_outliers else "#333333")
    ax.set_yticks(y, [f"{r.part}: {r.model}" for r in t.itertuples()], fontsize=8.5)
    ax.set_xscale("log")
    log_ticks(ax.xaxis, lo, hi)
    ax.set_xlim(lo / 1.6, hi * 1.6)
    ax.set_ylim(len(t) - 0.5, -1.5)
    style(ax, "Same models and seeds, different machines: energy per run", "Energy per run (Wh, log scale)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.62 / (height - 1.7)), ncol=2)
    fig.subplots_adjust(left=0.25, right=0.72, top=1 - 0.55 / height, bottom=1.15 / height)
    config.FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "env_rounds_hardware.png", dpi=200, facecolor="white")
    plt.close(fig)


def log_ticks(axis, lo: float, hi: float) -> None:
    """Plain decimals on a log axis; label 2-5 between decades only when the range is under ~one decade."""
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    axis.set_major_formatter(fmt)
    if np.log10(hi / lo) < 1.3:
        axis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if round(v / 10 ** np.floor(np.log10(v))) in (2, 3, 5) else ""))
    else:
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def plot_models(models: pd.DataFrame) -> None:
    t = models.sort_values(["part", "energy_kwh_total"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.5))
    labels = [f"{r.part}: {r.model}" for r in t.itertuples()]
    ax.barh(labels, t.energy_kwh_total * 1000, color=[PART_COLORS[p] for p in t.part], height=0.65)
    for y, (e, hw, n) in enumerate(zip(t.energy_kwh_total * 1000, t.hardware, t.outlier_runs)):
        flag = f" · {n} outlier run{'s' if n > 1 else ''}" if n else ""
        ax.text(e, y, f"  {e:.2f} Wh · {hw}{flag}", va="center", fontsize=8,
                color=MAUVE if n else "#333333")
    ax.set_xlim(0, t.energy_kwh_total.max() * 1000 * 1.6)
    ax.invert_yaxis()
    style(ax, "Final-run energy by model (reported runs, all seeds)", "Energy (Wh)")
    save(fig, "env_energy_by_model.png")


def place_labels(ax, points, labels) -> None:
    """Put each label at the first offset that does not overlap a marker or an earlier label."""
    renderer = ax.figure.canvas.get_renderer()
    taken = []
    for x, y in points:
        px, py = ax.transData.transform((x, y))
        taken.append(matplotlib.transforms.Bbox([[px - 8, py - 8], [px + 8, py + 8]]))
    offsets = [(7, 5, "left"), (7, -13, "left"), (-7, 5, "right"), (-7, -13, "right"), (0, 11, "center"),
               (0, -20, "center")]
    for (x, y), text in zip(points, labels):
        for dx, dy, ha in offsets:
            a = ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8,
                            color="#333333")
            box = a.get_window_extent(renderer)
            if not any(box.overlaps(b) for b in taken):
                break
            a.remove()
        else:
            a = ax.annotate(text, (x, y), textcoords="offset points", xytext=(7, 5), fontsize=8, color="#333333")
        taken.append(a.get_window_extent(renderer))


def plot_f1_vs_energy(models: pd.DataFrame) -> None:
    parts = [p for p in ("A", "B", "C") if (models.part == p).any() and models[models.part == p].test_macro_f1.notna().any()]
    fig, axes = plt.subplots(1, len(parts), figsize=(6.2 * len(parts), 4.6), squeeze=False)
    markers = {hw: m for hw, m in zip(sorted(models.hardware.unique()), "osD^vP")}
    tables = {}
    for ax, part in zip(axes[0], parts):
        t = models[(models.part == part) & models.test_macro_f1.notna()]
        tables[part] = t
        for r in t.itertuples():
            ax.errorbar(r.energy_kwh_per_run * 1000, r.test_macro_f1, xerr=r.energy_kwh_per_run_std * 1000,
                        yerr=r.test_macro_f1_std, fmt="none", ecolor=GRAY, elinewidth=0.8, capsize=2, zorder=2)
            ax.scatter(r.energy_kwh_per_run * 1000, r.test_macro_f1, s=70, marker=markers[r.hardware],
                       color=PART_COLORS[part], edgecolor=COBALT, linewidth=0.8, zorder=3)
        if part == "C":
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            xlabel = "Energy per run (Wh)"
        else:
            ax.set_xscale("log")
            e = t.energy_kwh_per_run * 1000
            log_ticks(ax.xaxis, e.min(), e.max())
            xlabel = "Energy per run (Wh, log scale)"
        ax.margins(x=0.15, y=0.08)
        lo, hi = ax.get_ylim()
        if hi - lo < 0.05:  # do not let a near-tie fill the panel
            mid = (lo + hi) / 2
            ax.set_ylim(mid - 0.025, mid + 0.025)
        ylabel = "Mean test macro-F1 across five conditions" if part == "C" else "Test macro-F1"
        style(ax, f"Part {part}: macro-F1 vs energy per run", xlabel, ylabel)
        ax.grid(axis="both", color="#E5E4F4", linewidth=0.8)
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=GRAY, label=hw) for hw, m in markers.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.canvas.draw()  # labels are placed in screen space, so the layout must be final first
    for ax, part in zip(axes[0], parts):
        t = tables[part]
        place_labels(ax, list(zip(t.energy_kwh_per_run * 1000, t.test_macro_f1)), list(t.model))
    config.FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "env_f1_vs_energy.png", dpi=200, facecolor="white")
    plt.close(fig)


def plot_scaling(scaling: pd.DataFrame) -> None:
    """Left: total per scenario (log). Right: what each total is made of (shares, so the fixed part is visible)."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    names = ["\n".join(textwrap.wrap(r.scenario.replace(",", ""), 13, break_long_words=False)) + f"\n({r.dataset})"
             for r in scaling.itertuples()]
    x = np.arange(len(scaling))
    colors = [GRAY if r.scenario == "Measured" else VIOLET for r in scaling.itertuples()]
    ax.bar(x, scaling.energy_kwh * 1000, color=colors, width=0.6)
    has_range = "emissions_low_kgco2e" in scaling
    for i, r in scaling.iterrows():
        e = r.energy_kwh * 1000
        energy = f"{e:.1f} Wh" if e < 1000 else f"{e / 1000:.2f} kWh"
        g = r.emissions_kgco2e * 1000
        em = f"{g:.1f} g" if g < 1000 else f"{g / 1000:.2f} kg"
        rng = (f"\n({r.emissions_low_kgco2e * 1000:.0f}–{r.emissions_high_kgco2e * 1000:.0f} g)" if has_range and g < 1000
               else f"\n({r.emissions_low_kgco2e:.2f}–{r.emissions_high_kgco2e:.2f} kg)" if has_range else "")
        ax.text(i, e * 1.18, f"{energy}\n{em} CO₂e{rng}", ha="center", fontsize=8, color="#333333")
    ax.set_yscale("log")
    ax.set_ylim(top=scaling.energy_kwh.max() * 1000 * 12)
    ax.set_xticks(x, names, fontsize=8)
    style(ax, "Projected energy for larger datasets", "", "Energy (Wh, log scale)")

    parts = [("fixed_kwh", "Fixed (per-run startup)", PEACH), ("feature_extraction_kwh", "Feature extraction (×s)", CYAN),
             ("training_kwh", "Training (×s × epochs × runs)", VIOLET)]
    left = np.zeros(len(scaling))
    for col, label, color in parts:
        share = (scaling[col] / scaling.energy_kwh).to_numpy()
        bx.barh(x, share, left=left, color=color, height=0.6, label=label)
        for i, (l, w) in enumerate(zip(left, share)):
            if w >= 0.04:
                bx.text(l + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=8, color="white")
        left += share
    bx.set_yticks(x, [n.replace("\n", " ") for n in names], fontsize=8)
    bx.invert_yaxis()
    bx.set_xlim(0, 1)
    bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(bx, "Share of each scenario's energy", "Share of energy")
    bx.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    save(fig, "env_scaling.png")


def plot_power(df: pd.DataFrame, outlier_w: float) -> None:
    d = df[df.runtime_s >= 1]
    hws = sorted(d.hardware.unique())
    fig, ax = plt.subplots(figsize=(8, 3.8))
    rng = np.random.default_rng(0)
    for i, hw in enumerate(hws):
        g = d[d.hardware == hw]
        jitter = rng.uniform(-0.15, 0.15, len(g))
        ax.scatter(g.implied_power_w, i + jitter, s=28, color=[MAUVE if o else VIOLET for o in g.outlier],
                   alpha=0.85, zorder=3)
    ax.axvline(outlier_w, color=GRAY, linestyle="--", linewidth=1)
    ax.text(outlier_w, 0.5, f" outlier threshold {outlier_w:.0f} W", fontsize=8, color=GRAY, va="center")
    ax.set_yticks(range(len(hws)), hws)
    style(ax, "Average power per run (energy / runtime)", "Implied power (W)")
    save(fig, "env_power_by_hardware.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outlier-w", type=float, default=300, help="implied power above this is flagged")
    p.add_argument("--fixed-kwh-per-run", type=float, default=None,
                   help="fixed cost per run for scaling; default = the majority-baseline run (no training)")
    p.add_argument("--epoch-ratio", type=float, default=1.0, help="H_new / H_current for scaled scenarios")
    p.add_argument("--run-ratio", type=float, default=1.0, help="R_new / R_current for scaled scenarios")
    p.add_argument("--ci-range", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                   help="carbon intensity range in gCO2e/kWh for the emissions sensitivity")
    args = p.parse_args()

    df = load_runs(args.outlier_w)
    stages = stage_table(df)
    final = reported_final_runs(df)
    models = model_table(final)
    baseline = final[final.model == "majority"].energy_kwh
    fixed = args.fixed_kwh_per_run if args.fixed_kwh_per_run is not None else (
        baseline.iloc[0] if len(baseline) else 0.0)
    scaling = scaling_table(df, fixed, args.epoch_ratio, args.run_ratio, args.ci_range)
    rounds = round_table(df)

    training = df[df.part.isin(["A", "B", "C"])]
    total, adjusted = df.energy_kwh.sum(), df.energy_kwh_adjusted.sum()
    ci = config.CARBON_INTENSITY_G_PER_KWH
    old = df[df["round"].str.startswith("superseded")]
    summary = {
        "runs": len(df), "runs_by_type": df.run_type.value_counts().to_dict(),
        "runs_by_status": df.run_status.value_counts().to_dict(),
        "energy_method": df.method.value_counts().to_dict(),
        "total_runtime_s": df.runtime_s.sum(), "completed_epochs": int(df.epochs.fillna(0).sum()),
        "total_energy_kwh": total, "total_emissions_kgco2e": df.emissions_kgco2e.sum(),
        "carbon_intensity_gco2e_per_kwh": ci,
        "energy_range_kwh": [min(adjusted, total), max(adjusted, total)],
        "outliers": df[df.outlier][["experiment_id", "runtime_s", "energy_kwh", "implied_power_w"]].to_dict("records"),
        # every run is logged by protocol, so unreported exploratory energy is zero
        "wasted_compute_ratio": training[training.run_type == "failed"].energy_kwh.sum() / training.energy_kwh.sum(),
        "debug_share_of_training": training[training.run_type == "debug"].energy_kwh.sum() / training.energy_kwh.sum(),
        # reflective, outside the guidance formula: valid runs later replaced by the one-device replication
        "superseded_runs": len(old), "superseded_energy_kwh": old.energy_kwh.sum(),
        "superseded_energy_kwh_adjusted": old.energy_kwh_adjusted.sum(),
        "superseded_share_of_training": old.energy_kwh.sum() / training.energy_kwh.sum(),
        "superseded_outlier_energy_kwh": old[old.outlier].energy_kwh.sum(),
        "planned_single_round_kwh": float(scaling.loc[scaling.scenario == "Planned single round", "energy_kwh"].iloc[0]),
        "feature_cache_kwh": df[df.part == "shared"].energy_kwh.sum(),
        "feature_cache_reuse_runs": int(df.cache_checkpoint_used.fillna("").str.contains("feature cache").sum()),
        "feature_cache_avoided_kwh": cache_avoided_kwh(df),
        "dataset_fraction_below_1": df[df.dataset_fraction < 1][["experiment_id", "dataset_fraction"]].to_dict("records"),
        "unlogged_analysis": unlogged_analysis(),
        "storage_mb": storage_mb(),
        "fixed_kwh_per_run": fixed,
    }
    if args.ci_range:
        lo, hi = sorted(args.ci_range)
        summary["emissions_range_kgco2e"] = [min(adjusted, total) * lo / 1000, max(adjusted, total) * hi / 1000]
        summary["ci_range_gco2e_per_kwh"] = [lo, hi]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "runs.csv", index=False)
    stages.to_csv(OUT_DIR / "stage_summary.csv", index=False)
    models.to_csv(OUT_DIR / "model_summary.csv", index=False)
    scaling.to_csv(OUT_DIR / "scaling.csv", index=False)
    rounds.to_csv(OUT_DIR / "round_comparison.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    plot_stages(stages)
    plot_models(models)
    plot_f1_vs_energy(models)
    plot_scaling(scaling)
    plot_power(df, args.outlier_w)
    if len(rounds):
        plot_rounds(rounds)

    print(f"{len(df)} runs, {total * 1000:.2f} Wh, {df.emissions_kgco2e.sum() * 1000:.3f} gCO2e "
          f"(range {summary['energy_range_kwh'][0] * 1000:.2f}-{summary['energy_range_kwh'][1] * 1000:.2f} Wh)")
    print(stages[["stage", "runs", "energy_kwh", "share"]].to_string(index=False))
    print(f"wasted-compute ratio {summary['wasted_compute_ratio']:.3f}; superseded round "
          f"{summary['superseded_energy_kwh'] * 1000:.2f} Wh ({summary['superseded_share_of_training']:.0%} of training); "
          f"cache avoided ~{summary['feature_cache_avoided_kwh'] * 1000:.0f} Wh; outliers: "
          f"{[o['experiment_id'] for o in summary['outliers']] or 'none'}")
    print(scaling[["scenario", "runs", "energy_kwh", "emissions_kgco2e", "storage_mb"]].to_string(index=False))
    print(f"-> {OUT_DIR}, figures/env_*.png")


if __name__ == "__main__":
    main()
