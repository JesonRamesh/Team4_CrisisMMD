"""Extend the existing C1 validation-only dropout search to four rates and three seeds."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.env_logger import existing_ids  # noqa: E402
from src.masks import CONDITIONS, MASKS_PATH, mask_fingerprint  # noqa: E402
from src.repro_audit import preflight_inputs  # noqa: E402

RATES = (0.15, 0.30, 0.50, 0.70)
GRID = [(seed, p, f"C-inf-fusion-moddrop-s{seed}-exp-{i:02}")
        for seed in (0, 1, 2) for i, p in enumerate(RATES, 1)]


def metric_row(log_dir: Path, seed: int, p: float, experiment_id: str, fingerprint: str) -> dict:
    m = json.loads((log_dir / experiment_id / "metrics.json").read_text(encoding="utf-8"))
    if ((m["experiment_id"], m["seed"], m["config"]["modality_dropout"]) != (experiment_id, seed, p)
            or m["model"] != "fusion_moddrop" or m["run_type"] != "exploratory"
            or set(m["dev"]) != set(CONDITIONS) or m["mask_sha256"] != fingerprint or "test" in m):
        raise ValueError(f"Unexpected selection data in {experiment_id}")
    scores = {c: m["dev"][c]["macro_f1"] for c in CONDITIONS}
    mean = sum(scores.values()) / len(CONDITIONS)
    if abs(mean - m["val_macro_f1"]) > 1e-10:
        raise ValueError(f"Mean validation score differs in {experiment_id}")
    return {"experiment_id": experiment_id, "seed": seed, "p": p, "selected_epoch": m["selected_epoch"],
            "val_macro_f1": mean, **{f"val_macro_f1_{c}": scores[c] for c in CONDITIONS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-logs", type=Path, help="directory with the three original seed-0 runs")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "reproductions" / "c1-expanded-search")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approved-ids", type=Path)
    args = parser.parse_args()
    planned = GRID[3:]
    ids = [run[2] for run in planned]
    print("\n".join(ids))
    if not args.execute:
        return
    if not args.previous_logs or not args.approved_ids:
        parser.error("--execute requires --previous-logs and --approved-ids")
    approved = json.loads(args.approved_ids.read_text(encoding="utf-8"))
    if not isinstance(approved, list) or len(approved) != len(ids) or set(approved) != set(ids):
        parser.error("approved IDs must match the nine exploratory runs exactly")
    output = args.output_root.resolve()
    if output == ROOT or (ROOT in output.parents and not output.is_relative_to(ROOT / "reproductions")):
        parser.error("output-root must be outside the repository or inside reproductions/")
    if output.exists() and any(output.iterdir()):
        parser.error("output-root must be absent or empty")
    if set(ids) & existing_ids(ROOT / "env_tracker.csv"):
        parser.error("at least one exploratory ID is already logged")
    data = preflight_inputs(ROOT, args.data_root)
    if data["errors"]:
        parser.error("preflight failed: " + "; ".join(data["errors"]))
    fingerprint = mask_fingerprint(MASKS_PATH)
    rows = [metric_row(args.previous_logs, *run, fingerprint) for run in GRID[:3]]
    env = dict(os.environ, CRISISMMD_OUTPUT_ROOT=str(output))
    if args.data_root:
        env["CRISISMMD_ROOT"] = str(args.data_root.resolve())
    for seed, rate, experiment_id in planned:
        subprocess.run(
            [sys.executable, "-u", "-m", "src.run_missing", "--model", "fusion_moddrop", "--seed", str(seed),
             "--modality-dropout", str(rate), "--run-type", "exploratory", "--exp-id", experiment_id,
             "--device", args.device], cwd=ROOT, env=env, check=True,
        )
        rows.append(metric_row(output / "logs", seed, rate, experiment_id, fingerprint))
    with (output / "p_search.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {rate: sum(r["val_macro_f1"] for r in rows if r["p"] == rate) / 3 for rate in RATES}
    best = max(RATES, key=lambda rate: (means[rate], -rate))
    print("Mean validation macro-F1 by p:", means)
    (output / "p_selected.json").write_text(
        json.dumps({"p": best, "validation_means": means, "mask_sha256": fingerprint}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Selected p={best:.2f}")


if __name__ == "__main__":
    main()
