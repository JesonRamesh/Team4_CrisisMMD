"""Print exact CPU/full-run commands; execute only an explicitly approved list of new runs."""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.repro_audit import preflight_inputs  # noqa: E402


def make_plan(parts=("A", "B", "C"), device="cpu", suffix="02", c1_p=0.5):
    if len(suffix) != 2 or not suffix.isdigit():
        raise ValueError("suffix must be two digits, e.g. 02")
    if not 0 < c1_p <= 1:
        raise ValueError("C1 modality-dropout probability must be in (0, 1]")
    runs = []

    def add(part, task, tag, module, options, seed=0, baseline=False):
        exp_id = f"{part}-{'hum' if task == 'humanitarian' else 'inf'}-{tag}-s{seed}-final-{suffix}"
        argv = [sys.executable, "-m", module, *options, "--run-type", "final", "--exp-id", exp_id]
        if not baseline:
            argv += ["--seed", str(seed), "--device", device, "--max-epochs", "20"]
        runs.append({"experiment_id": exp_id, "part": part, "task": task, "seed": seed,
                     "run_type": "final", "argv": argv})

    for part in parts:
        task = "humanitarian" if part == "B" else "informative"
        if part == "A":
            add(part, task, "majority", "src.baseline", ["--task", task], baseline=True)
        if part in ("A", "B"):
            for seed in (0, 1, 2):
                for weighted in (False, True) if part == "B" else (False,):
                    loss = "weighted" if weighted else "ce"
                    tag = "-w" if weighted else ""
                    add(part, task, "image" + tag, "src.run_image",
                        ["--task", task, "--loss", loss, "--lr", "0.001", "--dropout", "0.5"], seed)
                    for encoder in ("textcnn", "bilstm"):
                        add(part, task, encoder + tag, "src.run_text",
                            ["--task", task, "--encoder", encoder, "--loss", loss,
                             "--lr", "0.001", "--dropout", "0.5", "--min-freq", "2"], seed)
                        add(part, task, "fusion-" + encoder + tag, "src.run_fusion",
                            ["--task", task, "--encoder", encoder, "--loss", loss,
                             "--lr", "0.001", "--image-dropout", "0.5", "--fusion-dropout", "0.5",
                             "--hidden-dim", "128", "--min-freq", "2"], seed)
        else:
            for seed in (0, 1, 2):
                for model in ("fusion", "fusion_moddrop", "fusion_moddrop_noind"):
                    options = ["--model", model]
                    if model != "fusion":
                        options += ["--modality-dropout", str(c1_p)]
                    add(part, task, model.replace("_", "-"), "src.run_missing", options, seed)
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--suffix", default="02", help="unused two-digit experiment-ID suffix")
    p.add_argument("--c1-p", type=float, default=0.5, help="dropout probability selected on validation only")
    p.add_argument("--output-root", type=Path, default=ROOT / "reproductions" / "cpu-final-02")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--plan-json", type=Path, help="save commands and effective settings without execution")
    p.add_argument("--execute", action="store_true", help="actually train/evaluate all planned runs")
    p.add_argument("--approved-ids", type=Path, help="JSON array of every individually approved experiment ID")
    args = p.parse_args()
    if len(set(args.parts)) != len(args.parts):
        p.error("parts must not be repeated")
    try:
        runs = make_plan(args.parts, args.device, args.suffix, args.c1_p)
    except ValueError as error:
        p.error(str(error))
    output = args.output_root.resolve()
    if output == ROOT or ROOT in output.parents and not output.is_relative_to(ROOT / "reproductions"):
        p.error("output-root must be outside the repository, or inside reproductions/")
    manifest = {"schema_version": 1, "mode": "final_retraining_plan", "device": args.device,
                "output_root": str(output), "parts": args.parts, "runs": runs,
                "selection": "validation macro-F1; C1 five-condition mean; patience 3",
                "c1_probability": args.c1_p, "seeds": [0, 1, 2],
                "note": "Uses the documented validation-selected C1 p; does not repeat its search."}
    if args.plan_json:
        args.plan_json.parent.mkdir(parents=True, exist_ok=True)
        args.plan_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for run in runs:
        # "python" is the activated environment on both PowerShell and POSIX shells.
        # The executable argv retained in the JSON plan is the interpreter used to execute.
        print(run["experiment_id"] + ": " + shlex.join(["python", *run["argv"][1:]]))
    print(f"{len(runs)} runs; output root: {output}")
    if not args.execute:
        print("Plan only. No model execution and no environmental tracker rows.")
        return
    if not args.approved_ids:
        p.error("--execute requires --approved-ids with every agreed experiment ID")
    approved = json.loads(args.approved_ids.read_text(encoding="utf-8"))
    ids = [r["experiment_id"] for r in runs]
    if not isinstance(approved, list) or len(approved) != len(ids) or set(approved) != set(ids):
        p.error("approved IDs must match the plan exactly, without duplicates")
    if output.exists() and any(output.iterdir()):
        p.error("output-root must be absent or empty; use a fresh directory for each reproduction")
    preflight = preflight_inputs(ROOT, args.data_root)
    if preflight["errors"]:
        p.error("preflight failed: " + "; ".join(preflight["errors"]))
    with (ROOT / "env_tracker.csv").open(newline="", encoding="utf-8") as f:
        previous = {r["experiment_id"] for r in csv.DictReader(f)}
    if previous.intersection(ids):
        p.error("plan reuses existing experiment IDs; choose an unused --suffix")
    output.mkdir(parents=True, exist_ok=True)
    (output / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")
    env = dict(os.environ, CRISISMMD_OUTPUT_ROOT=str(output))
    if args.data_root:
        env["CRISISMMD_ROOT"] = str(args.data_root.resolve())
    for run in runs:
        subprocess.run(run["argv"], cwd=ROOT, env=env, check=True)
    for part in args.parts:
        cmd = ([sys.executable, "-m", "src.aggregate_c1"] if part == "C" else
               [sys.executable, "-m", "src.aggregate", "--part", part, "--task",
                "humanitarian" if part == "B" else "informative"])
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
