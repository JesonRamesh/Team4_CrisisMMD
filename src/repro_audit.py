"""Verify saved prediction artifacts and optional local inputs without running a model.

This establishes consistency of submitted results, not fresh checkpoint inference or
bitwise retraining reproducibility. It never appends to the environmental tracker.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

from src import config
from src.data import load_split
from src.metrics import compute_metrics

COUNTS = {"informative": {"train": 9601, "dev": 1573, "test": 1534},
          "humanitarian": {"train": 6126, "dev": 998, "test": 955}}
MODELS = {"A": ["majority", "textcnn", "bilstm", "image_only", "fusion_textcnn", "fusion_bilstm"],
          "B": [m + w for m in ("textcnn", "bilstm", "image_only", "fusion_textcnn", "fusion_bilstm")
                for w in ("", "_weighted")],
          "C": ["fusion", "fusion_moddrop", "fusion_moddrop_noind"]}
CONDITIONS = ("complete", "image25", "image50", "text25", "text50")
CACHE_SHA256 = "c8443e3e840cb487bfe121ab3e7ce3f88934eb2c3ad643f4c9705cc000baeb68"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compare_metrics(actual, expected, prefix="", atol=1e-8):
    problems = []
    for key, value in actual.items():
        name = f"{prefix}.{key}" if prefix else key
        if key not in expected:
            problems.append(f"{name}: missing saved metric")
        elif isinstance(value, dict):
            problems.extend(compare_metrics(value, expected[key], name, atol))
        elif isinstance(value, (int, float)):
            if not math.isclose(float(value), float(expected[key]), abs_tol=atol, rel_tol=atol):
                problems.append(f"{name}: recomputed {value} != saved {expected[key]}")
        elif value != expected[key]:
            problems.append(f"{name}: recomputed value differs")
    return problems


def compare_table(expected, saved, key, name):
    """Compare all recomputed numeric/string cells, treating missing baseline fields as NaN."""
    errors = []
    if saved[key].duplicated().any() or set(saved[key]) != set(expected[key]):
        return [f"{name}: missing, extra or duplicate {key} rows"]
    actual = saved.set_index(key).reindex(expected[key])
    wanted = expected.set_index(key)
    for column in wanted:
        if column not in actual:
            errors.append(f"{name}: missing {column}")
            continue
        if pd.api.types.is_numeric_dtype(wanted[column]):
            if not np.allclose(wanted[column], pd.to_numeric(actual[column], errors="coerce"),
                               atol=1e-8, rtol=1e-8, equal_nan=True):
                errors.append(f"{name}: {column} differs from recomputed values")
        elif not wanted[column].fillna("").astype(str).equals(actual[column].fillna("").astype(str)):
            errors.append(f"{name}: {column} differs from recomputed values")
    return errors


def summary_from_rows(rows, records):
    """Mean and sample SD; CM seed chosen only by median validation score."""
    entries = []
    for model, group in rows.groupby("model", sort=False):
        model_records = records[model]
        scores = sorted(r.get("val_macro_f1", r["dev"].get("macro_f1")) for r in model_records)
        median = scores[(len(scores) - 1) // 2]
        chosen = min((r for r in model_records if r.get("val_macro_f1", r["dev"].get("macro_f1")) == median),
                     key=lambda r: r.get("seed") or 0)
        entry = {"model": model, "n_seeds": len(group), "cm_seed": chosen.get("seed")}
        for column in group.columns:
            if column in ("model", "seed", "experiment_id"):
                continue
            values = group[column].astype(float)
            entry[column + "_mean"] = values.mean()
            entry[column + "_std"] = values.std(ddof=1) if len(group) > 1 else 0.0
        entries.append(entry)
    return pd.DataFrame(entries)


def audit_tables(root, records_by_part):
    from src.aggregate import run_row as ab_row
    from src.aggregate_c1 import run_row as c_row
    errors, checked = [], 0
    for part, records in records_by_part.items():
        task = "humanitarian" if part == "B" else "informative"
        rows = [c_row(model, r) if part == "C" else ab_row(r, task)
                for model, group in records.items() for r in group]
        if not rows or any(not group for group in records.values()):
            continue  # Missing runs are already reported by the run-level audit.
        expected_runs = pd.DataFrame(rows)
        expected_summary = summary_from_rows(expected_runs, records)
        folder = root / "results" / part / task
        for filename, expected, key in (("runs.csv", expected_runs, "experiment_id"),
                                         ("summary.csv", expected_summary, "model")):
            path = folder / filename
            if not path.is_file():
                errors.append(f"{part}/{filename}: missing table")
                continue
            errors.extend(compare_table(expected, pd.read_csv(path), key, f"{part}/{filename}"))
            checked += 1
    return errors, checked


def preflight_inputs(root=config.ROOT, data_root=None):
    root = Path(root)
    data_root = Path(data_root or os.environ.get("CRISISMMD_ROOT", root / "data" / "CrisisMMD_v2.0"))
    report = {"data_root": str(data_root.resolve()), "inputs": {}, "errors": []}
    recipe_path = root / "configs" / "reproduction.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8")) if recipe_path.exists() else {}
    for task, splits in COUNTS.items():
        for split, n in splits.items():
            path = data_root / config.SPLIT_DIRNAME / f"task_{task}_text_img_agreed_lab_{split}.tsv"
            key = f"{task}/{split}"
            if not path.is_file():
                report["errors"].append(f"missing official split {path}")
                continue
            try:
                df = load_split(task, split, data_root)
                if len(df) != n:
                    report["errors"].append(f"{key}: {len(df)} rows, expected {n}")
                if df["image_id"].duplicated().any():
                    report["errors"].append(f"{key}: duplicate image_id")
                if (df["image_id"] == "").any() or (df["tweet_id"] == "").any():
                    report["errors"].append(f"{key}: empty string ID")
                digest = sha256(path)
                reference_hash = recipe.get("reference_splits", {}).get(key, {}).get("sha256")
                if reference_hash and digest != reference_hash:
                    report["errors"].append(f"{key}: SHA-256 differs from the reference split")
                report["inputs"][key] = {"rows": len(df), "sha256": digest,
                                          "label_counts": df["label"].value_counts().to_dict()}
            except Exception as error:
                report["errors"].append(f"{key}: {error}")
    from src.text import Vocab
    for task in COUNTS:
        if f"{task}/train" in report["inputs"]:
            df = load_split(task, "train", data_root)
            vocab = Vocab.build(df["tweet_text"], min_freq=2)
            report["inputs"][f"{task}/training_vocabulary"] = {
                "size": len(vocab), "min_freq": 2, "fit_split": "train",
                "tokens_sha256": hashlib.sha256(json.dumps(vocab.itos, ensure_ascii=False).encode("utf-8")).hexdigest(),
            }
    feature = root / "features" / "resnet18_imagenet1k_v1.pt"
    if not feature.is_file():
        report["errors"].append(f"missing shared cache {feature}")
    else:
        digest = sha256(feature)
        report["inputs"]["shared_cache"] = {"sha256": digest, "expected_sha256": CACHE_SHA256}
        if digest != CACHE_SHA256:
            report["errors"].append("shared cache SHA-256 differs from the team reference")
    return report


def audit_saved_results(root=config.ROOT, data_root=None):
    root = Path(root)
    data_root = Path(data_root or os.environ.get("CRISISMMD_ROOT", root / "data" / "CrisisMMD_v2.0"))
    errors, warnings, files, runs = [], [], [], []
    ledger_path = root / "env_tracker.csv"
    ledger = list(csv.DictReader(ledger_path.open(newline="", encoding="utf-8")))
    ledger_ids = Counter(r["experiment_id"] for r in ledger)
    errors.extend(f"duplicate ledger ID: {i}" for i, n in ledger_ids.items() if n != 1)
    mask_path = root / "masks" / "c1_masks.json"
    masks = json.loads(mask_path.read_text(encoding="utf-8"))
    mask_hash = hashlib.sha256(mask_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if all((data_root / config.SPLIT_DIRNAME / f"task_informative_text_img_agreed_lab_{s}.tsv").is_file()
           for s in ("dev", "test")):
        from src.masks import generate_masks, verify_masks
        errors.extend(verify_masks(masks, data_root))
        regenerated = generate_masks(masks["meta"]["seed"], data_root)
        if any(masks[s] != regenerated[s] for s in ("dev", "test")):
            errors.append("committed masks differ from their recorded deterministic generator")
    refs, official_checks, models, records_by_part = {}, 0, {}, {}
    for part, expected_models in MODELS.items():
        records_by_part[part] = {}
        task = "humanitarian" if part == "B" else "informative"
        for model in expected_models:
            folder = root / "results" / part / task / model
            paths = [folder / "metrics.json"] if model == "majority" else sorted(folder.glob("seed*/metrics.json"))
            paths = [p for p in paths if p.is_file()]
            records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
            records_by_part[part][model] = records
            seeds = [r.get("seed") for r in records]
            if model != "majority" and (len(seeds) != 3 or set(seeds) != {0, 1, 2}):
                errors.append(f"{part}/{model}: expected seeds 0,1,2 once each, got {seeds}")
            if model == "majority" and len(records) != 1:
                errors.append("A/majority: expected one deterministic baseline")
            models[f"{part}/{model}"] = seeds
            for path, record in zip(paths, records):
                name = record.get("experiment_id", str(path.relative_to(root)))
                if record.get("model") != model or record.get("task") != task:
                    errors.append(f"{name}: model/task metadata differs from directory")
                if model != "majority" and path.parent.name != f"seed{record.get('seed')}":
                    errors.append(f"{name}: seed metadata differs from directory")
                if ledger_ids[name] != 1:
                    errors.append(f"{name}: expected one matching ledger row")
                if part == "C" and record.get("mask_sha256") != mask_hash:
                    errors.append(f"{name}: mask SHA-256 mismatch")
                history = record.get("history", [])
                if model != "majority":
                    if not (path.parent / "learning_curve.png").is_file():
                        errors.append(f"{name}: missing learning curve")
                    for field in ("trainable_params", "train_time_s", "selected_epoch", "val_macro_f1"):
                        if field not in record:
                            errors.append(f"{name}: missing required {field}")
                if history:
                    scores = [h.get("selection_score", h["dev_macro_f1"]) for h in history]
                    selected = scores.index(max(scores)) + 1
                    if record.get("selected_epoch") != selected:
                        errors.append(f"{name}: selected epoch is not first maximum validation score")
                    if abs(record["val_macro_f1"] - max(scores)) > 1e-9:
                        errors.append(f"{name}: recorded validation score differs from selected history")
                for split in ("dev", "test"):
                    conditions = CONDITIONS if part == "C" else (None,)
                    for condition in conditions:
                        label = f"{name}/{split}" + (f"/{condition}" if condition else "")
                        pred_path = path.parent / f"predictions_{split}{'_' + condition if condition else ''}.csv"
                        if not pred_path.is_file():
                            errors.append(f"{label}: missing predictions")
                            continue
                        df = pd.read_csv(pred_path, dtype={"tweet_id": str, "image_id": str}, keep_default_na=False)
                        expected_n = COUNTS[task][split]
                        if len(df) != expected_n:
                            errors.append(f"{label}: {len(df)} rows != {expected_n}")
                        keys = df[["tweet_id", "image_id", "label"]].to_dict("records")
                        ref_key = f"{task}/{split}"
                        if ref_key in refs and keys != refs[ref_key]:
                            errors.append(f"{label}: sample/label order differs across models")
                        refs.setdefault(ref_key, keys)
                        official = data_root / config.SPLIT_DIRNAME / f"task_{task}_text_img_agreed_lab_{split}.tsv"
                        if official.is_file():
                            source = load_split(task, split, data_root)
                            if keys != source[["tweet_id", "image_id", "label"]].to_dict("records"):
                                errors.append(f"{label}: sample order differs from official TSV")
                            official_checks += 1
                        labels = config.LABELS[task]
                        ids = {v: i for i, v in enumerate(labels)}
                        try:
                            y, pred = df["label"].map(ids), df["pred"].map(ids)
                            if y.isna().any() or pred.isna().any():
                                raise ValueError("unknown true or predicted label")
                            probabilities = df[[f"prob_{l}" for l in labels]].to_numpy(dtype=float)
                            if not np.isfinite(probabilities).all() or (probabilities < -1e-7).any() or (probabilities > 1 + 1e-7).any():
                                raise ValueError("nonfinite or out-of-range probabilities")
                            if not np.allclose(probabilities.sum(axis=1), 1, atol=2e-6, rtol=0):
                                raise ValueError("probabilities do not sum to one")
                            if not np.array_equal(probabilities.argmax(axis=1), pred.to_numpy()):
                                raise ValueError("predicted labels do not match probability argmax")
                            saved = record[split][condition] if condition else record[split]
                            errors.extend(compare_metrics(compute_metrics(y.to_numpy(), pred.to_numpy(), task), saved, label))
                            if condition and df["image_id"].tolist() != masks["meta"]["image_id"][split]:
                                errors.append(f"{label}: row order differs from fixed masks")
                        except (KeyError, ValueError, TypeError) as error:
                            errors.append(f"{label}: {error}")
                        files.append({"path": pred_path.relative_to(root).as_posix(), "sha256": sha256(pred_path)})
                runs.append({"experiment_id": name, "model": model, "part": part, "seed": record.get("seed"),
                             "metrics_path": path.relative_to(root).as_posix(), "sha256": sha256(path)})
    if not official_checks:
        warnings.append("Official TSVs unavailable: verified cross-model row consistency, not external split membership.")
    table_errors, tables_checked = audit_tables(root, records_by_part)
    errors.extend(table_errors)
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True,
                                                stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        git_sha = None
        git_dirty = None
    return {"schema_version": 1, "audit_type": "saved_prediction_consistency", "passed": not errors,
            "not_verified": ["fresh checkpoint inference", "independent retraining agreement", "historical environment reconstruction"],
            "git_commit": git_sha, "working_tree_dirty": git_dirty, "audit_script_sha256": sha256(Path(__file__)),
            "python": platform.python_version(), "platform": platform.platform(),
            "models": models, "learned_runs": sum(r["model"] != "majority" for r in runs),
            "runs_checked": len(runs), "prediction_files_checked": len(files),
            "summary_and_run_tables_checked": tables_checked,
            "official_tsv_checks": official_checks, "ledger_rows": len(ledger), "mask_sha256": mask_hash,
            "errors": errors, "warnings": warnings, "runs": runs, "prediction_files": files}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=config.ROOT)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--preflight", action="store_true", help="verify local official splits and shared cache instead of saved results")
    args = p.parse_args()
    report = preflight_inputs(args.root, args.data_root) if args.preflight else audit_saved_results(args.root, args.data_root)
    out = args.out or args.root / "results" / "repro" / ("preflight.json" if args.preflight else "audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("runs", "prediction_files", "models", "inputs")}, indent=2))
    print(f"-> {out}")
    raise SystemExit(1 if report["errors"] else 0)


if __name__ == "__main__":
    main()
