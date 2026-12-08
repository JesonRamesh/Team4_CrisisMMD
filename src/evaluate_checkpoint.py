"""Inspect or evaluate a selected checkpoint against its original final-run metrics.

Inspection is the default and performs no inference or environmental logging. Execution
requires --execute, a fresh --exp-id and CRISISMMD_OUTPUT_ROOT pointing to a separate
output directory. It evaluates the saved selected epoch; it never trains or selects
settings. Only checkpoints whose SHA-256 was independently obtained should be loaded.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import pandas as pd
import torch
from torch import nn

from src import config
from src.data import align_image_features, encode_labels, load_image_features, load_split, split_path
from src.env_logger import EnvRun
from src.masks import CONDITIONS, MASKS_PATH, load_masks, mask_fingerprint
from src.metrics import compute_metrics, save_json, save_predictions
from src.missing import condition_loaders, evaluate_conditions, save_condition_predictions
from src.models.fusion import FusionClassifier
from src.models.image import ImageClassifier, ImageEncoder
from src.models.missing import MissingFusionClassifier
from src.models.text import TextClassifier, build_text_encoder
from src.text import PAD, UNK, Vocab
from src.train import make_loader, predict
from src.utils import count_trainable_params, get_device

C1_MODELS = ("fusion", "fusion_moddrop", "fusion_moddrop_noind")
SHARED_CACHE_SHA256 = "c8443e3e840cb487bfe121ab3e7ce3f88934eb2c3ad643f4c9705cc000baeb68"
SPLIT_COUNTS = {"informative": {"dev": 1573, "test": 1534},
                "humanitarian": {"dev": 998, "test": 955}}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class RestoredCheckpoint:
    model: nn.Module
    vocab: Vocab | None
    metadata: dict
    family: str
    digest: str
    labels_embedded: bool


def restore_checkpoint(path: Path, metrics: dict, expected_sha256: str) -> RestoredCheckpoint:
    """Restore all supported historical layouts, rejecting mismatched paired metadata."""
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("--sha256 must be a complete 64-character SHA-256")
    digest = sha256(path)
    if digest != expected_sha256.lower():
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise ValueError("Expected a checkpoint dictionary containing state_dict")
    task, part, name = metrics["task"], metrics["part"], metrics["model"]
    if metrics.get("run_type") != "final" or part not in ("A", "B", "C"):
        raise ValueError("Only paired final-run metrics from Parts A/B/C are supported")
    if task not in config.LABELS or (part == "B") != (task == "humanitarian"):
        raise ValueError("Task/part metadata does not match the coursework tasks")
    if path.stem != metrics["experiment_id"]:
        raise ValueError("Checkpoint filename must match the paired original experiment_id")
    if checkpoint.get("task") != task or checkpoint.get("selected_epoch") != metrics["selected_epoch"]:
        raise ValueError("Checkpoint task or selected_epoch does not match the paired metrics")
    if not isinstance(metrics["selected_epoch"], int) or metrics["selected_epoch"] < 1:
        raise ValueError("selected_epoch must be a positive integer")
    if metrics.get("seed") not in config.SEEDS:
        raise ValueError("Expected one of the coursework seeds 0, 1 and 2")
    labels = config.LABELS[task]
    if "labels" in checkpoint and checkpoint["labels"] != labels:
        raise ValueError("Checkpoint class order differs from the official class order")
    for field in ("model", "seed", "experiment_id"):
        if field in checkpoint and checkpoint[field] != metrics[field]:
            raise ValueError(f"Checkpoint {field} differs from paired metrics")
    for split in ("dev", "test"):
        blocks = metrics[split].values() if part == "C" else [metrics[split]]
        if part == "C" and set(metrics[split]) != set(CONDITIONS):
            raise ValueError(f"Missing C1 {split} conditions")
        if any(block.get("labels") != labels for block in blocks):
            raise ValueError(f"Paired {split} class order differs from official class order")
    cfg = metrics["config"]
    if part == "C":
        if name not in C1_MODELS:
            raise ValueError(f"Unsupported C1 model {name}")
        if checkpoint.get("labels") != labels:
            raise ValueError("C1 checkpoint must embed the official class order")
        for field in ("config", "model", "seed", "experiment_id", "mask_sha256", "conditions"):
            if checkpoint.get(field) != metrics.get(field) or field not in checkpoint:
                raise ValueError(f"C1 checkpoint {field} differs from paired metrics")
        if checkpoint["mask_sha256"] != mask_fingerprint(MASKS_PATH):
            raise ValueError("C1 checkpoint did not use the committed fixed mask file")
        if cfg["use_indicators"] != (name != "fusion_moddrop_noind"):
            raise ValueError("C1 indicator flag does not match the model variant")
        if (name == "fusion" and cfg["modality_dropout"] != 0) or (
                name != "fusion" and not 0 < cfg["modality_dropout"] <= 1):
            raise ValueError("C1 modality-dropout setting does not match the model variant")
        family, encoder_name = "c1", cfg["text_encoder"]
    elif re.fullmatch(r"(?:textcnn|bilstm)(?:_weighted)?", name):
        family, encoder_name = "text", name.removesuffix("_weighted")
    elif name in ("image_only", "image_only_weighted"):
        family, encoder_name = "image", None
    elif re.fullmatch(r"fusion_(?:textcnn|bilstm)(?:_weighted)?", name):
        family, encoder_name = "fusion", name.removeprefix("fusion_").removesuffix("_weighted")
    else:
        raise ValueError(f"Unsupported learned model {name}")
    if part != "C":
        if checkpoint.get("loss", "ce") != ("weighted" if name.endswith("_weighted") else "ce"):
            raise ValueError("Checkpoint loss does not match the paired model variant")
        if "encoder" in checkpoint and checkpoint["encoder"] != encoder_name:
            raise ValueError("Checkpoint encoder differs from the paired model variant")
        for field, setting in (("dropout", "dropout"), ("image_dropout", "image_dropout"),
                               ("fusion_dropout", "fusion_dropout"), ("hidden_dim", "fusion_hidden_dim")):
            if field in checkpoint and checkpoint[field] != cfg.get(setting):
                raise ValueError(f"Checkpoint {field} differs from paired configuration")
    vocab, text_encoder = None, None
    if encoder_name is not None:
        tokens = checkpoint.get("vocab")
        if not isinstance(tokens, list) or len(tokens) != len(set(tokens)) or tokens[:2] != [PAD, UNK]:
            raise ValueError("Checkpoint vocabulary must have unique tokens, beginning with <pad>, <unk>")
        if len(tokens) != cfg["vocab_size"]:
            raise ValueError("Checkpoint vocabulary size differs from paired configuration")
        for field, value in (("max_tokens", config.MAX_TOKENS), ("embed_dim", config.EMBED_DIM)):
            if cfg.get(field) != value:
                raise ValueError(f"Unsupported saved {field}; current encoder cannot restore it faithfully")
        vocab = Vocab(tokens)
        text_encoder = build_text_encoder(encoder_name, len(vocab), vocab.pad_id)
        if text_encoder.out_dim != cfg["text_out_dim"]:
            raise ValueError("Saved text representation dimension does not match the current encoder")
    image_encoder = None
    if family != "text":
        if cfg["image_feature_dim"] != config.IMAGE_FEATURE_DIM:
            raise ValueError("Expected shared 512-dimensional ResNet18 features")
        image_encoder = ImageEncoder(cfg["image_feature_dim"], cfg["image_out_dim"],
                                     cfg["dropout"] if family == "image" else cfg["image_dropout"])
    if family == "text":
        model = TextClassifier(text_encoder, len(labels), dropout=cfg["dropout"])
    elif family == "image":
        model = ImageClassifier(image_encoder, len(labels))
    elif family == "fusion":
        model = FusionClassifier(text_encoder, len(labels), image_encoder,
                                 hidden_dim=cfg["fusion_hidden_dim"], dropout=cfg["fusion_dropout"])
    else:
        if cfg["hidden_dim"] != 128 or cfg["fusion_dropout"] != 0.5:
            raise ValueError("Current C1 class cannot faithfully restore non-default fusion dimensions/dropout")
        model = MissingFusionClassifier(text_encoder, len(labels), image_encoder=image_encoder,
                                        modality_dropout=cfg["modality_dropout"], use_indicators=cfg["use_indicators"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    if count_trainable_params(model) != metrics["trainable_params"]:
        raise ValueError("Restored parameter count differs from the paired metrics")
    return RestoredCheckpoint(model, vocab, metrics, family, digest, "labels" in checkpoint)


def compare_metrics(actual, expected, tolerance: float, prefix: str = "") -> list[str]:
    """Compare every reported metric, including per-class counts and confusion matrices."""
    problems = []
    if isinstance(expected, dict):
        for key, value in expected.items():
            name = f"{prefix}.{key}" if prefix else key
            if key not in actual:
                problems.append(f"{name}: missing")
            else:
                problems.extend(compare_metrics(actual[key], value, tolerance, name))
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            problems.append(f"{prefix}: list shape differs")
        else:
            for i, value in enumerate(expected):
                problems.extend(compare_metrics(actual[i], value, tolerance, f"{prefix}[{i}]"))
    elif isinstance(expected, (int, float)):
        if not math.isfinite(actual) or not math.isfinite(expected) or abs(actual - expected) > tolerance:
            problems.append(f"{prefix}: {actual} != {expected}")
    elif actual != expected:
        problems.append(f"{prefix}: {actual!r} != {expected!r}")
    return problems


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True, help="Original paired final-run metrics.json")
    parser.add_argument("--sha256", required=True, help="Independently obtained full checkpoint SHA-256")
    parser.add_argument("--features", type=Path, default=config.IMAGE_FEATURES)
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--execute", action="store_true", help="Perform final dev/test inference and append an EnvRun row")
    parser.add_argument("--exp-id", help="Fresh experiment ID approved for this final evaluation")
    parser.add_argument("--tolerance", type=float, default=1e-6, help="Absolute tolerance for comparing final metrics")
    args = parser.parse_args(argv)
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance must be finite and non-negative")
    if args.execute and not args.exp_id:
        parser.error("--execute requires a fresh approved --exp-id")
    if args.exp_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.exp_id):
        parser.error("--exp-id must contain only letters, digits, dots, underscores or hyphens")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    restored = restore_checkpoint(args.checkpoint, metrics, args.sha256)
    plan = {"mode": "execute" if args.execute else "inspection_only", "source_experiment_id": metrics["experiment_id"],
            "model": metrics["model"], "task": metrics["task"], "seed": metrics["seed"],
            "selected_epoch": metrics["selected_epoch"], "checkpoint_sha256": restored.digest,
            "labels": config.LABELS[metrics["task"]], "labels_embedded_in_checkpoint": restored.labels_embedded,
            "legacy_class_order_note": None if restored.labels_embedded else
                "Legacy checkpoint omits labels; class order is taken from the official task and checked against paired metrics.",
            "inference_splits": ["dev", "test"], "conditions": list(CONDITIONS) if restored.family == "c1" else ["complete"],
            "device": args.device, "will_log_environment": args.execute}
    print(json.dumps(plan, indent=2))
    if not args.execute:
        return
    output_root = Path(getattr(config, "OUTPUT_ROOT", config.ROOT)).resolve()
    if output_root == config.ROOT.resolve() or config.ENV_TRACKER.resolve() == (config.ROOT / "env_tracker.csv").resolve():
        raise ValueError("Set CRISISMMD_OUTPUT_ROOT to a separate directory before --execute")
    if args.exp_id == metrics["experiment_id"]:
        raise ValueError("Use a fresh experiment ID, not the original training ID")
    out_dir = config.RESULTS_DIR / "checkpoint_evaluation" / args.exp_id
    if out_dir.exists():
        raise ValueError(f"Refusing to overwrite existing output {out_dir}")
    device = get_device(args.device)
    config.ENV_TRACKER.parent.mkdir(parents=True, exist_ok=True)
    with EnvRun(args.exp_id, part=metrics["part"], task=metrics["task"], run_type="final", model=metrics["model"],
                seed=metrics["seed"], batch_size=config.BATCH_SIZE, device=device, log_path=config.ENV_TRACKER,
                cache_checkpoint_used=f"evaluation; checkpoint {args.checkpoint.name}; sha256 {restored.digest}") as run:
        features = index = invalid = None
        if restored.family != "text":
            if sha256(args.features) != SHARED_CACHE_SHA256:
                raise ValueError("Image features do not match the agreed shared cache SHA-256")
            features, index, invalid = load_image_features(args.features)
        model = restored.model.to(device).eval()
        outputs, input_hashes, problems, examples = {}, {}, [], 0
        masks = load_masks() if restored.family == "c1" else None
        out_dir.mkdir(parents=True, exist_ok=False)
        for split in ("dev", "test"):
            df = load_split(metrics["task"], split, args.data_root)
            if len(df) != SPLIT_COUNTS[metrics["task"]][split]:
                raise ValueError(f"{split} is not the expected official agreed-label split size")
            reference = args.metrics.parent / f"predictions_{split}{'_complete' if masks else ''}.csv"
            expected_rows = pd.read_csv(reference, dtype=str, keep_default_na=False)
            if any(df[column].tolist() != expected_rows[column].tolist() for column in ("tweet_id", "image_id", "label")):
                raise ValueError(f"{split} rows/labels differ from paired reference predictions")
            input_hashes[split] = sha256(split_path(metrics["task"], split, args.data_root))
            base = {"label": encode_labels(df, metrics["task"])}
            if restored.vocab:
                base["text"] = restored.vocab.encode_batch(df["tweet_text"])
            if features is not None:
                base["image"], present = align_image_features(df, features, index)
                if not present.all() or not invalid.isdisjoint(df["image_id"]):
                    raise ValueError(f"{split} has absent or invalid cached images")
            if masks:
                loaders = condition_loaders(base, masks, split, image_ids=df["image_id"], pad_id=restored.vocab.pad_id)
                outputs[split], predictions = evaluate_conditions(model, loaders, metrics["task"], device)
                if any(not torch.isfinite(probs).all() for _, probs in predictions.values()):
                    raise ValueError(f"{split} produced non-finite probabilities")
                save_condition_predictions(df, predictions, metrics["task"], out_dir, split)
                examples += len(df) * len(CONDITIONS)
            else:
                preds, probs, _ = predict(model, make_loader(base), device)
                if not torch.isfinite(probs).all():
                    raise ValueError(f"{split} produced non-finite probabilities")
                outputs[split] = compute_metrics(base["label"], preds, metrics["task"])
                save_predictions(df, preds, probs, metrics["task"], out_dir / f"predictions_{split}.csv")
                examples += len(df)
            problems.extend(compare_metrics(outputs[split], metrics[split], args.tolerance, split))
        result = {**plan, "experiment_id": args.exp_id, "source_metrics": str(args.metrics.resolve()),
                  "source_metrics_sha256": sha256(args.metrics), "split_sha256": input_hashes,
                  "feature_cache_sha256": SHARED_CACHE_SHA256 if features is not None else None,
                  "mask_sha256": mask_fingerprint() if masks else None, "metric_tolerance": args.tolerance,
                  "matches_reference": not problems, "differences": problems, **outputs}
        save_json(result, out_dir / "metrics.json")
        run.update(examples_processed=examples, epochs=0, val_macro_f1=f"{metrics['val_macro_f1']:.4f}")
        if problems:
            raise ValueError(f"Final metrics differ from reference ({len(problems)} fields); see {out_dir / 'metrics.json'}")
        run.update(run_status="completed")
    print(f"PASS: checkpoint final metrics match reference; outputs: {out_dir}")


if __name__ == "__main__":
    main()
