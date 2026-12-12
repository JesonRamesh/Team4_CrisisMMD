"""Measure the effect of forcing C1 classifier indicators on while keeping modality masks fixed."""

import argparse
import json
from pathlib import Path
import re

import pandas as pd
import torch
from torch import nn

from src import config
from src.data import align_image_features, encode_labels, load_image_features, load_split
from src.env_logger import EnvRun, existing_ids
from src.evaluate_checkpoint import SHARED_CACHE_SHA256, restore_checkpoint, sha256
from src.masks import CONDITIONS, MASKS_PATH, TASK, load_masks
from src.metrics import compute_metrics
from src.missing import condition_loaders
from src.train import predict
from src.utils import get_device, set_seed

VARIANTS = ("fusion", "fusion_moddrop")
MISSING_CONDITIONS = tuple(c for c in CONDITIONS if c != "complete")


class ForcedIndicators(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return self.model(batch, force_available_indicators=True)


def plan(suffix: str) -> list[tuple[str, int, str, str]]:
    if not re.fullmatch(r"[0-9]{2}", suffix):
        raise ValueError("suffix must be two digits")
    return [
        (variant, seed,
         f"C-inf-{variant.replace('_', '-')}-s{seed}-final-{suffix}",
         f"C-inf-{variant.replace('_', '-')}-indprobe-s{seed}-exp-{suffix}")
        for variant in VARIANTS for seed in config.SEEDS
    ]


def score_condition(model, forced_model, loader, device):
    true = loader.dataset.tensors
    missing = ~(true["image_avail"].bool() & true["text_avail"].bool())
    normal, normal_prob, _ = predict(model, loader, device)
    forced, forced_prob, _ = predict(forced_model, loader, device)
    torch.testing.assert_close(normal_prob[~missing], forced_prob[~missing], atol=1e-6, rtol=1e-5)
    same = normal == forced
    if not same[~missing].all():
        raise RuntimeError("Forcing already-available indicators changed a complete example")
    normal_f1 = compute_metrics(true["label"], normal, TASK)["macro_f1"]
    forced_f1 = compute_metrics(true["label"], forced, TASK)["macro_f1"]
    return {
        "n_examples": len(normal), "n_masked": int(missing.sum()),
        "macro_f1_correct_indicators": normal_f1, "macro_f1_forced_available": forced_f1,
        "delta_forced_minus_correct": forced_f1 - normal_f1,
        "unchanged_percent": 100.0 * int(same.sum()) / len(same),
        "unchanged_masked_percent": 100.0 * int(same[missing].sum()) / int(missing.sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suffix", default="02", help="suffix of the paired final checkpoints")
    p.add_argument("--device", default="cpu")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--approved-ids", type=Path)
    args = p.parse_args()
    try:
        runs = plan(args.suffix)
    except ValueError as error:
        p.error(str(error))
    ids = [run[-1] for run in runs]
    print("\n".join(ids))
    if not args.execute:
        return
    if config.OUTPUT_ROOT == config.ROOT:
        p.error("set CRISISMMD_OUTPUT_ROOT to the one-device run directory")
    if args.approved_ids is None:
        p.error("--execute requires --approved-ids containing all six IDs")
    approved = json.loads(args.approved_ids.read_text(encoding="utf-8"))
    if not isinstance(approved, list) or len(approved) != len(ids) or set(approved) != set(ids):
        p.error("approved IDs must match this probe exactly")
    if set(ids) & (existing_ids(config.ENV_TRACKER) | existing_ids(config.ROOT / "env_tracker.csv")):
        p.error("at least one probe ID is already logged")
    out = config.RESULTS_DIR / "C" / TASK / "indicator_probe.csv"
    if out.exists():
        p.error(f"probe output already exists: {out}")
    if sha256(config.IMAGE_FEATURES) != SHARED_CACHE_SHA256:
        p.error("shared image feature cache checksum mismatch")
    device = get_device(args.device)
    rows = []
    for variant, seed, original_id, exp_id in runs:
        checkpoint = config.CHECKPOINTS_DIR / f"{original_id}.pt"
        metric_path = config.RESULTS_DIR / "C" / TASK / variant / f"seed{seed}" / "metrics.json"
        metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        with EnvRun(exp_id, part="C", task=TASK, run_type="exploratory", model=variant, seed=seed,
                    batch_size=config.BATCH_SIZE, device=device,
                    cache_checkpoint_used=f"evaluation; indicator probe; checkpoint {checkpoint.name}") as run:
            set_seed(seed)
            restored = restore_checkpoint(checkpoint, metrics, sha256(checkpoint))
            model = restored.model.to(device)
            forced_model = ForcedIndicators(model)
            features, index, invalid = load_image_features(config.IMAGE_FEATURES)
            masks = load_masks()
            validation_scores = []
            examples = 0
            for split in ("dev", "test"):
                df = load_split(TASK, split)
                image, has_image = align_image_features(df, features, index)
                if not has_image.all() or not invalid.isdisjoint(df["image_id"]):
                    raise ValueError(f"missing cache entries in {split}")
                base = {"text": restored.vocab.encode_batch(df["tweet_text"]),
                        "image": image, "label": encode_labels(df, TASK)}
                loaders = condition_loaders(base, masks, split, image_ids=df["image_id"],
                                          conditions=MISSING_CONDITIONS, pad_id=restored.vocab.pad_id)
                for condition, loader in loaders.items():
                    scores = score_condition(model, forced_model, loader, device)
                    rows.append({"experiment_id": exp_id, "checkpoint_experiment_id": original_id,
                                 "checkpoint_sha256": restored.digest, "mask_sha256": metrics["mask_sha256"],
                                 "model": variant, "seed": seed, "split": split, "condition": condition, **scores})
                    examples += 2 * scores["n_examples"]
                    if split == "dev":
                        validation_scores.append(scores["macro_f1_correct_indicators"])
            run.update(examples_processed=examples, val_macro_f1=sum(validation_scores) / len(validation_scores))
            print(f"Finished {exp_id}")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
