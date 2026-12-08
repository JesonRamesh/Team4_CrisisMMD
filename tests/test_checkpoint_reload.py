"""Synthetic checkpoint round trips and metadata rejection; no real inference or EnvRun rows.

    python -m tests.test_checkpoint_reload
"""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src import config
from src.evaluate_checkpoint import compare_metrics, main, parse_args, restore_checkpoint, sha256
from src.masks import CONDITIONS, mask_fingerprint
from src.metrics import compute_metrics
from src.models.fusion import FusionClassifier
from src.models.image import ImageClassifier, ImageEncoder
from src.models.missing import MissingFusionClassifier
from src.models.text import TextClassifier, build_text_encoder


def fixture(name, task="informative", part="A"):
    labels = config.LABELS[task]
    vocab = ["<pad>", "<unk>", "rain", "help"]
    cfg = {"vocab_size": len(vocab), "max_tokens": 64, "embed_dim": 128, "text_out_dim": 300,
           "image_feature_dim": 512, "image_out_dim": 256, "dropout": 0.5,
           "image_dropout": 0.5, "fusion_dropout": 0.5, "fusion_hidden_dim": 128}
    cp = {"task": task, "selected_epoch": 2, "loss": "weighted" if name.endswith("_weighted") else "ce"}
    encoder_name = "bilstm" if "bilstm" in name else "textcnn"
    encoder = build_text_encoder(encoder_name, len(vocab))
    if part == "C":
        cfg.update(text_encoder="textcnn", modality_dropout=0.0 if name == "fusion" else 0.5,
                   use_indicators=name != "fusion_moddrop_noind", hidden_dim=128)
        model = MissingFusionClassifier(encoder, len(labels), image_encoder=ImageEncoder(),
                                        modality_dropout=cfg["modality_dropout"], use_indicators=cfg["use_indicators"])
        cp.update(vocab=vocab, labels=labels, model=name, seed=0,
                  config=cfg, mask_sha256=mask_fingerprint(), conditions=list(CONDITIONS))
    elif name.startswith("fusion_"):
        model = FusionClassifier(encoder, len(labels), ImageEncoder())
        cp.update(vocab=vocab, encoder=encoder_name, image_dropout=0.5, fusion_dropout=0.5, hidden_dim=128)
    elif name.startswith("image_only"):
        model = ImageClassifier(ImageEncoder(), len(labels))
        cp.update(dropout=0.5)
    else:
        model = TextClassifier(encoder, len(labels))
        cp.update(vocab=vocab, encoder=encoder_name, dropout=0.5)
    exp = f"{part}-{'inf' if task == 'informative' else 'hum'}-{name}-s0-final-01"
    if part == "C":
        cp["experiment_id"] = exp
    cp["state_dict"] = model.state_dict()
    m = compute_metrics([0, 1, 0], [0, 1, 1], task)
    blocks = {c: deepcopy(m) for c in CONDITIONS} if part == "C" else m
    metrics = {"model": name, "task": task, "part": part, "run_type": "final", "seed": 0,
               "selected_epoch": 2, "experiment_id": exp, "config": cfg,
               "trainable_params": sum(p.numel() for p in model.parameters()), "dev": blocks, "test": deepcopy(blocks)}
    if part == "C":
        metrics.update(mask_sha256=mask_fingerprint(), conditions=list(CONDITIONS))
    return cp, metrics, model.eval()


class CheckpointReloadTests(unittest.TestCase):
    def test_all_model_variants_round_trip(self):
        variants = [(n, "informative", "A") for n in ("textcnn", "bilstm", "image_only", "fusion_textcnn", "fusion_bilstm")]
        variants += [(n + suffix, "humanitarian", "B")
                     for n in ("textcnn", "bilstm", "image_only", "fusion_textcnn", "fusion_bilstm")
                     for suffix in ("", "_weighted")]
        variants += [(n, "informative", "C") for n in ("fusion", "fusion_moddrop", "fusion_moddrop_noind")]
        for name, task, part in variants:
            with self.subTest(name=name, task=task), tempfile.TemporaryDirectory() as tmp:
                checkpoint, metrics, model = fixture(name, task, part)
                path = Path(tmp) / f"{metrics['experiment_id']}.pt"
                torch.save(checkpoint, path)
                restored = restore_checkpoint(path, metrics, sha256(path))
                batch = {"text": torch.randint(0, 4, (2, 64)), "image": torch.randn(2, 512),
                         "image_avail": torch.tensor([1., 0.]), "text_avail": torch.tensor([0., 1.])}
                with torch.no_grad():
                    torch.testing.assert_close(restored.model(batch), model(batch), rtol=0, atol=0)
                self.assertFalse(restored.model.training)
                self.assertTrue(all(p.device.type == "cpu" for p in restored.model.parameters()))

    def test_metadata_and_hash_mismatches_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, metrics, _ = fixture("fusion_moddrop", part="C")
            path = Path(tmp) / f"{metrics['experiment_id']}.pt"
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                restore_checkpoint(path, metrics, "0" * 64)
            for field, value in (("labels", list(reversed(checkpoint["labels"]))), ("selected_epoch", 9),
                                 ("mask_sha256", "0" * 64), ("seed", 1)):
                broken = deepcopy(checkpoint)
                broken[field] = value
                torch.save(broken, path)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    restore_checkpoint(path, metrics, sha256(path))
            torch.save(checkpoint, path)
            wrong = deepcopy(metrics)
            wrong["run_type"] = "exploratory"
            with self.assertRaisesRegex(ValueError, "final-run"):
                restore_checkpoint(path, wrong, sha256(path))

    def test_legacy_class_order_is_checked_against_paired_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, metrics, _ = fixture("image_only")
            path = Path(tmp) / f"{metrics['experiment_id']}.pt"
            torch.save(checkpoint, path)
            restored = restore_checkpoint(path, metrics, sha256(path))
            self.assertFalse(restored.labels_embedded)
            metrics["test"]["labels"].reverse()
            with self.assertRaisesRegex(ValueError, "class order"):
                restore_checkpoint(path, metrics, sha256(path))

    def test_default_inspection_performs_no_inference_or_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, metrics, _ = fixture("image_only")
            path = Path(tmp) / f"{metrics['experiment_id']}.pt"
            torch.save(checkpoint, path)
            paired = Path(tmp) / "metrics.json"
            paired.write_text(json.dumps(metrics), encoding="utf-8")
            with patch("src.evaluate_checkpoint.predict", side_effect=AssertionError("inference called")), \
                 patch("src.evaluate_checkpoint.EnvRun", side_effect=AssertionError("logger called")), \
                 patch("builtins.print"):
                main(["--checkpoint", str(path), "--metrics", str(paired), "--sha256", sha256(path)])
            self.assertEqual(set(Path(tmp).iterdir()), {path, paired})

    def test_execution_needs_explicit_id_and_numeric_comparison_is_strict(self):
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            parse_args(["--checkpoint", "a.pt", "--metrics", "m.json", "--sha256", "0" * 64, "--execute"])
        self.assertTrue(compare_metrics({"macro_f1": float("nan")}, {"macro_f1": 0.8}, 1e-6))
        self.assertTrue(compare_metrics({"confusion_matrix": [[1, 2]]}, {"confusion_matrix": [[1, 3]]}, 1e-6))
        self.assertEqual(compare_metrics({"macro_f1": .8}, {"macro_f1": .8}, 1e-6), [])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
