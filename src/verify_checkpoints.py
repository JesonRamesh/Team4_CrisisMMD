"""Verify the selected checkpoint inventory without a forward pass or environmental run.

Hashes identify the supplied bytes. For hashes newly obtained from a download, matching
them does not independently establish the provenance of the historical training run.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import zipfile

from src import config
from src.evaluate_checkpoint import SHARED_CACHE_SHA256, restore_checkpoint, sha256


def verify_archive(path, expected):
    result = {"filename": path.name, "sha256": sha256(path), "members": [], "errors": []}
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            result["errors"].append(f"ZIP CRC failure: {bad}")
        members = [m for m in archive.infolist() if not m.is_dir()]
        names = [PurePosixPath(m.filename).name for m in members]
        if len(names) != 18 or len(set(names)) != 18 or set(names) != set(expected):
            result["errors"].append("ZIP must contain exactly the 18 selected checkpoint files, once each")
        for member, name in zip(members, names):
            parts = PurePosixPath(member.filename).parts
            if name not in expected or ".." in parts or member.filename.startswith("/"):
                result["errors"].append(f"Unexpected archive member: {member.filename}")
                continue
            digest = hashlib.sha256()
            with archive.open(member) as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(chunk)
            matched = digest.hexdigest() == expected[name].lower()
            result["members"].append({"name": member.filename, "bytes": member.file_size,
                                      "sha256": digest.hexdigest(), "matches_manifest": matched})
            if not matched:
                result["errors"].append(f"ZIP member SHA-256 mismatch: {name}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=config.ROOT / "configs" / "checkpoints.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=config.CHECKPOINTS_DIR)
    parser.add_argument("--archive", type=Path, help="optionally verify ZIP CRC, membership and member hashes")
    parser.add_argument("--features", type=Path, help="optionally verify the shared feature-cache checksum")
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR / "repro" / "checkpoint_inventory.json")
    args = parser.parse_args(argv)
    report = {"schema_version": 1, "date": datetime.now(timezone.utc).date().isoformat(),
              "mode": "bytes_and_strict_restoration_no_inference", "forward_passes": 0,
              "new_environmental_rows": 0, "manifest_sha256": None, "checkpoints": [], "errors": [],
              "provenance_boundary": "New download hashes identify supplied bytes, not independent proof of historical training.",
              "not_verified": ["fresh inference agreement", "independent retraining agreement"]}
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        report["manifest_sha256"] = sha256(args.manifest)
        entries = manifest["checkpoints"]
        expected = {Path(e["checkpoint"]).name: e["sha256"] for e in entries}
        if len(entries) != 18 or len(expected) != 18 or any(not h for h in expected.values()):
            raise ValueError("Manifest must identify 18 unique checkpoint files with non-null SHA-256 values")
        for entry in entries:
            name = Path(entry["checkpoint"]).name
            record = {"checkpoint": name, "hash_source": entry.get("hash_source"), "passed": False}
            try:
                metrics_path = config.ROOT / entry["metrics"]
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                for key in ("model", "task", "part", "seed", "selected_epoch", "val_macro_f1"):
                    if key == "val_macro_f1":
                        same = math.isclose(entry[key], metrics[key], rel_tol=0, abs_tol=1e-10)
                    else:
                        same = entry[key] == metrics[key]
                    if not same:
                        raise ValueError(f"Manifest {key} differs from paired metrics")
                checkpoint = args.checkpoint_dir / name
                restored = restore_checkpoint(checkpoint, metrics, entry["sha256"])
                record.update(passed=True, sha256=restored.digest, bytes=checkpoint.stat().st_size,
                              metrics=entry["metrics"], metrics_sha256=sha256(metrics_path),
                              family=restored.family, selected_epoch=metrics["selected_epoch"],
                              labels_embedded_in_checkpoint=restored.labels_embedded,
                              strict_state_restoration=True, inference_verified=False)
            except Exception as error:
                record["error"] = str(error)
                report["errors"].append(f"{name}: {error}")
            report["checkpoints"].append(record)
        if args.archive:
            report["archive"] = verify_archive(args.archive, expected)
            report["errors"].extend(report["archive"]["errors"])
        if args.features:
            digest = sha256(args.features)
            report["feature_cache"] = {"filename": args.features.name, "sha256": digest,
                                        "matches_team_reference": digest == SHARED_CACHE_SHA256}
            if digest != SHARED_CACHE_SHA256:
                report["errors"].append("Shared feature-cache SHA-256 differs from the team reference")
    except Exception as error:
        report["errors"].append(str(error))
    report["passed"] = not report["errors"]
    report["checkpoints_verified"] = sum(r["passed"] for r in report["checkpoints"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checkpoints_verified": report["checkpoints_verified"],
                      "mode": report["mode"], "errors": report["errors"], "output": str(args.out)}, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
