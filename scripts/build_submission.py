"""Package the committed source/results snapshot, excluding local inputs and environments."""

import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    if git("status", "--porcelain").strip():
        raise SystemExit("Commit the reviewed source/results snapshot before packaging.")
    commit = git("rev-parse", "HEAD").decode().strip()
    files = git("ls-tree", "-r", "--name-only", "HEAD").decode().splitlines()
    forbidden = []
    for name in files:
        path = Path(name)
        if ((path.parts[0] in {"data", "features", "checkpoints", "logs", "reproductions"}
             and path.name != ".gitkeep") or path.suffix.lower() in {".pt", ".pth", ".pyc"}
                or any(p.startswith(".venv") or p == "__pycache__" for p in path.parts)):
            forbidden.append(name)
    if forbidden:
        raise SystemExit("Remove prohibited tracked artifacts before submission: " + ", ".join(forbidden))
    output = ROOT / "reproductions"
    output.mkdir(exist_ok=True)
    archive = output / f"Team4_CrisisMMD-{commit[:8]}.zip"
    subprocess.run(["git", "archive", "--format=zip", "--prefix=Team4_CrisisMMD/",
                    f"--output={archive}", "HEAD"], cwd=ROOT, check=True)
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) >= len(files)
    manifest = {"git_commit": commit, "tracked_files": len(files), "archive": archive.name,
                "bytes": archive.stat().st_size, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "exclusions": ["raw data", "feature cache", "checkpoint binaries", "virtual environments", "untracked files"]}
    (output / "submission_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
