"""Preview or archive intermediate checkpoints of a completed run."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.workspace.paths import run_log_dir


def archive_run(
    root: Path, run_id: str, *, minimum_days: int = 0, apply: bool = False, prune: bool = False,
) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id) or minimum_days < 0 or prune and not apply:
        raise ValueError("Use a valid run ID and age. Pruning requires --apply.")
    run = root.absolute() / run_id
    snapshots = run / "snapshots"
    if run.is_symlink() or snapshots.is_symlink() or not snapshots.resolve().is_relative_to(root.resolve()):
        raise ValueError("The snapshots must belong to the selected run directory.")
    files = sorted(
        (item for item in snapshots.glob("*.json") if item.is_file() and not item.is_symlink()
         and re.fullmatch(r"\d+_.+\.json", item.name)),
        key=lambda item: (item.stat().st_mtime_ns, item.name), reverse=True,
    )
    readable = []
    for item in files:
        try:
            value = json.loads(item.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if isinstance(value, dict) and isinstance(value.get("run"), dict):
            readable.append((item, value["run"].get("status")))
    if not readable or readable[0][1] != "completed":
        raise ValueError("A readable completed checkpoint is required for archival.")
    keep = {item for item, _ in readable[:2]}
    cutoff = time.time() - minimum_days * 86400
    selected = [item for item in files if item not in keep and item.stat().st_mtime <= cutoff]
    plan = {"run_id": run_id, "checkpoints": [item.name for item in selected], "retained": sorted(item.name for item in keep)}
    if not apply or not selected:
        return plan

    hashes = {item.name: hashlib.sha256(item.read_bytes()).hexdigest() for item in selected}
    manifest = json.dumps(hashes, sort_keys=True)
    tag = hashlib.sha256(manifest.encode()).hexdigest()[:16]
    destination = run / f"snapshots-{tag}.zip"
    if destination.is_symlink():
        raise ValueError("The archive path must be a regular file in the run directory.")
    if not destination.exists():
        with NamedTemporaryFile(prefix="snapshot-archive-", suffix=".zip", dir=run, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
                for item in selected:
                    archive.write(item, arcname=item.name)
                archive.writestr("manifest.json", manifest)
            verify_archive(temporary, hashes)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    verify_archive(destination, hashes)
    if prune:
        if any(item.is_symlink() or hashlib.sha256(item.read_bytes()).hexdigest() != hashes[item.name] for item in selected):
            raise ValueError("Checkpoints changed during archival. The originals were kept.")
        for item in selected:
            item.unlink()
    return {**plan, "archive": str(destination), "pruned": prune}


def verify_archive(path: Path, hashes: dict[str, str]) -> None:
    try:
        with ZipFile(path) as archive:
            valid = not archive.testzip() and json.loads(archive.read("manifest.json")) == hashes and all(
                hashlib.sha256(archive.read(name)).hexdigest() == digest for name, digest in hashes.items()
            )
    except (BadZipFile, KeyError, ValueError) as error:
        raise ValueError("The archive failed verification.") from error
    if not valid:
        raise ValueError("The archive failed verification.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--minimum-days", type=int, default=0)
    parser.add_argument("--apply", action="store_true", help="Write and verify the archive")
    parser.add_argument("--prune", action="store_true", help="Remove archived intermediate checkpoints after verification")
    args = parser.parse_args()
    try:
        result = archive_run(run_log_dir(), args.run_id, minimum_days=args.minimum_days, apply=args.apply, prune=args.prune)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
