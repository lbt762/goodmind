"""Export the public GoodMind source tree from the current Git worktree."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_FILES = {
    ".editorconfig",
    ".env.example",
    ".gitignore",
    ".github/workflows/ci.yml",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "README.md",
    "RELEASE.md",
    "configure.py",
    "ingest.py",
    "main.py",
    "web.py",
    "workspace.py",
    "project.yaml",
    "prompts.yaml",
    "providers.json",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-web.txt",
    "docs/RESEARCH_REACT_DESIGN.md",
    "examples/field-notes.md",
    "examples/rag-benchmark.json",
    "examples/research_agent.py",
    "frontend/.gitignore",
    "frontend/index.html",
    "frontend/package-lock.json",
    "frontend/package.json",
    "frontend/vite.config.js",
    "scripts/archive_workspace_run.py",
    "scripts/build_source_release.py",
    "scripts/download_models.py",
    "scripts/view_model_logs.py",
    "tests/benchmark_rag.py",
}


def is_public(path: PurePosixPath) -> bool:
    if path.as_posix() in PUBLIC_FILES:
        return True
    if path.parts[0] == "src":
        return path.suffix == ".py"
    if path.parent.as_posix() == "tests":
        return path.name.startswith("test_") and path.suffix == ".py"
    return path.parts[:2] == ("frontend", "src") and path.suffix in {
        ".css",
        ".js",
        ".jsx",
        ".md",
    }


def build_source_release(output: Path) -> int:
    listed = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
        )
        .decode("utf-8")
        .split("\0")
    )
    files = sorted({path for path in listed if path and is_public(PurePosixPath(path))})
    missing = sorted(PUBLIC_FILES.difference(files))
    if missing:
        raise RuntimeError(
            f"Required release files are missing from the worktree: {', '.join(missing)}"
        )
    bad_files = [
        path
        for path in files
        if not (ROOT / path).is_file() or (ROOT / path).is_symlink()
    ]
    if bad_files:
        raise RuntimeError(
            f"Release entries must be regular files: {', '.join(bad_files)}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for path in files:
            member = ZipInfo(f"goodmind/{path}")
            member.external_attr = 0o100644 << 16
            archive.writestr(
                member, (ROOT / path).read_bytes(), compress_type=ZIP_DEFLATED
            )
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path for the new ZIP archive")
    output = parser.parse_args().output
    count = build_source_release(output)
    print(f"{output.resolve()} ({count} files)")


if __name__ == "__main__":
    main()
