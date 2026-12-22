#!/usr/bin/env python3
"""Package repository source files into a checksum-verified Colab zip bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

INCLUDE_ROOTS = (
    "src",
    "scripts",
    "configs",
    "data",
)
INCLUDE_FILES = (
    "DECISIONS.md",
    "RUNLOG.md",
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "reports/baseline_v3/hint_audit_100.csv",
)


def _git_head(repo_root: Path) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
        )
    except Exception:
        return "unknown"


def collect_bundle_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for root_name in INCLUDE_ROOTS:
        root_path = repo_root / root_name
        if not root_path.exists():
            continue
        for path in sorted(root_path.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and not path.name.endswith(".pyc"):
                files.append(path)
    for rel in INCLUDE_FILES:
        path = repo_root / rel
        if path.is_file():
            files.append(path)
    return files


def build_bundle(repo_root: Path, output_zip: Path, *, prefix: str = "lm47_a100") -> dict:
    files = collect_bundle_files(repo_root)
    manifest_files: dict[str, str] = {}
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            rel = path.relative_to(repo_root).as_posix()
            data = path.read_bytes()
            manifest_files[rel] = hashlib.sha256(data).hexdigest()
            zf.writestr(f"{prefix}/{rel}", data)
        manifest = {
            "base_git_head": _git_head(repo_root),
            "prefix": prefix,
            "file_count": len(manifest_files),
            "files": manifest_files,
        }
        zf.writestr(f"{prefix}/BUNDLE_MANIFEST.json", json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/LM47_Colab_A100_source.zip"),
    )
    parser.add_argument("--prefix", type=str, default="lm47_a100")
    args = parser.parse_args()
    manifest = build_bundle(args.repo_root, args.output, prefix=args.prefix)
    print(
        f"[build_colab_bundle] Wrote {args.output} "
        f"({manifest['file_count']} files, git_head={manifest['base_git_head'][:7]})"
    )


if __name__ == "__main__":
    main()
