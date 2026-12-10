#!/usr/bin/env python3
"""Resolve the public source tree's workstation and GPU templates locally."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

RESEARCH_DIRS = {"Common", "Data", "GNN_pilot", "LLM_pilot", "Model_development", "Model_murged"}
TEXT_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".sh", ".toml", ".in", ".txt", ".R"}
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def absolute_path(value: str) -> str:
    result = Path(value).expanduser().resolve().as_posix()
    if any(char in result for char in ("\n", "\r", "'", '"', "\\")):
        raise argparse.ArgumentTypeError("Use a path without quotes, backslashes, or line breaks")
    return result


def gpu_mapping(value: str) -> tuple[str, str]:
    alias, sep, uuid = value.partition("=")
    if not sep or not alias.startswith("GPU-00000000-0000-4000-8000-") or not all(
        GPU_UUID.fullmatch(part) for part in (alias, uuid)
    ):
        raise argparse.ArgumentTypeError("Expected a template GPU UUID and a device GPU UUID, separated by =")
    return alias, uuid


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", default="/inputs", type=absolute_path)
    parser.add_argument("--gpu-map", action="append", default=[], type=gpu_mapping)
    args = parser.parse_args()

    values = {
        "/workspace/asd-ndd-model": absolute_path(str(root)),
        "/inputs/": args.inputs_root.rstrip("/") + "/",
        **dict(args.gpu_map),
    }
    pattern = re.compile("|".join(
        (r"(?<![\w./-])" if key.startswith("/") else "") + re.escape(key) for key in values
    ))
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode()
    changes = {}
    for name in filter(None, tracked.split("\0")):
        relative = Path(name)
        path = root / relative
        if relative.parts[0] not in RESEARCH_DIRS or path.is_symlink() or path.suffix not in TEXT_SUFFIXES:
            continue
        original = path.read_text(encoding="utf-8")
        configured = pattern.sub(lambda found: values[found[0]], original)
        if original != configured:
            changes[path] = configured

    edit = root / "Model_development/model_v3_edit"
    manifest = edit / "vendor/SNAPSHOT.json"
    if manifest.is_file():
        snapshot = json.loads(changes.get(manifest, manifest.read_text(encoding="utf-8")))
        updated_hashes = False
        for row in snapshot["files"]:
            source = Path(row["source"]).resolve()
            vendored = (edit / row["snapshot"]).resolve()
            if source not in changes and vendored not in changes:
                continue
            prior = source.read_bytes()
            if prior != vendored.read_bytes() or hashlib.sha256(prior).hexdigest() != row["sha256"]:
                raise ValueError(f"Local source or snapshot already differs: {source.name}")
            updated = changes.get(source, prior.decode()).encode()
            if updated != changes.get(vendored, prior.decode()).encode():
                raise ValueError(f"Configured source and snapshot differ: {source.name}")
            row["sha256"] = hashlib.sha256(updated).hexdigest()
            updated_hashes = True
        if updated_hashes:
            changes[manifest] = json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"

    for path, value in changes.items():
        path.write_text(value, encoding="utf-8")
    print(f"Configured {len(changes)} files in {root}")


if __name__ == "__main__":
    main()
