"""Resolve archived artifact locations without rewriting historical evidence."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .data import PROJECT


def _absolute(path: str | os.PathLike[str], root: Path) -> Path:
    value = Path(path).expanduser()
    return Path(os.path.abspath(value if value.is_absolute() else root / value))


def resolve_artifact_path(
    path: str | os.PathLike[str],
    *,
    root: str | os.PathLike[str] = PROJECT,
    ledger_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Return an existing path, consulting the recorded archive moves if needed.

    Absolute paths and paths relative to ``root`` are accepted. Existing paths,
    including production benchmark paths, are returned without redirection.
    Only complete path-component prefixes recorded in ``moves[{old,new}]`` are
    translated. Missing or ambiguous targets raise instead of guessing another
    artifact. Historical JSON, source hashes and checkpoint bytes are untouched.
    """
    project_root = Path(os.path.abspath(Path(root).expanduser()))
    candidate = _absolute(path, project_root)
    if candidate.exists():
        return candidate
    ledger = _absolute(
        ledger_path if ledger_path is not None else
        "Common/provenance/gnn_results_reorganization_20261112/relocation.json",
        project_root,
    )
    if not ledger.is_file():
        raise FileNotFoundError(f"Artifact does not exist: {candidate}; relocation ledger unavailable: {ledger}")
    metadata = json.loads(ledger.read_text())
    moves = metadata.get("moves")
    if not isinstance(moves, list):
        raise ValueError(f"Invalid relocation ledger (moves must be a list): {ledger}")
    matches = []
    for move in moves:
        if not isinstance(move, dict) or not isinstance(move.get("old"), str) or not isinstance(move.get("new"), str) or not move["old"] or not move["new"]:
            raise ValueError(f"Invalid relocation entry in {ledger}: {move!r}")
        old = _absolute(move["old"], project_root)
        new = _absolute(move["new"], project_root)
        try:
            suffix = candidate.relative_to(old)
        except ValueError:
            continue
        matches.append((len(old.parts), new / suffix))
    if not matches:
        raise FileNotFoundError(f"Artifact does not exist and has no recorded relocation: {candidate}")
    longest = max(length for length, _ in matches)
    targets = {target for length, target in matches if length == longest}
    if len(targets) != 1:
        raise ValueError(f"Ambiguous recorded relocation for {candidate}: {sorted(map(str, targets))}")
    target = targets.pop()
    if not target.exists():
        raise FileNotFoundError(f"Recorded relocation target is missing: {candidate} -> {target}")
    return target
