#!/usr/bin/env python3
"""Build a fixed, bounded evaluation panel from existing full-master metadata.

The integrated expression matrix is never opened. Every input metadata row is
checked for contiguous original master order. Independent hash reservoirs keep
128 candidates per dataset/type/region/split/diagnosis stratum and 16 per known
supervised donor. Donor reservations are followed by minimum-filled-stratum
round robin, with a 128-cell donor cap (unknown donors are grouped per dataset).
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import heapq
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


EXPECTED_ROWS = 20_610_023
CHUNK_ROWS = 131_072
STRATUM_CAP = 128
DONOR_RESERVATION = 16
DONOR_CAP = 128
STRATA = ["dataset", "broad_cell_type", "coarse_region", "model_split", "class_label"]
COLUMNS = ["master_row", "cell_id", "dataset", "study_id", "donor_id",
           "broad_cell_type", "region", "coarse_region", "class_label",
           "class_index", "model_split", "supervised_eligible"]
MISSING_DONORS = {"", "na", "nan", "none", "unknown", "<na>"}


def _now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def _identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def _save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def _priority(rows, seed):
    """Bijective SplitMix64 of original row xor seed; independent of chunking."""
    value = np.asarray(rows, dtype=np.uint64) ^ np.uint64(seed)
    with np.errstate(over="ignore"):
        value = value + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return value ^ (value >> np.uint64(31))


def _smallest(frame, count):
    if len(frame) <= count:
        return frame.copy()
    indices = np.argpartition(frame["_priority"].to_numpy(), count - 1)[:count]
    return frame.iloc[indices].copy()


def _update(store, key, frame, count):
    candidate = _smallest(frame, count)
    if key in store:
        candidate = pd.concat((store[key], candidate), ignore_index=True)
    store[key] = _smallest(candidate, count)


def _stratum_tiebreak(key, seed):
    raw = json.dumps([seed, list(key)], ensure_ascii=False,
                     separators=(",", ":")).encode()
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


def _counts(frame, column):
    return {str(key): int(value) for key, value in
            frame[column].value_counts(dropna=False).sort_index().items()}


def _select_panel(strata, reservations, max_cells, seed, source_datasets):
    """Deterministically reserve donors, cover sources, then balance strata."""
    parts = list(strata.values()) + list(reservations.values())
    if not parts:
        raise ValueError("Metadata contains no panel candidates")
    candidates = pd.concat(parts, ignore_index=True).drop_duplicates("master_row")
    candidates = candidates.sort_values(["_priority", "master_row"]).reset_index(drop=True)
    row_lookup = {int(row): i for i, row in enumerate(candidates.master_row)}
    donor_keys = candidates["_donor_key"].to_numpy()
    candidate_rows = candidates.master_row.to_numpy()
    selected, donor_counts, stratum_counts = set(), Counter(), Counter()

    def add(index):
        row = int(candidate_rows[index])
        donor = donor_keys[index]
        if row in selected or donor_counts[donor] >= DONOR_CAP:
            return False
        if len(selected) >= max_cells:
            return False
        selected.add(row)
        donor_counts[donor] += 1
        key = tuple(candidates.iloc[index][STRATA])
        stratum_counts[key] += 1
        return True

    reserved_rows = sorted({int(row) for frame in reservations.values()
                            for row in frame.master_row})
    if len(reserved_rows) > max_cells:
        raise ValueError(f"{max_cells} panel slots cannot fit {len(reserved_rows)} donor reservations")
    for row in reserved_rows:
        if not add(row_lookup[row]):
            raise RuntimeError("A supervised donor reservation violates the fixed donor cap")

    covered = set(candidates.loc[candidates.master_row.isin(selected), "dataset"])
    for dataset in sorted(set(source_datasets) - covered):
        indices = np.flatnonzero(candidates.dataset.eq(dataset).to_numpy())
        if not any(add(int(index)) for index in indices):
            raise ValueError(f"Panel cannot retain at least one cell from source {dataset}")

    queues, heap = {}, []
    for key, positions in candidates.groupby(STRATA, observed=True, sort=False).indices.items():
        key = tuple(key)
        # candidates already follow the seeded priority order.
        queues[key] = list(map(int, positions))
        heapq.heappush(heap, (stratum_counts[key], _stratum_tiebreak(key, seed), key, 0))
    while heap and len(selected) < max_cells:
        _, tie, key, offset = heapq.heappop(heap)
        queue = queues[key]
        added = False
        while offset < len(queue):
            index = queue[offset]
            offset += 1
            if add(index):
                added = True
                break
        if added and offset < len(queue):
            heapq.heappush(heap, (stratum_counts[key], tie, key, offset))
    panel = candidates.loc[candidates.master_row.isin(selected)].copy()
    panel = panel.sort_values("master_row").reset_index(drop=True)
    if panel.master_row.duplicated().any() or panel.cell_id.duplicated().any():
        raise ValueError("Evaluation panel contains duplicate original cells")
    if set(panel.dataset) != set(source_datasets):
        raise RuntimeError("Evaluation panel silently omitted an input source")
    if panel.groupby("_donor_key").size().max() > DONOR_CAP:
        raise RuntimeError("Evaluation panel violates donor cap")
    for donor, reserved in reservations.items():
        have = int((panel["_donor_key"] == donor).sum())
        if have < len(reserved):
            raise RuntimeError(f"Evaluation panel lost reserved cells from {donor}")
    return panel, len(candidates), len(reserved_rows)


def prepare_panel(metadata_path, out_dir, max_cells=100000, seed=0, progress=None):
    """Return a manifest for panel_metadata.tsv, panel_rows.npy and coverage TSV.

    ``progress`` is called as ``progress(stage, **detail)``. The immutable
    compressed source remains read-only; only files under ``out_dir`` are made.
    No expression matrix is read or imported.
    """
    if not isinstance(max_cells, int) or isinstance(max_cells, bool) or max_cells < 1:
        raise ValueError("max_cells must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    metadata_path, out_dir = Path(metadata_path).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    source = _identity(metadata_path)
    settings = {"max_cells": max_cells, "seed": seed, "expected_rows": EXPECTED_ROWS,
                "stratum_cap": STRATUM_CAP, "supervised_donor_reservation": DONOR_RESERVATION,
                "donor_cap": DONOR_CAP, "strata": STRATA, "columns": COLUMNS}
    code_sha = _sha(Path(__file__))
    manifest_path = out_dir / "panel_sampling_manifest.json"
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text())
        if (not cached.get("complete") or cached.get("source_identity") != source
                or cached.get("settings") != settings or cached.get("code_sha256") != code_sha):
            raise ValueError("Existing panel belongs to different metadata, code or sampling settings")
        for name, record in cached["files"].items():
            if _sha(out_dir / name) != record["sha256"]:
                raise ValueError(f"Cached evaluation panel changed: {name}")
        if progress:
            progress("evaluation_panel_reused", panel_cells=cached["panel_cells"])
        return cached
    header = pd.read_csv(metadata_path, sep="\t", nrows=0).columns
    missing = set(COLUMNS) - set(header)
    if missing:
        raise ValueError(f"Prepared metadata lacks original columns {sorted(missing)}")
    dtype = {name: str for name in COLUMNS if name not in ["master_row", "class_index"]}
    dtype.update(master_row=np.int64, class_index=np.int64)
    strata, reservations = {}, {}
    stratum_totals, source_counts = Counter(), Counter()
    all_labels = {key: Counter() for key in ["broad_cell_type", "coarse_region", "class_label", "model_split"]}
    total = 0
    for frame in pd.read_csv(metadata_path, sep="\t", usecols=COLUMNS, dtype=dtype,
                             keep_default_na=False, chunksize=CHUNK_ROWS):
        frame = frame[COLUMNS].copy()
        if not np.array_equal(frame.master_row.to_numpy(), np.arange(total, total + len(frame))):
            raise ValueError("Prepared metadata no longer follows exact contiguous master row order")
        if frame.cell_id.str.strip().eq("").any() or frame.dataset.str.strip().eq("").any():
            raise ValueError("Original cell IDs and dataset labels must be nonempty")
        eligibility = frame.supervised_eligible.map({"True": True, "False": False,
                                                    "true": True, "false": False,
                                                    "1": True, "0": False})
        if eligibility.isna().any():
            raise ValueError("supervised_eligible must be an explicit boolean")
        frame["supervised_eligible"] = eligibility.astype(bool)
        known = ~frame.donor_id.str.strip().str.casefold().isin(MISSING_DONORS)
        if (frame.supervised_eligible & (~known | frame.class_index.lt(0))).any():
            raise ValueError("Supervised metadata has missing donor or class index")
        frame["_donor_key"] = np.where(known, "known::" + frame.donor_id,
                                        "unknown_source::" + frame.dataset)
        frame["_priority"] = _priority(frame.master_row.to_numpy(), seed)
        for key, indices in frame.groupby(STRATA, observed=True, sort=False).indices.items():
            key = tuple(key)
            stratum_totals[key] += len(indices)
            _update(strata, key, frame.iloc[indices], STRATUM_CAP)
        supervised = frame.loc[frame.supervised_eligible]
        for donor, indices in supervised.groupby("_donor_key", sort=False).indices.items():
            _update(reservations, donor, supervised.iloc[indices], DONOR_RESERVATION)
        source_counts.update(_counts(frame, "dataset"))
        for key in all_labels:
            all_labels[key].update(_counts(frame, key))
        total += len(frame)
        if progress:
            progress("evaluation_metadata_reservoir", processed_cells=total,
                     total_cells=EXPECTED_ROWS, strata=len(strata),
                     reserved_supervised_donors=len(reservations))
    if total != EXPECTED_ROWS:
        raise ValueError(f"Prepared metadata has {total} cells; expected {EXPECTED_ROWS}")
    if _identity(metadata_path) != source:
        raise RuntimeError("Prepared metadata changed while building evaluation panel")
    panel, candidate_count, reserved_count = _select_panel(
        strata, reservations, max_cells, seed, source_counts)
    selected_strata = panel.groupby(STRATA, observed=True).size().to_dict()
    coverage = pd.DataFrame([{**dict(zip(STRATA, key)), "source_cells": count,
                              "panel_cells": int(selected_strata.get(key, 0))}
                             for key, count in sorted(stratum_totals.items())])
    files = ["panel_metadata.tsv", "panel_rows.npy", "panel_stratum_coverage.tsv"]
    temporary = out_dir / (files[0] + ".partial")
    panel[COLUMNS].to_csv(temporary, sep="\t", index=False)
    temporary.replace(out_dir / files[0])
    temporary = out_dir / (files[1] + ".partial")
    with temporary.open("wb") as handle:
        np.save(handle, panel.master_row.to_numpy(dtype=np.int64), allow_pickle=False)
    temporary.replace(out_dir / files[1])
    temporary = out_dir / (files[2] + ".partial")
    coverage.to_csv(temporary, sep="\t", index=False)
    temporary.replace(out_dir / files[2])
    selected_counts = panel.groupby("_donor_key").size()
    result = {"complete": True, "created_KST": _now(), "source_identity": source,
              "code_sha256": code_sha, "settings": settings,
              "source_cells": total, "panel_cells": len(panel),
              "panel_metadata": str(out_dir / files[0]), "panel_rows": str(out_dir / files[1]),
              "expression_values_read": False, "original_data_modified": False,
              "candidate_cells": candidate_count, "reserved_supervised_cells": reserved_count,
              "reserved_supervised_donors": len(reservations),
              "all_datasets_included": set(panel.dataset) == set(source_counts),
              "source_dataset_count": len(source_counts), "panel_dataset_count": panel.dataset.nunique(),
              "source_dataset_counts": dict(sorted(source_counts.items())),
              "panel_dataset_counts": _counts(panel, "dataset"),
              "source_strata": len(strata), "panel_strata": len(selected_strata),
              "max_selected_cells_per_known_donor_or_unknown_source": int(selected_counts.max()),
              "label_coverage": {key: {"source": dict(sorted(counts.items())),
                                        "panel": _counts(panel, key)}
                                 for key, counts in all_labels.items()},
              "sampling": "SplitMix64(master_row XOR seed), top128/stratum and top16/supervised donor; reserve donor cells, cover sources, minimum-filled-stratum round robin with donor cap128",
              "panel_limit_interpretation": "A maximum, not an exact sample size. Candidate reservoirs and donor caps can yield fewer cells.",
              "row_order": "Increasing original master_row; all original metadata columns above retained",
              "files": {name: {"path": str(out_dir / name), "sha256": _sha(out_dir / name)}
                        for name in files}}
    # pandas/numpy scalar integers must be plain JSON-compatible values.
    result["panel_dataset_count"] = int(result["panel_dataset_count"])
    _save_json(manifest_path, result)
    if progress:
        progress("evaluation_panel_complete", panel_cells=len(panel),
                 datasets=result["panel_dataset_count"], strata=result["panel_strata"])
    return result
