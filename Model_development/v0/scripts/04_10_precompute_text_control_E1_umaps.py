#!/usr/bin/env python3
"""Precompute only shared-panel E1 UMAP caches after five-arm readouts finish.

This CPU helper overlaps E1 visualization with subsequent GPU E2 training.  Its
cache bindings exactly match the frozen final geometry driver and five-arm
wrapper.  It never creates a training or overall geometry completion marker.
"""

from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

import compare_text_encoder_controls_embeddings as controls
import compare_text_encoder_embeddings as geometry


ROOT = Path(__file__).resolve().parents[1]


def shared_geometry_binding() -> tuple[dict[str, Any], str]:
    """The exact code-source map constructed by the frozen final comparison."""
    sources = {
        "geometry_driver": {"path": str(Path(geometry.__file__).resolve()),
                            "sha256": geometry._sha(geometry.__file__)},
        "five_condition_wrapper": {"path": str(Path(controls.__file__).resolve()),
                                   "sha256": geometry._sha(controls.__file__)},
    }
    return sources, geometry._identity(sources)


@contextmanager
def precompute_lock(path: Path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another E1 UMAP precompute helper is active") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _readout_ready(path: Path) -> bool:
    return path.is_file() and json.loads(path.read_text()).get("complete") is True


def precompute(
    root: str | Path = ROOT, *, run_root: str | Path | None = None,
    panel_path: str | Path | None = None, output: str | Path | None = None,
    seed: int = 20261126, watch: bool = False, poll_seconds: float = 10,
    progress=None,
) -> dict[str, Any]:
    """Write compatible E1 sample/UMAP caches, independently of E2 completion."""
    root = Path(root).resolve()
    runs = Path(run_root).resolve() if run_root else root / "results" / controls.STUDY
    output = Path(output).resolve() if output else runs / "comparison"
    panel_path = Path(panel_path).resolve() if panel_path else root / "results/additional_validation_20261130/representation/sampled_cell_panel.tsv.gz"
    if seed != controls.EXPECTED_SEEDS[0]:
        raise ValueError("E1 precompute must use the fixed primary geometry seed 20261126")
    if not np.isfinite(poll_seconds) or not 0 < poll_seconds <= 60:
        raise ValueError("poll_seconds must be positive and at most 60")
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "precompute_E1_status.json"
    marker_path = output / "precompute_E1_manifest.json"
    readout_path = runs / "readouts_manifest.json"
    started = time.monotonic()

    def emit(stage, **facts):
        value = {"stage": stage, "complete": stage == "complete", "pid": os.getpid(),
                 "scope": "E1_sampled_UMAP_precompute_only", "overall_geometry_complete": False,
                 "updated_utc": datetime.now(timezone.utc).isoformat(), **facts}
        geometry.write_json(status_path, value)
        if progress is not None:
            progress(stage, **facts)
        else:
            print(json.dumps(value, ensure_ascii=False), flush=True)

    with precompute_lock(output / "precompute_E1.lock"):
        try:
            geometry.write_json(marker_path, {"complete": False, "scope": "E1_sampled_UMAP_precompute_only",
                                             "overall_geometry_complete": False, "pid": os.getpid()})
            while not _readout_ready(readout_path):
                emit("waiting_for_completed_five_arm_readouts", readouts_manifest=str(readout_path))
                if not watch:
                    raise RuntimeError("Five-arm full-cell readouts are not complete; use --watch to wait")
                time.sleep(poll_seconds)
            readout = json.loads(readout_path.read_text())
            readout_sha256 = geometry._sha(readout_path)
            prepared = root / "results/prepared_20261126"
            preparation_path = prepared / "preparation_manifest.json"
            preparation = json.loads(preparation_path.read_text())
            expected_full = int(preparation["cells"])
            if (readout.get("cells") != expected_full or readout.get("all_cells_encoded") is not True
                    or tuple(readout.get("variants", ())) != controls.ARMS
                    or set(readout.get("output_files", {})) != set(controls.ARMS)):
                raise ValueError("Readout marker must bind all five completed full-cohort arrays")
            sources, implementation_sha256 = shared_geometry_binding()
            panel = geometry.load_panel(panel_path)
            alignment_binding = {
                "panel_sha256": geometry._sha(panel_path),
                "metadata": geometry.stat_identity(prepared / "metadata.tsv.gz"),
                "preparation_sha256": geometry._sha(preparation_path),
                "implementation_sha256": implementation_sha256,
                "study_name": controls.STUDY, "arms": list(controls.ARMS),
            }
            alignment_path = output / "panel_alignment.json"
            emit("verifying_fixed_panel_alignment", sampled_cells=len(panel), full_cohort_cells=expected_full)
            if alignment_path.exists():
                cached = json.loads(alignment_path.read_text())
                if cached.get("binding") != alignment_binding:
                    raise ValueError("Comparison panel alignment inputs changed")
                alignment = cached["alignment"]
            else:
                alignment = geometry.validate_panel_alignment(panel, prepared / "metadata.tsv.gz",
                                                               expected_full_cells=expected_full)
                geometry.write_json(alignment_path, {"binding": alignment_binding, "alignment": alignment})
            artifacts, input_identities = {}, []
            for arm in controls.ARMS:
                readout_array = runs / arm / "readouts.npy"
                source = geometry.stat_identity(readout_array)
                recorded = readout["output_files"][arm].get("readouts.npy", {})
                if any(recorded.get(key) != value for key, value in source.items()):
                    raise ValueError(f"Completed readout identity differs from its manifest: {arm}")
                sample_path = output / f"{arm}_E1_sample.npy"
                sample_manifest = sample_path.with_suffix(".json")
                binding = {"source": source, "panel_sha256": alignment_binding["panel_sha256"],
                           "implementation_sha256": alignment_binding["implementation_sha256"]}
                if sample_path.exists() and sample_manifest.exists():
                    stored = json.loads(sample_manifest.read_text())
                    if stored.get("binding") != binding or stored.get("sample_sha256") != geometry._sha(sample_path):
                        raise ValueError("Sampled embedding cache identity/checksum changed")
                    vectors = np.load(sample_path, allow_pickle=False)
                else:
                    emit("gathering_saved_E1_panel_rows", arm=arm, sampled_cells=len(panel))
                    vectors = geometry.sample_array(readout_array, panel.master_row.to_numpy(),
                                                     expected_full_cells=expected_full)
                    if geometry.stat_identity(readout_array) != source:
                        raise ValueError("Readouts changed while gathering the fixed E1 panel")
                    temporary = sample_path.with_suffix(".partial.npy")
                    np.save(temporary, vectors, allow_pickle=False)
                    temporary.replace(sample_path)
                    geometry.write_json(sample_manifest, {"binding": binding,
                        "sample_sha256": geometry._sha(sample_path), "shape": list(vectors.shape)})
                if vectors.ndim != 2 or len(vectors) != len(panel) or not np.isfinite(vectors).all():
                    raise ValueError("E1 sampled embeddings must remain finite and aligned to the fixed panel")
                coordinate_path = output / f"{arm}_E1_umap.npz"
                coordinate_manifest = coordinate_path.with_suffix(".json")
                binding = {"sample_sha256": geometry._sha(sample_path), "seed": seed,
                           "implementation_sha256": implementation_sha256}
                if coordinate_path.exists() and coordinate_manifest.exists():
                    stored = json.loads(coordinate_manifest.read_text())
                    if stored.get("binding") != binding or stored.get("sha256") != geometry._sha(coordinate_path):
                        raise ValueError("UMAP checkpoint identity/checksum changed")
                    with np.load(coordinate_path, allow_pickle=False) as cached:
                        coords, statuses = cached["coordinates"], cached["status"]
                    facts = stored["facts"]
                    if coords.shape != (len(panel), 2) or statuses.shape != (len(panel),):
                        raise ValueError("UMAP checkpoint rows differ from the original panel")
                    emit("reused_E1_umap", arm=arm, sampled_cells=len(panel))
                else:
                    emit("fitting_independent_E1_umap", arm=arm, sampled_cells=len(panel))
                    with threadpool_limits(limits=2):
                        coords, statuses, facts = geometry.umap_coordinates(vectors, seed)
                    temporary = coordinate_path.with_suffix(".partial.npz")
                    np.savez_compressed(temporary, coordinates=coords, status=statuses.astype(np.str_))
                    temporary.replace(coordinate_path)
                    geometry.write_json(coordinate_manifest, {"binding": binding,
                        "sha256": geometry._sha(coordinate_path), "facts": facts})
                if geometry.stat_identity(readout_array) != source:
                    raise ValueError("Completed E1 readouts changed during precompute")
                artifacts[arm] = {"sample": str(sample_path), "sample_sha256": geometry._sha(sample_path),
                    "sample_manifest_sha256": geometry._sha(sample_manifest),
                    "coordinates": str(coordinate_path), "coordinates_sha256": geometry._sha(coordinate_path),
                    "coordinates_manifest_sha256": geometry._sha(coordinate_manifest), "umap": facts}
                input_identities.append(source)
                emit("E1_arm_precompute_complete", arm=arm, arms_completed=len(artifacts), total_arms=len(controls.ARMS))
                del vectors, coords, statuses
            if geometry._sha(readout_path) != readout_sha256 or shared_geometry_binding() != (sources, implementation_sha256):
                raise ValueError("Readout manifest or frozen shared geometry code changed during precompute")
            manifest = {
                "schema_version": 1, "complete": True, "scope": "E1_sampled_UMAP_precompute_only",
                "overall_geometry_complete": False, "training_completion_asserted": False,
                "study_name": controls.STUDY, "arms": list(controls.ARMS), "representation": "E1",
                "seed": seed, "sampled_cells": len(panel), "full_cohort_cells_encoded_per_arm": expected_full,
                "query_cells": int(panel.is_query.sum()), "panel_path": str(panel_path),
                "panel_sha256": alignment_binding["panel_sha256"], "panel_alignment": alignment,
                "readouts_manifest": str(readout_path), "readouts_manifest_sha256": readout_sha256,
                "input_arrays": input_identities, "artifacts": artifacts,
                "shared_geometry_sources": sources, "shared_geometry_implementation_sha256": implementation_sha256,
                "precompute_script_sha256": geometry._sha(__file__), "cpu_threads": 2, "umap_n_jobs": 1,
                "elapsed_seconds": time.monotonic() - started,
            }
            geometry.write_json(marker_path, manifest)
            emit("complete", completed_arms=len(artifacts), manifest=str(marker_path), elapsed_seconds=manifest["elapsed_seconds"])
            return manifest
        except BaseException as error:
            emit("failed", error=repr(error))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args(argv)
    if args.detach:
        logs = args.root.resolve() / "logs" / controls.STUDY
        logs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log = logs / f"precompute_E1_{stamp}_{os.getpid()}.log"
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(args.root.resolve()),
                   "--seed", str(args.seed), "--poll-seconds", str(args.poll_seconds)]
        for flag, path in (("--run-root", args.run_root), ("--panel", args.panel), ("--output", args.output)):
            if path is not None:
                command.extend([flag, str(path.resolve())])
        if args.watch:
            command.append("--watch")
        with log.open("ab", buffering=0) as stream:
            process = subprocess.Popen(command, cwd=args.root.resolve(), stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
                env={**os.environ, **{name: "2" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")}})
        output = args.output.resolve() if args.output else (args.run_root.resolve() if args.run_root else args.root.resolve() / "results" / controls.STUDY) / "comparison"
        launch = {"pid": process.pid, "session_detached": True, "command": command, "log": str(log),
                  "status": str(output / "precompute_E1_status.json"),
                  "manifest": str(output / "precompute_E1_manifest.json")}
        geometry.write_json(logs / "precompute_E1_launch.json", launch)
        print(json.dumps(launch), flush=True)
        return launch
    return precompute(args.root, run_root=args.run_root, panel_path=args.panel, output=args.output,
                       seed=args.seed, watch=args.watch, poll_seconds=args.poll_seconds)


if __name__ == "__main__":
    main()
