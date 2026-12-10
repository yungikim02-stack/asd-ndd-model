#!/usr/bin/env python
"""Replace scatter figures using saved coordinates and existing shift statistics."""
import argparse
from dataclasses import fields
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import h5py
import numpy as np
import pandas as pd
from anndata._io.specs import read_elem
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.evaluation import EvaluationConfig, plot_cell_coordinates, plot_shift_summary, write_json


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def redraw(folder, point_size):
    folder = folder.expanduser().resolve()
    config_path = folder / "evaluation_config.json"
    metrics_path = folder / "metrics/evaluation.json"
    coordinate_path = folder / "tables/plot_coordinates.tsv"
    settings = json.loads(config_path.read_text())
    metrics = json.loads(metrics_path.read_text())
    method = metrics.get("plot", {}).get("method")
    if method not in {"UMAP", "PCA"}:
        raise ValueError(f"No saved UMAP/PCA plot in {folder}")
    config = EvaluationConfig(**{f.name: settings[f.name] for f in fields(EvaluationConfig) if f.name in settings})
    config.point_size = point_size
    table_hashes = {path.name: sha256(path) for path in (folder / "tables").glob("*.tsv")}
    coordinates = pd.read_csv(coordinate_path, sep="\t", dtype={"cell_id": str}).set_index("cell_id")
    if not coordinates.index.is_unique:
        raise ValueError("Saved plot cell IDs must be unique.")
    source = Path(metrics["input_embedding"])
    if not source.is_file():
        source = folder / "embeddings" / source.name
    source_stat = source.stat()
    with h5py.File(source, "r") as handle:
        obs = read_elem(handle["obs"])
    plot_obs = obs.loc[coordinates.index].copy()
    xy = coordinates[["axis_1", "axis_2"]].to_numpy(float)
    summary = pd.read_csv(folder / "tables/disease_shift.tsv", sep="\t")
    old_size = settings.get("point_size", metrics.get("plot", {}).get("point_size", 4.0))

    # Draw and verify the replacements first. Atomic replacement removes old PNGs.
    with tempfile.TemporaryDirectory(prefix=".redraw_", dir=folder) as temporary:
        stage = Path(temporary)
        replacements = plot_cell_coordinates(xy, plot_obs, stage, config, method)
        replacements += plot_shift_summary(summary, stage)
        for path in replacements:
            with Image.open(path) as picture:
                picture.verify()
        assert np.isfinite(xy).all()
        assert table_hashes == {path.name: sha256(path) for path in (folder / "tables").glob("*.tsv")}
        assert (source.stat().st_size, source.stat().st_mtime_ns) == (source_stat.st_size, source_stat.st_mtime_ns)
        names = {path.name for path in replacements}
        figures = folder / "figures"
        stale = [path for pattern in ["umap_*.png", "pca_*.png", "disease_shift.png"]
                 for path in figures.glob(pattern) if path.name not in names]
        for path in replacements:
            path.replace(figures / path.name)
        for path in stale:
            path.unlink()

    at = datetime.now(timezone.utc).isoformat()
    settings["point_size"] = point_size
    write_json(config_path, settings)
    analysis_path = folder / "analysis_config.json"
    if analysis_path.is_file():
        analysis = json.loads(analysis_path.read_text())
        analysis["point_size"] = point_size
        write_json(analysis_path, analysis)
    metrics["plot"].update(point_size=point_size, point_linewidth=0, draw_order="seeded_random",
                           shift_point_size=12, redrawn_at_utc=at, coordinates_reused=True)
    write_json(metrics_path, metrics)
    record = {"redrawn_at_utc": at, "analysis_folder": str(folder), "previous_point_size": old_size,
              "point_size": point_size, "point_linewidth": 0, "draw_order": "seeded_random",
              "shift_point_size": 12, "coordinates_sha256": sha256(coordinate_path),
              "replaced_figures": sorted(names), "removed_stale_figures": [path.name for path in stale],
              "old_images_retained": False, "embedding_and_tables_unchanged": True,
              "evaluation_source_sha256": sha256(ROOT / "Common/src/asd_ndd/evaluation.py"),
              "command": [sys.executable, *sys.argv]}
    write_json(folder / 'logs/figure_redraw.json', record)
    return {"analysis": folder.name, "replaced_figures": len(names), "point_size": point_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--input", type=Path, help="Existing analysis folder to update in place.")
    selection.add_argument("--all", action="store_true", help="Update all completed analyses under LLM_pilot/results/analyses.")
    parser.add_argument("--point-size", type=float, default=EvaluationConfig().point_size,
                        help="UMAP/PCA marker area in points squared; default 2.")
    args = parser.parse_args()
    if not math.isfinite(args.point_size) or args.point_size <= 0:
        parser.error("--point-size must be finite and positive.")
    folders = [args.input] if args.input else [path for path in sorted((ROOT / "LLM_pilot/results/analyses").iterdir())
               if (path / "metrics/evaluation.json").is_file() and (path / "tables/plot_coordinates.tsv").is_file()]
    if not folders:
        parser.error("No completed analyses with saved plot coordinates were found.")
    total = 0
    for folder in folders:
        result = redraw(folder, args.point_size)
        total += result["replaced_figures"]
        print(json.dumps(result, ensure_ascii=False), flush=True)
    print(json.dumps({"status": "completed", "analyses": len(folders), "replaced_figures": total}), flush=True)


if __name__ == "__main__":
    main()
