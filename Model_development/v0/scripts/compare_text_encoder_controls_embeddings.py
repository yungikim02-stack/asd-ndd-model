"""Paired E1/E2 cell geometry for three text encoders and two textless controls.

The 16,000 original unique reference cells contain the 4,000 original queries.
Every same-canonical-donor reference is excluded, including the query itself.
No full-cohort array is copied; only the shared sampled rows enter geometry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import compare_text_encoder_embeddings as geometry


ROOT = Path(__file__).resolve().parents[1]
STUDY = "text_encoder_controls_20261130"
ARMS = ("biobert", "langcell", "word2vec", "no_text_random", "no_text_constant")
EXPECTED_SEEDS = (20261126, 20261127, 20261128)
EXPECTED_RUNS = 15


def validate_completed_design(root: str | Path, run_root: str | Path, *, primary_seed=20261126):
    """Require all five arms and all three exact-budget fits before analysis."""
    root, runs = Path(root).resolve(), Path(run_root).resolve()
    preparation_path = root / "results/prepared_20261126/preparation_manifest.json"
    preparation = json.loads(preparation_path.read_text())
    full_cells = int(preparation["cells"])
    training_path = runs / "training_manifest.json"
    training = json.loads(training_path.read_text())
    if (training.get("complete") is not True or training.get("runs_completed") != EXPECTED_RUNS
            or tuple(training.get("arms", ())) != ARMS
            or tuple(training.get("seeds", ())) != EXPECTED_SEEDS
            or primary_seed != EXPECTED_SEEDS[0]):
        raise ValueError("Five-condition geometry requires all 15 exact-design completed fits")
    readout_path = runs / "readouts_manifest.json"
    readout = json.loads(readout_path.read_text())
    if (readout.get("complete") is not True or readout.get("cells") != full_cells
            or readout.get("all_cells_encoded") is not True
            or tuple(readout.get("variants", ())) != ARMS):
        raise ValueError("All five conditions must retain the same completed full-cohort readouts")
    files = [{"path": str(training_path), "sha256": geometry._sha(training_path)},
             {"path": str(readout_path), "sha256": geometry._sha(readout_path)}]
    for arm in ARMS:
        for seed in EXPECTED_SEEDS:
            path = runs / arm / f"seed_{seed}/run_manifest.json"
            manifest = json.loads(path.read_text())
            if (manifest.get("complete") is not True or manifest.get("seed") != seed
                    or manifest.get("updates_completed") != 2_580
                    or manifest.get("all_master_cells_in_readout") != full_cells):
                raise ValueError(f"Missing completed 2580-update full-cohort fit: {arm}/seed_{seed}")
            files.append({"path": str(path), "sha256": geometry._sha(path)})
    return {"complete": True, "training_runs": EXPECTED_RUNS, "arms": list(ARMS),
            "seeds": list(EXPECTED_SEEDS), "primary_seed": primary_seed,
            "full_cohort_cells": full_cells,
            "preparation_manifest_sha256": geometry._sha(preparation_path),
            "completed_manifests": files}


def compare_controls(
    root: str | Path = ROOT, *, run_root: str | Path | None = None,
    panel_path: str | Path | None = None, output: str | Path | None = None,
    figures: str | Path | None = None, seed: int = 20261126,
    skip_umap: bool = False, block_size: int = 128, progress=None,
) -> dict[str, Any]:
    """Use the shared geometry implementation with explicit five-column plots."""
    root = Path(root).resolve()
    runs = Path(run_root).resolve() if run_root else root / "results" / STUDY
    result_dir = Path(output).resolve() if output else runs / "comparison"
    design = validate_completed_design(root, runs, primary_seed=seed)
    source = {"five_condition_wrapper": {"path": str(Path(__file__).resolve()),
                                         "sha256": geometry._sha(__file__)}}

    def finalize(manifest):
        # Retain all fifteen bindings and detect changes before the shared
        # driver writes its final completion marker.
        for identity in design["completed_manifests"]:
            if geometry._sha(identity["path"]) != identity["sha256"]:
                raise ValueError("A five-condition completed run changed during geometry analysis")
        manifest.update(
            analysis="fixed_panel_text_encoder_and_textless_controls_geometry",
            completed_five_condition_design=design,
            condition_definitions={
                "biobert": "frozen BioBERT gene-description features",
                "langcell": "frozen official LangCell text encoder and pretrained text alignment projection",
                "word2vec": "frozen classic biomedical Word2Vec gene-description features",
                "no_text_random": "fixed random gene features with no description information",
                "no_text_constant": "the same fixed vector for every gene with no description information",
            },
            controls_are_textless=True, graph_and_expression_information_retained=True,
            umap_figure_layout="five condition columns by two rows (cell type, diagnosis)",
        )
        return manifest

    return geometry.compare(
        root, run_root=runs, panel_path=panel_path, output=result_dir, figures=figures,
        seed=seed, skip_umap=skip_umap, block_size=block_size, progress=progress,
        arms=ARMS, study_name=STUDY, expected_training_runs=EXPECTED_RUNS,
        umap_filename_suffix="five_conditions", driver_code_sources=source,
        finalize_manifest=finalize,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--skip-umap", action="store_true")
    parser.add_argument("--block-size", type=int, default=128)
    args = parser.parse_args(argv)
    return compare_controls(args.root, run_root=args.run_root, panel_path=args.panel,
                            output=args.output, figures=args.figures, seed=args.seed,
                            skip_umap=args.skip_umap, block_size=args.block_size)


if __name__ == "__main__":
    main()
