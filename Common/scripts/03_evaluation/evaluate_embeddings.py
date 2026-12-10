#!/usr/bin/env python
"""Evaluate an existing embedding and keep all artifacts in one analysis folder."""
import argparse
from dataclasses import fields
import json
import math
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.evaluation import EvaluationConfig, evaluate_embedding, write_json


def add_evaluation_arguments(parser):
    parser.add_argument("--donor-key", default="donor_id")
    parser.add_argument("--condition-key", default="condition")
    parser.add_argument("--cell-type-key", default="cell_type")
    parser.add_argument("--control-label", default="control")
    parser.add_argument("--disease-label", default="ASD")
    parser.add_argument("--region-key", default="brain_region")
    parser.add_argument("--region", help="Optional within-region evaluation, e.g. PFC or ACC.")
    parser.add_argument("--covariates", nargs="*", default=list(EvaluationConfig().covariates), help="Available obs covariates; empty list disables adjustment.")
    parser.add_argument("--numeric-covariates", nargs="*", default=list(EvaluationConfig().numeric_covariates), help="Numeric fields; other covariates become donor cell fractions.")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--folds-file", type=Path, help="Shared TSV with donor_id, condition, fold; overrides --folds.")
    parser.add_argument("--min-cells", type=int, default=20, help="Minimum cells per donor x cell type.")
    parser.add_argument("--min-donors", type=int, default=5, help="Minimum eligible donors per condition within cell type.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--max-plot-cells", type=int, default=20000, help="Evaluation still uses all supplied cells.")
    parser.add_argument("--point-size", type=float, default=EvaluationConfig().point_size,
                        help="UMAP/PCA marker area in points squared; default 2.")
    parser.add_argument("--no-umap", action="store_true", help="Use PCA plots for a faster run.")


def validate_arguments(args, parser):
    if not math.isfinite(args.point_size) or args.point_size <= 0:
        parser.error("--point-size must be finite and positive.")
    if args.min_cells < 1 or args.min_donors < 2 or args.folds < 2:
        parser.error("Require --min-cells >= 1, --min-donors >= 2, --folds >= 2.")
    if min(args.bootstrap, args.permutations) < 2 or args.max_plot_cells < 4:
        parser.error("Require at least 2 bootstrap/permutation repeats and --max-plot-cells >= 4.")
    if args.seed < 0 or args.seed >= 2**32:
        parser.error("--seed must be between 0 and 2**32-1.")
    if args.control_label == args.disease_label:
        parser.error("Control and disease labels must differ.")
    forbidden = {args.condition_key, args.donor_key, args.cell_type_key, "diagnosis", "condition", "donor_id", "individual", "cell", "cell_id"}
    if forbidden.intersection(args.covariates):
        parser.error("Diagnosis, donor ID, and cell type cannot be nuisance covariates for this within-cell-type analysis.")


def resolve_path(value, prompt):
    text = str(value) if value is not None else input(prompt).strip().strip("\"'")
    if not text:
        raise ValueError("A path is required.")
    return Path(text).expanduser().resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Embedding H5AD (not raw gene counts); prompted when omitted.")
    parser.add_argument("--output", type=Path, help="New analysis DIRECTORY; prompted when omitted.")
    parser.add_argument("--embedding-key", help="Explicit .obsm key for other encoders/integration tools.")
    parser.add_argument("--in-place", action="store_true", help=argparse.SUPPRESS)
    add_evaluation_arguments(parser)
    args = parser.parse_args()
    validate_arguments(args, parser)
    try:
        source = resolve_path(args.input, "입력 embedding H5AD 경로: ")
        output = resolve_path(args.output, "출력 분석 폴더 경로/이름: ")
    except (ValueError, EOFError) as error:
        parser.error(str(error))
    if not source.is_file():
        parser.error(f"Input does not exist: {source}")
    if output.suffix.lower() == ".h5ad" or output.is_file():
        parser.error("--output must be an analysis directory, not an H5AD filename.")
    if output.exists() and any(output.iterdir()):
        manifest = output / "run_manifest.json"
        allowed = args.in_place and manifest.is_file() and source.parent == output / "embeddings"
        if not allowed or (output / "evaluation_config.json").exists():
            parser.error("Output folder is not empty; choose a new analysis name.")
    config = EvaluationConfig(**{f.name: getattr(args, f.name) for f in fields(EvaluationConfig) if f.name != "umap"}, umap=not args.no_umap)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    (output / 'logs/evaluation_command.json').write_text(json.dumps([sys.executable, *sys.argv], ensure_ascii=False, indent=2) + "\n")
    if not args.in_place:
        write_json(output / "run_manifest.json", {"status": "evaluating", "kind": "existing_embedding_evaluation", "input": str(source)})
    try:
        result = evaluate_embedding(source, output, config, args.embedding_key, args.folds_file)
    except Exception:
        (output / 'logs/evaluation_error.txt').write_text(traceback.format_exc())
        manifest = json.loads((output / "run_manifest.json").read_text())
        write_json(output / "run_manifest.json", {**manifest, "status": "failed_evaluation"})
        raise
    manifest = json.loads((output / "run_manifest.json").read_text())
    write_json(output / "run_manifest.json", {**manifest, "status": result["status"], "report": "report.md"})
    print(json.dumps({"status": result["status"], "analysis_folder": str(output),
                      "evaluated_donors": result["evaluated_donors"],
                      "cell_type_status": result["cell_type_status"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
