#!/usr/bin/env python
"""Run a representation and donor evaluation in one user-named analysis folder.

Run from the analysis environment. LangCell/biolord extraction is dispatched
to the project's models environment; evaluation always uses analysis Python.
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.evaluation import EvaluationConfig, resolve_donor_folds, write_json
from asd_ndd.model_io import CountReader
from asd_ndd.pilot_protocol import add_protocol_arguments, reject_protocol_overrides, ProtocolPlan

spec = importlib.util.spec_from_file_location("evaluate_cli", ROOT / "Common/scripts/03_evaluation/evaluate_embeddings.py")
evaluate_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_cli)


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["pca", "genept", "scelmo", "langcell", "biolord"])
    parser.add_argument("--input", type=Path, help="Raw-count H5AD; prompted when omitted.")
    parser.add_argument("--output", type=Path, help="New analysis DIRECTORY; prompted when omitted.")
    parser.add_argument("--counts-layer", default="counts")
    parser.add_argument("--asset", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gene-column", default="auto")
    parser.add_argument("--normalization", choices=["raw", "cp10k", "log1p_cp10k"])
    parser.add_argument("--pooling", choices=["aa", "wa"])
    parser.add_argument("--target-sum", type=float, default=10000)
    parser.add_argument("--max-cells", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-top-genes", type=int, default=2000)
    parser.add_argument("--n-components", type=int)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--known-attributes", nargs="*", default=[])
    parser.add_argument("--reuse-embedding", type=Path,
                        help="Protocol LangCell only: reuse a frozen embedding after input/checkpoint hash verification.")
    evaluate_cli.add_evaluation_arguments(parser)
    add_protocol_arguments(parser)
    args = parser.parse_args()
    if args.protocol:
        try:
            reject_protocol_overrides(sys.argv[1:])
            plan = ProtocolPlan(args.protocol, args.dataset, args.protocol_metadata, args.input)
            plan.projection_condition(args.model, args.preprocessing_condition)
        except (ValueError, KeyError, FileNotFoundError) as error:
            parser.error(str(error))
        if args.plan_only:
            print(json.dumps(plan.provenance(args.model, args.preprocessing_condition), indent=2, ensure_ascii=False))
            return 0
        try:
            destination = evaluate_cli.resolve_path(args.output, "출력 분석 폴더 경로/이름: ")
        except (EOFError, ValueError) as error:
            parser.error(str(error))
        from asd_ndd.protocol_runner import run_protocol_analysis
        return run_protocol_analysis(plan, args, destination)
    if args.dataset or args.protocol_metadata or args.preprocessing_condition or args.plan_only or args.reuse_embedding:
        parser.error("Protocol-specific arguments require --protocol.")
    evaluate_cli.validate_arguments(args, parser)
    try:
        source = evaluate_cli.resolve_path(args.input, "입력 raw-count H5AD 경로: ")
        output = evaluate_cli.resolve_path(args.output, "출력 분석 폴더 경로/이름: ")
    except (EOFError, ValueError) as error:
        parser.error(str(error))
    for field in ["asset", "checkpoint", "folds_file"]:
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.expanduser().resolve())
    if not source.is_file():
        parser.error(f"Input does not exist: {source}")
    if output.is_file() or output.suffix.lower() == ".h5ad" or (output.exists() and any(output.iterdir())):
        parser.error("Choose a new/empty analysis directory for --output, not an H5AD filename.")
    # Validate metadata/folds before spending model extraction time. Use the
    # full input cohort for a stable fold map even when --max-cells is set.
    reader = CountReader(source, args.counts_layer)
    try:
        config = EvaluationConfig(**{f.name: getattr(args, f.name) for f in evaluate_cli.fields(EvaluationConfig) if f.name != "umap"}, umap=not args.no_umap)
        folds = resolve_donor_folds(reader.obs, config, args.folds_file)
    finally:
        reader.close()
    output.mkdir(parents=True, exist_ok=True)
    for directory in ["embeddings", "figures", "tables", "metrics", "logs"]:
        (output / directory).mkdir(exist_ok=True)
    shared_folds = output / "tables/planned_donor_folds.tsv"
    # Snapshot external folds as well, so later edits cannot change this run.
    folds.to_csv(shared_folds, sep="\t", index=False)
    write_json(output / "analysis_config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    manifest = {"status": "running_model", "model": args.model, "input": str(source),
                "analysis_folder": str(output), "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "entrypoint_command": [sys.executable, *sys.argv]}
    write_json(output / "run_manifest.json", manifest)
    analysis_python = ROOT / ".envs/analysis/bin/python"
    model_python = ROOT / f".envs/{'models' if args.model in {'langcell', 'biolord'} else 'analysis'}/bin/python"
    embedding = output / "embeddings" / f"{args.model}.h5ad"
    model_command = [str(model_python), str(ROOT / "LLM_pilot/scripts/02_embedding/run_model.py"), "--model", args.model,
                     "--input", str(source), "--output", str(embedding), "--seed", str(args.seed)]
    for flag in ["counts_layer", "asset", "checkpoint", "gene_column", "normalization", "pooling", "target_sum",
                 "max_cells", "batch_size", "device", "n_top_genes", "n_components", "epochs"]:
        value = getattr(args, flag)
        if value is not None:
            model_command.extend(["--" + flag.replace("_", "-"), str(value)])
    if args.known_attributes:
        model_command.extend(["--known-attributes", *args.known_attributes])
    evaluation_command = [str(analysis_python), str(ROOT / "Common/scripts/03_evaluation/evaluate_embeddings.py"),
                          "--input", str(embedding), "--output", str(output), "--in-place", "--folds-file", str(shared_folds)]
    for flag in [f.name for f in evaluate_cli.fields(evaluate_cli.EvaluationConfig) if f.name not in {"umap", "covariates", "numeric_covariates"}]:
        value = getattr(args, flag)
        if value is not None:
            evaluation_command.extend(["--" + flag.replace("_", "-"), str(value)])
    evaluation_command.extend(["--covariates", *args.covariates, "--numeric-covariates", *args.numeric_covariates])
    if args.no_umap:
        evaluation_command.append("--no-umap")
    environment = os.environ.copy()
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
        environment[name] = "4"
    environment.update({"MPLBACKEND": "Agg", "JAX_PLATFORMS": "cpu", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    for step, command in [("model", model_command), ("evaluation", evaluation_command)]:
        write_json(output / "run_manifest.json", {**manifest, "status": f"running_{step}"})
        write_json(output / 'logs' / f"{step}_command.json", command)
        print(f"[{step}] {output}", flush=True)
        with (output / 'logs' / f"{step}.log").open("w") as log:
            process = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            write_json(output / "run_manifest.json", {**manifest, "status": f"failed_{step}", "exit_code": process.returncode})
            print(f"{step} failed. See {output / 'logs' / (step + '.log')}", file=sys.stderr)
            return process.returncode
    final = json.loads((output / "run_manifest.json").read_text())
    write_json(output / "run_manifest.json", {**final, "runtime_seconds": time.perf_counter() - started,
               "completed_at_utc": datetime.now(timezone.utc).isoformat()})
    print(f"{final['status']}: {output / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
