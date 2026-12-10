#!/usr/bin/env python
"""Extract real-data embeddings (or fit exploratory biolord) from raw-count H5AD."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
import anndata as ad
import numpy as np
import pandas as pd
from asd_ndd.model_io import CountReader
from asd_ndd.representations import run_gene_projection, run_pca, run_biolord, run_langcell
from asd_ndd.pilot_protocol import add_protocol_arguments, reject_protocol_overrides, ProtocolPlan, CommonGeneReader


def named_path(value, prompt):
    text = str(value) if value is not None else input(prompt).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1]
    if not text:
        raise ValueError("A file path is required.")
    return Path(text).expanduser()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=str.lower, choices=["pca", "genept", "scelmo", "langcell", "biolord"])
    parser.add_argument("--input", type=Path, help="Input H5AD; prompted for when omitted.")
    parser.add_argument("--output", type=Path, help="Embedding H5AD filename; prompted for when omitted.")
    parser.add_argument("--counts-layer", default="counts", help="Raw-count layer, or X when X is raw counts.")
    parser.add_argument("--asset", type=Path, help="GenePT/scELMo author gene dictionary (.pickle or numeric .npz).")
    parser.add_argument("--checkpoint", type=Path, help="LangCell checkpoint directory containing cell_bert and cell_proj.bin.")
    parser.add_argument("--gene-column", default="auto", help="var column for gene IDs, var_names, or auto.")
    parser.add_argument("--normalization", choices=["raw", "cp10k", "log1p_cp10k"], help="GenePT/scELMo input transform; default log1p_cp10k.")
    parser.add_argument("--pooling", choices=["aa", "wa"], help="Default: GenePT aa (official notebook), scELMo wa.")
    parser.add_argument("--target-sum", type=float, default=10000)
    parser.add_argument("--max-cells", type=int, help="Uniform seeded cell subset for execution checks; omit to use every cell.")
    parser.add_argument("--batch-size", type=int, help="Default: LangCell 8, biolord 128, other models 1024.")
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N (LangCell/biolord only).")
    parser.add_argument("--n-top-genes", type=int, default=2000, help="PCA/biolord HVGs; 0 retains all features.")
    parser.add_argument("--n-components", type=int, help="PCA components or biolord unknown latent dimension; defaults 50/32.")
    parser.add_argument("--epochs", type=int, default=50, help="biolord training epochs.")
    parser.add_argument("--known-attributes", nargs="*", default=[], help="biolord categorical obs columns; default none.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing embedding output, not input counts.")
    add_protocol_arguments(parser)
    args = parser.parse_args()
    plan = None
    if args.protocol:
        try:
            reject_protocol_overrides(sys.argv[1:])
            plan = ProtocolPlan(args.protocol, args.dataset, args.protocol_metadata, args.input)
            condition, transform = plan.projection_condition(args.model, args.preprocessing_condition)
        except (ValueError, KeyError, FileNotFoundError) as error:
            parser.error(str(error))
        if args.plan_only:
            print(json.dumps(plan.provenance(args.model, args.preprocessing_condition), indent=2, ensure_ascii=False))
            return
        args.input = plan.input_path
        args.counts_layer = plan.spec["preprocessing"]["raw_counts_layer"]
        args.target_sum = plan.spec["preprocessing"]["normalize_target"]
        args.seed = plan.spec["evaluation"]["velmeshev_splits"]["primary_seed"]
        if args.model in {"genept", "scelmo"}:
            args.gene_column = "gene_symbol"
            args.pooling = transform["pooling"]
            args.normalization = transform["normalization"]
        if args.model == "pca":
            args.n_top_genes = plan.spec["reference_models"]["pca"]["hvg"]["n"]
            args.n_components = plan.spec["reference_models"]["pca"]["components"]
    elif args.dataset or args.protocol_metadata or args.preprocessing_condition or args.plan_only:
        parser.error("--dataset, --protocol-metadata, --preprocessing-condition and --plan-only require --protocol.")
    try:
        input_path = named_path(args.input, "입력 H5AD 파일 경로: ")
        output_path = named_path(args.output, "출력 embedding H5AD 경로/이름: ")
    except (EOFError, ValueError) as error:
        parser.error(f"Supply --input and --output: {error}")
    if output_path.is_dir():
        parser.error("--output must name an H5AD file, not an existing directory.")
    if not output_path.suffix:
        output_path = output_path.with_suffix(".h5ad")
    if output_path.suffix.lower() != ".h5ad":
        parser.error("--output must use the .h5ad extension.")
    artifacts = [output_path, output_path.with_suffix(".genes.tsv"), output_path.with_suffix(".run.json")]
    if any(path.resolve() == input_path.resolve() for path in artifacts):
        parser.error("Model outputs must not overwrite the raw-count input.")
    if output_path.exists() and not args.overwrite:
        parser.error("Output exists; choose another name or use --overwrite.")
    if args.max_cells is not None and args.max_cells < 1:
        parser.error("--max-cells must be positive.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.target_sum <= 0 or args.epochs < 1 or args.n_top_genes < 0:
        parser.error("Invalid target sum, epoch count, or HVG count.")
    if args.n_components is not None and args.n_components < 1:
        parser.error("--n-components must be positive.")
    if args.model not in {"genept", "scelmo"} and (args.normalization is not None or args.pooling is not None or args.asset is not None):
        parser.error("--normalization, --pooling, and --asset apply only to GenePT/scELMo.")
    if args.model != "langcell" and args.checkpoint is not None:
        parser.error("--checkpoint applies only to LangCell.")
    if args.model != "biolord" and args.known_attributes:
        parser.error("--known-attributes applies only to biolord.")
    if args.model in {"pca", "genept", "scelmo"} and args.device != "cpu":
        parser.error("PCA and frozen gene projections use CPU; --device applies to LangCell/biolord.")
    if args.model not in {"pca", "biolord"} and args.n_components is not None:
        parser.error("The pretrained asset determines this model's embedding dimension.")
    batch_size = args.batch_size or (8 if args.model == "langcell" else 128 if args.model == "biolord" else 1024)
    checkpoint_dir = output_path.with_suffix(".biolord_model")
    if args.model == "biolord" and checkpoint_dir.exists():
        parser.error(f"biolord checkpoint already exists: {checkpoint_dir}; use a new output name.")
    started = time.perf_counter()
    reader = CountReader(input_path, args.counts_layer)
    try:
        count = reader.shape[0]
        rows = plan.rows if plan else np.arange(count)
        if plan and args.model != "langcell":
            reader = CommonGeneReader(reader, plan.symbols, plan.setting["gene_symbol_key"])
        if args.max_cells is not None and args.max_cells < count:
            rows = np.sort(np.random.default_rng(args.seed).choice(count, args.max_cells, replace=False))
        obs = reader.obs.iloc[rows].copy()
        print(f"Running {args.model}: {len(rows)} of {count} cells, {reader.shape[1]} source features", flush=True)
        if args.model in {"genept", "scelmo"}:
            default_asset = ROOT / "LLM_pilot/assets" / ("GenePT/official/GenePT_gene_embedding_ada_text.pickle" if args.model == "genept" else "scELMo/ensem_emb_gpt3.5all_new.pickle")
            embedding, genes, details = run_gene_projection(
                reader, rows, (args.asset or default_asset).expanduser(), args.model, args.gene_column,
                args.pooling or ("aa" if args.model == "genept" else "wa"),
                args.normalization or "log1p_cp10k", batch_size, args.target_sum,
                cell_l2=bool(transform.get("cell_l2")) if plan else False,
            )
        elif args.model == "pca":
            embedding, genes, details = run_pca(reader, rows, batch_size, args.target_sum, args.n_top_genes, args.n_components or 50, args.seed)
        elif args.model == "biolord":
            output_path.parent.mkdir(parents=True, exist_ok=True)
            embedding, genes, details = run_biolord(reader, rows, batch_size, args.target_sum, args.n_top_genes,
                args.n_components or 32, args.seed, args.device, args.epochs, args.known_attributes, checkpoint_dir)
        else:
            embedding, genes, details = run_langcell(reader, rows, (args.checkpoint or ROOT / "LLM_pilot/assets/LangCell/ckpt").expanduser(), args.gene_column, batch_size, args.device)
    finally:
        reader.close()
    if embedding.ndim != 2 or len(embedding) != len(obs) or not np.isfinite(embedding).all():
        raise ValueError("The model did not produce one finite embedding per selected cell.")
    if plan and (np.linalg.norm(embedding, axis=1) == 0).any():
        raise ValueError("Protocol output contains zero vectors; no cells were silently excluded.")
    key = "X_" + args.model
    report = {
        "status": "completed", "model": args.model, "input": str(input_path.resolve()), "output": str(output_path.resolve()),
        "artifact_kind": "embedding_only_AnnData_X_and_obsm_not_gene_expression",
        "obsm_key": key, "input_cells": count, "output_cells": len(obs), "embedding_dimension": embedding.shape[1],
        "embedding_dtype": str(embedding.dtype),
        "cell_selection": "protocol_primary_cohort" if plan else "all" if len(rows) == count else "seeded_uniform_subset_for_execution_pilot",
        "cell_id_sha256": hashlib.sha256("\n".join(obs.index.astype(str)).encode()).hexdigest(),
        "zero_vector_cells": int(np.count_nonzero(np.linalg.norm(embedding, axis=1) == 0)),
        "seed": args.seed, "counts_layer": args.counts_layer, "batch_size": batch_size, "device": args.device,
        "runtime_seconds": time.perf_counter() - started,
        "process_peak_memory_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2,
        "held_out_donor_evaluation_performed": False, "input_counts_modified": False, **details,
    }
    if plan:
        report["pilot_protocol"] = plan.provenance(args.model, args.preprocessing_condition)
        report["protocol_primary_evaluation_performed"] = False
        if args.model == "pca":
            report["note"] = "Descriptive cohort PCA only. Use 30 --protocol for training-fold HVG/PCA and primary evaluation."
    report["versions"] = {}
    for package in ["anndata", "numpy", "scipy", "scanpy", "torch", "transformers", "scvi-tools", "biolord"]:
        try:
            report["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    source_config = json.loads((ROOT / "LLM_pilot/configs/model_sources.json").read_text())
    source_name = {"genept": "GenePT", "scelmo": "scELMo", "langcell": "LangCell", "biolord": "biolord"}.get(args.model)
    if source_name:
        report["official_source"] = source_config[source_name]
    output = ad.AnnData(np.asarray(embedding, dtype=np.float32), obs=obs,
                        var=pd.DataFrame(index=[f"embedding_{i}" for i in range(embedding.shape[1])]))
    output.obsm[key] = output.X
    output.uns["model_run_json"] = json.dumps(report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".part")
    output.write_h5ad(temporary, compression="gzip")
    temporary.replace(output_path)
    genes.to_csv(output_path.with_suffix(".genes.tsv"), sep="\t", index=True)
    output_path.with_suffix(".run.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if plan:
        plan.snapshot(output_path.with_suffix(".protocol"), args.model, args.preprocessing_condition)
    print(json.dumps({key: report[key] for key in ["status", "model", "output_cells", "embedding_dimension", "fit_scope", "output"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
