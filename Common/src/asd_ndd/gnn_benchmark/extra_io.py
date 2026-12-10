"""Read-only sources for the two frozen-embedding supplementary experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import PROJECT, write_json
from .evaluation import EVALUATION_PROTOCOL, _finite_json
from .summary import main_run_qualification

MODELS = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50")
SEEDS = (20261111, 20261112, 20261113)
SAMPLING_SEED = 20261112
CELL_CAP = 30
LABELS = {"scnet": "scNET", "scgnn": "scGNN 2.0", "scgae": "scGAE",
          "cgc": "CGCompass", "gcn": "GCN", "mlp": "MLP", "pca50": "PCA50 reference"}
VERSIONS = {"P1": "p1_native_loss_v1", "P2": "p2_diagnosis_loss_v1"}
ROOT = PROJECT


def read_json(path):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON token {value}: {path}")
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_write_json(path, value):
    write_json(path, _finite_json(value))


def load_cohort(dataset):
    folder = PROJECT / "Common/data/metadata/gnn_benchmark_v1" / dataset
    metadata = read_json(folder / "manifest.json")
    execution = read_json(folder / "execution_manifest.json")
    for name in ("obs.tsv", "source_rows.npy", "splits.json"):
        if sha256(folder / name) != metadata["artifact_sha256"][name]:
            raise ValueError(f"Prepared source changed: {dataset}/{name}")
    obs = pd.read_csv(folder / "obs.tsv", sep="\t", dtype={"cell_id": str, "donor_id": str, "group_id": str})
    rows = np.load(folder / "source_rows.npy", allow_pickle=False)
    if len(obs) != metadata["cells"] or obs.cell_id.isna().any() or obs.cell_id.duplicated().any():
        raise ValueError("Invalid cell IDs or prepared cohort size.")
    if not np.array_equal(rows, obs.source_row.to_numpy()):
        raise ValueError("Prepared source rows and cell IDs disagree.")
    if set(obs.cell_type.astype(str)) != set(metadata["cell_types"]):
        raise ValueError("Prepared annotation disagrees with the source contract.")
    if obs.groupby("donor_id", observed=True).y.nunique().max() != 1:
        raise ValueError("A group has contradictory diagnosis labels.")
    splits = read_json(folder / "splits.json")["splits"]
    for split in splits:
        train, test = set(map(str, split["train"])), set(map(str, split["test"]))
        if train & test or train | test != set(obs.donor_id):
            raise ValueError(f"Invalid donor partition: {split['id']}")
        for typ in metadata["cell_types"]:
            if set(obs.loc[obs.cell_type.eq(typ), "donor_id"]) != train | test:
                raise ValueError("A primary cell type lacks a required donor.")
    cell_hash = hashlib.sha256(("\n".join(obs.cell_id) + "\n").encode()).hexdigest()
    return {"root": folder, "folder": folder, "dataset": dataset, "obs": obs,
            "splits": splits, "manifest": metadata, "metadata": metadata,
            "execution": execution, "cell_id_sha256": cell_hash,
            "input_sha256": {name: sha256(folder / name) for name in
                             ("manifest.json", "execution_manifest.json", "obs.tsv", "source_rows.npy", "splits.json")}}


def source_specs(pipeline, dataset, run_id="run_20261111", data=None, models=MODELS, seeds=SEEDS):
    data = load_cohort(dataset) if data is None else data
    sources = []
    for model in models:
        combinations = [(None, None)] if model == "pca50" else [
            (seed, split) for seed in seeds for split in ([None] if pipeline == "P1" else data["splits"])]
        for seed, split in combinations:
            if model == "pca50":
                folder = PROJECT / "Common/reports/gnn_benchmark/pca50" / run_id / dataset
                manifest_path = folder / "run.json"
            else:
                split_name = "all_splits" if split is None else split["id"]
                folder = (PROJECT / "GNN_pilot" / pipeline / "results/benchmarks" / VERSIONS[pipeline]
                          / run_id / dataset / model / split_name / f"seed_{seed}")
                manifest_path = folder / "manifest.json"
            manifest = read_json(manifest_path)
            completion = read_json(folder / "completion.json")
            if completion.get("status") != "complete":
                raise ValueError(f"Source has not completed evaluation: {folder}")
            if manifest.get("model") != model or manifest.get("dataset") != dataset:
                raise ValueError(f"Model/dataset mismatch: {folder}")
            if model != "pca50":
                if manifest.get("seed") != seed or manifest.get("completed_updates", manifest.get("optimizer_updates")) != 3000:
                    raise ValueError(f"Source seed/update mismatch: {folder}")
                if not main_run_qualification(manifest, pipeline, model)["qualified"]:
                    raise ValueError(f"Excluded legacy encoder: {folder}")
                if Path(manifest["prepared"]).resolve() != data["root"].resolve():
                    raise ValueError("Source used a different prepared cohort.")
                if pipeline == "P2":
                    if manifest["split_id"] != split["id"]:
                        raise ValueError("Wrong P2 checkpoint for the requested diagnosis split.")
                    for field in ("train", "test"):
                        if set(map(str, manifest[field + "_donors"])) != set(map(str, split[field])):
                            raise ValueError("P2 label mask differs from the original split.")
                    for key, filename in (("prepared_manifest_sha256", "manifest.json"),
                                          ("execution_manifest_sha256", "execution_manifest.json")):
                        if manifest[key] != data["input_sha256"][filename]:
                            raise ValueError("P2 frozen input contract changed.")
                elif manifest["execution_manifest"]["artifact_sha256"] != data["execution"]["artifact_sha256"]:
                    raise ValueError("P1 frozen execution features/context changed.")
                evaluation = folder / "evaluation"
            else:
                evaluation = folder
            evaluated = read_json(evaluation / "metrics/evaluation.json")
            if evaluated.get("evaluation_protocol") != EVALUATION_PROTOCOL:
                raise ValueError("The source does not use the accepted evaluation protocol.")
            splits = data["splits"] if split is None else [split]
            sources.append({"pipeline": pipeline, "dataset": dataset, "model": model,
                            "seed": seed, "source_seed": 20261111 if seed is None else seed,
                            "kind": "fixed_reference" if model == "pca50" else "trained_encoder",
                            "split_id": "all_splits" if split is None else split["id"],
                            "splits": splits, "source_dir": folder, "out": folder,
                            "embedding_path": folder / "embedding.npy", "manifest_path": manifest_path,
                            "manifest": manifest, "evaluation_dir": evaluation,
                            "source_id": f"{pipeline}:{dataset}:{model}:{'reference' if seed is None else seed}:{'all_splits' if split is None else split['id']}",
                            "embedding_sha256": sha256(folder / "embedding.npy"),
                            "manifest_sha256": sha256(manifest_path),
                            "completion_sha256": sha256(folder / "completion.json"),
                            "original_evaluation_sha256": sha256(evaluation / "metrics/evaluation.json")})
    return sources


def load_embedding(source, data=None):
    values = np.load(source["embedding_path"], mmap_mode="r", allow_pickle=False)
    if values.ndim != 2 or not np.isfinite(values).all() or (data is not None and len(values) != len(data["obs"])):
        raise ValueError("Source embedding must be finite and retain the prepared cell order.")
    if source["model"] == "pca50" and data is not None:
        with np.load(source["source_dir"] / "pca_transform.npz", allow_pickle=False) as saved:
            indices = np.load(data["root"] / "execution_gene_indices.npy", allow_pickle=False)
            if not np.array_equal(indices, saved["gene_indices"]):
                raise ValueError("PCA reference feature ordering differs.")
            x = np.load(data["root"] / "x512.npy", mmap_mode="r", allow_pickle=False)
            with threadpool_limits(limits=2):
                projected = (x - saved["mean"]) @ saved["components"].T
            if not np.allclose(projected, values, atol=5e-5, rtol=1e-5):
                raise ValueError("Saved PCA projection does not reproduce source cell ordering.")
    return values


def source_record(source):
    keys = ("source_id", "pipeline", "dataset", "model", "seed", "source_seed", "kind", "split_id",
            "embedding_path", "manifest_path", "source_dir", "evaluation_dir", "embedding_sha256",
            "manifest_sha256", "completion_sha256", "original_evaluation_sha256")
    return {key: str(source[key]) if isinstance(source[key], Path) else source[key] for key in keys}


def output_dir(pipeline, experiment):
    return PROJECT / "GNN_pilot" / pipeline / "results/extra_exp" / experiment


iter_sources = source_specs
load_dataset = load_cohort
