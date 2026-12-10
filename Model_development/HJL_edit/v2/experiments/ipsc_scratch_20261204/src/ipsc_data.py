"""iPSC-only raw RNA preparation; no learned prior or brain data is read.

The remote worker streams the original CSC H5AD.  The 3,000-gene axis is
selected from train-only logCP10K variance, with stable external Ensembl
mapping.  All 36,601 raw genes contribute to each cell's library size.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import time
from zoneinfo import ZoneInfo

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


EXPECTED_SHAPE = (651012, 36601)
CELL_TYPES = ["GABA", "NEFM+ glut", "NEFM- glut"]
CONDITIONS = ["0h", "1h", "6h"]
REFERENCE_NAMES = ["metadata.tsv.gz", "donor_splits.tsv", "genes.tsv",
                   "cell_library_totals.npy", "preparation_manifest.json"]


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def order_sha(values):
    return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest()


def binding(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_identity(path):
    path = Path(path).resolve()
    s = path.stat()
    return {"path": str(path), "size_bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def read_vector(node):
    if isinstance(node, h5py.Dataset):
        return node.asstr()[()] if node.dtype.kind in "OSU" else node[()]
    if "codes" in node and "categories" in node:
        categories = np.asarray(read_vector(node["categories"]), dtype=object)
        codes = np.asarray(node["codes"][()])
        if (codes < -1).any() or (codes >= len(categories)).any():
            raise ValueError(f"Invalid categorical codes at {node.name}")
        result = np.full(codes.shape, None, dtype=object)
        valid = codes >= 0
        result[valid] = categories[codes[valid]]
        return result
    if "values" in node and "mask" in node:
        result = np.asarray(read_vector(node["values"]), dtype=object)
        result[np.asarray(node["mask"][()], dtype=bool)] = None
        return result
    raise ValueError(f"Unsupported H5AD vector {node.name}")


def verified_references(reference_dir):
    directory = Path(reference_dir)
    original = read(directory / "preparation_manifest.json")
    files = {}
    for name in REFERENCE_NAMES:
        path = directory / name
        digest = sha(path)
        if name != "preparation_manifest.json" and digest != original["files"][name]["sha256"]:
            raise ValueError(f"Read-only iPSC reference changed: {name}")
        files[name] = {"path": str(path.resolve()), "sha256": digest}
    metadata = pd.read_csv(directory / "metadata.tsv.gz", sep="\t", low_memory=False)
    genes = pd.read_csv(directory / "genes.tsv", sep="\t", keep_default_na=False)
    donors = pd.read_csv(directory / "donor_splits.tsv", sep="\t", keep_default_na=False)
    totals = np.load(directory / "cell_library_totals.npy", allow_pickle=False)
    if len(metadata) != EXPECTED_SHAPE[0] or len(genes) != EXPECTED_SHAPE[1] or totals.shape != (len(metadata),):
        raise ValueError("iPSC source/reference dimensions differ")
    if not np.array_equal(metadata.master_row.to_numpy(), np.arange(len(metadata))):
        raise ValueError("Original iPSC row axis changed")
    if order_sha(metadata.cell_id) != original["cell_order_sha256"]:
        raise ValueError("Original iPSC cell order changed")
    if order_sha(genes.source_symbol) != original["source_gene_order_sha256"]:
        raise ValueError("Original iPSC gene order changed")
    if not np.array_equal(genes.source_gene_row.to_numpy(), np.arange(len(genes))):
        raise ValueError("Source gene row numbers are not a complete original axis")
    if not np.isfinite(totals).all() or (totals < 0).any() or (totals != np.floor(totals)).any():
        raise ValueError("Full-source library totals are invalid")
    if donors.donor_id.duplicated().any() or donors.split_group_id.nunique() != 28:
        raise ValueError("Original donor/co-culture split changed")
    joined = metadata[["donor_id", "diagnosis", "heldout_split", "split_group_id"]].drop_duplicates()
    if joined.groupby("donor_id").size().gt(1).any():
        raise ValueError("A donor crosses diagnosis, split or culture component")
    expected = donors.sort_values("donor_id").reset_index(drop=True)
    if not joined.sort_values("donor_id").reset_index(drop=True).equals(expected):
        raise ValueError("Metadata no longer matches the original iPSC donor split")
    if metadata.groupby("split_group_id").heldout_split.nunique().gt(1).any():
        raise ValueError("A co-culture component crosses splits")
    observed = donors.groupby("heldout_split").size().to_dict()
    if observed != {"test": 10, "train": 69, "val": 21}:
        raise ValueError(f"Original iPSC split sizes differ: {observed}")
    return metadata, genes, donors, totals, original, files


def batch_name(value):
    if pd.isna(value):
        return "UNK"
    number = float(value)
    if not np.isfinite(number) or number != int(number):
        raise ValueError("Sequencing batches must have known integral identifiers")
    return f"{int(number):03d}"


def prepare_metadata(reference_dir, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    m, _, donor_table, _, original, references = verified_references(reference_dir)
    fold = m.heldout_split.map({"train": 2, "val": 1, "test": 0}).to_numpy(dtype=np.int64)
    if pd.isna(fold).any():
        raise ValueError("Unknown held-out split")
    donors = sorted(m.donor_id.unique())
    donor_lookup = {name: i for i, name in enumerate(donors)}
    groups = sorted(m.split_group_id.unique())
    group_lookup = {name: i for i, name in enumerate(groups)}
    condition_lookup = {name: i for i, name in enumerate(CONDITIONS)}
    if set(m.condition) != set(CONDITIONS):
        raise ValueError("Original 0h/1h/6h conditions differ")
    batch_strings = m.batch.map(batch_name)
    train_batches = sorted(set(batch_strings[fold == 2]) - {"UNK"})
    dataset_lookup = {name: i + 1 for i, name in enumerate(train_batches)}
    age = pd.to_numeric(m.age, errors="coerce").to_numpy(dtype=np.float64)
    age[~np.isfinite(age)] = np.nan
    donor_ages = pd.DataFrame({"donor_id": m.donor_id, "age": age}).dropna().drop_duplicates()
    if donor_ages.groupby("donor_id").age.nunique().gt(1).any():
        raise ValueError("One donor has inconsistent age metadata")
    train_donors = set(donor_table.loc[donor_table.heldout_split.eq("train"), "donor_id"])
    train_age = donor_ages.loc[donor_ages.donor_id.isin(train_donors), "age"].to_numpy()
    if len(train_age) < 2:
        raise ValueError("Not enough train donor ages to fit a donor-balanced scaler")
    age_mean, age_std = float(train_age.mean()), float(train_age.std())
    age_scale = max(age_std, 1e-6)
    scaled_age = np.where(np.isfinite(age), (age - age_mean) / age_scale, 0).astype(np.float32)
    sex_string = m.sex.astype(str).str.strip().str.upper().str[0]
    sex = np.where(sex_string.eq("F"), 1, np.where(sex_string.eq("M"), 2, 0)).astype(np.int64)
    cell_type = m.cell_type_original.map({name: i for i, name in enumerate(CELL_TYPES)}).fillna(-1).to_numpy(dtype=np.int64)
    diagnosis = m.diagnosis.map({"Control": 0, "SCZ": 1})
    if diagnosis.isna().any():
        raise ValueError("Only verified Control and SCZ diagnoses are allowed")
    native_ct = cell_type >= 0
    diagnosis_eligible = native_ct & m.diagnosis_eligible.to_numpy(dtype=bool)
    arrays = {"cell_type": cell_type, "diagnosis": diagnosis.to_numpy(dtype=np.int64),
        "donor": m.donor_id.map(donor_lookup).to_numpy(dtype=np.int64),
        "condition": m.condition.map(condition_lookup).to_numpy(dtype=np.int64),
        "batch": pd.to_numeric(m.batch).to_numpy(dtype=np.int64),
        "age": scaled_age, "sex": sex,
        "region": np.ones(len(m), dtype=np.int64), "species": np.ones(len(m), dtype=np.int64),
        "dataset": batch_strings.map(dataset_lookup).fillna(0).to_numpy(dtype=np.int64),
        "fold": fold, "split_group": m.split_group_id.map(group_lookup).to_numpy(dtype=np.int64),
        "source_row": np.arange(len(m), dtype=np.int64),
        "supervised_eligible": native_ct, "diagnosis_eligible": diagnosis_eligible}
    np.savez_compressed(output / "metadata.npz", **arrays)
    names = {"cell_type": CELL_TYPES, "diagnosis": ["Control", "SCZ"], "donor": donors,
        "condition": CONDITIONS, "sex": ["UNK", "F", "M"], "region": ["UNK", "in_vitro"],
        "species": ["UNK", "human"], "dataset": ["UNK", *train_batches], "split_group": groups}
    write(output / "names.json", names)
    m[["cell_id", "master_row", "donor_id", "diagnosis", "condition", "cell_type_original", "batch",
       "age", "sex", "heldout_split", "split_group_id", "supervised_eligible", "diagnosis_eligible"]].to_csv(
        output / "metadata.tsv.gz", sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
    donor_table.to_csv(output / "donor_splits.tsv", sep="\t", index=False)
    manifest = {"complete": True, "cells": len(m), "donors": len(donors), "culture_components": len(groups),
        "reference_files": references, "original_cell_order_sha256": original["cell_order_sha256"],
        "all_source_cells_preserved": True, "brain_RNA_or_learned_prior_used": False,
        "split_policy": "Exact existing iPSC donor/co-culture component split; same donor across all times",
        "donors_per_split": donor_table.groupby("heldout_split").size().to_dict(),
        "supervised_cell_types": CELL_TYPES, "native_CT_eligible_cells": int(native_ct.sum()),
        "diagnosis_eligible_cells": int(diagnosis_eligible.sum()),
        "age": {"fit_unit": "one known age per train donor", "train_donors_with_age": len(train_age),
            "mean": age_mean, "std": age_std, "scale": age_scale, "missing_cells": int(np.isnan(age).sum()),
            "missing_value": "standardized zero", "fitted_on_train_only": True},
        "dataset": {"vocabulary_fitted_on_train_only": True, "names": names["dataset"],
            "unknown_code": 0, "unknown_validation_cells": int(((fold == 1) & (arrays["dataset"] == 0)).sum()),
            "unknown_test_cells": int(((fold == 0) & (arrays["dataset"] == 0)).sum())},
        "files": {name: {"sha256": sha(output / name), "bytes": (output / name).stat().st_size}
                  for name in ["metadata.npz", "metadata.tsv.gz", "names.json", "donor_splits.tsv"]}}
    write(output / "metadata_manifest.json", manifest)
    return manifest


def remote_prepare(source, reference_dir, output_dir, *, n_genes=3000, block_genes=64):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "preparation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        m, mapping, _, totals, original, references = verified_references(reference_dir)
        source = Path(source)
        source_record = source_identity(source)
        if source_record != original["source_identity"]:
            raise ValueError("Raw iPSC H5AD differs from the verified original source")
        identity = {"schema_version": 1, "source": source_record,
            "references": {name: item["sha256"] for name, item in references.items()},
            "code_sha256": sha(Path(__file__)), "n_genes": n_genes,
            "selection": "train-only unbiased variance of full-library log1p CP10K; min20 train nonzero cells; unambiguous Ensembl mapping",
            "block_genes": block_genes, "cell_order_sha256": original["cell_order_sha256"],
            "gene_order_sha256": original["source_gene_order_sha256"]}
        protocol = output / "preparation_protocol.json"
        if protocol.exists() and read(protocol)["identity_sha256"] != binding(identity):
            raise ValueError("Preparation source/code/settings changed; use a new output directory")
        write(protocol, {"identity_sha256": binding(identity), **identity})
        final_path = output / "remote_manifest.json"
        if final_path.exists():
            result = read(final_path)
            for name, record in result["files"].items():
                if sha(output / name) != record["sha256"]:
                    raise ValueError("Completed preparation artifact changed")
            return result
        started = time.monotonic()

        def progress(stage, **facts):
            state = {"stage": stage, "complete": False, "pid": os.getpid(), "host": socket.gethostname(),
                     "updated_KST": now(), "elapsed_seconds": time.monotonic() - started, **facts}
            write(output / "preparation_status.json", state)
            print(json.dumps(state), flush=True)

        train = m.heldout_split.eq("train").to_numpy()
        n_train = int(train.sum())
        denominator = np.maximum(totals.astype(np.float64), 1)
        with h5py.File(source, "r") as h:
            x = h["X"]
            if x.attrs["encoding-type"] != "csc_matrix" or tuple(x.attrs["shape"]) != EXPECTED_SHAPE:
                raise ValueError("Expected the unchanged original iPSC CSC RNA matrix")
            if order_sha(read_vector(h["obs"][h["obs"].attrs["_index"]])) != original["cell_order_sha256"]:
                raise ValueError("Raw source cell order differs")
            if order_sha(read_vector(h["var"][h["var"].attrs["_index"]])) != original["source_gene_order_sha256"]:
                raise ValueError("Raw source feature order differs")
            source_ncount = np.asarray(read_vector(h["obs"]["nCount_RNA"]), dtype=np.float64)
            if not np.array_equal(source_ncount, totals):
                raise ValueError("Verified all-gene library totals differ from source nCount_RNA")
            pointers = x["indptr"][()].astype(np.int64)
            stats_path = output / "train_gene_statistics.npz"
            if not stats_path.exists() or not (output / "counts_validation.json").exists():
                mean = np.zeros(EXPECTED_SHAPE[1], dtype=np.float64)
                variance = np.zeros_like(mean)
                nonzero = np.zeros(EXPECTED_SHAPE[1], dtype=np.int64)
                observed_totals = np.zeros(EXPECTED_SHAPE[0], dtype=np.float64)
                raw_stream = hashlib.sha256()
                raw_stream.update(pointers.tobytes())
                for first in range(0, EXPECTED_SHAPE[1], block_genes):
                    last = min(first + block_genes, EXPECTED_SHAPE[1])
                    left, right = pointers[first], pointers[last]
                    rows = x["indices"][left:right]
                    values = x["data"][left:right]
                    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
                        raise ValueError("Original RNA counts are not finite nonnegative integers")
                    if (rows < 0).any() or (rows >= EXPECTED_SHAPE[0]).any():
                        raise ValueError("Invalid source RNA cell index")
                    raw_stream.update(memoryview(rows))
                    raw_stream.update(memoryview(values))
                    observed_totals += np.bincount(rows, weights=values, minlength=EXPECTED_SHAPE[0])
                    normalized = np.log1p(values * (10000.0 / denominator[rows]))
                    for gene in range(first, last):
                        a, b = pointers[gene:gene + 2] - left
                        if (np.diff(rows[a:b]) <= 0).any():
                            raise ValueError("Source CSC gene columns must have sorted unique cell indices")
                        selected = normalized[a:b][train[rows[a:b]]]
                        nonzero[gene] = int(np.count_nonzero(selected))
                        total = selected.sum(dtype=np.float64)
                        square = np.square(selected).sum(dtype=np.float64)
                        mean[gene] = total / n_train
                        variance[gene] = max(0.0, (square - total * total / n_train) / max(n_train - 1, 1))
                    progress("train_gene_variance", genes_completed=last, total_genes=EXPECTED_SHAPE[1],
                             count_values_checked=int(right), total_count_values=int(pointers[-1]), train_cells=n_train)
                if not np.array_equal(observed_totals, totals):
                    raise ValueError("All raw source counts do not exactly reproduce every cell's library total")
                temporary_stats = output / "train_gene_statistics.partial.npz"
                np.savez(temporary_stats, mean_logCP10k=mean, variance_logCP10k=variance, train_nonzero_cells=nonzero)
                temporary_stats.replace(stats_path)
                write(output / "counts_validation.json", {"all_source_counts_validated": True,
                    "stored_values": int(pointers[-1]), "nCount_RNA_exact_match": True,
                    "full_source_count_sum": float(totals.sum()), "train_cells": n_train,
                    "train_only_gene_statistics": True, "statistics_sha256": sha(stats_path),
                    "source_X_ordered_block_stream_sha256": raw_stream.hexdigest()})
            else:
                if sha(stats_path) != read(output / "counts_validation.json")["statistics_sha256"]:
                    raise ValueError("Completed train-only gene statistics changed")
            with np.load(stats_path, allow_pickle=False) as archive:
                mean, variance, nonzero = [archive[name] for name in ("mean_logCP10k", "variance_logCP10k", "train_nonzero_cells")]
            mapping["gene_id"] = mapping.mapped_prior_gene_id.astype(str)
            valid = mapping.gene_id.str.match(r"^ENSG[0-9]+$") & (nonzero >= 20)
            if mapping.loc[valid, "gene_id"].duplicated().any():
                raise ValueError("Unambiguous source-to-Ensembl mapping is not one-to-one")
            selected = mapping.loc[valid, ["source_gene_row", "source_symbol", "gene_id"]].copy()
            selected["train_mean_logCP10k"] = mean[valid]
            selected["train_variance_logCP10k"] = variance[valid]
            selected["train_nonzero_cells"] = nonzero[valid]
            selected = selected.sort_values(["train_variance_logCP10k", "gene_id", "source_gene_row"],
                                            ascending=[False, True, True], kind="stable").head(n_genes).reset_index(drop=True)
            if len(selected) != n_genes:
                raise ValueError("Not enough eligible train-variable mapped genes")
            if selected.source_symbol.duplicated().any():
                raise ValueError("Selected source gene symbols are not unique")
            selected.insert(0, "selected_index", np.arange(n_genes))
            selected.to_csv(output / "selected_genes.tsv", sep="\t", index=False)
            write(output / "genes.json", selected.gene_id.tolist())
            progress("genes_selected", genes_completed=n_genes, total_genes=n_genes,
                     selected_genes_path=str(output / "selected_genes.tsv"), train_cells=n_train)
            source_columns = selected.source_gene_row.to_numpy(dtype=np.int64)
            lengths = pointers[source_columns + 1] - pointers[source_columns]
            out_pointer = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
            total_nnz = int(out_pointer[-1])
            data_path, index_path = output / "selected_CSC_data.npy", output / "selected_CSC_indices.npy"
            values_out = np.lib.format.open_memmap(data_path, mode="w+", dtype=np.float32, shape=(total_nnz,))
            indices_out = np.lib.format.open_memmap(index_path, mode="w+", dtype=np.int32, shape=(total_nnz,))
            for number, gene in enumerate(source_columns):
                a, b = pointers[gene:gene + 2]
                rows = x["indices"][a:b]
                raw = x["data"][a:b]
                left, right = out_pointer[number:number + 2]
                values_out[left:right] = np.log1p(raw * (10000.0 / denominator[rows])).astype(np.float32)
                indices_out[left:right] = rows
                if (number + 1) % 50 == 0 or number + 1 == n_genes:
                    values_out.flush(); indices_out.flush()
                    progress("extract_selected_genes", genes_completed=number + 1, total_genes=n_genes,
                             selected_nonzero_values=total_nnz)
            values_out.flush(); indices_out.flush()
        if source_identity(source) != source_record:
            raise ValueError("Original H5AD changed during read-only preparation")
        progress("converting_to_CSR", selected_nonzero_values=total_nnz)
        matrix = sparse.csc_matrix((values_out, indices_out, out_pointer), shape=(EXPECTED_SHAPE[0], n_genes)).tocsr()
        matrix.sort_indices()
        if matrix.dtype != np.float32 or not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
            raise ValueError("Selected expression is not finite nonnegative raw-derived logCP10k")
        progress("writing_expression_cache", shape=list(matrix.shape), selected_nonzero_values=matrix.nnz)
        expression = output / "expression.npz"
        temporary = output / "expression.partial.npz"
        sparse.save_npz(temporary, matrix, compressed=True)
        temporary.replace(expression)
        names = ["expression.npz", "selected_genes.tsv", "genes.json", "train_gene_statistics.npz", "counts_validation.json", "preparation_protocol.json"]
        result = {"complete": True, "completed_KST": now(), "host": socket.gethostname(),
            "identity_sha256": binding(identity), "source": source_record, "shape": list(matrix.shape),
            "nnz": matrix.nnz, "dtype": str(matrix.dtype), "source_cells_preserved": EXPECTED_SHAPE[0],
            "source_genes_for_library_size": EXPECTED_SHAPE[1], "train_cells_for_feature_selection": n_train,
            "selection": identity["selection"], "no_brain_RNA_or_learned_model_used": True,
            "files": {name: {"sha256": sha(output / name), "bytes": (output / name).stat().st_size} for name in names}}
        write(final_path, result)
        progress("complete", complete=True, shape=list(matrix.shape), nnz=matrix.nnz)
        return result


def load_data(directory, *, mask_test_diagnosis=True, verify=True):
    directory = Path(directory)
    manifest = read(directory / "manifest.json")
    if not manifest.get("complete"):
        raise ValueError("iPSC data preparation is incomplete")
    if verify:
        for name, item in manifest["files"].items():
            if sha(directory / name) != item["sha256"]:
                raise ValueError(f"Prepared iPSC cache artifact changed: {name}")
    matrix = sparse.load_npz(directory / "expression.npz").tocsr()
    with np.load(directory / "metadata.npz", allow_pickle=False) as archive:
        metadata = {name: archive[name] for name in archive.files}
    if mask_test_diagnosis:
        metadata["diagnosis"][metadata["fold"] == 0] = -1
    names = read(directory / "names.json")
    return matrix, metadata, names, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-worker", action="store_true")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-genes", type=int, default=3000)
    parser.add_argument("--block-genes", type=int, default=64)
    args = parser.parse_args()
    if not args.remote_worker:
        parser.error("Use scripts/01_prepare_data.py for the local orchestration")
    remote_prepare(args.source, args.references, args.output, n_genes=args.n_genes, block_genes=args.block_genes)


if __name__ == "__main__":
    main()
