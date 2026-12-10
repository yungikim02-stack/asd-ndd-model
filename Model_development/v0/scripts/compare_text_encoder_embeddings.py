"""CPU comparison of the three new text-encoder arms on one fixed cell panel.

The full cohort remains encoded by the training workflow.  This analysis reads
only the original 16,000 sampled rows from each saved full-cohort array, excludes
every reference cell of the query's canonical donor, and fits independent UMAPs.
UMAP coordinates and distances must not be compared numerically across arms.
"""

from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from validate_full_master_representation import cross_donor_knn, stat_identity, write_json


HERE = Path(__file__).resolve().parents[1]
ARMS = ("biobert", "langcell", "word2vec")
REPRESENTATIONS = ("E1", "E2")
K_VALUES = (10, 30, 50)
SCOPES = ("all_query_all_reference", "test_query_all_reference", "test_query_train_reference")
REQUIRED_PANEL = {"master_row", "donor_id", "broad_cell_type", "class_label", "model_split", "is_query"}
ZERO_EPSILON = 1e-15


def _sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_panel(path: str | Path, *, expected_cells: int | None = 16_000,
               expected_queries: int | None = 4_000) -> pd.DataFrame:
    """Validate IDs and boolean roles while preserving the original panel order."""
    panel = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if not REQUIRED_PANEL <= set(panel):
        raise ValueError(f"Panel is missing columns: {sorted(REQUIRED_PANEL - set(panel))}")
    rows = pd.to_numeric(panel.master_row, errors="raise").to_numpy()
    if (not len(rows) or np.any(rows < 0) or not np.isfinite(rows).all()
            or np.any(rows != rows.astype(np.int64))):
        raise ValueError("Panel master_row values must be nonnegative integers")
    panel["master_row"] = rows.astype(np.int64)
    if panel.master_row.duplicated().any():
        raise ValueError("Panel master_row values must be unique")
    role = panel.is_query.str.lower()
    if not role.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Panel is_query must contain explicit boolean values")
    panel["is_query"] = role.isin(["true", "1"])
    if (panel.donor_id.str.strip().eq("").any() or
            panel.donor_id.ne(panel.donor_id.str.strip()).any()):
        raise ValueError("Panel requires nonempty canonical donor IDs without surrounding whitespace")
    for column in ("class_label", "model_split"):
        if panel.groupby("donor_id", sort=False)[column].nunique().gt(1).any():
            raise ValueError(f"Panel canonical donor has conflicting {column}")
    if expected_cells is not None and len(panel) != expected_cells:
        raise ValueError(f"Expected exactly {expected_cells} original panel cells, found {len(panel)}")
    if expected_queries is not None and int(panel.is_query.sum()) != expected_queries:
        raise ValueError(f"Expected exactly {expected_queries} original query cells")
    return panel


def validate_panel_alignment(panel: pd.DataFrame, metadata_path: str | Path, *,
                             expected_full_cells: int | None = None,
                             chunk_rows: int = 100_000) -> dict[str, Any]:
    """Stream metadata once; match every sampled row's donor, labels, and IDs."""
    header = pd.read_csv(metadata_path, sep="\t", nrows=0).columns
    columns = [column for column in ("master_row", "donor_id", "broad_cell_type", "class_label",
               "model_split", "cell_id", "dataset", "library_id") if column in panel and column in header]
    required = REQUIRED_PANEL - {"is_query"}
    if not required <= set(columns):
        raise ValueError("Full metadata lacks the columns required to verify panel row alignment")
    order = np.argsort(panel.master_row.to_numpy(), kind="stable")
    sorted_panel = panel.iloc[order].reset_index(drop=True)
    rows = sorted_panel.master_row.to_numpy()
    seen = offset = 0
    for chunk in pd.read_csv(metadata_path, sep="\t", dtype=str, keep_default_na=False,
                             usecols=columns, chunksize=chunk_rows):
        end = offset + len(chunk)
        left, right = np.searchsorted(rows, [offset, end])
        selected_rows = rows[left:right]
        if len(selected_rows):
            selected = chunk.iloc[selected_rows - offset].reset_index(drop=True)
            expected = sorted_panel.iloc[left:right].reset_index(drop=True)
            for column in columns:
                actual_values = selected[column].astype(str).to_numpy()
                expected_values = expected[column].astype(str).to_numpy()
                if not np.array_equal(actual_values, expected_values):
                    raise ValueError(f"Sampled master-row alignment mismatch in {column}")
            seen += len(selected_rows)
        offset = end
    if seen != len(panel):
        raise ValueError("Some panel master rows lie outside the full metadata")
    if expected_full_cells is not None and offset != expected_full_cells:
        raise ValueError("Full metadata row count differs from preparation manifest")
    return {"all_panel_rows_verified": True, "verified_columns": columns,
            "full_metadata_rows_streamed": offset, "sampled_rows_verified": seen,
            "metadata": stat_identity(metadata_path)}


def sample_array(path: str | Path, master_rows: np.ndarray, *,
                 expected_full_cells: int | None = None, batch_rows: int = 1_024) -> np.ndarray:
    """Gather a small panel from a memory map without copying the full array."""
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    rows = np.asarray(master_rows, dtype=np.int64)
    if array.ndim != 2 or array.dtype != np.float32 or array.shape[1] < 1:
        raise ValueError("Saved embeddings must be a 2D float32 array")
    if expected_full_cells is not None and array.shape[0] != expected_full_cells:
        raise ValueError("Saved embedding row count differs from original full cohort")
    if not len(rows) or rows.min() < 0 or rows.max() >= len(array):
        raise ValueError("Panel master rows lie outside saved embeddings")
    result = np.empty((len(rows), array.shape[1]), dtype=np.float32)
    order = np.argsort(rows, kind="stable")
    for start in range(0, len(rows), batch_rows):
        positions = order[start:start + batch_rows]
        result[positions] = array[rows[positions]]
    if not np.isfinite(result).all():
        raise ValueError("Sampled embeddings contain nonfinite values")
    return result


def _neighbors(reference: np.ndarray, query: np.ndarray, reference_donors,
                query_donors, k_values, block_size):
    if not len(reference) or not len(query):
        return (np.full((len(query), max(k_values)), -1, dtype=np.int64),
                np.zeros(len(query), dtype=np.int64))
    return cross_donor_knn(reference, query, reference_donors, query_donors,
                            k_values=k_values, block_size=block_size)


def query_metrics(panel: pd.DataFrame, vectors: np.ndarray, *, arm: str,
                  representation: str, k_values=K_VALUES, block_size: int = 128):
    """Compute all-query/full-reference and test-query/train-reference geometry."""
    if vectors.ndim != 2 or len(vectors) != len(panel) or not np.isfinite(vectors).all():
        raise ValueError("Panel and finite sampled embeddings must have matching rows")
    if not k_values or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in k_values):
        raise ValueError("k_values must contain positive integers")
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    is_query = panel.is_query.to_numpy(dtype=bool)
    is_test = panel.model_split.eq("test").to_numpy()
    # In the original artifact, 4,000 queries are a subset of the 16,000-cell
    # reference panel.  Same-donor exclusion removes each query and every other
    # cell of that donor; retain these exact roles in the paired comparison.
    reference_all = np.arange(len(panel))
    reference_train = np.flatnonzero(panel.model_split.eq("train").to_numpy())
    queries_all = np.flatnonzero(is_query)
    queries_test = np.flatnonzero(is_query & is_test)
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    records, zero_records = [], []
    for reference, query, scopes in (
        (reference_all, queries_all, (SCOPES[0], SCOPES[1])),
        (reference_train, queries_test, (SCOPES[2],)),
    ):
        nonzero_reference = reference[norms[reference] > ZERO_EPSILON]
        directions = vectors[nonzero_reference] / norms[nonzero_reference, None]
        reference_constant = len(nonzero_reference) > 1 and not np.any(np.ptp(directions, axis=0) > 1e-7)
        neighbors, available = _neighbors(vectors[reference], vectors[query],
            panel.donor_id.iloc[reference], panel.donor_id.iloc[query], k_values, block_size)
        for scope in scopes:
            selected = np.arange(len(query)) if scope != SCOPES[1] else np.flatnonzero(is_test[query])
            zero_records.append({"arm": arm, "representation": representation, "scope": scope,
                                 "reference_cells": len(reference), "query_cells": len(selected),
                                 "reference_cosine_constant": bool(reference_constant),
                                 "zero_reference_vectors": int(np.sum(norms[reference] <= ZERO_EPSILON)),
                                 "zero_query_vectors": int(np.sum(norms[query[selected]] <= ZERO_EPSILON))})
            for position in selected:
                global_query = query[position]
                cell = panel.iloc[global_query]
                for k in k_values:
                    zero = bool(norms[global_query] <= ZERO_EPSILON)
                    valid = not zero and not reference_constant and available[position] >= k
                    purity = {"cell_type_purity": np.nan, "diagnosis_purity": np.nan}
                    if valid:
                        global_neighbors = reference[neighbors[position, :k]]
                        if np.any(panel.donor_id.iloc[global_neighbors].to_numpy() == cell.donor_id):
                            raise AssertionError("Same canonical donor leaked into neighbor set")
                        purity = {"cell_type_purity": float(np.mean(
                            panel.broad_cell_type.iloc[global_neighbors].to_numpy() == cell.broad_cell_type)),
                            "diagnosis_purity": float(np.mean(
                            panel.class_label.iloc[global_neighbors].to_numpy() == cell.class_label))}
                    records.append({"arm": arm, "representation": representation, "scope": scope,
                                    "k": k, "master_row": int(cell.master_row), "donor_id": cell.donor_id,
                                    "broad_cell_type": cell.broad_cell_type, "class_label": cell.class_label,
                                    "model_split": cell.model_split, "query_zero_vector": zero,
                                    "reference_cosine_constant": bool(reference_constant),
                                    "reference_cells": len(reference),
                                    "available_cross_donor_neighbors": int(available[position]),
                                    "status": "evaluated" if valid else ("zero_query_vector" if zero else
                                              ("constant_reference_cosine_geometry" if reference_constant else
                                               "insufficient_cross_donor_candidates")), **purity})
    columns = ["arm", "representation", "scope", "k", "master_row", "donor_id", "broad_cell_type",
               "class_label", "model_split", "query_zero_vector", "reference_cosine_constant", "reference_cells",
               "available_cross_donor_neighbors", "status", "cell_type_purity", "diagnosis_purity"]
    return pd.DataFrame(records, columns=columns), pd.DataFrame(zero_records)


def summarize_queries(detail: pd.DataFrame) -> pd.DataFrame:
    """Report explicit cell, equal-donor, and equal-cell-type means."""
    rows = []
    for keys, group in detail.groupby(["arm", "representation", "scope", "k"], sort=False):
        valid = group[group.status.eq("evaluated")]
        result = dict(zip(["arm", "representation", "scope", "k"], keys),
                      query_cells=len(group), evaluated_query_cells=len(valid),
                      excluded_query_cells=len(group) - len(valid),
                      zero_query_cells=int(group.query_zero_vector.sum()),
                      degenerate_reference_query_cells=int(group.reference_cosine_constant.sum()) if "reference_cosine_constant" in group else 0,
                      evaluated_donors=int(valid.donor_id.nunique()),
                      evaluated_cell_types=int(valid.broad_cell_type.nunique()))
        for metric in ("cell_type_purity", "diagnosis_purity"):
            result[f"cell_mean_{metric}"] = float(valid[metric].mean()) if len(valid) else np.nan
            result[f"donor_macro_{metric}"] = float(valid.groupby("donor_id")[metric].mean().mean()) if len(valid) else np.nan
            result[f"cell_type_macro_{metric}"] = float(valid.groupby("broad_cell_type")[metric].mean().mean()) if len(valid) else np.nan
            nested = valid.groupby(["broad_cell_type", "donor_id"])[metric].mean()
            result[f"cell_type_donor_macro_{metric}"] = float(nested.groupby(level=0).mean().mean()) if len(valid) else np.nan
        rows.append(result)
    return pd.DataFrame(rows)


def _save_figure(figure, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in (".png", ".pdf"):
        path = stem.with_suffix(suffix)
        figure.savefig(path, dpi=180, bbox_inches="tight")
        outputs.append(str(path))
    plt.close(figure)
    return outputs


def plot_knn(summary: pd.DataFrame, figures: Path, *, arms=ARMS):
    paths = []
    colors = dict(zip(arms, ("#3267a8", "#d47721", "#3a8b66", "#9c4b91", "#6b665b")))
    if len(colors) != len(arms):
        raise ValueError("The geometry figure supports at most five conditions")
    for metric in ("cell_type_purity", "diagnosis_purity"):
        fig, axes = plt.subplots(2, 3, figsize=(15.5, 8), sharey=True)
        for row, representation in enumerate(REPRESENTATIONS):
            for column, scope in enumerate(SCOPES):
                ax = axes[row, column]
                for arm in arms:
                    selected = summary[(summary.arm == arm) & (summary.representation == representation)
                                       & (summary.scope == scope)].sort_values("k")
                    ax.plot(selected.k, selected[f"donor_macro_{metric}"], "-o", color=colors[arm], label=f"{arm}: donor macro")
                    ax.plot(selected.k, selected[f"cell_type_macro_{metric}"], "--s", color=colors[arm], alpha=.65, label=f"{arm}: type macro")
                ax.set(title=f"{representation}: {scope.replace('_', ' ')}", xlabel="Cosine neighbors (k)", ylim=(0, 1.02))
                ax.grid(alpha=.2)
                if column == 0:
                    ax.set_ylabel(metric.replace("_", " "))
        axes[0, 2].legend(fontsize=7, loc="best")
        fig.suptitle("Fixed sampled cell panel; every same-canonical-donor reference excluded")
        fig.tight_layout()
        paths.extend(_save_figure(fig, figures / f"knn_{metric}"))
    return paths


def umap_coordinates(vectors: np.ndarray, seed: int = 20261126):
    """Fit one independent cosine UMAP; mark undefined zero/constant cases."""
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    valid = norms > ZERO_EPSILON
    coordinates = np.full((len(vectors), 2), np.nan, dtype=np.float32)
    status = np.full(len(vectors), "zero_vector", dtype=object)
    if valid.sum() < 4:
        status[valid] = "insufficient_nonzero_support"
        return coordinates, status, {"status": "insufficient_nonzero_support", "fitted_cells": 0}
    selected = np.ascontiguousarray(vectors[valid], dtype=np.float32)
    # Cosine geometry is also constant when norms differ but all directions
    # agree; fitting UMAP would display arbitrary optimizer noise in that case.
    normalized = selected / norms[valid, None]
    if not np.any(np.ptp(normalized, axis=0) > 1e-7):
        status[valid] = "constant_nonzero_representation"
        return coordinates, status, {"status": "constant_nonzero_representation", "fitted_cells": 0}
    import umap
    reducer = umap.UMAP(n_components=2, n_neighbors=min(30, len(selected) - 1), min_dist=.3,
                        metric="cosine", random_state=seed, transform_seed=seed, n_jobs=1)
    fitted = reducer.fit_transform(selected)
    if fitted.shape != (len(selected), 2) or not np.isfinite(fitted).all():
        raise ValueError("UMAP returned invalid coordinates")
    coordinates[valid] = fitted
    status[valid] = "fitted"
    return coordinates, status, {"status": "fitted", "fitted_cells": int(valid.sum()),
        "zero_vectors_excluded": int((~valid).sum()), "seed": seed, "n_neighbors": min(30, len(selected) - 1),
        "min_dist": .3, "metric": "cosine", "n_jobs": 1, "umap_version": umap.__version__}


def plot_umaps(panel: pd.DataFrame, coordinates: dict[str, np.ndarray], representation: str,
               figures: Path, *, arms=ARMS, filename_suffix="three_text_encoders"):
    fig, axes = plt.subplots(2, len(arms), figsize=(5.7 * len(arms), 10), squeeze=False)
    for row, label in enumerate(("broad_cell_type", "class_label")):
        categories = sorted(panel[label].unique())
        palette = plt.get_cmap("tab20", max(20, len(categories)))
        for column, arm in enumerate(arms):
            ax = axes[row, column]
            points = coordinates[arm]
            for index, category in enumerate(categories):
                chosen = panel[label].eq(category).to_numpy() & np.isfinite(points).all(axis=1)
                ax.scatter(points[chosen, 0], points[chosen, 1], s=2, alpha=.55,
                           linewidths=0, color=palette(index), label=category, rasterized=True)
            ax.set(title=f"{arm} | {representation}", xlabel="UMAP 1", ylabel="UMAP 2")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, -1].legend(markerscale=4, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1),
                            title="Cell type" if row == 0 else "Diagnosis", frameon=False)
    fig.suptitle(f"{representation}: same fixed sampled cells; independently fitted cosine UMAP per arm\n"
                 "Top: cell type; bottom: diagnosis. Cross-panel distances and axes are not comparable.")
    fig.tight_layout()
    return _save_figure(fig, figures / f"umap_{representation}_{filename_suffix}")


def compare(root: str | Path = HERE, *, run_root: str | Path | None = None,
            panel_path: str | Path | None = None, output: str | Path | None = None,
            figures: str | Path | None = None, seed: int = 20261126,
            skip_umap: bool = False, block_size: int = 128, progress=None,
            arms=ARMS, study_name="text_encoder_ablation_20261130", expected_training_runs=9,
            umap_filename_suffix="three_text_encoders", driver_code_sources=None,
            finalize_manifest=None):
    root = Path(root).resolve()
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or any(not isinstance(a, str) or not a or "/" in a for a in arms):
        raise ValueError("Geometry requires unique nonempty condition names")
    sources = {"geometry_driver": {"path": str(Path(__file__).resolve()), "sha256": _sha(__file__)},
               **(driver_code_sources or {})}
    implementation_sha256 = _identity(sources)
    runs = Path(run_root).resolve() if run_root else root / "results" / study_name
    panel_path = Path(panel_path).resolve() if panel_path else root / "results/additional_validation_20261130/representation/sampled_cell_panel.tsv.gz"
    output = Path(output).resolve() if output else runs / "comparison"
    figures = Path(figures).resolve() if figures else root / "reports" / study_name / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def emit(stage, **facts):
        state = {"stage": stage, "updated_utc": datetime.now(timezone.utc).isoformat(), **facts}
        write_json(output / "status.json", state)
        if progress is not None:
            progress(stage, **facts)
        else:
            print(json.dumps(state, ensure_ascii=False), flush=True)

    prepared = root / "results/prepared_20261126"
    preparation = json.loads((prepared / "preparation_manifest.json").read_text())
    expected_full = int(preparation["cells"])
    prerequisite_paths = [runs / "readouts_manifest.json", runs / "training_manifest.json"]
    prerequisite_paths.extend(runs / arm / f"seed_{seed}/run_manifest.json" for arm in arms)
    prerequisites = []
    for path in prerequisite_paths:
        manifest = json.loads(path.read_text())
        if not manifest.get("complete"):
            raise ValueError(f"Comparison requires completed all-cell runs: {path}")
        if path.name == "training_manifest.json" and manifest.get("runs_completed") != expected_training_runs:
            raise ValueError(f"Comparison requires all {expected_training_runs} completed training runs")
        prerequisites.append({"path": str(path), "sha256": _sha(path)})
    panel = load_panel(panel_path)
    emit("verifying_fixed_panel_alignment", sampled_cells=len(panel), full_cohort_cells=expected_full)
    alignment_path = output / "panel_alignment.json"
    alignment_binding = {"panel_sha256": _sha(panel_path),
                         "metadata": stat_identity(prepared / "metadata.tsv.gz"),
                         "preparation_sha256": _sha(prepared / "preparation_manifest.json"),
                         "implementation_sha256": implementation_sha256,
                         "study_name": study_name, "arms": list(arms)}
    if alignment_path.exists():
        cached_alignment = json.loads(alignment_path.read_text())
        if cached_alignment.get("binding") != alignment_binding:
            raise ValueError("Comparison panel alignment inputs changed")
        alignment = cached_alignment["alignment"]
    else:
        alignment = validate_panel_alignment(panel, prepared / "metadata.tsv.gz", expected_full_cells=expected_full)
        write_json(alignment_path, {"binding": alignment_binding, "alignment": alignment})
    panel.to_csv(output / "sampled_cell_panel.tsv.gz", sep="\t", index=False)
    details, zero_tables, input_identities, sample_paths = [], [], [], {}
    for representation in REPRESENTATIONS:
        for arm in arms:
            path = runs / arm / ("readouts.npy" if representation == "E1" else f"seed_{seed}/cell_embeddings.npy")
            source = stat_identity(path)
            sample_path = output / f"{arm}_{representation}_sample.npy"
            sample_manifest = sample_path.with_suffix(".json")
            binding = {"source": source, "panel_sha256": alignment_binding["panel_sha256"],
                       "implementation_sha256": alignment_binding["implementation_sha256"]}
            if sample_path.exists() and sample_manifest.exists():
                stored = json.loads(sample_manifest.read_text())
                if stored.get("binding") != binding or stored.get("sample_sha256") != _sha(sample_path):
                    raise ValueError("Sampled embedding cache identity/checksum changed")
                vectors = np.load(sample_path, allow_pickle=False)
            else:
                emit("gathering_saved_panel_rows", arm=arm, representation=representation)
                vectors = sample_array(path, panel.master_row.to_numpy(), expected_full_cells=expected_full)
                if stat_identity(path) != source:
                    raise ValueError("Saved embeddings changed while gathering the fixed panel")
                temporary = sample_path.with_suffix(".partial.npy")
                np.save(temporary, vectors, allow_pickle=False)
                temporary.replace(sample_path)
                write_json(sample_manifest, {"binding": binding, "sample_sha256": _sha(sample_path),
                                             "shape": list(vectors.shape)})
            input_identities.append(dict(source, arm=arm, representation=representation,
                                         sampled_array_sha256=_sha(sample_path)))
            sample_paths[(arm, representation)] = sample_path
            emit("cross_donor_knn", arm=arm, representation=representation, query_cells=int(panel.is_query.sum()))
            with threadpool_limits(limits=2):
                detail, zeros = query_metrics(panel, vectors, arm=arm,
                    representation=representation, block_size=block_size)
            details.append(detail)
            zero_tables.append(zeros)
            del vectors
    detail = pd.concat(details, ignore_index=True)
    summary = summarize_queries(detail)
    detail.to_csv(output / "knn_query_metrics.tsv.gz", sep="\t", index=False, na_rep="NA")
    summary.to_csv(output / "knn_summary.tsv", sep="\t", index=False, na_rep="NA")
    zeros = pd.concat(zero_tables, ignore_index=True)
    zeros.to_csv(output / "zero_vector_counts.tsv", sep="\t", index=False)
    valid = detail[detail.status.eq("evaluated")]
    valid.groupby(["arm", "representation", "scope", "k", "donor_id"], sort=False)[
        ["cell_type_purity", "diagnosis_purity"]].mean().reset_index().to_csv(
        output / "knn_donor_metrics.tsv.gz", sep="\t", index=False)
    figure_paths = plot_knn(summary, figures, arms=arms)
    umap_facts = {}
    if not skip_umap:
        for representation in REPRESENTATIONS:
            coordinates = {}
            table = panel.copy()
            for arm in arms:
                emit("independent_umap", arm=arm, representation=representation, sampled_cells=len(panel))
                coordinate_path = output / f"{arm}_{representation}_umap.npz"
                coordinate_manifest = coordinate_path.with_suffix(".json")
                binding = {"sample_sha256": _sha(sample_paths[(arm, representation)]),
                           "seed": seed, "implementation_sha256": implementation_sha256}
                if coordinate_path.exists() and coordinate_manifest.exists():
                    stored = json.loads(coordinate_manifest.read_text())
                    if stored.get("binding") != binding or stored.get("sha256") != _sha(coordinate_path):
                        raise ValueError("UMAP checkpoint identity/checksum changed")
                    with np.load(coordinate_path, allow_pickle=False) as cached:
                        coords, status = cached["coordinates"], cached["status"]
                    facts = stored["facts"]
                    if coords.shape != (len(panel), 2) or status.shape != (len(panel),):
                        raise ValueError("UMAP checkpoint rows differ from the original panel")
                else:
                    vectors = np.load(sample_paths[(arm, representation)], allow_pickle=False)
                    with threadpool_limits(limits=2):
                        coords, status, facts = umap_coordinates(vectors, seed)
                    temporary = coordinate_path.with_suffix(".partial.npz")
                    np.savez_compressed(temporary, coordinates=coords, status=status.astype(np.str_))
                    temporary.replace(coordinate_path)
                    write_json(coordinate_manifest, {"binding": binding, "sha256": _sha(coordinate_path), "facts": facts})
                    del vectors
                coordinates[arm] = coords
                table[f"{arm}_UMAP1"], table[f"{arm}_UMAP2"] = coords[:, 0], coords[:, 1]
                table[f"{arm}_status"] = status
                umap_facts[f"{arm}_{representation}"] = facts
            table.to_csv(output / f"umap_{representation}_coordinates.csv", index=False, na_rep="NA")
            figure_paths.extend(plot_umaps(panel, coordinates, representation, figures,
                                           arms=arms, filename_suffix=umap_filename_suffix))
    manifest = {
        "schema_version": 1, "complete": True, "analysis": "fixed_panel_text_encoder_geometry",
        "implementation_sha256": implementation_sha256, "implementation_sources": sources,
        "study_name": study_name, "training_runs_required": expected_training_runs,
        "seed": seed, "arms": list(arms),
        "representations": list(REPRESENTATIONS), "full_cohort_cells_encoded_per_arm": expected_full,
        "all_cells_retained_in_upstream_training": True, "geometry_uses_sampled_rows": True,
        "sampled_panel_cells": len(panel), "reference_cells": len(panel),
        "nonquery_cells": int((~panel.is_query).sum()),
        "query_cells": int(panel.is_query.sum()),
        "test_query_cells": int((panel.is_query & panel.model_split.eq("test")).sum()),
        "train_reference_cells": int(panel.model_split.eq("train").sum()),
        "panel_path": str(panel_path), "panel_sha256": _sha(panel_path),
        "panel_alignment": alignment, "completed_run_manifests": prerequisites,
        "preparation_manifest_sha256": _sha(prepared / "preparation_manifest.json"),
        "upstream_cell_order_sha256": preparation.get("cell_order_sha256"),
        "input_arrays": input_identities, "distance": "cosine_on_native_E1_and_E2_vectors",
        "same_canonical_donor_references_excluded": True, "query_reference_disjoint": False,
        "query_is_subset_of_reference": True, "query_reference_overlap_cells": int(panel.is_query.sum()),
        "k_values": list(K_VALUES), "scopes": list(SCOPES),
        "scope_definitions": {
            SCOPES[0]: "all 4000 original queries against all 16000 original panel reference cells; same donor and self excluded",
            SCOPES[1]: "test-split original queries against all 16000 original panel reference cells; same donor and self excluded",
            SCOPES[2]: "test-split original queries against training-split original panel reference cells only"},
        "summary_weighting": {
            "cell_mean": "equal evaluated query cells", "donor_macro": "equal canonical donors after averaging their query cells",
            "cell_type_macro": "equal broad cell types after averaging their query cells",
            "cell_type_donor_macro": "equal cell types and equal donors within each type"},
        "zero_vector_policy": "exclude zero reference vectors; mark zero queries unevaluated; never assign artificial cosine neighbors",
        "degenerate_cosine_policy": "if all nonzero reference directions coincide within 1e-7, report purity as undefined instead of ranking arbitrary ties",
        "finite_checks_scope": "sampled embeddings; full-array generation validation belongs to upstream manifests",
        "zero_norm_threshold": ZERO_EPSILON, "umap_skipped": bool(skip_umap), "umap": umap_facts,
        "umap_interpretation": "descriptive; independent fit per arm and representation; cross-panel axes and distances not comparable",
        "figure_paths": figure_paths, "elapsed_seconds": time.monotonic() - started,
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    }
    if finalize_manifest is not None:
        manifest = finalize_manifest(manifest)
    write_json(output / "geometry_manifest.json", manifest)
    emit("complete", elapsed_seconds=manifest["elapsed_seconds"], summary_rows=len(summary))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--skip-umap", action="store_true")
    parser.add_argument("--block-size", type=int, default=128)
    args = parser.parse_args()
    compare(args.root, run_root=args.run_root, panel_path=args.panel, output=args.output,
            figures=args.figures, seed=args.seed, skip_umap=args.skip_umap, block_size=args.block_size)


if __name__ == "__main__":
    main()
