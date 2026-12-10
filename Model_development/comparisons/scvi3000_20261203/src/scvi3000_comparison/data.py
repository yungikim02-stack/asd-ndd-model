"""Read-only HJL corrected-expression and frozen-prior input preparation.

The supplied expression is already corrected log1p CP10k. This module never
normalizes, logarithmizes, fits scVI, reads a SysVI latent, or reuses the old
v3-specific readout. Every model receives the same retained cells and columns.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

VERSIONS = ("v0", "v1", "v2", "v3", "v4")
CLASSES = ("Control", "ASD", "Dup15q")
EXCLUDED = ("D_EXAMPLE001", "D_EXAMPLE002", "D_EXAMPLE003")


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _npy(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    os.replace(temporary, path)


def _read(path):
    return json.loads(Path(path).read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def default_sources(project_root):
    """Only the already prepared corrected RNA and fixed knowledge are consumed."""
    p = Path(project_root).resolve()
    merged = p / "Model_murged/v0/results/prepared_scvi_20261203"
    v0 = p / "Model_development/v0/assets/full_master_prior_20261126"
    v1 = p / "Model_development/v1/results/disease_prior_20261201/disease_gene"
    v2 = p / "Model_development/v2/results/disease_transformer_20261201/prior"
    v3 = p / "Model_development/v3/results/no_gnn_prior_20261201/no_gnn"
    v4 = p / "Model_development/v4/results/disease_text_views_20261202/all/seed_20261126/prior"
    original = Path("/inputs/collaborator-model")
    sources = dict(
        x=merged / "x.npy", metadata=merged / "metadata.tsv",
        genes=merged / "genes.tsv", prepared_manifest=merged / "manifest.json",
        original_genes=original / "model/v0/inputs/genes.txt",
        correction_metadata=original / "model/v0/results/run_20261124/integration/scvi/meta.json",
        correction_code=original / "model/v0/codes/integrate_bc_v0.py",
        canonical_genes=v0 / "nodes.tsv",
        disease_table=p / "Model_development/v1/assets/disease_prior_20261201/disease_nodes.tsv",
        v4_genes=p / "Model_development/v4/results/disease_text_views_20261202/genes.tsv",
        v0_prior=v0 / "frozen_gene_prior.npz", v0_manifest=v0 / "prior_manifest.json",
    )
    for version, folder in (("v1", v1), ("v2", v2), ("v3", v3), ("v4", v4)):
        sources[f"{version}_gene"] = folder / "gene_embeddings.npy"
        sources[f"{version}_disease"] = folder / "disease_embeddings.npy"
        sources[f"{version}_manifest"] = folder / "prior_manifest.json"
    return {key: str(value) for key, value in sources.items()}


def align_gene_indices(wanted, available):
    wanted, available = tuple(map(str, wanted)), tuple(map(str, available))
    _require(len(set(wanted)) == len(wanted) and len(set(available)) == len(available),
             "Gene IDs must be unique in both requested and source orders")
    positions = {gene: i for i, gene in enumerate(available)}
    missing = [gene for gene in wanted if gene not in positions]
    _require(not missing, f"Missing exact source genes: {missing[:5]}")
    return np.asarray([positions[gene] for gene in wanted], dtype=np.int64)


def _gene_ids(path):
    frame = pd.read_csv(path, sep="\t", keep_default_na=False, dtype=str, usecols=["gene_id"])
    _require("gene_id" in frame, f"Gene table requires gene_id: {path}")
    return tuple(frame.gene_id.astype(str))


def _verify_prepared_sources(sources, prepared, metadata, genes):
    """Honor the original immutable preparation's recorded row/column identity."""
    _require(int(prepared.get("cells", -1)) == len(metadata)
             and int(prepared.get("selected_genes", -1)) == len(genes),
             "Original prepared dimensions disagree with the corrected-input snapshots")
    outputs = prepared.get("outputs", {})
    for key, filename in (("x", "x.npy"), ("metadata", "metadata.tsv"), ("genes", "genes.tsv")):
        record = outputs.get(filename)
        _require(isinstance(record, dict), f"Missing original prepared artifact identity: {filename}")
        path = Path(sources[key]).resolve()
        stat = path.stat()
        _require(Path(record["path"]).resolve() == path, f"Original prepared artifact path changed: {filename}")
        for field, observed in (("bytes", stat.st_size), ("mtime_ns", stat.st_mtime_ns), ("inode", stat.st_ino)):
            _require(record.get(field) == observed, f"Original prepared artifact identity changed: {filename}/{field}")
        if "sha256" in record:
            _require(record["sha256"] == sha(path), f"Original prepared artifact SHA256 changed: {filename}")
    audit = prepared.get("corrected_input_audit", {})
    _require(audit.get("retained_cell_ids_explicitly_mapped") is True
             and audit.get("additional_normalization") is False,
             "Original corrected-input row mapping or normalization is unverified")
    _require(int(metadata.corrected_source_row.max()) < int(audit.get("source_rows", -1)),
             "Retained corrected row index lies outside the original input")


def normalize_metadata(frame, config):
    """Keep exact cell order, restore string labels and retain source row maps."""
    m = frame.copy()
    required = {"cell_id", "donor_id", "dataset", "broad_cell_type", "coarse_region",
                "model_split", "class_index", "corrected_source_row"}
    _require(required <= set(m), f"Missing metadata columns: {sorted(required-set(m))}")
    m["master_row"] = np.arange(len(m), dtype=np.int64)
    m["class_index"] = pd.to_numeric(m.class_index, errors="raise").astype(np.int64)
    _require(m.class_index.isin(range(3)).all(), "Only Control/ASD/Dup15q class indices are allowed")
    expected_labels = np.asarray(CLASSES)[m.class_index.to_numpy()]
    if "diagnosis_label" in m:
        _require(np.array_equal(m.diagnosis_label.astype(str), expected_labels),
                 "Diagnosis label and class index disagree")
    m["diagnosis"] = expected_labels
    m["diagnosis_label"] = expected_labels
    for column in ("cell_id", "donor_id", "dataset", "broad_cell_type", "coarse_region", "model_split"):
        m[column] = m[column].astype(str)
        _require(m[column].str.strip().ne("").all(), f"Empty metadata identity: {column}")
    for column in ("supervised_eligible", "supcon_eligible"):
        values = m[column] if column in m else pd.Series(True, index=m.index)
        mapped = values.map({True: True, False: False, 1: True, 0: False,
                             "True": True, "False": False, "true": True, "false": False})
        _require(mapped.notna().all(), f"Invalid explicit boolean: {column}")
        m[column] = mapped.astype(bool)
    _require(m.supervised_eligible.all(), "All retained corrected-input cells must be supervised eligible")
    _require(m.cell_id.is_unique, "Duplicate retained cell IDs")
    _require(m.model_split.isin(("train", "val", "test")).all(), "Unknown donor split")
    _require(m.groupby("donor_id").model_split.nunique().max() == 1, "Donor split leakage")
    _require(m.groupby("donor_id").class_index.nunique().max() == 1, "Conflicting donor diagnosis")
    _require(not m.donor_id.isin(config.get("excluded_donors", EXCLUDED)).any(),
             "An excluded mixed-diagnosis donor reappeared")
    m["corrected_source_row"] = pd.to_numeric(m.corrected_source_row, errors="raise").astype(np.int64)
    _require(m.corrected_source_row.is_unique and m.corrected_source_row.ge(0).all(),
             "Corrected source rows must be unique nonnegative integers")
    _require(len(m) == int(config.get("expected_cells", 69740)), "Retained corrected cell count differs")
    _require(m.donor_id.nunique() == int(config.get("expected_donors", 93)), "Retained donor count differs")
    observed = m.drop_duplicates("donor_id").model_split.value_counts().to_dict()
    expected = config.get("expected_split_donors", {"train": 55, "val": 19, "test": 19})
    _require(observed == expected, f"Donor split changed: {observed}")
    return m.reset_index(drop=True)


def _external_manifest(path):
    record = _read(path)
    _require(record.get("complete") is True, f"Incomplete frozen E1 prior: {path}")
    label_use = record.get("patient_diagnoses_used", record.get("diagnosis_labels_used"))
    _require(label_use is False and record.get("patient_expression_used") is False,
             f"Frozen E1 must not use patient diagnosis or expression: {path}")
    return record


def _verified_prior_file(path, manifest):
    expected = manifest.get("outputs_sha256", {}).get(Path(path).name)
    _require(expected is not None and sha(path) == expected, f"Frozen prior SHA256 mismatch: {path}")


def _load_priors(sources, genes, canonical, disease_positions):
    priors = {}
    for version in VERSIONS:
        manifest = _external_manifest(sources[f"{version}_manifest"])
        if version == "v0":
            _verified_prior_file(sources["v0_prior"], manifest)
            with np.load(sources["v0_prior"], allow_pickle=False) as record:
                source_genes = tuple(record["gene_ids"].astype(str))
                full = np.asarray(record["embeddings"], dtype=np.float32)
            _require(source_genes == canonical, "v0 NPZ gene IDs differ from canonical nodes.tsv")
            disease = None
        else:
            source_genes = _gene_ids(sources["v4_genes"]) if version == "v4" else canonical
            _verified_prior_file(sources[f"{version}_gene"], manifest)
            _verified_prior_file(sources[f"{version}_disease"], manifest)
            full = np.load(sources[f"{version}_gene"], allow_pickle=False)
            disease_full = np.load(sources[f"{version}_disease"], allow_pickle=False)
            if version == "v4":
                _require(disease_full.shape == (2, 128), "v4 must retain ASD/Dup15q disease order")
                disease = np.asarray(disease_full, dtype=np.float32).copy()
            else:
                _require(disease_full.ndim == 2 and disease_full.shape[1] == 128
                         and max(disease_positions) < len(disease_full), "Invalid full disease prior")
                disease = np.asarray(disease_full[disease_positions], dtype=np.float32).copy()
        _require(full.shape == (len(source_genes), 128), f"Invalid frozen gene prior shape: {version}")
        selected = align_gene_indices(genes, source_genes)
        gene = np.asarray(full[selected], dtype=np.float32).copy()
        _require(np.isfinite(gene).all() and (disease is None or np.isfinite(disease).all()),
                 f"Nonfinite frozen knowledge vectors: {version}")
        gene.flags.writeable = False
        if disease is not None:
            disease.flags.writeable = False
        priors[version] = dict(gene=gene, disease=disease, source_gene_indices=selected,
            source_gene_count=len(source_genes), fixed_E1=True,
            source_manifest=str(Path(sources[f"{version}_manifest"]).resolve()),
            disease_labels=list(CLASSES[1:]) if disease is not None else [])
    return priors


def prepare(project_root, study_root, config):
    """Validate/hash sources, snapshot metadata/priors, return a read-only RNA mmap.

    Config may override physical files using ``sources`` (default_sources keys),
    ``prepared`` (relative under study_root), and explicit expected counts.
    Returns metadata, genes, x, priors, output, binding and provenance. No old
    standardized readout or SysVI coordinates are opened.
    """
    study_root = Path(study_root).resolve()
    output = Path(config.get("prepared", "prepared"))
    output = (study_root / output).resolve() if not output.is_absolute() else output.resolve()
    _require(output.is_relative_to(study_root), "Prepared outputs must remain within this new study")
    sources = default_sources(project_root)
    unknown = set(config.get("sources", {})) - set(sources)
    _require(not unknown, f"Unknown source overrides: {sorted(unknown)}")
    sources.update({key: str(Path(value).resolve()) for key, value in config.get("sources", {}).items()})
    for key, value in sources.items():
        _require(Path(value).is_file(), f"Missing immutable input {key}: {value}")
    metadata = normalize_metadata(pd.read_csv(sources["metadata"], sep="\t", keep_default_na=False), config)
    genes = _gene_ids(sources["genes"])
    original_genes = tuple(line.strip() for line in Path(sources["original_genes"]).read_text().splitlines() if line.strip())
    _require(genes == original_genes and len(genes) == int(config.get("n_genes", 3000))
             and len(set(genes)) == len(genes), "Fixed original HJL 3000-gene order changed")
    prepared = _read(sources["prepared_manifest"])
    _require(prepared.get("complete") is True and prepared.get("input_mode") == "hjl_scvi_corrected",
             "Use the complete original scVI corrected-expression prepared cache")
    _require(prepared.get("sysvi_coordinates_used") is False
             and prepared.get("raw_rna_used_for_model_input") is False,
             "Corrected input provenance must exclude raw counts and SysVI coordinates")
    _verify_prepared_sources(sources, prepared, metadata, genes)
    _require(_read(sources["correction_metadata"]).get("method") == "scvi", "Correction provenance must be scVI")
    x = np.load(sources["x"], mmap_mode="r", allow_pickle=False)
    _require(x.shape == (len(metadata), len(genes)) and x.dtype == np.float32,
             "Corrected RNA dimensions/dtype differ from retained cells and genes")
    for start in range(0, len(x), 2048):
        block = x[start:start + 2048]
        _require(np.isfinite(block).all() and (block >= 0).all() and (block.sum(1) > 0).all(),
                 "Corrected RNA must be finite, nonnegative and nonempty; no re-normalization is applied")
    canonical = _gene_ids(sources["canonical_genes"])
    disease_table = pd.read_csv(sources["disease_table"], sep="\t", keep_default_na=False)
    disease_positions = []
    for label in CLASSES[1:]:
        rows = disease_table.loc[disease_table.class_label.astype(str).eq(label)]
        _require(len(rows) == 1, f"Expected one exact disease label: {label}")
        disease_positions.append(int(rows.class_index.iloc[0]) - 1)
    priors = _load_priors(sources, genes, canonical, disease_positions)
    identities = {key: dict(path=str(Path(path).resolve()), bytes=Path(path).stat().st_size,
                           sha256=sha(path)) for key, path in sources.items()}
    provenance = dict(schema_version=1, source_files=identities,
        input_mode="original_HJL_scVI_corrected_log1p_CP10k", no_additional_log_or_library_normalization=True,
        cells=len(metadata), genes=len(genes), donors=int(metadata.donor_id.nunique()),
        donor_split_counts=metadata.drop_duplicates("donor_id").model_split.value_counts().to_dict(),
        class_labels=list(CLASSES), gene_selection="fixed_original_HJL_genes_txt_no_new_selection",
        scvi_fit_scope="original96donors including validation/test; reused transductive correction, no refit",
        sysvi_coordinates_used=False, old_standardized_readouts_used=False, E1_retrained=False,
        prepared_code_sha256=sha(__file__),
        disease_selection=dict(full_prior_rows=disease_positions, labels=list(CLASSES[1:])),
        output=str(output))
    binding = hashlib.sha256(json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    marker = output / "manifest.json"
    if marker.exists():
        cached = _read(marker)
        _require(cached.get("complete") is True and cached.get("binding") == binding,
                 "Prepared comparison is bound to different immutable inputs or code")
        for name, expected in cached["outputs_sha256"].items():
            _require(sha(output / name) == expected, f"Prepared snapshot changed: {name}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        metadata.to_csv(output / "metadata.tsv", sep="\t", index=False)
        pd.DataFrame({"gene_id": genes, "corrected_column": np.arange(len(genes))}).to_csv(
            output / "genes.tsv", sep="\t", index=False)
        tracked = ["metadata.tsv", "genes.tsv"]
        for version, prior in priors.items():
            for key, name in (("gene", "gene_embeddings.npy"), ("disease", "disease_embeddings.npy"),
                              ("source_gene_indices", "source_gene_indices.npy")):
                if prior[key] is not None:
                    relative = f"priors/{version}/{name}"
                    _npy(output / relative, prior[key])
                    tracked.append(relative)
        _json(marker, dict(complete=True, binding=binding, provenance=provenance,
                           outputs_sha256={name: sha(output / name) for name in tracked}))
    return dict(metadata=metadata, genes=genes, x=x, priors=priors, output=output,
                binding=binding, provenance=provenance)


__all__ = ["prepare", "default_sources", "normalize_metadata", "align_gene_indices", "VERSIONS", "CLASSES"]
