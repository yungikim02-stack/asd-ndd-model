from pathlib import Path
import sys
import zipfile
import gzip
import io

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_non_geo_sources import (convert_column_sorted_mtx, restored_counts,
    standardize_obs, safe_extract_members, convert_npz_arrays, prepare_other_mtx,
    prepare_hwang_snrna, prepare_hwang_multiome_library, prepare_brainscope_entry,
    iter_mtx_coordinates)


def metadata(cells=5, genes=3):
    return pd.DataFrame(index=[f"C{i}" for i in range(cells)]), pd.DataFrame({"gene_symbol": [f"S{i}" for i in range(genes)]}, index=[f"G{i}" for i in range(genes)])


def test_mtx_stream_boundary_duplicates_zero_cells_and_empty_tail(tmp_path):
    source = tmp_path / "counts.mtx"
    source.write_text("%%MatrixMarket matrix coordinate integer general\n3 5 5\n2 1 2\n1 1 3\n2 1 4\n3 3 0\n1 4 5\n")
    obs, var = metadata(); output = tmp_path / "counts.h5ad"; records = []
    result = convert_column_sorted_mtx(source, obs, var, output, chunk_entries=2, progress=records.append)
    data = anndata.read_h5ad(output)
    np.testing.assert_array_equal(data.X.toarray(), [[3, 6, 0], [0, 0, 0], [0, 0, 0], [5, 0, 0], [0, 0, 0]])
    assert result["cells"] == 5 and result["count_sum"] == 14
    assert records[-1]["source_entries"] == 5
    assert data.X.dtype == np.int32 and len(data.layers) == 0


def test_raw_coordinate_iterator_needs_no_millions_of_empty_obs_rows(tmp_path):
    path = tmp_path / "droplets.mtx"
    path.write_text("%%MatrixMarket matrix coordinate integer general\n30000 6794880 3\n1 1 0\n2 4000000 5\n3 6794880 2\n")
    chunks = list(iter_mtx_coordinates(path, chunk_entries=1))
    assert len(chunks) == 3
    assert [int(cells[0]) for _, cells, _ in chunks] == [0, 3999999, 6794879]
    assert [int(counts[0]) for _, _, counts in chunks] == [0, 5, 2]


def test_documented_log2_inverse_not_arbitrary_rounding(tmp_path):
    source = tmp_path / "log.mtx"
    source.write_text(f"%%MatrixMarket matrix coordinate real general\n3 5 3\n1 1 {np.log2(4):.15e}\n2 2 {np.log2(8):.15e}\n3 5 {np.log2(3):.15e}\n")
    obs, var = metadata(); output = tmp_path / "restored.h5ad"
    convert_column_sorted_mtx(source, obs, var, output, transform="inverse_log2p1", chunk_entries=1)
    result = anndata.read_h5ad(output)
    assert int(result.X[0, 0]) == 3 and int(result.X[1, 1]) == 7 and int(result.X[4, 2]) == 2
    with pytest.raises(ValueError, match="consistent"):
        restored_counts([1.2], "inverse_log2p1")
    with pytest.raises(ValueError, match="non-integer"):
        restored_counts([1.2], "identity")


def test_unsorted_source_is_explicitly_rejected(tmp_path):
    path = tmp_path / "bad.mtx"
    path.write_text("%%MatrixMarket matrix coordinate integer general\n3 5 2\n1 3 1\n1 2 1\n")
    obs, var = metadata()
    with pytest.raises(NotImplementedError, match="column-sorted"):
        convert_column_sorted_mtx(path, obs, var, tmp_path / "bad.h5ad", chunk_entries=1)
    assert not (tmp_path / "bad.h5ad").exists()


def test_donor_map_confidence_preserved_and_no_donor_exclusions():
    meta = pd.DataFrame({"cell": ["a", "b", "c"], "individual": ["fixture-individual-1", "fixture-individual-2", ""], "sample": ["s1", "s2", "s3"], "dx": ["Dup15q", "control", "unresolved diagnosis"]})
    donor_map = pd.DataFrame({"dataset": ["perez2025", "perez2025"], "donor_id": ["fixture-individual-1", "fixture-individual-2"], "donor_uid": ["D_FIXTURE001", "D_FIXTURE002"], "link": ["inferred_dup15q(높음)", ""]})
    obs, original = standardize_obs(meta, ["c", "a", "b"], "perez2025", cell_column="cell", donor_column="individual", library_column="sample", diagnosis_column="dx", donor_map=donor_map)
    assert len(obs) == 3 and obs.donor_id.tolist() == [None, "D_FIXTURE001", "D_FIXTURE002"]
    assert obs.donor_link_original.tolist() == ["", "inferred_dup15q(높음)", ""]
    assert obs.diagnosis.tolist() == ["", "Dup15q", "Control"]
    assert obs.label_known.tolist() == [False, True, True]
    assert original.cell.tolist() == ["c", "a", "b"]


def test_safe_extraction_never_traverses_or_extracts_extra_members(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("safe/a.txt", "counts"); z.writestr("safe/unused.txt", "unused"); z.writestr("../escape", "bad")
    target = tmp_path / "staging"
    paths = safe_extract_members(archive, ["safe/a.txt"], target)
    assert paths[0].read_text() == "counts" and not (target / "safe/unused.txt").exists()
    with pytest.raises(ValueError, match="unsafe"):
        safe_extract_members(archive, ["../escape"], target)


def test_npz_components_are_mapped_and_streamed_not_loaded_as_matrix(tmp_path):
    counts = sparse.csr_matrix([[0, 2, 0], [3, 0, 1], [0, 0, 0], [5, 0, 0], [0, 1, 2]])
    path = tmp_path / "counts.npz"; sparse.save_npz(path, counts)
    obs, var = metadata(); output = tmp_path / "npz.h5ad"
    result = convert_npz_arrays(path, obs.index.tolist(), var.index.tolist(), obs, var, output, staging_dir=tmp_path / "components", chunk_rows=2)
    np.testing.assert_array_equal(anndata.read_h5ad(output).X.toarray(), counts.toarray())
    assert result["count_sum"] == 14


@pytest.mark.parametrize("unsorted", [False, True])
def test_coo_npz_mmap_sorted_stream_or_external_buckets(tmp_path, unsorted):
    row = np.array([0, 0, 1, 3, 4]); col = np.array([0, 0, 2, 1, 2]); values = np.array([1, 2, 3, 4, 5])
    if unsorted:
        order = [4, 0, 3, 1, 2]; row = row[order]; col = col[order]; values = values[order]
    counts = sparse.coo_matrix((values, (row, col)), shape=(5, 3))
    path = tmp_path / "coo.npz"; sparse.save_npz(path, counts)
    obs, var = metadata(); out = tmp_path / "coo.h5ad"
    convert_npz_arrays(path, obs.index.tolist(), var.index.tolist(), obs, var, out,
        staging_dir=tmp_path / "components", chunk_entries=2)
    data = anndata.read_h5ad(out)
    np.testing.assert_array_equal(data.X.toarray(), counts.toarray())
    assert data.uns['source_conversion'].get('external_cell_buckets', False) == unsorted


def test_als_metadata_adapter_does_not_drop_regions_or_unknown_clinical_labels(tmp_path):
    folder = tmp_path / "raw/als_m1_multiome_zenodo"; folder.mkdir(parents=True)
    (folder / "Multiome_Dataset_RNA_barcodes.tsv").write_text("a\nb\n")
    (folder / "Multiome_Dataset_RNA_features.tsv").write_text("G0\nG1\n")
    (folder / "Multiome_Dataset_RNA_counts_raw.mtx").write_text("%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 1\n2 2 2\n")
    (folder / "Multiome_Dataset_Metadata.txt").write_text("CellId\tID\tWell\tCase_Type\tHist_Layer_CellType\tSex\na\tALS29\tChip1\tALS\tneuron\tf\nb\tHC1\tChip1\tunclear\tglia\tm\n")
    output = tmp_path / "als.h5ad"
    prepare_other_mtx("als_m1_zenodo", output, raw_root=tmp_path / "raw", chunk_entries=1)
    data = anndata.read_h5ad(output)
    assert data.shape == (2, 2) and data.obs.region.tolist() == ["M1", "M1"]
    assert data.obs.diagnosis.astype(str).tolist() == ["ALS", ""]
    assert data.obs.source_donor_id.tolist() == ["ALS29", "HC1"]
    assert data.obs.cell_type_original.tolist() == ["neuron", "glia"]


def test_hwang_snrna_nested_npz_preserves_capture_prefix_without_fake_donors(tmp_path, monkeypatch):
    import prepare_non_geo_sources as module
    monkeypatch.setattr(module, "HERE", tmp_path / "isolated_project")
    folder = tmp_path / "raw/hwang2025_ptsd_mdd_zenodo"; folder.mkdir(parents=True)
    native = tmp_path / "native.npz"; sparse.save_npz(native, sparse.csr_matrix([[1, 0], [0, 2], [3, 0]]))
    with zipfile.ZipFile(folder / "snRNA-seq.zip", "w") as archive:
        archive.writestr("RNA_cellnames.txt", "MS0007NN-AAAA\nMS0007NN-CCCC\nMS0008NN-GGGG\n")
        archive.writestr("RNA_genenames.txt", "ENSG00000000001,8970,True\nENSG00000000002,688,False\n")
        archive.writestr("RNA_count_mat.npz", native.read_bytes())
    out = tmp_path / "hwang.h5ad"
    prepare_hwang_snrna(out, raw_root=tmp_path / "raw", staging_dir=tmp_path / "staging")
    data = anndata.read_h5ad(out)
    assert data.shape == (3, 2) and data.obs.donor_id.isna().all()
    assert data.obs.library_id.astype(str).tolist() == ["hwang2025_snrna::MS0007NN", "hwang2025_snrna::MS0007NN", "hwang2025_snrna::MS0008NN"]
    assert not data.obs.label_known.any()
    assert data.var_names.tolist() == ["ENSG00000000001", "ENSG00000000002"]
    assert data.var.author_gene_annotation_1.astype(str).tolist() == ["8970", "688"]


def test_hwang_explicit_partial_clinical_table_does_not_fill_unknowns(tmp_path, monkeypatch):
    import prepare_non_geo_sources as module
    monkeypatch.setattr(module, "HERE", tmp_path / "project")
    meta_dir = module.HERE / "metadata"; meta_dir.mkdir(parents=True)
    (meta_dir / "hwang_partial_author_sample_metadata_20261126.tsv").write_text(
        "author_sample_id\tdiagnosis_original\tsex\tregion\nMS9001XX\tCON\tF\tdlPFC\n")
    folder = tmp_path / "raw/hwang2025_ptsd_mdd_zenodo"; folder.mkdir(parents=True)
    native = tmp_path / "native.npz"; sparse.save_npz(native, sparse.coo_matrix([[1, 0], [0, 2]]))
    with zipfile.ZipFile(folder / "snRNA-seq.zip", "w") as archive:
        archive.writestr("RNA_cellnames.txt", "MS9001XX-AAAA\nMS9002XX-CCCC\n")
        archive.writestr("RNA_genenames.txt", "ENSG00000000001\nENSG00000000002\n")
        archive.writestr("RNA_count_mat.npz", native.read_bytes())
    out = tmp_path / "partial_meta.h5ad"
    prepare_hwang_snrna(out, raw_root=tmp_path / "raw", staging_dir=tmp_path / "staging")
    data = anndata.read_h5ad(out)
    assert data.obs.diagnosis.astype(str).tolist() == ["Control", ""]
    assert data.obs.label_known.tolist() == [True, False]
    assert data.obs.donor_id.isna().all()


def test_hwang_multiome_one_rna_library_and_unknown_diagnosis(tmp_path):
    folder = tmp_path / "raw/hwang2025_ptsd_mdd_zenodo"; folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / "snMultiome.zip", "w") as archive:
        prefix = "RT0001/outs/raw_feature_bc_matrix/"
        for name, text in [("barcodes.tsv.gz", "AAAC-1\nCCCC-1\n"),
            ("features.tsv.gz", "ENSG00000000001\tA\tGene Expression\nENSG00000000002\tB\tGene Expression\n"),
            ("matrix.mtx.gz", "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 1\n2 2 2\n")]:
            archive.writestr(prefix + name, gzip.compress(text.encode()))
    out = tmp_path / "multi.h5ad"
    prepare_hwang_multiome_library("RT0001", out, raw_root=tmp_path / "raw", staging_dir=tmp_path / "staging")
    data = anndata.read_h5ad(out)
    np.testing.assert_array_equal(data.X.toarray(), [[1, 0], [0, 2]])
    assert data.obs.library_id.astype(str).eq("hwang2025_snmultiome::RT0001").all()
    assert not data.obs.label_known.any()


def test_brainscope_annotations_are_not_barcodes_and_exact_clinical_join(tmp_path):
    folder = tmp_path / "raw/brainscope"; folder.mkdir(parents=True)
    entry = "snrna_expr_matrices/CohortX/ID1-annotated_matrix.txt.gz"
    with zipfile.ZipFile(folder / "snrna_expr_matrices.zip", "w") as archive:
        archive.writestr(entry, gzip.compress(b"featurekey\tL2/3 IT\tL2/3 IT\tAstro\nG0\t1.0\t0.0\t2.0\nG1\t0.0\t3.0\t0.0\n"))
    (folder / "PEC2_sample_metadata.txt").write_text("Cohort\tIndividual_ID\tDisorder\tBiological_Sex\nCohortX\tID1\tcontrol\tmale\n")
    out = tmp_path / "brain.h5ad"
    prepare_brainscope_entry(entry, out, raw_root=tmp_path / "raw")
    data = anndata.read_h5ad(out)
    np.testing.assert_array_equal(data.X.toarray(), [[1, 0], [0, 3], [2, 0]])
    assert data.obs.source_cell_id.tolist() == ["column_000000", "column_000001", "column_000002"]
    assert data.obs.cell_type_original.tolist() == ["L2/3 IT", "L2/3 IT", "Astro"]
    assert data.obs.diagnosis.astype(str).eq("Control").all()
    assert data.obs.cell_identity_status.astype(str).str.contains("no_original_barcode").all()


def test_brainscope_fractional_corrected_expression_not_silently_rounded(tmp_path):
    folder = tmp_path / "raw/brainscope"; folder.mkdir(parents=True)
    entry = "snrna_expr_matrices/Cohort/ID1-annotated_matrix.txt.gz"
    with zipfile.ZipFile(folder / "snrna_expr_matrices.zip", "w") as archive:
        archive.writestr(entry, gzip.compress(b"featurekey\tAstro\nG0\t0.5\n"))
    (folder / "PEC2_sample_metadata.txt").write_text("Cohort\tIndividual_ID\tDisorder\tBiological_Sex\n")
    with pytest.raises(ValueError, match="non-integer"):
        prepare_brainscope_entry(entry, tmp_path / "bad.h5ad", raw_root=tmp_path / "raw")
    assert not (tmp_path / "bad.h5ad").exists()
