"""Prepare compact official PPI/CGCompass priors without modifying upstream assets."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import pickle

os.environ.setdefault("DGLBACKEND", "pytorch")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "GNN_pilot/assets/source"
TARGETS = ["CHD8", "SHANK3", "SYNGAP1", "ARID1B", "UBE3A", "GABRB3", "GABRA5", "GABRG3"]


class PandasLegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "pandas.core.indexes.numeric" and name in {"Int64Index", "UInt64Index", "Float64Index", "NumericIndex"}:
            return pd.Index
        return super().find_class(module, name)


def load_pickle(path):
    with path.open("rb") as stream:
        return PandasLegacyUnpickler(stream).load()


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def subgraph_tuple(obj, genes, attribute=False):
    graph, names_to_id, id_to_names, gene_set = obj
    local = {str(g).upper(): i for i, g in enumerate(genes)}
    # The author's TF/chromosome graph uses uppercase symbols.
    selected = {int(value): local[str(name).upper()] for name, value in names_to_id.items() if str(name).upper() in local}
    src, dst = (x.cpu().numpy() for x in graph.edges())
    ids = np.flatnonzero(np.isin(src, list(selected)) & np.isin(dst, list(selected)))
    edges = np.array([[selected[int(src[i])], selected[int(dst[i])]] for i in ids], dtype=np.int64).T
    if not len(ids):
        edges = np.empty((2, 0), dtype=np.int64)
    values = graph.edata["dis"][ids].cpu().numpy().reshape(-1) if attribute else None
    return edges, values


def prepare(prepared, vocab, text, tf_graph, chrom_graph):
    genes = pd.read_csv(prepared / "execution_genes.tsv", sep="\t").gene_symbol.astype(str).to_numpy()
    X = np.load(prepared / "x512.npy", mmap_mode="r")
    lookup = {g: i for i, g in enumerate(genes)}
    ppi_path = SOURCE / "scNET/scNET/Data/format_h_sapiens.csv"
    ppi = pd.read_csv(ppi_path, usecols=["g1_symbol", "g2_symbol", "conn"])
    present = ppi.g1_symbol.isin(lookup) & ppi.g2_symbol.isin(lookup) & ppi.conn.ge(.5)
    pairs = set()
    for a, b in zip(ppi.loc[present, "g1_symbol"], ppi.loc[present, "g2_symbol"]):
        if lookup[a] != lookup[b]:
            pairs.add((lookup[a], lookup[b]))
            pairs.add((lookup[b], lookup[a]))
    ppi_edges = np.asarray(sorted(pairs), dtype=np.int64).T if pairs else np.empty((2, 0), dtype=np.int64)
    np.save(prepared / "ppi_edges.npy", ppi_edges)

    reserved = [lookup[g] for g in TARGETS if g in lookup and g in vocab]
    variance = np.asarray(X).var(axis=0, dtype=np.float64)
    order = np.argsort(-variance, kind="stable")
    chosen = list(reserved)
    for i in order:
        if int(i) not in chosen and genes[i] in vocab:
            chosen.append(int(i))
        if len(chosen) == 128:
            break
    chosen = np.array(chosen, dtype=np.int64)
    cgenes = genes[chosen]
    token_ids = np.array([vocab["<cls>"]] + [vocab[g] for g in cgenes], dtype=np.int64)
    vectors = np.stack([np.asarray(text.loc[int(i)], dtype=np.float32) for i in token_ids])
    values = np.asarray(X[:, chosen], dtype=np.float32)
    corr = np.nan_to_num(np.corrcoef(values.astype(np.float64), rowvar=False), nan=0.0).astype(np.float32)
    tf_edges, _ = subgraph_tuple(tf_graph, cgenes)
    chrom_edges, dis = subgraph_tuple(chrom_graph, cgenes, attribute=True)
    tf_pairs = set(map(tuple, tf_edges.T.tolist()))
    chrom = {tuple(edge): float(d) for edge, d in zip(chrom_edges.T.tolist(), dis)}
    corr_pairs = set(map(tuple, np.argwhere(np.abs(corr) > .6).tolist()))
    all_pairs = sorted(tf_pairs | set(chrom) | corr_pairs)
    edges, attrs = [], []
    for a, b in all_pairs:
        edges.append((a + 1, b + 1))
        distance = np.clip(chrom[(a, b)], -50, 50) + 51 if (a, b) in chrom else 0
        attrs.append((int((a, b) in tf_pairs), float(corr[a, b]), float(distance)))
    # The official graph adds gene -> CLS edges with zero relation attributes.
    for i in range(len(cgenes)):
        edges.append((i + 1, 0))
        attrs.append((0, 0., 0.))
    edge_index = np.asarray(edges, dtype=np.int64).T
    edge_attr = np.asarray(attrs, dtype=np.float32).T
    np.savez_compressed(prepared / "cgc_priors.npz", execution_indices=chosen,
                        gene_indices=np.load(prepared / "execution_gene_indices.npy")[chosen],
                        token_ids=token_ids, text_embeddings=vectors, edge_index=edge_index,
                        edge_attr=edge_attr, vocab_size=np.array(max(vocab.values()) + 1))
    pd.DataFrame({"cgc_index": np.arange(len(chosen)), "execution_index": chosen,
                  "gene_symbol": cgenes, "vocab_id": token_ids[1:]}).to_csv(prepared / "cgc_genes.tsv", sep="\t", index=False)
    assets = SOURCE / "CGCompass/scData/bioFeature_embs"
    manifest = {"status": "prepared", "ppi_source": str(ppi_path.relative_to(ROOT)), "ppi_confidence_cutoff": .5,
                "ppi_directed_edges": int(ppi_edges.shape[1]),
                "ppi_nodes_with_edges": int(len(np.unique(ppi_edges))), "execution_genes": len(genes),
                "cgc_genes": len(cgenes), "cgc_token_nodes_including_cls": len(token_ids),
                "cgc_gene_edges": len(edges), "tf_edges": len(tf_pairs), "chromosome_edges": len(chrom),
                "coexpression_edges": len(corr_pairs), "coexpression_threshold": .6,
                "gene_selection": "predeclared_8_C4_targets_reserved_then_label_free_execution_variance",
                "coexpression_fit_scope": "full_cohort_expression_transductive_no_diagnosis",
                "text_dimension": int(vectors.shape[1]), "text_source": "official NCBI gene descriptions embedding pickle",
                "graph_attribute_layout": ["TF_indicator", "signed_correlation", "chromosome_distance_encoded_0_or_1_to_101"],
                "token_and_edge_sampling": "materialized_once_frozen_across_inputs",
                "legacy_compatibility": "pandas numeric Index pickle classes mapped to pandas.Index; original files unchanged",
                "source_sha256": {p.name: checksum(p) for p in [ppi_path, assets / "vocab.json", assets / "embeding.pickle", assets / "tf_tg_graph", assets / "chromo_graph"]},
                "artifact_sha256": {p.name: checksum(p) for p in [prepared / "ppi_edges.npy", prepared / "cgc_priors.npz", prepared / "cgc_genes.tsv"]}}
    (prepared / "prior_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"dataset": prepared.name, **{k: manifest[k] for k in ["ppi_directed_edges", "ppi_nodes_with_edges", "cgc_genes", "cgc_gene_edges", "tf_edges", "chromosome_edges", "coexpression_edges"]}}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", nargs="+")
    args = parser.parse_args()
    assets = SOURCE / "CGCompass/scData/bioFeature_embs"
    vocab = json.loads((assets / "vocab.json").read_text())
    text = load_pickle(assets / "embeding.pickle")
    tf_graph = load_pickle(assets / "tf_tg_graph")
    chrom_graph = load_pickle(assets / "chromo_graph")
    for path in args.prepared:
        prepare(Path(path), vocab, text, tf_graph, chrom_graph)
