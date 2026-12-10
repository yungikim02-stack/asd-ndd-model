"""A single immutable symbol/Ensembl reference for every library in this run."""
from pathlib import Path
import json
import os

ROOT=Path(__file__).resolve().parents[1]


def load_frozen_reference():
    import h5py
    from anndata._io.specs import read_elem
    from gene_harmonization import GeneReference,load_reference_maps
    target=ROOT/"metadata/frozen_gene_reference_20261126.json"
    if target.exists():
        data=json.loads(target.read_text())
        return GeneReference({k:tuple(v) for k,v in data["symbol_to_ids"].items()},
            {k:tuple(v) for k,v in data["id_to_symbols"].items()},
            frozenset(data["mitochondrial_ids"]),tuple(data["sources"]))
    inventory=json.loads((ROOT/"metadata/hjl_source_inventory_20261126.json").read_text())
    paths=[entry["path"] for entry in inventory["h5ad_files"] if "/raw/" in entry["path"]]
    paths.append(str(ROOT.parent/"Common/data/processed/velmeshev2019_original_counts.h5ad"))
    frames=[];source_tables=[]
    for path in dict.fromkeys(paths):
        with h5py.File(path,"r") as f:
            key="raw/var" if "raw/var" in f else "var"
            frames.append(read_elem(f[key]))
            source_tables.append({"path":path,"gene_table":key,"genes":len(frames[-1])})
    maps="/inputs/collaborator-rna/data/processed"
    ref=load_reference_maps(maps,feature_frames=frames)
    payload={"schema_version":1,"symbol_to_ids":ref.symbol_to_ids,"id_to_symbols":ref.id_to_symbols,
        "mitochondrial_ids":sorted(ref.mitochondrial_ids),"sources":list(ref.sources),
        "source_gene_tables":source_tables,"policy":"exact symbol matches only; retain ambiguity and all counts"}
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    os.replace(temp,target)
    return ref
