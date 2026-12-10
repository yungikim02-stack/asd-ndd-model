"""Post-hoc C4 input-transform audit; never creates or runs a neural model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_dataset, transform_common_count_row, sha256_file, write_json
from .encoders import cgc_bin_values


def audit_c4_input_transform(run_dir, prepared_dir, data=None):
    """Compare exact normalized features and CGCompass quantile-bin values.

    Original C4 tables and checkpoint files are not changed.  Repeated LPO rows
    remain repeated query conditions and are not interpreted as new donors.
    """
    run_dir, prepared_dir = Path(run_dir), Path(prepared_dir)
    evaluation = run_dir / "evaluation" if (run_dir/"evaluation").is_dir() else run_dir
    source = evaluation/"tables/c4_target_effects.tsv"
    if not source.exists():
        return {"status":"not_available_no_c4_table"}
    manifest = json.loads((run_dir/"manifest.json").read_text()) if (run_dir/"manifest.json").exists() else {}
    model = manifest.get("model","unknown")
    if model not in {"cgc","CGCompass","cgcompass"}:
        return {"status":"not_applicable_non_CGCompass"}
    data = data or load_dataset(prepared_dir)
    effects = pd.read_csv(source,sep="\t")
    if effects.empty:
        return {"status":"not_available_empty_c4_table"}
    output = evaluation/"tables/input_transform_audit.tsv"
    summary_path = evaluation/"metrics/input_transform_audit.json"
    source_digest = sha256_file(source)
    if summary_path.exists() and output.exists():
        existing = json.loads(summary_path.read_text())
        if existing.get("source_c4_sha256")==source_digest:
            return existing
    execution = np.load(prepared_dir/"execution_gene_indices.npy")
    with np.load(prepared_dir/"cgc_priors.npz") as prior:
        selected = prior["execution_indices"].copy()
    source_to_feature = {int(g):i for i,g in enumerate(execution)}
    feature_to_node = {int(f):i for i,f in enumerate(selected)}
    symbols = {gene:i for i,gene in enumerate(data["genes"])}
    cache = {}
    records = []
    for row in effects.itertuples(index=False):
        q, gene, factor = int(row.query_index), str(row.gene), float(row.factor)
        normalization = getattr(row,"normalization","library_fixed")
        if pd.isna(normalization):
            normalization="library_fixed"
        key=(q,gene,factor,normalization)
        if key not in cache:
            original=data["counts"].getrow(q).astype(np.float64)
            present=gene in symbols
            gene_index=symbols.get(gene)
            feature=source_to_feature.get(gene_index)
            node=feature_to_node.get(feature)
            changed=original.tolil(copy=True)
            amount=float(original[0,gene_index])*(factor-1) if present else 0.
            if present:
                changed[0,gene_index]=float(original[0,gene_index])*factor
            changed=changed.tocsr()
            before=transform_common_count_row(data,q,original,"library_fixed",hvg=False)[execution]
            after=transform_common_count_row(data,q,changed,normalization,hvg=False)[execution]
            b_before=cgc_bin_values(before[selected])
            b_after=cgc_bin_values(after[selected])
            changed_features=int(np.count_nonzero(before!=after))
            changed_bins=int(np.count_nonzero(b_before!=b_after))
            if not present:
                status="gene_not_in_common_universe"
            elif amount==0:
                status="zero_count_change"
            elif feature is None:
                status="outside_execution_gene_panel"
            elif node is None:
                status="outside_cgc_subgraph"
            elif changed_bins==0:
                status="input_transform_no_change"
            else:
                status="input_transform_changed"
            cache[key]={"actual_delta_count_audit":amount,"target_in_execution_panel":feature is not None,
                        "target_in_cgc_subgraph":node is not None,"changed_execution_features":changed_features,
                        "changed_cgc_bins":changed_bins,"input_transform_changed":bool(changed_bins),
                        "target_feature_before":float(before[feature]) if feature is not None else np.nan,
                        "target_feature_after":float(after[feature]) if feature is not None else np.nan,
                        "target_bin_before":float(b_before[node]) if node is not None else np.nan,
                        "target_bin_after":float(b_after[node]) if node is not None else np.nan,
                        "input_audit_status":status}
        record={name:getattr(row,name) for name in ["split","donor_id","cell_type","query_index","gene","factor"]}
        record.update(normalization=normalization,**cache[key])
        norm=getattr(row,"embedding_delta_norm",np.nan)
        record["embedding_delta_norm_original"]=norm
        record["unchanged_input_embedding_moved_gt_1e_minus6"]=bool(not record["input_transform_changed"] and np.isfinite(norm) and norm>1e-6)
        records.append(record)
    audit=pd.DataFrame(records)
    audit.to_csv(output,sep="\t",index=False)
    result={"status":"completed","model":model,"query_conditions":len(audit),"unique_input_conditions":len(cache),
            "source_c4_sha256":source_digest,"bin_helper_source_sha256":sha256_file(Path(__file__).with_name("encoders.py")),
            "posthoc_only":True,"neural_model_inference_performed":False,"original_c4_results_modified":False,
            "status_counts":audit.input_audit_status.value_counts().to_dict(),
            "changed_input_conditions":int(audit.input_transform_changed.sum()),
            "unchanged_input_embedding_movement_flags":int(audit.unchanged_input_embedding_moved_gt_1e_minus6.sum()),
            "interpretation":"A nonzero count intervention can preserve all CGCompass quantile bins. Such a zero embedding response is input-transform insensitivity, not evidence of biological nonresponse."}
    write_json(summary_path,result)
    return result


def audit_c3_input_transform(run_dir,prepared_dir,data=None):
    """Replay declared C3 marker additions through normalization/bins only."""
    run_dir,prepared_dir=Path(run_dir),Path(prepared_dir)
    evaluation=run_dir/'evaluation' if (run_dir/'evaluation').is_dir() else run_dir
    effects_path=evaluation/'tables/c3_marker_effects.tsv'
    markers_path=evaluation/'tables/c3_markers.tsv'
    manifest=json.loads((run_dir/'manifest.json').read_text()) if (run_dir/'manifest.json').exists() else {}
    if manifest.get('model')!='cgc' or not effects_path.exists() or not markers_path.exists():
        return {'status':'not_applicable_or_unavailable'}
    data=data or load_dataset(prepared_dir)
    digest=sha256_file(effects_path)+':'+sha256_file(markers_path)
    output=evaluation/'tables/c3_input_transform_audit.tsv'
    summary_path=evaluation/'metrics/c3_input_transform_audit.json'
    if output.exists() and summary_path.exists():
        old=json.loads(summary_path.read_text())
        if old.get('source_sha256')==digest:return old
    effects=pd.read_csv(effects_path,sep='\t')
    markers=pd.read_csv(markers_path,sep='\t')
    execution=np.load(prepared_dir/'execution_gene_indices.npy')
    with np.load(prepared_dir/'cgc_priors.npz') as prior:selected=prior['execution_indices'].copy()
    gene_to_common={g:i for i,g in enumerate(data['genes'])}
    selected_common=set(execution[selected])
    profile={(str(split),str(typ)):part.set_index('gene_symbol').training_mean_cp10k.to_dict()
             for (split,typ),part in markers.groupby(['split','cell_type'])}
    cache={};records=[]
    for row in effects.itertuples(index=False):
        q=int(row.query_index);normalization=str(row.normalization)
        marker_list=str(row.markers).split(';')
        means=profile[(str(row.split),str(row.target_type))]
        weights=np.array([means[g] for g in marker_list],float);weights/=weights.sum()
        key=(q,tuple(marker_list),tuple(weights),normalization)
        if key not in cache:
            original=data['counts'].getrow(q).astype(np.float64)
            changed=original.tolil(copy=True)
            for gene,weight in zip(marker_list,weights):
                index=gene_to_common[gene]
                changed[0,index]=float(original[0,index])+.01*float(data['library_sizes'][q])*weight
            before=transform_common_count_row(data,q,original,'library_fixed',hvg=False)[execution][selected]
            after=transform_common_count_row(data,q,changed.tocsr(),normalization,hvg=False)[execution][selected]
            bins_before,bins_after=cgc_bin_values(before),cgc_bin_values(after)
            count=int(np.count_nonzero(bins_before!=bins_after))
            cache[key]={'marker_genes':len(marker_list),'markers_in_cgc_subgraph':sum(gene_to_common[g] in selected_common for g in marker_list),
                        'changed_cgc_bins':count,'input_transform_changed':bool(count)}
        records.append({'split':row.split,'donor_id':row.donor_id,'source_type':row.source_type,'target_type':row.target_type,
                        'query_index':q,'normalization':normalization,**cache[key]})
    frame=pd.DataFrame(records);frame.to_csv(output,sep='\t',index=False)
    result={'status':'completed','source_sha256':digest,'query_conditions':len(frame),
            'mean_markers_in_cgc_subgraph':float(frame.markers_in_cgc_subgraph.mean()),
            'changed_bin_query_conditions':int(frame.input_transform_changed.sum()),
            'unchanged_bin_query_conditions':int((~frame.input_transform_changed).sum()),
            'model_inference_performed':False,'original_c3_results_modified':False}
    write_json(summary_path,result)
    return result
