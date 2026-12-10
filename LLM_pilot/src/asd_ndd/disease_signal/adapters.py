"""Fixed transforms. Simulated nonnegative float expression is not raw UMI data."""
import importlib.util
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from asd_ndd.model_io import CountReader
from asd_ndd.representations import aggregation,gene_values,load_gene_embeddings
from .common import ROOT,folder,cohort,panel,save_table,write_json


def log_expression(counts, library=None):
    x=counts.astype(np.float64).tocsr(copy=True)
    # Keep the original float32 library-size convention for real and simulated
    # expression, so a dtype-only change is an exact no-op.
    totals=np.asarray(counts.sum(1),dtype=np.float32).ravel() if library is None else np.asarray(library,dtype=np.float32)
    assert np.isfinite(x.data).all() and np.all(x.data>=0) and np.all(totals>0)
    x=sparse.diags(10000/totals)@x
    x.data=np.log1p(x.data)
    return x.tocsr()


def expression_cache(cfg,run,dataset,obs):
    """Store group log-expression means and a diagnosis-blind training cell panel."""
    base=run/'shared'/dataset
    if (base/'expression_cache.json').exists():return
    counts=cohort(obs,cfg,dataset)
    reader=CountReader(ROOT/cfg['datasets'][dataset]['input'])
    try:
        ids=panel(obs,counts,cfg['pca']['training_cells_per_group_type_context'],cfg['seed'])
        # Read once; each fold then excludes the held-out groups from this panel.
        raw=reader.block(ids)
        sparse.save_npz(base/'training_counts.npz',raw)
        np.save(base/'training_rows.npy',ids)
        reader.var.to_csv(base/'features.tsv',sep='\t')
        membership=counts[['context','cell_type','donor_id']]
        lookup={tuple(v):i for i,v in enumerate(membership.to_numpy())}
        codes=np.array([lookup[v] for v in obs[['context','cell_type','donor_id']].itertuples(index=False,name=None)])
        means=sparse.csr_matrix((len(counts),reader.shape[1]),dtype=np.float64)
        detection=sparse.csr_matrix(means.shape,dtype=np.float64)
        for start in range(0,len(obs),2048):
            positions=np.arange(start,min(start+2048,len(obs)))
            raw=reader.block(positions)
            a=sparse.csr_matrix((np.ones(len(positions)),(codes[positions],np.arange(len(positions)))),shape=(len(counts),len(positions)))
            means+=a@log_expression(raw)
            detection+=a@(raw>0)
        np.save(base/'expression_means.npy',(means.multiply(1/counts.cells.to_numpy()[:,None])).toarray().astype(np.float32))
        np.save(base/'detection_means.npy',(detection.multiply(1/counts.cells.to_numpy()[:,None])).toarray().astype(np.float32))
        save_table(counts,base/'centroid_rows.tsv')
        write_json(base/'expression_cache.json',dict(status='completed',training_panel_cells=len(ids),
                   original_features=reader.shape[1],group_context_type_rows=len(counts),
                   hvg_selection='per_fold_training_panel_only',training_panel_cap=cfg['pca']['training_cells_per_group_type_context']))
    finally:reader.close()


def fit_pca_fold(cfg,run,dataset,obs,excluded,fold_id):
    dest=folder(run,dataset,'pca')/'artifacts/folds'/fold_id
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'transform.npz').exists():
        return np.load(dest/'group_centroids.npy',mmap_mode='r')
    import scanpy as sc
    import anndata as ad
    base=run/'shared'/dataset
    training_ids=np.load(base/'training_rows.npy')
    raw=sparse.load_npz(base/'training_counts.npz')
    train_mask=~obs.iloc[training_ids].donor_id.isin(excluded).to_numpy()
    assert not set(obs.iloc[training_ids[train_mask]].donor_id)&set(excluded)
    train=log_expression(raw[train_mask]).astype(np.float32)
    var=pd.read_csv(base/'features.tsv',sep='\t',index_col=0)
    data=ad.AnnData(train,var=var.copy())
    sc.pp.highly_variable_genes(data,flavor='seurat',n_top_genes=cfg['pca']['hvg'])
    selected=np.flatnonzero(data.var.highly_variable.to_numpy())
    dimensions=min(cfg['pca']['components'],len(selected)-1,len(data)-1)
    transformer=PCA(n_components=dimensions,svd_solver='randomized',iterated_power=3,random_state=cfg['seed'])
    transformed=transformer.fit_transform(train[:,selected].toarray())
    means=np.load(base/'expression_means.npy',mmap_mode='r')
    z=(means[:,selected]-transformer.mean_)@transformer.components_.T
    # The saved transform must reproduce the fitted training transform.
    check=transformer.transform(train[:8,selected].toarray())
    manual=(train[:8,selected].toarray()-transformer.mean_)@transformer.components_.T
    assert np.allclose(check,manual,atol=2e-5,rtol=2e-5)
    np.savez_compressed(dest/'transform.npz',features=selected,mean=transformer.mean_,components=transformer.components_)
    np.save(dest/'group_centroids.npy',z.astype(np.float32))
    write_json(dest/'fit.json',dict(excluded_groups=list(excluded),training_groups=sorted(set(obs.iloc[training_ids[train_mask]].donor_id)),
               training_cells=int(train_mask.sum()),hvg=len(selected),components=dimensions,fit_scope='training_groups_only',
               balanced_training_panel=True,seed=cfg['seed']))
    print('PCA FIT',dataset,fold_id,'cells',int(train_mask.sum()),flush=True)
    return z


class ProjectionAdapter:
    def __init__(self,var,model):
        asset=ROOT/('LLM_pilot/assets/GenePT/official/GenePT_gene_embedding_ada_text.pickle' if model=='genept' else 'LLM_pilot/assets/scELMo/ensem_emb_gpt3.5all_new.pickle')
        embeddings=load_gene_embeddings(asset)
        self.keys,self.mapping=aggregation(gene_values(var,'gene_symbol'))
        self.support=np.array([k in embeddings for k in self.keys])
        self.vectors=np.stack([embeddings[k] for k in self.keys[self.support]])
        self.pooling='aa' if model=='genept' else 'wa'
        self.supported_symbols=set(self.keys[self.support])
        self.cache={}

    def encode(self,counts,library=None):
        x=counts.astype(np.float64)@self.mapping
        v=log_expression(x,library)
        v.sort_indices()
        hashes=[];missing={}
        for i in range(v.shape[0]):
            lo,hi=v.indptr[i:i+2]
            key=hashlib.sha256(v.indices[lo:hi].tobytes()+v.data[lo:hi].tobytes()).digest()
            hashes.append(key)
            if key not in self.cache:missing.setdefault(key,i)
        if missing:
            selected=np.array(list(missing.values()))
            values=v[selected][:,self.support].tocsr()
            # Batch interventions share a sparse set of expressed genes. Dense
            # BLAS on just those columns is algebraically the same projection.
            columns=np.unique(values.indices)
            z=values[:,columns].toarray()@self.vectors[columns]
            denominator=len(self.keys) if self.pooling=='aa' else np.asarray(v[selected].sum(1)).ravel()[:,None]
            z=(z/denominator).astype(np.float32)
            for key,row in zip(missing,z):self.cache[key]=row
        return np.stack([self.cache[key] for key in hashes])


class PCAAdapter:
    def __init__(self,path,var):
        with np.load(path) as stored:
            self.features=stored['features'];self.mean=stored['mean'];self.components=stored['components']
        self.supported_symbols=set(var.iloc[self.features].gene_symbol.astype(str))

    def encode(self,counts,library=None):
        return ((log_expression(counts,library)[:,self.features].toarray()-self.mean)@self.components.T).astype(np.float32)


class LangCellAdapter:
    def __init__(self,var):
        import torch
        from transformers import BertModel
        torch.set_num_threads(int(os.environ.get('ASD_LANGCELL_THREADS','8')))
        self.torch=torch
        # The upstream module mutates a shared token dictionary while defining
        # <cls>. Execute it once, including when evaluating multiple datasets.
        module_name='_asd_disease_lang_utils'
        if module_name not in sys.modules:
            spec=importlib.util.spec_from_file_location(module_name,ROOT/'LLM_pilot/models/LangCell/data_preprocess/utils.py')
            module=importlib.util.module_from_spec(spec)
            sys.modules[module_name]=module
            spec.loader.exec_module(module)
        module=sys.modules[module_name]
        self.tokenizer=module.LangCellTranscriptomeTokenizer({},nproc=1)
        self.collator=module.LangCellDataCollatorForCellClassification()
        self.keys,self.mapping=aggregation(gene_values(var,'ensembl_id'))
        checkpoint=ROOT/'LLM_pilot/assets/LangCell/ckpt'
        self.encoder=BertModel.from_pretrained(checkpoint/'cell_bert',local_files_only=True,add_pooling_layer=False).eval()
        self.backend=f'torch_{torch.__version__}_cpu_eager_float32'
        if os.environ.get('ASD_LANGCELL_SDPA')=='1':
            enable_cpu_sdpa(self.encoder)
            self.backend=f'torch_{torch.__version__}_cpu_sdpa_float32'
        state=torch.load(checkpoint/'cell_proj.bin',map_location='cpu')
        self.projection=torch.nn.Linear(state['weight'].shape[1],state['weight'].shape[0])
        self.projection.load_state_dict(state);self.projection.eval()
        assert int(self.collator.tokenizer.cls_token_id)<self.encoder.embeddings.word_embeddings.num_embeddings
        self.cache={};self.new_sequences=0
        self.supported_symbols=set(var.loc[var.ensembl_id.astype(str).isin(self.tokenizer.gene_median_dict),'gene_symbol'].astype(str))

    def sequences(self,counts,library=None):
        import anndata as ad
        # Match the official CountReader float32 path for both real and simulated
        # inputs. Otherwise a dtype-only change can reorder near-tied gene ranks.
        x=(counts@self.mapping).astype(np.float32).tocsr()
        data=ad.AnnData(x);data.var['ensembl_id']=self.keys
        data.obs['n_counts']=np.asarray(x.sum(1)).ravel() if library is None else np.asarray(library,dtype=np.float32)
        data.obs['filter_pass']=1
        tokens,_=self.tokenizer.tokenize_anndata(data)
        cls=int(self.collator.tokenizer.cls_token_id)
        return [tuple([cls]+list(map(int,t[:2047]))) for t in tokens]

    def encode(self,counts,library=None):
        sequences=self.sequences(counts,library)
        missing=list(dict.fromkeys(s for s in sequences if s not in self.cache))
        torch=self.torch
        for start in range(0,len(missing),8):
            seqs=missing[start:start+8];width=max(map(len,seqs))
            ids=torch.full((len(seqs),width),int(self.collator.tokenizer.pad_token_id),dtype=torch.long)
            mask=torch.zeros_like(ids)
            for i,s in enumerate(seqs):ids[i,:len(s)]=torch.tensor(s);mask[i,:len(s)]=1
            with torch.no_grad():
                hidden=self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state[:,0]
                z=torch.nn.functional.normalize(self.projection(hidden),dim=-1).numpy()
            for s,row in zip(seqs,z):self.cache[s]=row
            self.new_sequences+=len(seqs)
        return np.stack([self.cache[s] for s in sequences])


def enable_cpu_sdpa(encoder):
    """Same BERT parameters and float32 math, using PyTorch's optimized attention.

    This inference-only adapter supports the checkpoint's absolute positions,
    encoder self-attention and no requested attention-weight output.
    """
    import torch
    from types import MethodType

    def forward(self,hidden_states,attention_mask=None,head_mask=None,
                encoder_hidden_states=None,encoder_attention_mask=None,
                past_key_value=None,output_attentions=False):
        assert not self.training and not self.is_decoder
        assert self.position_embedding_type=='absolute'
        assert head_mask is None and encoder_hidden_states is None and past_key_value is None and not output_attentions
        q=self.transpose_for_scores(self.query(hidden_states))
        k=self.transpose_for_scores(self.key(hidden_states))
        v=self.transpose_for_scores(self.value(hidden_states))
        mask=attention_mask
        if mask is not None and not torch.any(mask!=0):mask=None
        context=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.0)
        context=context.permute(0,2,1,3).contiguous()
        return (context.view(context.shape[:-2]+(self.all_head_size,)),)

    for layer in encoder.encoder.layer:
        attention=layer.attention.self
        attention.forward=MethodType(forward,attention)
