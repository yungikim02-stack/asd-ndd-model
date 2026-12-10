"""Bounded count-preserving 10x H5 -> RNA-only cell-by-gene CSR cache."""
from pathlib import Path
import hashlib
import json
import os

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from anndata._io.specs import write_elem

from source_readers import _text, validate_count_values, aggregate_duplicate_genes


def decompress_h5ad(source,directory):
    """Return a validated native H5AD, decompressing only actual gzip bytes.

    GEO resource materialization can already have decompressed a source while
    its manifest still records ``h5ad_gzip``. Detect the content rather than
    decompressing such a native HDF5 file a second time.
    """
    import gzip
    source=Path(source).resolve()
    if h5py.is_hdf5(source):
        with h5py.File(source,'r')as handle:
            if 'obs' not in handle or 'var' not in handle:
                raise ValueError('native HDF5 source is not H5AD')
        return str(source)
    with source.open('rb')as stream:
        if stream.read(2)!=b'\x1f\x8b':
            raise ValueError('source is neither native H5AD nor gzip-compressed H5AD')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    stat=source.stat();identity={'path':str(source),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
    output=directory/(key+'.h5ad');proof=directory/(key+'.json');partial=directory/(key+'.partial.h5ad')
    if proof.exists():
        saved=json.loads(proof.read_text())
        if saved['source']!=identity or not output.exists() or output.stat().st_size!=saved['output_bytes']:raise ValueError('decompression proof mismatch')
        return str(output)
    if output.exists() or partial.exists():raise FileExistsError('unverified decompression output exists')
    digest=hashlib.sha256()
    with gzip.open(source,'rb') as stream,partial.open('xb') as target:
        while True:
            block=stream.read(8<<20)
            if not block:break
            digest.update(block);target.write(block)
    with h5py.File(partial,'r') as handle:
        if 'obs' not in handle or 'var' not in handle:raise ValueError('decompressed source is not H5AD')
    if source.stat().st_size!=stat.st_size or source.stat().st_mtime_ns!=stat.st_mtime_ns:raise RuntimeError('compressed source changed')
    os.replace(partial,output)
    value={'complete':True,'source':identity,'output':str(output),'output_bytes':output.stat().st_size,'decompressed_sha256':digest.hexdigest(),'gzip_CRC_verified':True}
    temp=proof.with_suffix('.partial.json');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(proof)
    return str(output)


def build_10x_h5_cache(source, directory, *, chunk_nnz=2_000_000):
    source=Path(source).resolve();directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    before=source.stat();identity={'path':str(source),'bytes':before.st_size,'mtime_ns':before.st_mtime_ns,
        'conversion':'10x_CSC_genes_by_cells_to_RNA_CSR_cells_by_genes_v1'}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
    output=directory/(key+'.h5ad');proof=directory/(key+'.json');partial=directory/(key+'.partial.h5ad')
    if proof.exists():
        saved=json.loads(proof.read_text())
        if saved['source_identity']!=identity or not output.is_file() or output.stat().st_size!=saved['output_bytes']:
            raise ValueError('streamed 10x cache identity changed')
        return saved
    if output.exists() or partial.exists():raise FileExistsError('unverified streamed 10x cache exists')
    with h5py.File(source,'r') as original:
        if 'matrix' in original:
            node=original['matrix'];features=node['features'];ids=_text(features['id'][()]);names=_text(features['name'][()])
            types=_text(features['feature_type'][()]) if 'feature_type' in features else ['Gene Expression']*len(ids)
        else:
            groups=[x for x in original if isinstance(original[x],h5py.Group) and 'data' in original[x]]
            if len(groups)!=1:raise ValueError('ambiguous 10x v2 genome')
            node=original[groups[0]];ids=_text(node['genes'][()]);names=_text(node['gene_names'][()]);types=['Gene Expression']*len(ids)
        shape=tuple(map(int,node['shape'][()]));barcodes=_text(node['barcodes'][()])
        if shape!=(len(ids),len(barcodes)) or len(set(barcodes))!=len(barcodes):raise ValueError('10x axes invalid')
        rna=np.array(types)=='Gene Expression'
        if not rna.any():raise ValueError('10x contains no RNA features')
        raw_var=pd.DataFrame({'gene_symbol':np.array(names)[rna],'feature_type':np.array(types)[rna]},index=pd.Index(np.array(ids)[rna],name='gene_id'))
        _,var=aggregate_duplicate_genes(sparse.csr_matrix((0,int(rna.sum())),dtype=np.int64),raw_var)
        codes=pd.Index(var.index).get_indexer(raw_var.index)
        projection=sparse.csr_matrix((np.ones(int(rna.sum()),dtype=np.int64),(np.flatnonzero(rna),codes)),shape=(shape[0],len(var)))
        indptr=np.asarray(node['indptr'][()],dtype=np.int64)
        if len(indptr)!=shape[1]+1 or indptr[0]!=0 or (np.diff(indptr)<0).any() or indptr[-1]!=len(node['data']):raise ValueError('10x pointer axis invalid')
        written=0;total_counts=0;source_counts=0
        with h5py.File(partial,'w') as target:
            target.attrs['encoding-type']='anndata';target.attrs['encoding-version']='0.1.0'
            write_elem(target,'obs',pd.DataFrame(index=pd.Index(barcodes,name='cell_id')));write_elem(target,'var',var)
            for name in ['obsm','varm','obsp','varp','layers','uns']:write_elem(target,name,{})
            x=target.create_group('X');x.attrs['encoding-type']='csr_matrix';x.attrs['encoding-version']='0.1.0';x.attrs['shape']=(shape[1],len(var))
            data=x.create_dataset('data',shape=(0,),maxshape=(None,),dtype='int64',chunks=True,compression='lzf')
            index=x.create_dataset('indices',shape=(0,),maxshape=(None,),dtype='int64',chunks=True,compression='lzf')
            ptr=x.create_dataset('indptr',shape=(shape[1]+1,),dtype='int64');ptr[0]=0
            start=0
            while start<shape[1]:
                end=min(shape[1],start+4096)
                while end>start+1 and indptr[end]-indptr[start]>chunk_nnz:end=start+max(1,(end-start)//2)
                lo,hi=map(int,(indptr[start],indptr[end]));values=validate_count_values(node['data'][lo:hi]);source_counts+=int(values.sum(dtype=np.int64))
                cols=np.asarray(node['indices'][lo:hi],dtype=np.int64)
                if cols.size and ((cols<0).any() or (cols>=shape[0]).any()):raise ValueError('10x feature index outside axis')
                original_chunk=sparse.csr_matrix((values,cols,indptr[start:end+1]-lo),shape=(end-start,shape[0]))
                block=(original_chunk@projection).tocsr();block.sum_duplicates();block.eliminate_zeros()
                count=block.nnz;data.resize((written+count,));index.resize((written+count,))
                data[written:written+count]=block.data;index[written:written+count]=block.indices
                ptr[start+1:end+1]=block.indptr[1:]+written;written+=count;total_counts+=int(block.data.sum(dtype=np.int64));start=end
        if source.stat().st_size!=before.st_size or source.stat().st_mtime_ns!=before.st_mtime_ns:raise RuntimeError('10x source changed')
    os.replace(partial,output)
    result={'complete':True,'source_identity':identity,'output':str(output),'output_bytes':output.stat().st_size,
        'source_shape_genes_by_cells':list(shape),'shape':[shape[1],len(var)],'RNA_nnz':written,
        'RNA_total_counts':total_counts,'source_total_counts':source_counts,'excluded_non_RNA_features':int((~rna).sum()),
        'source_counts_modified':False,'chunk_nnz':chunk_nnz,'source_cells_filtered':False}
    temporary=proof.with_suffix('.partial.json');temporary.write_text(json.dumps(result,indent=2)+'\n');os.replace(temporary,proof)
    return result
