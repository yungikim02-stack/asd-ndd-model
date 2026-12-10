"""Bounded raw gene-by-cell CSV -> count-preserving cell-by-gene CSR H5AD.

Only one dense gene row and one bounded cell bucket are materialized. Native
cell order is retained; exact duplicate gene names are summed. There is no QC,
normalization, cell filtering, capture inference, or diagnosis interpretation.
"""
from __future__ import annotations

import csv
import fcntl
import gzip
import hashlib
from itertools import chain
import json
import os
from pathlib import Path
import shutil
import time

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from prepare_non_geo_sources import CSRCountWriter
from source_readers import validate_count_values


RECORD=np.dtype([('cell','<i4'),('gene','<i4'),('value','<i8')])
GENE_HEADER_NAMES={'','gene','genes','gene_id','gene_ids','gene_name','gene_names',
    'gene_symbol','gene_symbols','symbol','symbols','feature','features','feature_id',
    'feature_name','id'}


def _cell_header(header, first_row):
    """Resolve explicit or R-style implicit gene headings without losing a cell.

    R's write.table can omit the gene-axis heading entirely: the header is N
    cell IDs while data rows contain one gene ID plus N values. Standard CSV
    has a blank/named gene heading, so header and data widths are both N+1.
    Other widths and ambiguous equal-width unnamed headings fail explicitly.
    """
    if not header or first_row is None:
        raise ValueError('CSV contains no gene rows')
    if len(first_row)==len(header)+1:
        if not header[0].strip():
            raise ValueError('CSV first data row is wider than its explicit gene heading')
        cells=header;layout='implicit_gene_heading_R_style'
    elif len(first_row)==len(header):
        if header[0].strip().casefold() not in GENE_HEADER_NAMES:
            raise ValueError('CSV equal-width header requires an explicit blank or named gene heading')
        cells=header[1:];layout='explicit_gene_heading'
    else:
        raise ValueError('CSV first data row has the wrong number of cells')
    if not cells or any(not name.strip() for name in cells) or len(set(cells))!=len(cells):
        raise ValueError('CSV needs unique nonblank cell IDs')
    return cells,layout


def _json(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def _identity(source):
    stat=source.stat()
    return {'path':str(source),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,
        'conversion':'raw_gene_by_cell_csv_external_CSR_v1'}


def _reader(path):
    opener=gzip.open if path.name.endswith('.gz') else open
    return opener(path,'rt',encoding='utf-8-sig',newline='')


def _stage(source,directory,identity,*,bucket_cells,buffer_bytes,progress):
    """One CSV pass, append sorted-by-gene coordinates into cell-range files."""
    manifest=directory/'stage.json'
    if manifest.exists():
        staged=json.loads(manifest.read_text())
        if staged['source_identity']!=identity:
            raise ValueError('CSV stage identity changed')
        if staged['bucket_cells']==bucket_cells:
            if all((directory/item['name']).stat().st_size==item['bytes'] for item in staged['buckets']):
                return staged
            raise ValueError('CSV stage bucket bytes changed')
    if directory.exists():
        owner=directory/'owner.json'
        if not owner.exists() or json.loads(owner.read_text())!=identity:
            raise ValueError('refusing to remove an unowned CSV scratch directory')
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    _json(directory/'owner.json',identity)
    started=time.monotonic();cells=[];genes=[];handles={};buffers={};buffer_sizes={}
    bucket_nnz={};nnz=0;count_sum=0
    def flush(bucket):
        pieces=buffers.get(bucket,[])
        if not pieces:return
        values=pieces[0] if len(pieces)==1 else np.concatenate(pieces)
        handles[bucket].write(values.tobytes());buffers[bucket]=[];buffer_sizes[bucket]=0
    try:
        with _reader(source) as stream:
            first=stream.readline()
            if not first:raise ValueError('empty gene-by-cell CSV')
            delimiter='\t' if '\t' in first else ','
            header=next(csv.reader([first],delimiter=delimiter))
            reader=csv.reader(stream,delimiter=delimiter)
            numbered=((reader.line_num+1,row) for row in reader)
            first_data=next(((number,row) for number,row in numbered if row),None)
            cells,header_layout=_cell_header(header,None if first_data is None else first_data[1])
            if len(cells)>np.iinfo(np.int32).max:raise OverflowError('cell axis exceeds external coordinate format')
            for line_number,row in chain([first_data],numbered):
                if not row:continue
                if len(row)!=len(cells)+1:raise ValueError(f'CSV row {line_number} has the wrong number of cells')
                gene=row[0]
                if not gene.strip():raise ValueError(f'CSV row {line_number} has a missing gene ID')
                if len(genes)>=np.iinfo(np.int32).max:raise OverflowError('gene axis exceeds external coordinate format')
                try:values=np.asarray(row[1:],dtype=np.float64)
                except ValueError as error:raise ValueError(f'nonnumeric expression at CSV row {line_number}') from error
                counts=validate_count_values(values);where=np.flatnonzero(counts)
                # The current minimal H5AD writer uses integer32 RNA values.
                if counts.size and int(counts.max())>np.iinfo(np.int32).max:
                    raise OverflowError('integer count exceeds int32 H5AD storage')
                nnz+=len(where);count_sum+=int(counts[where].sum(dtype=np.int64))
                if len(where):
                    buckets=where//bucket_cells
                    boundaries=np.r_[0,np.flatnonzero(np.diff(buckets))+1,len(where)]
                    for lo,hi in zip(boundaries[:-1],boundaries[1:]):
                        bucket=int(buckets[lo]);positions=where[lo:hi]
                        if bucket not in handles:
                            handles[bucket]=(directory/f'bucket_{bucket:06d}.bin').open('wb')
                            buffers[bucket]=[];buffer_sizes[bucket]=0;bucket_nnz[bucket]=0
                        records=np.empty(len(positions),dtype=RECORD)
                        records['cell']=positions-bucket*bucket_cells
                        records['gene']=len(genes);records['value']=counts[positions]
                        buffers[bucket].append(records);buffer_sizes[bucket]+=records.nbytes
                        bucket_nnz[bucket]+=len(records)
                        if buffer_sizes[bucket]>=buffer_bytes:flush(bucket)
                genes.append(gene)
                if progress is not None and len(genes)%1000==0:
                    progress({'stage':'streaming_gene_csv','genes_read':len(genes),'cells':len(cells),
                        'stored_nonzero_entries':nnz,'elapsed_seconds':time.monotonic()-started})
        if not genes:raise ValueError('CSV contains no gene rows')
        for bucket in handles:flush(bucket)
    finally:
        for stream in handles.values():stream.close()
    if _identity(source)!=identity:raise RuntimeError('gene CSV changed while being staged')
    staged={'complete':True,'source_identity':identity,'cells':cells,'genes':genes,
        'CSV_header_layout':header_layout,
        'source_nnz':nnz,'source_raw_count_sum':str(count_sum),'bucket_cells':bucket_cells,
        'gzip_CRC_verified':source.name.endswith('.gz'),
        'buckets':[{'number':bucket,'name':f'bucket_{bucket:06d}.bin','nnz':int(entries),
            'bytes':int(entries*RECORD.itemsize)} for bucket,entries in sorted(bucket_nnz.items())]}
    _json(manifest,staged)
    return staged


def build_gene_csv_cache(source,directory,*,bucket_cells=2048,max_bucket_nnz=32_000_000,
                         buffer_bytes=262144,progress=None):
    """Return a proven CSR H5AD cache, without cohort-sized sparse matrices.

    The stage survives interruption after its CSV pass. Temporary incomplete
    passes are recreated under an identity-owned scratch directory. A single
    cell bucket beyond max_bucket_nnz fails explicitly; decrease bucket_cells.
    """
    if min(bucket_cells,max_bucket_nnz,buffer_bytes)<1:raise ValueError('CSV stream bounds must be positive')
    source=Path(source).resolve();directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    identity=_identity(source)
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
    output=directory/f'{key}.h5ad';proof=directory/f'{key}.json';scratch=directory/f'{key}.scratch'
    with (directory/f'{key}.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if proof.exists():
            saved=json.loads(proof.read_text())
            if saved['source_identity']!=identity or not output.exists() or output.stat().st_size!=saved['output_bytes']:
                raise ValueError('gene CSV cache proof changed')
            return saved
        staged=_stage(source,scratch,identity,bucket_cells=bucket_cells,buffer_bytes=buffer_bytes,progress=progress)
        if any(item['nnz']>max_bucket_nnz for item in staged['buckets']):
            raise NotImplementedError('CSV sparse bucket exceeds bounded nnz; decrease bucket_cells')
        if output.exists():raise FileExistsError('unverified final CSV cache exists')
        partial=Path(str(output)+'.partial')
        if partial.exists():partial.unlink()  # identity-owned interrupted CSR assembly
        raw_genes=pd.Index(staged['genes'],name='gene_id');genes=raw_genes.drop_duplicates()
        codes=genes.get_indexer(raw_genes).astype(np.int64)
        obs=pd.DataFrame(index=pd.Index(staged['cells'],name='source_cell_id'))
        var=pd.DataFrame({'gene_symbol':genes.astype(str)},index=genes)
        writer=CSRCountWriter(output,obs,var,{'source_paths':[str(source)],'counts_kind':'raw_integer_counts',
            'transform':'none','external_cell_buckets':True,'bucket_cells':bucket_cells,
            'original_gene_rows':len(raw_genes),'duplicate_gene_rows_summed':len(raw_genes)-len(genes)})
        by_number={item['number']:item for item in staged['buckets']};max_observed=0
        try:
            for start in range(0,len(obs),bucket_cells):
                stop=min(start+bucket_cells,len(obs));bucket=start//bucket_cells
                if bucket in by_number:
                    item=by_number[bucket];records=np.fromfile(scratch/item['name'],dtype=RECORD)
                    if len(records)!=item['nnz']:raise RuntimeError('CSV bucket record accounting mismatch')
                    max_observed=max(max_observed,len(records))
                    if ((records['cell']<0)|(records['cell']>=stop-start)).any():raise ValueError('CSV bucket cell outside declared axis')
                    block=sparse.coo_matrix((records['value'],(records['cell'],codes[records['gene']])),
                        shape=(stop-start,len(genes))).tocsr()
                    del records
                else:block=sparse.csr_matrix((stop-start,len(genes)),dtype=np.int64)
                writer.append(block)
                if progress is not None:progress({'stage':'assembling_gene_csv_CSR',
                    'written_cells':stop,'total_cells':len(obs)})
            if writer.count_sum!=int(staged['source_raw_count_sum']):raise RuntimeError('CSV RNA count mass changed')
            converted=writer.finish()
        except BaseException:
            writer.close_failed();raise
        if _identity(source)!=identity:raise RuntimeError('gene CSV changed during CSR conversion')
        check=ad.read_h5ad(output,backed='r')
        try:
            if not check.obs_names.equals(obs.index) or not check.var_names.equals(var.index):
                raise RuntimeError('CSV H5AD row/gene order changed')
        finally:check.file.close()
        saved={'complete':True,'source_identity':identity,'output':str(output),'output_bytes':output.stat().st_size,
            'shape':[len(obs),len(var)],'source_gene_rows':len(raw_genes),'duplicate_gene_rows_summed':len(raw_genes)-len(genes),
            'source_nnz':staged['source_nnz'],'RNA_nnz':converted['nnz'],'RNA_total_counts':converted['count_sum'],
            'gzip_CRC_verified':staged['gzip_CRC_verified'],'source_cells_filtered':False,
            'CSV_header_layout':staged.get('CSV_header_layout','explicit_gene_heading'),
            'source_counts_modified':False,'QC_applied':False,'bucket_cells':bucket_cells,
            'max_bucket_nnz':max_bucket_nnz,'observed_max_bucket_nnz':max_observed,
            'memory_policy':'one dense gene row + bounded coordinate buffers + one sparse cell bucket',
            'source_cell_order_preserved':True}
        _json(proof,saved)
        shutil.rmtree(scratch)
        return saved
