#!/usr/bin/env python3
"""Expand local GEO sources without reading count matrices or changing originals.

Public GEO SOFT metadata is optional. Archive extraction is explicit and confined
to Data/staging; missing clinical labels never exclude readable RNA counts.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import csv
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time
import urllib.request
import zipfile

DATA=Path(__file__).resolve().parents[1]
RAW=Path('/inputs/collaborator-rna/data/raw/geo')
STAGING=DATA/'staging'
GSM_RE=re.compile(r'GSM\d+')
NON_RNA=re.compile(r'(?:snatac|atac|fragments|peak[_\.-]|bulk(?:rna)?|ipscmicroglia|img[_-])',re.I)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(temp,path)


def safe_target(base,name):
    """Reject absolute/traversal/Windows paths, including pre-existing symlinks."""
    posix=PurePosixPath(name)
    if not name or '\\'in name or posix.is_absolute()or '..'in posix.parts or re.match(r'^[A-Za-z]:',name):
        raise ValueError(f'Unsafe archive member: {name!r}')
    base=Path(base).resolve();target=base.joinpath(*posix.parts)
    if not target.resolve().is_relative_to(base):raise ValueError('Archive target escapes staging')
    if not base.is_relative_to(STAGING.resolve()):raise ValueError('Extraction base must be under Data/staging')
    return target


def resource(path,*,archive=None,member=None):
    if archive is None:return {'path':str(Path(path).resolve())}
    archive=Path(archive).resolve();study=archive.parent.name
    destination=safe_target(STAGING/'geo'/study/archive.name,member)
    return {'archive':str(archive),'member':member,'staging_path':str(destination)}


def materialize_resource(spec):
    """Materialize exactly one regular-file member; never call extractall()."""
    if 'archive'not in spec:
        source=Path(spec['path'])
        if not spec.get('decompress_gzip'):return source
        target=safe_target(STAGING/'geo'/source.parent.name,source.name.removesuffix('.gz'))
        if target.exists():return target
        target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_suffix(target.suffix+'.partial')
        with gzip.open(source,'rb')as src,temporary.open('xb')as dst:shutil.copyfileobj(src,dst,16*1024*1024)
        os.replace(temporary,target);return target
    archive=Path(spec['archive']);name=spec['member']
    target=safe_target(STAGING/'geo'/archive.parent.name/archive.name,name)
    if 'staging_path'in spec and target!=Path(spec['staging_path']):raise ValueError('Unexpected staging path')
    if target.exists():return target
    target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_suffix(target.suffix+'.partial')
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive)as z:
            info=z.getinfo(name)
            if info.is_dir()or (info.external_attr>>16)&0o170000==0o120000:raise ValueError('Only regular files can be materialized')
            with z.open(info)as src,temporary.open('xb')as dst:shutil.copyfileobj(src,dst,16*1024*1024)
    else:
        with tarfile.open(archive,'r:*')as tar:
            info=tar.getmember(name)
            if not info.isfile():raise ValueError('Links/devices are not extractable source files')
            with tar.extractfile(info)as src,temporary.open('xb')as dst:shutil.copyfileobj(src,dst,16*1024*1024)
    os.replace(temporary,target);return target


def resolve_library_resources(library):
    """Resolve one selected library for count readers; extraction remains explicit."""
    resolved=dict(library)
    if library['format']!='nested_10x_tar_gz':
        resolved['resolved_resources']={key:str(materialize_resource(value))for key,value in library['resources'].items()}
        return resolved
    nested=materialize_resource(library['resources']['nested_archive'])
    target_root=STAGING/'geo_nested'/library['source_id']/library['library_id']
    with tarfile.open(nested,'r:*')as tar:
        for member in tar:
            if member.isdir():continue
            target=safe_target(target_root,member.name)
            if not member.isfile():raise ValueError('Nested archive links/devices rejected')
            if target.exists():continue
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_suffix(target.suffix+'.partial')
            with tar.extractfile(member)as src,temporary.open('xb')as dst:shutil.copyfileobj(src,dst,16*1024*1024)
            os.replace(temporary,target)
    files=[p for p in target_root.rglob('*')if p.is_file()and not NON_RNA.search(str(p.relative_to(target_root)))]
    matrices=[p for p in files if p.name.endswith(('.mtx','.mtx.gz'))]
    if len(matrices)!=1:raise ValueError(f'Nested archive needs explicit RNA matrix selection: {len(matrices)} candidates')
    features=[p for p in files if re.search(r'(?:features|genes)\.(?:tsv|txt)(?:\.gz)?$',p.name,re.I)]
    barcodes=[p for p in files if re.search(r'barcodes\.(?:tsv|txt)(?:\.gz)?$',p.name,re.I)]
    if len(features)!=1 or len(barcodes)!=1:raise ValueError('Nested RNA matrix axes are ambiguous or missing')
    resolved['format']='10x_mtx';resolved['resolved_resources']={'matrix':str(matrices[0]),'features':str(features[0]),'barcodes':str(barcodes[0])}
    return resolved


def parse_soft(path):
    samples={};series={};current=None;in_table=False
    opener=gzip.open if str(path).endswith('.gz')else open
    with opener(path,'rt',encoding='utf-8',errors='replace')as f:
        for line in f:
            line=line.rstrip('\r\n')
            if line.endswith('_table_begin'):in_table=True;continue
            if line.endswith('_table_end'):in_table=False;continue
            if in_table:continue
            if line.startswith('^SAMPLE = '):
                gsm=line.split(' = ',1)[1];current=samples.setdefault(gsm,{'accession':gsm});continue
            if line.startswith('^SERIES = '):current=series;continue
            if line.startswith('^'):current=None;continue
            if current is not None and line.startswith('!')and' = 'in line:
                key,value=line[1:].split(' = ',1);current.setdefault(key,[]).append(value)
    for sample in samples.values():
        chars={}
        for value in sample.get('Sample_characteristics_ch1',[]):
            if ':'in value:
                key,val=value.split(':',1);chars.setdefault(key.strip().lower(),[]).append(val.strip())
        sample['characteristics']=chars
    return {'series':series,'samples':samples}


def fetch_soft(accession,fetch=False):
    folder=STAGING/'geo_metadata'/accession;folder.mkdir(parents=True,exist_ok=True)
    target=folder/f'{accession}_family.soft.gz';provenance=folder/'provenance.json'
    group=re.sub(r'\d{3}$','nnn',accession)
    url=f'https://ftp.ncbi.nlm.nih.gov/geo/series/{group}/{accession}/soft/{accession}_family.soft.gz'
    if not target.exists()and fetch:
        errors=[]
        for attempt in range(3):
            temporary=target.with_suffix('.partial')
            try:
                req=urllib.request.Request(url,headers={'User-Agent':'ASD-NDD-local-data-integration/1.0 (public GEO metadata)'})
                with urllib.request.urlopen(req,timeout=45)as src,temporary.open('wb')as dst:shutil.copyfileobj(src,dst)
                with gzip.open(temporary,'rb')as f:f.read(10)
                os.replace(temporary,target)
                break
            except Exception as error:
                errors.append(str(error));temporary.unlink(missing_ok=True)
                if attempt<2:time.sleep(attempt+1)
        if not target.exists():return {'status':'unavailable','url':url,'errors':errors,'samples':{}}
    if not target.exists():return {'status':'not_cached','url':url,'samples':{}}
    try:
        parsed=parse_soft(target)
        proof={'source_url':url,'local_path':str(target),'sha256':sha256(target),'bytes':target.stat().st_size,
            'fetched_or_checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'public_metadata_only':True}
        atomic_json(provenance,proof)
        return {'status':'available','provenance':proof,**parsed}
    except Exception as error:return {'status':'parse_error','url':url,'error':str(error),'samples':{}}


def sample_fields(sample):
    chars=sample.get('characteristics',{})
    def first(names):
        for name in names:
            if chars.get(name):return {'value':chars[name][0],'source_key':name}
        return None
    donor=first(['donor','donor id','donor_id','donor identifier','subject','subject id','subject_id','patient','patient id','patient_id','individual','individual id','individual_id','npid'])
    diagnosis=first(['diagnosis','disease','disease status','disease_status','condition','clinical diagnosis','disease state','pathological diagnosis','pathdx','subject group','group','status'])
    region=first(['brain region','brain_region','region','tissue','tissue type','source tissue','brain area','anatomical location'])
    return {'donor':donor,'diagnosis':diagnosis,'region':region,
        'organism':sample.get('Sample_organism_ch1',[]),'title':sample.get('Sample_title',[]),
        'source_name':sample.get('Sample_source_name_ch1',[]),'characteristics':chars,
        'label_known':diagnosis is not None,'donor_known':donor is not None,
        'GSM_is_not_assumed_independent_donor':True}


def table_profile(path):
    opener=gzip.open if str(path).endswith('.gz')else open
    try:
        with opener(path,'rt',encoding='utf-8-sig',errors='replace')as f:
            text=f.read(16384)
        delimiter='\t'if'\t'in text.splitlines()[0]else','
        rows=list(csv.reader(text.splitlines(),delimiter=delimiter))[:3]
        return {'path':str(path),'delimiter':delimiter,'header':rows[0]if rows else[],
            'example_rows':rows[1:],'profile_is_truncated':len(text)==16384}
    except Exception as error:return {'path':str(path),'error':str(error)}


def archive_resources(path):
    with tarfile.open(path,'r:')as tar:
        return [{'name':m.name,'bytes':m.size,'resource':resource(None,archive=path,member=m.name)}
            for m in tar.getmembers()if m.isfile()]


def matrix_format(name):
    lower=name.lower()
    if NON_RNA.search(lower):return None
    if re.search(r'(?:barcodes|genes_rows|cells_columns|genenames|cellnames|metadata|cell_meta)',lower):return None
    if lower.endswith('.h5ad.gz'):return 'h5ad_gzip'
    if lower.endswith('.h5ad'):return 'h5ad'
    if lower.endswith('.h5'):return '10x_h5'
    if lower.endswith(('.mtx','.mtx.gz')):return '10x_mtx'
    if lower.endswith('.tar.gz')and GSM_RE.search(name):return 'nested_10x_tar_gz'
    if lower.endswith(('.csv.gz','.csv','.txt.gz'))and re.search(r'(?:count|[_\.-]mat(?:rix)?[_\.-])',lower):return 'dense_gene_by_cell_csv'
    return None


def priority(name):
    n=name.lower()
    if 'unfiltered'in n:return 0
    if 'filtered'in n:return 4
    if re.search(r'(^|[_.-])raw([_.-]|$)',n):return 1
    return 3


def same_axes(matrix,entries,study_files):
    name=matrix['name'];gsm=GSM_RE.search(name)
    pool=[e for e in entries if (gsm and gsm.group()in e['name'])or(not gsm and'GSM'not in e['name'])]
    stem=re.sub(r'(?:[_.-](?:matrix|counts?))?\.mtx(?:\.gz)?$','',name,flags=re.I)
    def choose(pattern):
        matches=[e for e in pool if re.search(pattern,e['name'],re.I)and not NON_RNA.search(e['name'])]
        exact=[e for e in matches if re.sub(r'[_.-](?:features|genes|barcodes)\.(?:tsv|txt)(?:\.gz)?$','',e['name'],flags=re.I)==stem]
        if exact:matches=exact
        if len(matches)>1:
            filtered='filtered'in name.lower()and'unfiltered'not in name.lower()
            same=[e for e in matches if ('filtered'in e['name'].lower()and'unfiltered'not in e['name'].lower())==filtered]
            if same:matches=same
        return matches[0]['resource']if len(matches)==1 else None
    features=choose(r'(?:features|genes|GeneNames|genes_rows)\.(?:tsv|csv|txt)(?:\.gz)?$')
    barcodes=choose(r'(?:barcodes|CellNames|cells_columns)\.(?:tsv|csv|txt)(?:\.gz)?$')
    if features is None:
        candidates=[p for p in study_files if re.search(r'(?:Common\.features|GeneNames|genes_rows)\.(?:tsv|csv)(?:\.gz)?$',p.name,re.I)]
        if len(candidates)==1:features=resource(candidates[0])
    if barcodes is None:
        candidates=[p for p in study_files if re.search(r'(?:CellNames|cells_columns)\.csv(?:\.gz)?$',p.name,re.I)]
        if len(candidates)==1:barcodes=resource(candidates[0])
    return features,barcodes


CELL_JOINS={
    'GSE144136':{'cell_axis':'CellNames.csv column x; fileorder','gene_axis':'GeneNames.csv column x; fileorder',
        'library_rule':'cell name: annotation.cluster_Diagnosis_library_DNAbarcode; split prefix before barcode and identify library token such as B3',
        'diagnosis_rule':'explicit Control/Depression token in cell names; preserve original token','donor_rule':'library token not assumed person without GEO mapping'},
    'GSE174367':{'metadata_filename_contains':'snRNA-seq_cell_meta','cell_join_key':'Barcode','library_candidate':'SampleID + capture suffix audit','donor_candidate':'SampleID','diagnosis_column':'Diagnosis','cell_type_column':'Cell.Type'},
    'GSE213982':{'cell_axis':'cells_columns.csv column x; fileorder','gene_axis':'genes_rows.csv column x; fileorder',
        'library_rule':'cell name first dot-separated token, e.g.F1; verify via GSM SOFT','donor_rule':'map F1 via GEO sample metadata; do not invent diagnosis from F-prefix'},
    'GSE214979':{'metadata_filename_contains':'cell_metadata','cell_join_key':'first column','library_rule':'metadata id + barcode GEM suffix; Sub.batch is batch, not automatically capture',
        'donor_column':'id','diagnosis_column':'Diagnosis','secondary_diagnosis_column':'Status','region_column':'structure','cell_type_column':'predicted.id'},
    'GSE222494':{'metadata_filename_contains':'metadata','cell_join_key':'first column','library_candidate':'orig.ident; audit capture sequencing context','donor_column':'Patient','diagnosis_column':'Diagnosis','cell_type_column':'Cluster.id'},
    'GSE259298':{'metadata_filename_contains':'snRNA_cell_meta','cell_join_key':'first column equals matrix barcode','library_candidate':'SampleID','donor_column':'Case','diagnosis_column':'DX','region_column':'Region','cell_type_column':'cell_type'},
    'GSE281069':{'metadata_filename_contains':'seurat_metadata','cell_join_key':'Barcode; requires explicit normalization of archive prefix and DNA suffix','library_candidate':'ProcessNumber + X10X_chip; audit pooled capture','donor_column':'donor_id','diagnosis_column':'donor_status','region_column':'Tissue','cell_type_column':'Fine_cluster'},
    'GSE288106':{'cell_axis':'Lashley_barcodes.tsv; fileorder','gene_axis':'Lashley_features.tsv; fileorder',
        'library_mapping':'contained in companion Seurat RDS; must recover before per-library Scrublet; plain barcodes not enough','metadata_unavailable_policy':'preserve readable RNA counts with unknown labels; capture grouping unresolved until RDS metadata recovered'},
    'GSE311334':{'metadata_filename_contains':'metadata_24149','cell_join_key':'first column','library_candidate':'cell ID prefix before DNA barcode; orig.ident audit','donor_candidate':'orig.ident; verify specimen-to-person via SOFT','diagnosis_column':'group','cell_type_column':'Cell_type'},
}


def build_study(folder,soft):
    study=folder.name;files=[p for p in sorted(folder.iterdir())if p.is_file()and not p.name.startswith('.')]
    entries=[];excluded=[];archives=[]
    for p in files:
        if p.name.endswith('.tar'):
            try:
                members=archive_resources(p);entries.extend(members)
                archives.append({'path':str(p),'members':len(members),'bytes':p.stat().st_size,'headers_only':True})
            except Exception as error:archives.append({'path':str(p),'error':str(error)})
        else:entries.append({'name':p.name,'bytes':p.stat().st_size,'resource':resource(p)})
    candidates=[]
    for e in entries:
        name=e['name'];fmt=matrix_format(name)
        if fmt is None:
            reason='non_RNA_ATAC_bulk_or_in_vitro_alternative'if NON_RNA.search(name)else'axis_metadata_reference_or_unsupported_alternative'
            excluded.append({'resource':e['resource'],'reason':reason,'name':name});continue
        e={**e,'format':fmt};match=GSM_RE.search(name);e['GSM']=match.group()if match else None;candidates.append(e)
    # Prefer called-cell matrices over the raw droplet version of the same GSM.
    selected=[]
    groups={}
    for e in candidates:
        # Combined direct filtered/unfiltered files are alternatives too.
        key=e['GSM']or re.sub(r'(?:unfiltered|filtered)','CELL_CALLING_VERSION',e['name'],flags=re.I)
        groups.setdefault(key,[]).append(e)
    for _,group in sorted(groups.items()):
        if len(group)>1:
            best=max(group,key=lambda e:(priority(e['name']),e['format']=='10x_h5'))
            selected.append(best)
            for e in group:
                if e is not best:excluded.append({'resource':e['resource'],'name':e['name'],'reason':'duplicate_uncalled_or_alternate_matrix_for_same_GSM','preferred':best['name']})
        else:selected.extend(group)
    libraries=[]
    metadata_files=[p for p in files if ('meta'in p.name.lower()or'renumber'in p.name.lower()or'numbering'in p.name.lower())and p.name.endswith(('.csv.gz','.csv','.txt','.tsv','.xlsx'))]
    table_profiles=[table_profile(p)for p in metadata_files if not p.name.endswith('.xlsx')]
    for e in selected:
        gsm=e['GSM'];sample=soft.get('samples',{}).get(gsm,{})if gsm else{}
        clinical=sample_fields(sample);fmt=e['format'];resources={'matrix':e['resource']};blocked=[]
        if fmt=='nested_10x_tar_gz':resources={'nested_archive':e['resource']}
        if fmt=='h5ad_gzip':resources['matrix']={**e['resource'],'decompress_gzip':True}
        if fmt=='10x_mtx':
            features,barcodes=same_axes(e,entries,files)
            if features:resources['features']=features
            else:blocked.append('gene_axis_resource_missing_or_ambiguous')
            if barcodes:resources['barcodes']=barcodes
            else:blocked.append('cell_axis_resource_missing_or_ambiguous')
            if 'GeneBarcodeMatrix_Annotated'in e['name']or'combined_counts_matrix'in e['name']:fmt='mtx_with_table_axes'
        if clinical['organism']and set(clinical['organism'])!={'Homo sapiens'}:
            blocked.append('nonhuman_or_mixed_species_GSM')
        text=' '.join(sample.get('Sample_title',[])+sample.get('Sample_source_name_ch1',[])).lower()
        if 'bulk'in text:blocked.append('explicit_bulk_GEO_sample')
        if any(x in text for x in ['fibroblast','ipsc-derived','cell line'])and 'brain'not in text:blocked.append('nonbrain_or_in_vitro_GEO_sample')
        joins=CELL_JOINS.get(study,{}).copy()
        lib_id=gsm or re.sub(r'[^A-Za-z0-9_.-]+','_',e['name'].removesuffix('.gz'))
        library={'source_id':study,'library_id':lib_id,'GSM':gsm,'matrix_name':e['name'],'format':fmt,
            'resources':resources,'metadata_resources':[resource(p)for p in metadata_files],
            'clinical_metadata':clinical,'cell_metadata_join':joins,
            'library_scope':'GEO_sample_matrix; donor unknown unless explicitly linked'if gsm else'combined_matrix_requires_cell_to_capture_mapping',
            'feature_type_filter':'Gene Expression only; exclude Peaks/ATAC features',
            'count_values_verified':False,'counts_need_nonnegative_integer_verification':True,
            'status':'blocked'if blocked else'ready_for_reader_and_QC'if gsm else'needs_cell_library_mapping',
            'blocked_reasons':blocked,'label_known':clinical['label_known'],'donor_known':clinical['donor_known'],
            'train_eligible':bool(clinical['label_known']and clinical['donor_known']and not blocked),
            'missing_labels_exclude_from_master':False}
        if 'cellbender'in e['name'].lower():library['count_semantics']='author_cellbender_corrected_called_cells; raw_uncalled_countalternative recorded separately'
        if study=='GSE213982':
            library['version_selection']={'keep_cell_regex':r'^F[0-9]+\.',
                'exclude_cell_regex':r'^M[0-9]+(?:_2)?\.',
                'retained_cohort':'Maitra female F1-F38 cells',
                'excluded_cohort':'male M1-M34 reprocessing of Nagy GSE144136',
                'preferred_male_source':'GSE144136',
                'evidence':'58,925 same subject-number plus DNA barcode matches across33sharedmale subjecttokens; retain one whole processing version',
                'policy_scope':'exact row metadata filter only; no new count manipulation'}
        if not gsm and fmt in ['h5ad','h5ad_gzip']:library['library_scope']='read H5AD obs and select raw/count matrix after explicit verification'
        libraries.append(library)
    return {'accession':study,'source_folder':str(folder),'metadata_status':soft.get('status'),
        'SOFT_provenance':soft.get('provenance',{'url':soft.get('url'),'errors':soft.get('errors',[])}),
        'series_metadata':soft.get('series',{}),'GEO_samples':soft.get('samples',{}),
        'archives':archives,'libraries':libraries,'alternatives_and_exclusions':excluded,
        'local_cell_metadata_table_profiles':table_profiles,
        'counts_available':bool(libraries),'clinical_labels_missing_do_not_exclude_master':True,
        'blocked_reasons':[]if libraries else['no_supported_RNA_count_matrix_identified'],
        'status':'expanded'if libraries else'blocked','expression_values_read':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root',type=Path,default=RAW)
    parser.add_argument('--output',type=Path,default=DATA/'manifests/geo_sources_20261126.json')
    parser.add_argument('--fetch-metadata',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    folders=[p for p in sorted(args.raw_root.iterdir())if p.is_dir()and re.fullmatch(r'GSE\d+',p.name)]
    metadata={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)as pool:
        jobs={pool.submit(fetch_soft,p.name,args.fetch_metadata):p.name for p in folders}
        for job in concurrent.futures.as_completed(jobs):
            accession=jobs[job]
            try:metadata[accession]=job.result()
            except Exception as error:metadata[accession]={'status':'error','error':str(error),'samples':{}}
            print(json.dumps({'GSE':accession,'metadata':metadata[accession]['status']}),flush=True)
    studies=[]
    for p in folders:
        studies.append(build_study(p,metadata[p.name]))
        print(json.dumps({'GSE':p.name,'libraries':len(studies[-1]['libraries']),'status':studies[-1]['status']}),flush=True)
    result={'schema_version':1,'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'raw_root':str(args.raw_root),'source_files_modified':False,'count_expression_values_read':False,
        'uniform_QC_done_by_this_script':False,'metadata_only_expansion_not_completed_integration':True,
        'policy':{'keep_unknown_clinical_labels_in_master':True,'unknown_labels_train_eligible':False,
            'GSM_never_assumed_person':True,'prefer_called_cell_matrix_over_uncalled_alternative':True,
            'only_Gene_Expression_features_from_multiome':True,'all_human_brain_regions':True},
        'study_count':len(studies),'studies':studies}
    atomic_json(args.output,result)
    print(json.dumps({'manifest':str(args.output),'studies':len(studies),
        'libraries':sum(len(s['libraries'])for s in studies),'metadata_available':sum(s['metadata_status']=='available'for s in studies)}),flush=True)


if __name__=='__main__':main()
