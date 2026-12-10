"""Exact author/GEO capture and clinical joins for two native RNA H5ADs.

GSE254205's official LDAM notebook computes Scrublet separately for obs.sample.
GSE254569's sN_PFC_RNA GEO records describe each independent 10x preparation;
lib_batch is never substituted for a capture, and numeric disease flags are
never substituted for the author's diagnostic Classification.
"""
from __future__ import annotations

import re
import numpy as np


def _single(sample, key):
    values=sample.get('characteristics',{}).get(key,[])
    values=list(dict.fromkeys(str(v).strip() for v in values if str(v).strip()))
    if len(values)!=1:raise ValueError(f'GEO sample requires one unambiguous {key}')
    return values[0]


def enrich_h5ad_source(library, raw_obs, study):
    """Add explicit source fields without changing counts/order/original fields."""
    sid=library['source_id'];result=raw_obs.copy()
    fields={name:np.full(len(result),'',dtype=object) for name in
        ['capture_library','donor_id','diagnosis','region','sex','cell_type']}
    samples=study.get('GEO_samples',{})
    if sid=='GSE254569':
        if 'Donor' not in result or 'Classification' not in result:
            raise ValueError('GSE254569 requires author Donor and Classification columns')
        mapping={}
        for gsm,sample in samples.items():
            title=sample.get('Sample_title',[''])[0];match=re.fullmatch(r'(s\d+)_PFC_RNA',title)
            if not match:continue
            donor=match.group(1)
            if donor in mapping:raise ValueError('GSE254569 donor has ambiguous GEO preparation mapping')
            mapping[donor]=(gsm,sample)
        original=result['Donor'].astype(object).map(str)
        for donor in original.unique():
            if donor not in mapping:raise ValueError(f'GSE254569 author donor lacks exact GEO preparation: {donor}')
            gsm,sample=mapping[donor];mask=original.eq(donor).to_numpy()
            diagnosis=_single(sample,'classification')
            if set(result.loc[mask,'Classification'].astype(str))!={diagnosis}:
                raise ValueError('GSE254569 author and GEO clinical classifications disagree')
            fields['capture_library'][mask]=gsm;fields['donor_id'][mask]=donor
            fields['diagnosis'][mask]=diagnosis;fields['region'][mask]='Orbitofrontal cortex'
            fields['sex'][mask]=_single(sample,'sex')
        annotation='celltypes_final' if 'celltypes_final' in result else 'major_celltypes' if 'major_celltypes' in result else None
        if annotation:fields['cell_type']=result[annotation].astype(object).fillna('').astype(str).to_numpy()
        resolution='author_Donor_exact_GEO_sN_PFC_RNA_10x_preparation'
    elif sid=='GSE254205':
        if 'sample' not in result or 'type' not in result:
            raise ValueError('GSE254205 requires author sample and type columns')
        mapping={}
        for gsm,sample in samples.items():
            title=sample.get('Sample_title',[''])[0]
            match=re.fullmatch(r'Sample (\d{2})-(\d{2})-L\d{3} \[snRNA-seq\]',title)
            if match:mapping.setdefault(''.join(match.groups()),[]).append((gsm,sample))
        original=result['sample'].astype(object).map(str)
        for capture in original.unique():
            if capture not in mapping:raise ValueError(f'GSE254205 sample lacks exact GEO library identity: {capture}')
            records=mapping[capture];mask=original.eq(capture).to_numpy()
            diagnoses={_single(sample,'disease status')for _,sample in records}
            sexes={_single(sample,'sex')for _,sample in records}
            treatments={_single(sample,'treatment')for _,sample in records}
            if len(diagnoses)!=1 or len(sexes)!=1 or len(treatments)!=1:
                raise ValueError('GSE254205 sequencing records disagree on clinical specimen identity')
            if set(result.loc[mask,'type'].astype(str))!=treatments:
                raise ValueError('GSE254205 original type and GEO treatment disagree')
            diagnosis=next(iter(diagnoses))
            if diagnosis not in {'AD','Healthy'}:raise ValueError('unrecognized GSE254205 clinical group')
            fields['capture_library'][mask]='LDAM_sample_'+capture
            fields['donor_id'][mask]=capture;fields['diagnosis'][mask]='Control'if diagnosis=='Healthy'else'AD'
            fields['region'][mask]='Frontal cortex';fields['sex'][mask]=next(iter(sexes))
        resolution='author_LDAM_per_sample_Scrublet_10x_preparation'
    else:raise ValueError('unsupported exact H5AD metadata adapter')
    for name,values in fields.items():
        if name in result and not np.array_equal(result[name].fillna('').astype(str).to_numpy(),values):
            raise ValueError(f'refusing to overwrite original column {name}')
        result[name]=values
    result['_verified_capture_resolution']=resolution
    return result
