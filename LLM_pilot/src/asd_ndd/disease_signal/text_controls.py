"""Prepare auditable redactions; never substitute a different text embedding model."""
import hashlib
import json
import os
import re
from .common import ROOT,folder,save_table,write_json
import pandas as pd


def audit(cfg,run):
    shared=run/'shared/text_controls';shared.mkdir(parents=True,exist_ok=True)
    source=ROOT/'LLM_pilot/assets/GenePT/official/NCBI_summary_of_genes.json'
    texts=json.loads(source.read_text())
    pattern=re.compile(r'\b(?:autism(?:\s+spectrum\s+disorders?)?|autistic|ASD|dup15q|15q\s+duplication(?:\s+syndrome)?)\b',re.IGNORECASE)
    redacted={};rows=[]
    for gene,text in texts.items():
        cleaned,n=pattern.subn('',text)
        redacted[gene]=cleaned
        if n:rows.append(dict(gene=gene,mentions_removed=n,characters_before=len(text),characters_after=len(cleaned)))
    (shared/'genept_disease_terms_removed.json').write_text(json.dumps(redacted,ensure_ascii=False))
    save_table(pd.DataFrame(rows),shared/'redaction_audit.tsv')
    write_json(shared/'redaction_rules.json',dict(regex=pattern.pattern,source=str(source),
               source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),genes=len(texts),changed_genes=len(rows),
               redaction_scope='explicit terms only; indirect disease knowledge and pretraining are not removed'))
    notebook=ROOT/'LLM_pilot/models/scELMo/Get outputs from LLMs/query_35.ipynb'
    write_json(shared/'scelmo_recipe_audit.json',dict(example_notebook=str(notebook),
               example_notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
               example_text_generator='gpt-3.5-turbo-1106',example_embedding_model='text-embedding-ada-002',
               example_description_file='ensem_describe.pickle',example_vector_file='ensem_emb_35.pickle',
               actual_vector_asset='ensem_emb_gpt3.5all_new.pickle',
               exact_description_and_asset_identity_verified=False,
               note='Author example recipe is available, but its named output differs from the downloaded asset; no descriptions or vectors were regenerated.'))
    for dataset in cfg['datasets']:
        for model in ['genept','scelmo']:
            dest=folder(run,dataset,model)/'text_ablation/disease_terms_removed'
            dest.mkdir(parents=True,exist_ok=True)
            reason=('Original NCBI descriptions and redactions prepared, but no configured original-model embedding credential/backend; full and redacted vectors were not regenerated.'
                    if model=='genept' else 'Current official asset manifest contains vectors only; original GPT-generated descriptions and exact embedding-generation recipe are not verified.')
            write_json(dest/'status.json',dict(status='unavailable',reason=reason,paid_api_calls=0,
                       credential_detected=bool(os.environ.get('OPENAI_API_KEY')) if model=='genept' else None,
                       different_embedding_model_substituted=False,reference_and_axis_recomputed=False,
                       resume_requirement='Provide reproducible full and redacted vector assets from the same embedding model; rerun reference and axes consistently.'))
    write_json(shared/'status.json',dict(status='unavailable_for_model_evaluation',genept_redactions_prepared=True,
               affected_genes=len(rows),paid_api_calls=0,not_claimed_as_completed_ablation=True))
