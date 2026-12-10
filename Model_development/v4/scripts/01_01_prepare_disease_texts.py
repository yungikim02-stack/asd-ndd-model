#!/usr/bin/env python3
"""Prepare source-grounded disease text views without reading patient data.

The English texts below are short, source-grounded synthesized paraphrases, not
verbatim quotations or independently observed training subjects.
Every statement keeps its source and biological scope. This script never loads
BioBERT, opens a patient H5AD, initializes CUDA or fits a model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'assets/disease_text_views_20261202'
LEGACY_NODES = ROOT.parent / 'v1/assets/disease_prior_20261201/disease_nodes.tsv'
VIEWS = ('definition', 'molecular', 'cellular', 'phenotype')
CLASSES = ('ASD', 'Dup15q')
RETRIEVAL_DATE = '2026-12-02'
SOURCES = {
    'nimh': dict(url='https://www.nimh.nih.gov/health/topics/autism-spectrum-disorders-asd',
        title='Autism Spectrum Disorder — NIMH health topic', date=RETRIEVAL_DATE,
        date_type='retrieved; publication date not asserted', terms=['developmental', 'communication']),
    'nimh_publication': dict(url='https://www.nimh.nih.gov/health/publications/autism-spectrum-disorder',
        title='Autism Spectrum Disorder — NIMH brochure', date=RETRIEVAL_DATE,
        date_type='retrieved; publication date not asserted', terms=['sensory', 'repetitive']),
    'medline': dict(url='https://medlineplus.gov/genetics/condition/15q11-q13-duplication-syndrome/',
        title='15q11-q13 duplication syndrome — MedlinePlus Genetics', date=RETRIEVAL_DATE,
        date_type='retrieved; publication date not asserted', terms=['isodicentric', 'imprinting']),
    'genereviews': dict(url='https://www.ncbi.nlm.nih.gov/sites/books/NBK367946/',
        title='Maternal 15q Duplication Syndrome — GeneReviews', date='2021',
        date_type='displayed update year', terms=['UBE3A', 'GABRB3']),
    'chd8': dict(url='https://pmc.ncbi.nlm.nih.gov/articles/PMC10577079/',
        title='Heterozygous deletion of the autism-associated gene CHD8 impairs synaptic function through widespread changes in gene expression and chromatin compaction',
        date='2023', date_type='publication year', pmid='37802044', pmcid='PMC10577079',
        terms=['CHD8', 'synaptic']),
    'satterstrom': dict(url='https://pmc.ncbi.nlm.nih.gov/articles/PMC7250485/',
        title='Large-Scale Exome Sequencing Study Implicates Both Developmental and Functional Changes in the Neurobiology of Autism',
        date='2020', date_type='publication year', pmid='31981491', pmcid='PMC7250485',
        terms=['102', 'neuronal communication']),
    'schafer': dict(url='https://pmc.ncbi.nlm.nih.gov/articles/PMC6402576/',
        title='Pathological priming causes developmental gene network heterochronicity in autism patient-derived neurons',
        date='2019', date_type='publication year', pmid='30617258', pmcid='PMC6402576',
        terms=['chromatin accessibility', 'macrocephaly']),
    'shank3': dict(url='https://pmc.ncbi.nlm.nih.gov/articles/PMC8349370/',
        title='Defective AMPA-mediated synaptic transmission and morphology in human neurons with hemizygous SHANK3 deletion engrafted in mouse prefrontal cortex',
        date='2021', date_type='publication year', pmcid='PMC8349370',
        terms=['SHANK3', 'AMPA']),
    'dupfink': dict(url='https://pmc.ncbi.nlm.nih.gov/articles/PMC8571044/',
        title='Hyperexcitable phenotypes in iPSC-derived neurons from patients with 15q11-q13 duplication syndrome, a genetic form of autism',
        date='2021', date_type='publication year', pmcid='PMC8571044',
        terms=['KCNQ2', 'homeostatic']),
    'dupcorrect': dict(url='https://pmc.ncbi.nlm.nih.gov/articles/PMC10147551/',
        title='The role of UBE3A in the autism and epilepsy-related Dup15q syndrome using patient-derived, CRISPR-corrected neurons',
        date='2023', date_type='publication year', pmid='36898382', pmcid='PMC10147551',
        terms=['isogenic', 'antisense']),
}

# class, view, source, evidence status, subtype/model scope, source-grounded text.
TEXTS = [
    ('ASD', 'definition', 'nimh_publication', 'curated_clinical_definition', 'broad clinical category; not a single molecular subtype',
     'This neurodevelopmental condition affects social communication and behavior, with differences in reciprocal interaction and restricted or repetitive patterns of interests and activities.'),
    ('ASD', 'definition', 'nimh', 'curated_clinical_definition', 'broad clinical category; heterogeneous presentation',
     'The condition spans a spectrum of traits, support needs, strengths, and challenges that vary substantially across affected people and across developmental stages.'),
    ('ASD', 'definition', 'nimh', 'curated_clinical_definition', 'early developmental onset; diagnosis may occur later',
     'Features generally appear during early development, often in the first two years of life, although clinical recognition and diagnosis can occur later.'),
    ('ASD', 'definition', 'nimh_publication', 'curated_clinical_definition', 'broad clinical category; variable daily functioning',
     'The defining clinical pattern combines social communication differences with repetitive behavior or restricted interests, with variable effects on learning, relationships, and daily functioning.'),
    ('ASD', 'molecular', 'satterstrom', 'human_genetic_association', 'risk-gene association; not a universal molecular cause',
     'Human genetic association studies implicate regulation of gene expression and neuronal communication, supporting multiple biological routes rather than one universal molecular cause across affected individuals.'),
    ('ASD', 'molecular', 'chd8', 'experimental_human_cell_model', 'CHD8 haploinsufficiency in engineered human cortical neurons; not all patients',
     'In CHD8-haploinsufficient human cortical neurons, altered chromatin compaction and broad transcriptional changes link reduced remodeler dosage to impaired synaptic function in this genetic model.'),
    ('ASD', 'molecular', 'schafer', 'experimental_human_cell_model', 'macrocephalic patient-derived cellular subgroup; not all patients',
     'In a macrocephalic patient-derived subset, altered chromatin accessibility in neural stem cells precedes accelerated developmental transcriptional programs, supporting an early regulatory-network priming mechanism.'),
    ('ASD', 'molecular', 'shank3', 'experimental_human_cell_model', 'SHANK3 deletion in human cortical neurons engrafted in mouse cortex; not all patients',
     'SHANK3 encodes an excitatory postsynaptic scaffold; experimentally reducing its dosage disrupts AMPA-mediated synaptic transmission, linking a molecular synapse organizer to a specific genetic model.'),
    ('ASD', 'cellular', 'chd8', 'experimental_human_cell_model', 'CHD8 haploinsufficiency; isogenic human cortical neurons',
     'CHD8-haploinsufficient human neurons show reduced spontaneous firing and excitatory synaptic activity relative to isogenic controls, describing a cellular phenotype restricted to this experimental genotype.'),
    ('ASD', 'cellular', 'schafer', 'experimental_human_cell_model', 'macrocephalic patient-derived neural stem-cell subgroup',
     'Patient-derived neural stem cells from a macrocephalic subgroup exhibit altered developmental timing and accelerated morphological growth during cortical neuron differentiation; this finding is subgroup-specific.'),
    ('ASD', 'cellular', 'shank3', 'experimental_human_cell_model', 'SHANK3 deletion; human cortical neurons engrafted in mouse cortex',
     'Human cortical neurons with one deleted SHANK3 copy display impaired AMPA-mediated excitatory synaptic transmission after engraftment in mouse cortex, with deficits across developmental stages.'),
    ('ASD', 'cellular', 'shank3', 'experimental_human_cell_model', 'SHANK3 deletion; experimental neuronal morphology',
     'Reducing SHANK3 dosage in human neuronal models produces abnormal dendritic morphology and synaptic maturation, indicating altered cellular connectivity rather than a universal feature of every clinical case.'),
    ('ASD', 'phenotype', 'nimh_publication', 'curated_clinical_phenotype', 'clinical features vary among individuals',
     'Clinical features may include difficulty with back-and-forth conversation, sharing interests or emotions, and interpreting social communication, with presentation varying across individuals and developmental levels.'),
    ('ASD', 'phenotype', 'nimh_publication', 'curated_clinical_phenotype', 'clinical examples; not required in every individual',
     'Repetitive movements or speech, difficulty with transitions, distress about changes, and unusually focused interests can contribute to the observed behavioral presentation of the condition.'),
    ('ASD', 'phenotype', 'nimh_publication', 'curated_clinical_phenotype', 'sensory and associated features vary among individuals',
     'Sensitivity or reduced sensitivity to sensory input may accompany the core behavioral features; language, learning, sleep, and attention profiles can differ substantially among affected individuals.'),
    ('ASD', 'phenotype', 'nimh', 'curated_clinical_phenotype', 'heterogeneous health and service needs',
     'Health care and service needs vary widely across affected individuals, alongside differences in intellectual abilities, communication, and other physical or mental health conditions.'),
    ('Dup15q', 'definition', 'medline', 'curated_clinical_definition', 'maternal-origin clinical form described by the source; cohort parent-of-origin not inferred',
     'This genomic developmental disorder results from extra dosage of a chromosome fifteen region and has variable neurobehavioral manifestations, developmental impairment, and frequently associated seizures.'),
    ('Dup15q', 'definition', 'medline', 'curated_clinical_definition', 'interstitial and isodicentric forms; variable severity',
     'Two common genomic configurations are interstitial duplication within a chromosome and an additional isodicentric chromosome, producing different copy numbers and often different clinical severity.'),
    ('Dup15q', 'definition', 'medline', 'curated_clinical_definition', 'maternal-origin form; parent-of-origin in target donors not established here',
     'For the maternal-origin form, the duplicated interval contains genes regulated by parental origin, making genomic imprinting important to the characteristic developmental and behavioral presentation.'),
    ('Dup15q', 'definition', 'medline', 'curated_clinical_definition', 'broad chromosomal category; subtype must remain explicit',
     'Clinical presentation is heterogeneous within this chromosomal condition; developmental, motor, communication, and seizure features should be interpreted together with the particular copy-number configuration and parental origin.'),
    ('Dup15q', 'molecular', 'genereviews', 'curated_molecular_mechanism', 'maternal-origin duplication; expression depends on neuronal maturation and imprinting',
     'For maternal-origin duplications, neuronal imprinting favors expression of the maternal UBE3A allele, so additional maternal copies can increase its dosage in brain neurons.'),
    ('Dup15q', 'molecular', 'genereviews', 'supported_molecular_hypothesis', 'GABA receptor dosage contribution is implicated, not a complete established mechanism',
     'Duplicated GABRB3, GABRA5, and GABRG3 encode GABA receptor subunits; altered dosage is implicated in seizure susceptibility, with contributions depending on genetic and cellular context.'),
    ('Dup15q', 'molecular', 'dupcorrect', 'experimental_human_cell_model', 'patient-derived maternal idic(15) neurons; other duplicated genes may contribute',
     'In patient-derived neurons, correcting the extra maternal segment and normalizing excess UBE3A help identify dosage-dependent phenotypes, while incomplete reproduction by UBE3A alone implicates additional genes.'),
    ('Dup15q', 'molecular', 'dupfink', 'experimental_human_cell_model', 'patient-derived cultured neurons; not established for all clinical cases',
     'Patient-derived neuronal experiments implicate disrupted KCNQ2 channel function and altered excitatory-inhibitory transmission as contributors to hyperexcitability; these mechanisms are supported in cellular models.'),
    ('Dup15q', 'cellular', 'dupfink', 'experimental_human_cell_model', 'patient-derived cultured neurons; maternal duplicated interval',
     'Patient-derived neurons with the duplicated region show increased excitatory synaptic event frequency and amplitude, providing an experimental correlate of altered network excitability in cultured cells.'),
    ('Dup15q', 'cellular', 'dupfink', 'experimental_human_cell_model', 'patient-derived cultured neurons; synaptic scaling protocol',
     'Cultured patient-derived neurons display reduced inhibitory synaptic event frequency and impaired synaptic scaling after increased network activity, indicating altered homeostatic control in the tested models.'),
    ('Dup15q', 'cellular', 'dupcorrect', 'experimental_human_cell_model', 'patient-derived maternal idic(15) line and its CRISPR-corrected isogenic control',
     'Comparisons with a CRISPR-corrected isogenic neuronal line identify increased spontaneous action-potential firing and excitatory synaptic transmission associated with the duplicated segment in that model.'),
    ('Dup15q', 'cellular', 'dupcorrect', 'experimental_human_cell_model', 'UBE3A antisense normalization in cultured neurons; phenotype and treatment timing matter',
     'Normalizing excess UBE3A in patient-derived neurons prevented many hyperexcitability phenotypes, while effects on synaptic abnormalities depended on the phenotype and timing of treatment.'),
    ('Dup15q', 'phenotype', 'medline', 'curated_clinical_phenotype', 'clinical features vary with genomic configuration',
     'Low muscle tone can contribute to delayed sitting and walking, an uncoordinated gait, and feeding difficulties related to reduced strength of facial and swallowing muscles.'),
    ('Dup15q', 'phenotype', 'medline', 'curated_clinical_phenotype', 'variable developmental impairment; not every individual has absent speech',
     'Intellectual and language development can be substantially affected, with abilities ranging widely across individuals and some developing little functional speech during childhood or later life.'),
    ('Dup15q', 'phenotype', 'genereviews', 'curated_clinical_phenotype', 'maternal-origin clinical form; seizure burden is heterogeneous',
     'Epilepsy may include infantile spasms and other seizure types, while developmental progress, motor skills, and adaptive abilities require assessment in the individual clinical context.'),
    ('Dup15q', 'phenotype', 'genereviews', 'curated_clinical_phenotype', 'maternal-origin form; presentation varies among subtypes and individuals',
     'Social communication difficulties and repetitive behaviors can accompany developmental impairment, while hypotonia and seizures contribute additional clinical features; presentation varies with the maternal duplication subtype.'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_tsv(path, rows):
    handle = io.StringIO(newline='')
    writer = csv.DictWriter(handle, list(rows[0]), delimiter='\t', lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    Path(path).write_text(handle.getvalue())


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__(); self.skip = 0; self.parts = []
    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'): self.skip += 1
    def handle_endtag(self, tag):
        if tag in ('script', 'style') and self.skip: self.skip -= 1
    def handle_data(self, value):
        if not self.skip: self.parts.append(value)


def readable(raw, content_type):
    value = raw.decode('utf-8', errors='replace')
    if 'xml' in content_type or value.lstrip().startswith('<?xml'):
        try: return re.sub(r'\s+', ' ', ' '.join(ET.fromstring(value).itertext())).strip()
        except ET.ParseError: pass
    parser = VisibleText(); parser.feed(value)
    return re.sub(r'\s+', ' ', html.unescape(' '.join(parser.parts))).strip()


def source_record(output, source_id, previous):
    source = SOURCES[source_id]
    folder = output / 'sources'; folder.mkdir(parents=True, exist_ok=True)
    record = previous.get(source_id, {})
    raw_path = folder / f'{source_id}.raw'
    if raw_path.exists() and record.get('sha256') == sha(raw_path):
        raw = raw_path.read_bytes()
    else:
        urls = [source['url']]
        if source.get('pmcid'):
            pid = source['pmcid']
            urls += [f'https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_xml/{pid}/unicode',
                     f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pid}/fullTextXML']
        errors = []
        for url in urls:
            try:
                request = urllib.request.Request(url, headers={'User-Agent': 'ASD-NDD-v4-source-audit/1.0'})
                with urllib.request.urlopen(request, timeout=25) as response:
                    raw = response.read(); content_type = response.headers.get('Content-Type', '')
                    final_url = response.geturl()
                text = readable(raw, content_type)
                if len(text) < 1000 or not all(term.lower() in text.lower() for term in source['terms']):
                    raise ValueError('response lacks required source content; may be an access challenge')
                raw_path.write_bytes(raw)
                record = dict(url=url, final_url=final_url, content_type=content_type,
                    bytes=len(raw), sha256=sha(raw_path), raw_file=str(raw_path.relative_to(output)),
                    retrieved_utc=datetime.now(timezone.utc).isoformat(), failed_retrieval_attempts=errors)
                break
            except Exception as error:
                errors.append({'url': url, 'error': f'{type(error).__name__}: {error}'})
        else:
            raise RuntimeError(f'Cannot verify required source {source_id}: {errors}')
    text = readable(raw, record.get('content_type', ''))
    if not all(term.lower() in text.lower() for term in source['terms']):
        raise ValueError(f'Archived source lacks required support terms: {source_id}')
    text_path = folder / f'{source_id}.txt'; text_path.write_text(text + '\n')
    return {**source, **record, 'source_url': source['url'], 'text_file': str(text_path.relative_to(output)),
            'text_sha256': sha(text_path), 'support_terms_verified': source['terms']}


def prepare(output=DEFAULT_OUTPUT):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    previous_path = output / 'retrieval.json'
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    # This legacy table is an external-knowledge table only; no patient data are opened.
    with LEGACY_NODES.open() as handle:
        legacy = {row['class_label']: row for row in csv.DictReader(handle, delimiter='\t') if row['class_label'] in CLASSES}
    if set(legacy) != set(CLASSES): raise ValueError('Original v3 disease identities are missing')
    sources = {key: source_record(output, key, previous) for key in sorted({r[2] for r in TEXTS})}
    atomic_json(output / 'retrieval.json', {**previous, **{key: {k: v for k, v in record.items()
        if k not in ('terms', 'support_terms_verified')} for key, record in sources.items()}})
    rows = []; counts = Counter()
    for label, view, source_id, status, scope, text in TEXTS:
        counts[(label, view)] += 1; source = sources[source_id]; node = legacy[label]
        if re.search(r'\b(?:autism|autistic|ASD|Dup15q|15q11q13 microduplication syndrome|15q11-q13 duplication syndrome)\b', text, re.I):
            raise ValueError('A disease name/abbreviation leaked into an attribute text')
        words = len(text.split())
        if not 20 <= words <= 35: raise ValueError(f'Out-of-budget view ({words} words): {label}/{view}')
        rows.append(dict(snippet_id=f'{label}_{view}_{counts[(label, view)]:02d}',
            disease_id=node['disease_id'], class_label=label, canonical_name=node['name'], view=view,
            text=text, evidence_status=status, subtype_scope=scope, source_id=source_id,
            source_url=source['source_url'], source_date=source['date'], source_date_type=source['date_type'],
            word_count=words, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            raw_source_sha256=source['sha256']))
    if counts != Counter({(label, view): 4 for label in CLASSES for view in VIEWS}):
        raise ValueError('Need exactly four snippets in every disease/view cell')
    write_tsv(output / 'views.tsv', rows)
    atomic_json(output / 'views.json', rows)
    nodes = [dict(class_index=i + 1, class_label=label, disease_id=legacy[label]['disease_id'],
        name=legacy[label]['name'], source_url=legacy[label]['source_url']) for i, label in enumerate(CLASSES)]
    write_tsv(output / 'disease_nodes.tsv', nodes)
    old = [dict(class_index=i + 1, class_label=label, disease_id=legacy[label]['disease_id'],
        name=legacy[label]['name'], description=legacy[label]['description'],
        encoded_text=f"{legacy[label]['name']}. {legacy[label]['description']}".strip(),
        source_url=legacy[label]['source_url']) for i, label in enumerate(CLASSES)]
    write_tsv(output / 'legacy_v3.tsv', old)
    atomic_json(output / 'sources.json', sources)
    filenames = ['views.tsv', 'views.json', 'disease_nodes.tsv', 'legacy_v3.tsv', 'sources.json']
    result = dict(schema_version=1, complete=True, created_utc=datetime.now(timezone.utc).isoformat(),
        preparation_script_sha256=sha(__file__), diseases=list(CLASSES), views=list(VIEWS),
        snippets_per_disease_view=4, total_snippets=len(rows), word_budget=[20,35],
        disease_name_masking='canonical names and common aliases absent from modern attribute inputs; names retained as anchors/metadata; legacy_v3 intentionally preserves exact old text',
        text_origin='agent-synthesized source-grounded English paraphrases; source partitioning is not independent clinical replication',
        cohort_data_used=False, patient_labels_used=False, patient_expression_or_DEG_used=False,
        subtype_policy='Statements restricted to a genetic subtype or cellular model remain qualified in text and subtype_scope; no universal mechanism is asserted.',
        missing_information_policy='No fabricated content; every retained statement has a retrieved source and explicit scope.',
        gene_name_policy='Mechanism texts may legitimately contain gene symbols; this is node-text biological content and must be distinguished from isolated graph-edge ablations.',
        definition_phenotype_overlap='Clinical definitions naturally include symptoms; views are not claimed to be statistically or semantically independent.',
        legacy_source=dict(path=str(LEGACY_NODES), sha256=sha(LEGACY_NODES)),
        per_group_counts={f'{label}/{view}': counts[(label,view)] for label in CLASSES for view in VIEWS},
        sources={key:dict(source_url=value['source_url'], archive_url=value['url'], raw_file=value['raw_file'],
            raw_sha256=value['sha256'], text_file=value['text_file'], text_sha256=value['text_sha256'],
            retrieved_utc=value['retrieved_utc']) for key,value in sources.items()},
        outputs={name:dict(sha256=sha(output/name),bytes=(output/name).stat().st_size) for name in filenames})
    atomic_json(output / 'manifest.json', result)
    return result


def verify(output=DEFAULT_OUTPUT):
    output = Path(output).resolve(); value = json.loads((output/'manifest.json').read_text())
    if not value.get('complete') or value['total_snippets'] != 32: raise ValueError('Incomplete text assets')
    for name, record in value['outputs'].items():
        if sha(output/name) != record['sha256']: raise ValueError(f'Asset bytes changed: {name}')
    for key, record in value['sources'].items():
        if sha(output/record['raw_file']) != record['raw_sha256'] or sha(output/record['text_file']) != record['text_sha256']:
            raise ValueError(f'Source archive bytes changed: {key}')
    rows = json.loads((output/'views.json').read_text())
    if Counter((row['class_label'],row['view']) for row in rows) != Counter({(c,v):4 for c in CLASSES for v in VIEWS}):
        raise ValueError('Unbalanced modern text views')
    return dict(complete=True, snippets=len(rows), sources=len(value['sources']), patient_data_opened=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--verify-only', action='store_true', help='Hash/shape/schema audit only; no network or output writes')
    args = parser.parse_args()
    value = verify(args.output) if args.verify_only else prepare(args.output)
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
