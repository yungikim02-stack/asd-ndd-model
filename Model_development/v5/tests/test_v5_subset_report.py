"""Statistical estimands and held-out geometry for the reduced-cohort report."""
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('subset_report_test_module',
    ROOT/'scripts/03_02_compare_v4_subset.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


@pytest.fixture
def probabilities():
    y = np.repeat(np.arange(3), [4, 3, 2])
    rng = np.random.default_rng(17)
    a, b = rng.uniform(.02, 1., (3, len(y), 3)), rng.uniform(.02, 1., (3, len(y), 3))
    a /= a.sum(2, keepdims=True)
    b /= b.sum(2, keepdims=True)
    return y, a, b


def test_bootstrap_estimand_matches_explicit_resampled_metrics(probabilities):
    y, a, _ = probabilities
    counts = report.base.stratified_bootstrap_counts(y, 199, 181)
    actual = report.metric_arrays(a, y, counts)
    for i in (0, 15, 198):
        rows = np.repeat(np.arange(len(y)), counts[i])
        truth = y[rows]
        metrics = []
        for p in a:
            scores = p[rows]
            guess = scores.argmax(1)
            metrics.append({'auroc_ovr_macro': np.mean([roc_auc_score(truth == c, scores[:, c]) for c in range(3)]),
                'balanced_accuracy': balanced_accuracy_score(truth, guess),
                'macro_f1': f1_score(truth, guess, labels=range(3), average='macro', zero_division=0),
                'control_recall': np.mean(guess[truth == 0] == 0), 'accuracy': np.mean(guess == truth)})
        for key in report.METRICS:
            assert actual[key][i] == pytest.approx(np.mean([x[key] for x in metrics]), abs=1e-12)


def test_intervals_point_is_seed_mean_not_ensemble(probabilities):
    y, a, b = probabilities
    counts = report.base.stratified_bootstrap_counts(y, 199, 52)
    intervals = report.paired_intervals(a, b, y, counts).set_index('metric')
    expected = np.mean([report.base.classification_metrics(y, p)['auroc_ovr_macro'] for p in a]) - np.mean([
        report.base.classification_metrics(y, p)['auroc_ovr_macro'] for p in b])
    ensemble = report.base.classification_metrics(y, a.mean(0))['auroc_ovr_macro'] - report.base.classification_metrics(y, b.mean(0))['auroc_ovr_macro']
    assert intervals.loc['auroc_ovr_macro', 'difference'] == pytest.approx(expected)
    assert not np.isclose(expected, ensemble)
    assert set(intervals.estimand) == {'mean of seed-wise donor metrics'}


def test_identical_models_have_exact_zero_paired_differences(probabilities):
    y, a, _ = probabilities
    counts = report.base.stratified_bootstrap_counts(y, 199, 3)
    intervals = report.paired_intervals(a, a, y, counts)
    assert np.array_equal(intervals[['difference', 'ci_lower_95', 'ci_upper_95']].to_numpy(), np.zeros((5,3)))


def test_paired_bootstrap_preserves_class_counts(probabilities):
    y, _, _ = probabilities
    weights = report.base.stratified_bootstrap_counts(y, 199, 7)
    assert np.array_equal(weights.sum(1), np.full(199, len(y)))
    for c in range(3): assert np.all(weights[:, y == c].sum(1) == (y == c).sum())


def test_donor_alignment_checks_labels_even_with_equal_ids():
    frame = pd.DataFrame({'donor_id': ['a', 'b', 'c'], 'class_index': [0,1,2],
        'probability_0': [.6,.2,.1], 'probability_1': [.3,.6,.2], 'probability_2': [.1,.2,.7]})
    changed = frame.copy(); changed['class_index'] = [1,0,2]
    with pytest.raises(ValueError, match='diagnoses differ'):
        report.base.align_predictions([frame, changed])


def test_donor_alignment_rejects_extra_or_missing_ids():
    frame = pd.DataFrame({'donor_id': ['a', 'b', 'c'], 'class_index': [0,1,2],
        'probability_0': [.6,.2,.1], 'probability_1': [.3,.6,.2], 'probability_2': [.1,.2,.7]})
    changed = frame.copy(); changed.loc[0, 'donor_id'] = 'other'
    with pytest.raises(ValueError, match='IDs differ'):
        report.base.align_predictions([frame, changed])


def test_conditional_binary_is_derived_from_multiclass_probabilities():
    y = np.array([0,0,1,1,2,2])
    p = np.array([[.6,.3,.1],[.2,.3,.5],[.3,.5,.2],[.1,.3,.6],[.1,.1,.8],[.4,.2,.4]])
    actual = report.base.classification_metrics(y,p)['disease_vs_control_auc']
    pick = y != 2
    assert actual['ASD'] == pytest.approx(roc_auc_score(y[pick] == 1, p[pick,1]/p[pick,:2].sum(1)))


def test_correctness_test_is_not_auc_test():
    y = np.array([0,1,2])
    p = np.array([[.7,.2,.1],[.2,.7,.1],[.2,.1,.7]])
    actual = report.base.exact_mcnemar(y,p,p)
    assert actual['p_exact_mcnemar'] == 1
    assert actual['baseline_only_correct'] == actual['candidate_only_correct'] == 0
    assert 'not AUROC' in actual['hypothesis']


def test_type_donor_purity_does_not_weight_large_cell_bags():
    frame = pd.DataFrame({'cell_type': ['A']*101+['B']*2,
        'donor_id': ['large']*100+['small','x','y'], 'purity': [1.]*100+[0.,0.,0.]})
    assert report.aggregate_purity(frame) == pytest.approx(.25)
    assert frame.purity.mean() > .9


def test_neighbors_are_cosine_and_exclude_same_donor():
    query_meta = pd.DataFrame({'cell_id': ['q'], 'donor_id':['same'], 'broad_cell_type':['A']})
    reference_meta = pd.DataFrame({'cell_id': ['self','a','b','c'], 'donor_id':['same','d1','d2','d3'], 'broad_cell_type':['A','B','A','B']})
    query = np.array([[10.,0.]])
    # Same-donor point is the closest; it must be excluded. Magnitudes cannot
    # turn the opposite vector into a closer neighbor than the same direction.
    reference = np.array([[100.,0.],[1.,.01],[0.,1.],[-.1,0.]])
    actual = report.query_reference_purity(query, query_meta, reference, reference_meta, ks=(1,2), threads=1)
    assert actual.loc[actual.k.eq(1),'purity'].iloc[0] == 0.
    assert actual.loc[actual.k.eq(2),'purity'].iloc[0] == .5


def test_neighbors_reject_insufficient_cross_donor_reference():
    meta = pd.DataFrame({'cell_id':['a','b'], 'donor_id':['same','same'], 'broad_cell_type':['A','A']})
    with pytest.raises(ValueError, match='Insufficient other-donor'):
        report.query_reference_purity(np.ones((1,2)),meta.iloc[:1],np.ones((2,2)),meta,ks=(1,))


def test_neighbors_reject_zero_vectors():
    query_meta = pd.DataFrame({'cell_id':['q'], 'donor_id':['q'], 'broad_cell_type':['A']})
    ref_meta = pd.DataFrame({'cell_id':['r'], 'donor_id':['r'], 'broad_cell_type':['A']})
    with pytest.raises(ValueError, match='nonzero'):
        report.query_reference_purity(np.zeros((1,2)),query_meta,np.ones((1,2)),ref_meta,ks=(1,))


def test_same_balanced_umap_panel_is_unique_and_deterministic():
    meta = pd.DataFrame({'cell_id':[str(i) for i in range(100)], 'donor_id':['a']*50+['b']*50,
        'model_split':['train']*50+['test']*50, 'broad_cell_type':['A','B']*50})
    a = report.base.balanced_panel(meta, maximum=30, seed=4)
    b = report.base.balanced_panel(meta, maximum=30, seed=4)
    assert np.array_equal(a,b) and len(np.unique(a)) == 30
    assert set(meta.iloc[a].donor_id) == {'a','b'}


def test_config_only_accepts_predeclared_v3_v5_pair(tmp_path):
    value = {'name':report.NAME,'arms':list(report.ARMS),'seeds':list(report.SEEDS),
        'output':f'results/{report.NAME}','report':f'reports/{report.NAME}'}
    path = tmp_path/'config.json'; report.base.atomic_json(path,value)
    assert report.load_settings(tmp_path,path) == value
    value['arms'] = ['name_only','v5_repaired']; report.base.atomic_json(path,value)
    with pytest.raises(ValueError,match='prespecified'): report.load_settings(tmp_path,path)


def test_report_outputs_cannot_escape_v5(tmp_path):
    value = {'name':report.NAME,'arms':list(report.ARMS),'seeds':list(report.SEEDS),
        'output':f'../results/{report.NAME}','report':f'reports/{report.NAME}'}
    path = tmp_path/'config.json'; report.base.atomic_json(path,value)
    with pytest.raises(ValueError,match='stay in'): report.load_settings(tmp_path,path)


@pytest.fixture
def completed_run_contract(tmp_path, monkeypatch):
    """Tiny unit fixture for identity integrity; no scientific outputs are made."""
    output = tmp_path/'results'/report.NAME; output.mkdir(parents=True)
    source = tmp_path/'source'; source.mkdir()
    text = 'cell_id\tdonor_id\ncell\tdonor\n'
    for folder in (output, source): (folder/'metadata.tsv').write_text(text)
    protocol = {'test_fixture_only':True}
    binding = report.base.digest(protocol)
    report.base.atomic_json(output/'protocol_identity.json',protocol)
    report.base.atomic_json(output/'training_runs.json',{'complete':True,'runs':list(range(6)),'execution_binding':binding})
    for arm in report.ARMS:
        for seed in report.SEEDS:
            folder = output/arm/f'seed_{seed}'; (folder/'prior').mkdir(parents=True)
            identity = {'protocol':binding,'arm':arm,'seed':seed}
            report.base.atomic_json(folder/'run_identity.json',identity)
            report.base.atomic_json(folder/'run_manifest.json',{'complete':True,'updates_completed':2580,'seed':seed,
                'cells':69740,'genes':30031,'E1_newly_trained':True,'source_data_modified':False,
                'execution_binding':report.base.digest(identity),'paired_sampler_final_state_match':True,
                'sampler_trajectory_sha256':str(seed),'sampler_final_state_sha256':f'end-{seed}'})
            report.base.atomic_json(folder/'prior/prior_manifest.json',{'complete':True,'updates':1000,'genes':30031,'diseases':2})
            for name in ('test_donor_predictions.tsv','val_donor_predictions.tsv','best_model.pt'):
                (folder/name).write_text('unit fixture only')
    monkeypatch.setattr(report,'verify_metadata',lambda _:None)
    return tmp_path, {'output':str(output),'reference_prepared':str(source)}, output


def test_run_binding_can_differ_but_protocol_and_sampling_must_match(completed_run_contract):
    root,settings,output = completed_run_contract
    _,_,records,_,binding = report.verify_runs(root,settings)
    assert len({r['execution_binding'] for r in records.values()}) == 6
    assert len(records) == 6 and isinstance(binding,str)


def test_run_binding_rejects_a_tampered_per_run_identity(completed_run_contract):
    root,settings,output = completed_run_contract
    path = output/report.ARMS[1]/f'seed_{report.SEEDS[0]}'/'run_identity.json'
    value = report.base.read_json(path); value['changed'] = True; report.base.atomic_json(path,value)
    with pytest.raises(ValueError,match='per-run identity'): report.verify_runs(root,settings)


def test_run_comparison_rejects_different_patient_sampling(completed_run_contract):
    root,settings,output = completed_run_contract
    path = output/report.ARMS[1]/f'seed_{report.SEEDS[0]}'/'run_manifest.json'
    value = report.base.read_json(path); value['sampler_final_state_sha256'] = 'different'; report.base.atomic_json(path,value)
    with pytest.raises(ValueError,match='patient sampling stream'): report.verify_runs(root,settings)


def test_metadata_rejects_changed_donor_split():
    path = ROOT.parent/'v4/results/disease_text_views_20261202/metadata.tsv'
    if not path.is_file():
        pytest.skip('requires the prepared v4 cohort metadata')
    metadata = pd.read_csv(path,sep='\t')
    assert len(report.verify_metadata(metadata)) == 93
    metadata.loc[0,'model_split'] = 'test' if metadata.loc[0,'model_split'] != 'test' else 'train'
    with pytest.raises(ValueError,match='crosses'): report.verify_metadata(metadata)


def test_coverage_uses_subset_edges_and_exact_ids(tmp_path):
    settings = report.base.read_json(ROOT/'configs/v4_subset_comparison_20261202.json')
    output = ROOT.parent/'v4/results/disease_text_views_20261202'
    if not (output/'genes.tsv').is_file():
        pytest.skip('requires the prepared v4 cohort and knowledge assets')
    frame, info = report.coverage_table(output,settings,tmp_path)
    assert info['genes'] == 30031 and frame.genes.sum() == 30031
    assert info['v5_real_attribute_genes'] == 17520 and info['recovered_genes'] == 355
    assert info['gg_edges'] == 151194 and info['dg_edges'] == 918
    assert info['dg_by_disease'] == {'ASD':912,'Dup15q':6}
    audit = pd.read_csv(tmp_path/'tables/selected_gene_attribute_audit.tsv',sep='\t')
    assert len(audit) == 30031 and audit.gene_id.is_unique


def test_figures_export_valid_png_pdf(tmp_path):
    from PIL import Image
    fig, ax = report.plt.subplots(); ax.plot([0,1],[0,1])
    relative = report.save_figure(fig,tmp_path,'example')
    with Image.open(tmp_path/relative) as image: image.verify()
    assert (tmp_path/'figures/example.pdf').read_bytes().startswith(b'%PDF-')
    assert not list(tmp_path.rglob('*.partial'))


def test_markdown_keeps_donor_counts_and_seed_ids_as_integers():
    frame = pd.DataFrame({'seed':[20261126], 'baseline_only_correct':[1],
        'candidate_only_correct':[0], 'p_exact_mcnemar':[1.]})
    text = report.markdown(frame)
    assert '| 20261126 | 1 | 0 | 1.0000 |' in text
    assert '20261126.0000' not in text


def test_actual_pipeline_figure_renders_its_branch_arrow(tmp_path, monkeypatch):
    """Exercise the actual canvas: invalid angle3 connections fail at save."""
    class PipelineSaved(Exception): pass
    original = report.save_figure
    def stop_after_pipeline(fig, folder, name):
        path = original(fig,folder,name)
        assert name == 'pipeline'
        raise PipelineSaved(path)
    monkeypatch.setattr(report,'save_figure',stop_after_pipeline)
    with pytest.raises(PipelineSaved):
        report.make_figures(tmp_path,None,None,None,None,None,None,None,None,None)
    assert (tmp_path/'figures/pipeline.png').is_file()
    assert (tmp_path/'figures/pipeline.pdf').read_bytes().startswith(b'%PDF-')
