"""The additional checks must update the original report without losing its body."""
from pathlib import Path
import importlib.util
import json
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'scripts/04_01_publish_additional_validation.py'
SPEC = importlib.util.spec_from_file_location('additional_validation_publisher', SOURCE)
publisher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(publisher)


def report_fixture(tmp_path):
    report = tmp_path / 'reports' / publisher.NAME
    report.mkdir(parents=True)
    path = report / 'report.md'
    prefix = '# Original scientific report\n\n## 6. Original comparison\n\nDo not change 0.912.\n'
    path.write_text(prefix)
    return report, path, prefix


def test_updates_only_one_appendix_and_preserves_original_body(tmp_path):
    report, path, prefix = report_fixture(tmp_path)
    first = publisher.publish(tmp_path)
    publisher.publish(tmp_path)
    text = path.read_text()
    assert text.startswith(prefix)
    assert text.count(publisher.START) == text.count(publisher.END) == 1
    assert '추가 반복 실험 진행 중' in text
    assert first['graph_repeat_complete'] is False
    assert first['separate_research_report_created'] is False
    assert list(tmp_path.rglob('report.md')) == [path]


def test_user_text_after_existing_appendix_is_preserved(tmp_path):
    _, path, _ = report_fixture(tmp_path)
    publisher.publish(tmp_path)
    path.write_text(path.read_text() + '\n## User note\nKeep this.\n')
    publisher.publish(tmp_path)
    assert path.read_text().endswith('\n## User note\nKeep this.\n')


def test_changed_completed_figure_blocks_publication(tmp_path):
    report, path, prefix = report_fixture(tmp_path)
    folder = report / 'additional_validation/01_mean_auroc'
    folder.mkdir(parents=True)
    (folder / 'figure.png').write_bytes(b'changed figure')
    (folder / 'manifest.json').write_text(json.dumps({'complete': True, 'output_sha256': {'figure.png': 'invalid'}}))
    with pytest.raises(ValueError, match='output changed'):
        publisher.publish(tmp_path)
    assert path.read_text() == prefix


def test_completed_grid_summary_updates_the_same_report(tmp_path):
    report, path, prefix = report_fixture(tmp_path)
    folder = report / 'additional_validation/02_graph_reproducibility'
    folder.mkdir(parents=True)
    (folder / 'summary.json').write_text(json.dumps({'complete': True, 'runs_total': 45,
        'overall_contrasts': [{'candidate': 'disease_gene', 'baseline': 'disease_text',
            'difference': .002, 'ci_lower_95': -.001, 'ci_upper_95': .005,
            'ci_lower_family95': -.002, 'ci_upper_family95': .006}],
        'positive_e1_counts': {'real_vs_text': 2, 'real_vs_mean_shuffled': 3, 'total_E1': 3},
        'positive_e1_graph_contrasts': 8, 'total_e1_graph_contrasts': 9, 'output_sha256': {}}))
    receipt = publisher.publish(tmp_path)
    text = path.read_text()
    assert text.startswith(prefix)
    assert receipt['graph_repeat_complete'] is True
    assert '2/3' in text and '8/9' in text
    assert '보정 donor 구간에 0이 포함' in text
    assert list(tmp_path.rglob('report.md')) == [path]
