#!/usr/bin/env python3
"""Append the authorized AUROC and graph-repeat results to the existing v1 report.

Only an explicitly marked appendix and its update receipt are written. No model,
training configuration, earlier result table or separate research report changes.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
NAME = 'disease_prior_20261201'
START = '<!-- v1-additional-validation-20261201:start -->'
END = '<!-- v1-additional-validation-20261201:end -->'
LABELS = {'disease_gene': '실제 연결', 'disease_text': '설명만',
          'shuffled_disease_gene': '연결 섞음',
          'mean_shuffled_disease_gene': '셔플 그래프 평균'}


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(path, fallback=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {} if fallback is None else fallback


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, content):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(content); temporary.replace(path)


def fmt(value, signed=False):
    return f'{float(value):+.6f}' if signed else f'{float(value):.6f}'


def table_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def render_mean(report):
    folder = report / 'additional_validation/01_mean_auroc'
    manifest = read(folder / 'manifest.json')
    if manifest.get('complete') is not True:
        return ['## 9. 추가 검증: 3 seed 평균 AUROC 차이', '', '상태: 계산 대기.', '']
    for name, expected in manifest['output_sha256'].items():
        if sha(folder / name) != expected:
            raise ValueError(f'Completed mean-AUROC output changed: {name}')
    protocol = read(folder / 'protocol.json')
    rows = manifest['contrasts']
    lines = ['## 9. 추가 검증: 3 seed 평균 AUROC 차이', '',
        f'완료: {manifest["completed_KST"]}. 앞의 6절은 primary seed 하나의 비교였다. '
        '이번 검증은 그림 1의 **3개 E2 seed 평균 macro OVR AUROC**를 그대로 비교한다. '
        '원래 선택한 모델의 저장 예측만 사용했으며 모델을 다시 학습하지 않았다.', '',
        '### 9.1 비교 방법과 사전에 고정한 검정군', '',
        '- 비교는 실제 연결−설명만, 실제 연결−연결 섞음의 두 가지다.',
        f'- 같은 185 test donor를 진단별 표본 수를 유지하며 **{protocol["bootstrap"]["repeats"]:,}회** 재추출했다. 모든 모델·seed에 같은 donor 가중치를 적용했다.',
        '- 각 반복에서 seed별 macro AUROC를 계산한 다음 세 seed를 평균했다. 확률을 먼저 평균한 ensemble AUROC가 아니며, donor×seed 555개를 독립 표본으로 세지 않았다.',
        '- 보정 전 95% 구간과 **두 비교를 함께 고려한 family 95% 구간**을 제시한다. 후자는 Bonferroni에 따라 각 비교의 97.5% percentile 구간을 사용한다. 유한 표본 bootstrap의 근사 구간이다.',
        f'- 보조 검정은 donor별 전체 14개 질환 확률과 세 seed를 묶어 두 모델 사이에서 **{protocol["auxiliary_permutation"]["repeats"]:,}회** 교환했다. 두 비교의 Holm p와 BH q를 계산했다.',
        '- 보조 순열검정의 귀무가설은 모델 이름을 바꿔도 예측벡터가 교환 가능하다는 것으로, AUROC 차이=0보다 강한 가정이다. 주 판단은 보정된 bootstrap 구간으로 한다.', '',
        '### 9.2 결과', '',
        '| 실제 연결 대비 기준 | 3 seed 평균 ΔAUROC | 보정 전 95% 구간 | 두 비교 보정 구간 | 보조 Holm p | 보조 BH q |',
        '|---|---:|---|---|---:|---:|']
    for row in rows:
        lines.append('| ' + ' | '.join([LABELS[row['baseline']], fmt(row['mean_seed_AUROC_difference'], True),
            f"{fmt(row['ci_lower_95'],True)} ~ {fmt(row['ci_upper_95'],True)}",
            f"{fmt(row['ci_lower_family95'],True)} ~ {fmt(row['ci_upper_family95'],True)}",
            fmt(row['p_auxiliary_Holm_two_contrasts']), fmt(row['q_auxiliary_BH_two_contrasts'])]) + ' |')
    lines += ['', '![그림 7. 3 seed 평균 AUROC 차이와 donor 불확실성](additional_validation/01_mean_auroc/mean_auc_paired_differences.png)', '',
        '점은 평균 AUROC 차이이며 선은 동일 donor를 재추출한 구간이다. 0은 두 모델의 AUROC가 같은 기준이다. '
        'Seed별 점은 학습 반복의 차이를 보여주며 독립 donor 표본으로 취급하지 않는다.', '']
    if not any(row['ci_excludes_zero_family95'] for row in rows):
        lines += ['**두 비교 모두 보정 구간에 0을 포함했다. 실제 연결의 평균 AUROC는 가장 높지만, 이 test cohort에서 설명만 또는 섞은 연결보다 우수하다는 통계적 근거는 확보하지 못했다.** 차이가 없다는 동등성 결론은 아니다.', '']
    else:
        lines += ['0을 제외한 보정 구간의 비교에서만 고정 모델·현재 test donor에 조건부인 차이를 해석한다. 모델 전체의 학습 불확실성이나 외부 일반화를 입증하는 검정은 아니다.', '']
    lines += ['이 구간은 고정된 원래 E1과 선택된 E2 모델에 조건부다. 희귀 진단의 적은 donor 수, 실제 동일인 중복 가능성·연구 출처 교란은 추가 재추출로 해결되지 않는다.', '',
        '[원표](additional_validation/01_mean_auroc/paired_mean_auroc.tsv) · '
        '[사전 고정 protocol](additional_validation/01_mean_auroc/protocol.json) · '
        '[입력·완료 검증](additional_validation/01_mean_auroc/manifest.json) · '
        '[그림 PDF](additional_validation/01_mean_auroc/mean_auc_paired_differences.pdf)', '']
    return lines


def render_repeats(root, report):
    folder = report / 'additional_validation/02_graph_reproducibility'
    config_path = Path(root) / 'configs/disease_prior_reproducibility_20261201.json'
    config = read(config_path)
    summary = read(folder / 'summary.json')
    status = read(folder / 'status.json')
    supervisor = read(folder / 'supervisor_status.json')
    lines = ['## 10. 추가 검증: E1 초기화와 셔플 그래프 반복', '',
        '목적은 같은 평가 자료에서 E1 초기화와 연결 섞기의 무작위성이 바뀌어도 실제 연결의 이득이 유지되는지 확인하는 것이다. '
        '9절의 기존 모델 검정과 구분한다.', '',
        '### 10.1 반복 설계', '',
        '| 항목 | 고정한 조건 |', '|---|---|',
        '| E1 seed | 20261126 · 20261202 · 20261203 |',
        '| E2 seed | 20261126 · 20261127 · 20261128 |',
        '| 셔플 그래프 seed | 20261201 · 20261202 · 20261203 |',
        '| 설명만·실제 연결 | 각각 E1 seed 3개 × E2 seed 3개 |',
        '| 연결 섞음 | E1 seed 3개 × 그래프 seed 3개 × E2 seed 3개 |',
        '| 전체 반복 | E1 15개 · E2 45개; 검증 후 기존 E1 3개·E2 9개 재사용 |',
        '| 새 학습 | E1 12개 × 1,000 update · E2 36개 × 2,580 update |',
        '| 데이터 | 전체 20,610,023세포·78,414유전자와 원래 donor 분할·185 test donor 유지 |',
        '| 모델·loss·checkpoint 선택 | 원래 v1 함수·원래 validation CE 기준 유지 |',
        '| 추가 저장 | 전체 세포 E1 readout·체크포인트·예측·학습 기록 보존; 반복별 전체 세포 E2 embedding 저장은 생략 |', '',
        '동일한 그래프 seed가 만든 edge 배열은 세 E1 seed에서 공통으로 사용한다. 질환·유전자 각각의 비가중 degree와 질환별 가중치 목록을 보존한다. '
        '실제 연결과의 잔여 overlap도 기록한다. 셔플 seed 하나를 E1 seed 하나에만 대응시키지 않아 두 무작위 요인을 분리한다.', '',
        '전체 세포 readout은 새 prior 12개를 한 번의 raw-count 판독으로 함께 계산한다. E2의 학습 sampler와 validation/test 평가는 원래와 같다. '
        '전체 세포 E2 embedding 파일을 따로 저장하지 않는 선택은 AUROC 계산이나 학습 자료 범위를 줄이는 변경이 아니다.', '']
    if summary.get('complete') is not True:
        current = status or supervisor
        lines += ['### 10.2 실행 상태', '',
            f'갱신: {now()}. **추가 반복 실험 진행 중이며 최종 재현성 결론은 아직 제시하지 않는다.**', '']
        if current:
            lines += [f"- 상태: `{current.get('status', 'recorded')}` · 단계: `{current.get('stage', 'recorded')}`."]
            detail = current.get('detail', {})
            if detail:
                selected = {key: detail[key] for key in ('cell_id', 'arm', 'e1_seed', 'graph_seed',
                    'seed', 'update', 'target_updates', 'processed_cells', 'total_cells',
                    'completed_E2_runs', 'total_E2_runs') if key in detail}
                if selected:
                    lines += [f"- 진행 기록: `{json.dumps(selected, ensure_ascii=False, sort_keys=True)}`."]
            if current.get('updated_KST'):
                lines += [f"- 상태 기록 시각: {current['updated_KST']}."]
            eta = current.get('ETA', {})
            if eta.get('available'):
                lines += [f"- 현재 처리 속도 기준 예상 완료: {eta.get('estimated_finish_KST', 'ETA 기록 참조')}. 처리 속도·재개 여부에 따라 달라진다."]
            elif current.get('stage') == 'waiting_for_GPU0':
                lines += ['- GPU0은 기존 v3 작업이 사용 중이며, 공유 예약이 해제될 때까지 대기한다. 대기 중 중복 GPU 학습을 실행하지 않는다.']
        else:
            lines += ['- 실행 코드·재개 검증을 준비 중이다. GPU0의 기존 작업 종료 후 공유 예약을 통해 실행한다.']
        lines += ['', '원래 실행 로그 기준 새 반복 계산은 GPU0 예약 뒤 약 2–4.5시간으로 예상한다. 실제 ETA는 현재 처리 속도로 갱신하며, GPU 예약 대기는 별도다.', '']
    else:
        for name, expected in summary.get('output_sha256', {}).items():
            if sha(folder / name) != expected:
                raise ValueError(f'Completed graph-repeat output changed: {name}')
        lines += ['### 10.2 반복 결과', '', f"완료: {summary.get('completed_KST', '완료 기록 참조')}. 모든 예정 반복과 donor 정렬을 확인한 뒤 집계했다.", '']
        metrics_path = folder / 'metric_summary.tsv'
        if metrics_path.exists():
            lines += ['| 조건 | E2 반복 수 | 평균 macro AUROC | 반복 간 SD | 평균 BA | 평균 macro F1 | 평균 Control recall |',
                '|---|---:|---:|---:|---:|---:|---:|']
            for row in table_rows(metrics_path):
                lines.append('| ' + ' | '.join([LABELS[row['arm']], row['runs'],
                    fmt(row['mean_macro_OVR_AUROC']), fmt(row['descriptive_run_sd']),
                    fmt(row['mean_balanced_accuracy']), fmt(row['mean_macro_f1']), fmt(row['mean_control_recall'])]) + ' |')
            lines += ['', '반복 간 SD는 E1·E2·그래프 조건에 따른 기술적 산포이며 donor 신뢰구간이나 독립 연구 간 표준오차가 아니다. 조건별 반복 수가 다른 이유는 셔플 조건에 그래프 3개를 교차했기 때문이다.', '']
        contrasts = summary.get('overall_contrasts', [])
        if contrasts:
            lines += ['| 실제 연결 대비 기준 | 반복 평균 ΔAUROC | donor 95% 구간 | 두 비교 보정 구간 |', '|---|---:|---|---|']
            for row in contrasts:
                value = row.get('difference', row.get('mean_AUROC_difference'))
                lines += ['| ' + ' | '.join([LABELS.get(row['baseline'], row['baseline']), fmt(value, True),
                    f"{fmt(row['ci_lower_95'],True)} ~ {fmt(row['ci_upper_95'],True)}",
                    f"{fmt(row['ci_lower_family95'],True)} ~ {fmt(row['ci_upper_family95'],True)}"]) + ' |']
        e1_path = folder / 'e1_paired_contrasts.tsv'
        if e1_path.exists():
            lines += ['', '| E1 seed | 설명만 AUROC | 실제 연결 AUROC | 셔플 3개 평균 AUROC | 실제−설명만 | 실제−셔플 평균 |',
                '|---|---:|---:|---:|---:|---:|']
            for row in table_rows(e1_path):
                lines.append('| ' + ' | '.join([row['e1_seed'], fmt(row['disease_text_mean_AUROC']),
                    fmt(row['disease_gene_mean_AUROC']), fmt(row['shuffled_mean_AUROC']),
                    fmt(row['real_minus_text'], True), fmt(row['real_minus_mean_shuffled'], True)]) + ' |')
            lines += ['', '각 칸은 동일한 E2 seed 세 개의 AUROC 평균이다. 설명만과 실제 연결은 같은 E1 seed로 짝을 맞췄다.', '']
        counts = summary.get('positive_e1_counts', {})
        if counts:
            lines += [f"실제 연결이 설명만보다 높았던 E1 반복은 **{counts['real_vs_text']}/{counts['total_E1']}**, "
                f"셔플 그래프 평균보다 높았던 E1 반복은 **{counts['real_vs_mean_shuffled']}/{counts['total_E1']}**다. "
                f"개별 E1×셔플 그래프 비교는 **{summary['positive_e1_graph_contrasts']}/{summary['total_e1_graph_contrasts']}**에서 양수였다.", '']
        for row in contrasts:
            target = LABELS.get(row['baseline'], row['baseline'])
            if row['ci_lower_family95'] > 0:
                judgment = '현재 고정 반복 모델 집합에서 실제 연결의 양의 AUROC 차이가 보정 donor 구간에서 유지됐다.'
            elif row['ci_upper_family95'] < 0:
                judgment = '현재 고정 반복 모델 집합에서 실제 연결의 AUROC가 더 낮은 방향으로 보정 donor 구간이 유지됐다.'
            else:
                judgment = '보정 donor 구간에 0이 포함돼 실제 연결의 AUROC 우위를 입증하지 못했다.'
            lines += [f'**실제 연결−{target}:** {judgment}', '']
        if (folder / 'graph_reproducibility.png').exists():
            lines += ['', '![그림 8. E1 seed와 셔플 그래프별 AUROC 차이](additional_validation/02_graph_reproducibility/graph_reproducibility.png)', '']
        if (folder / 'pooled_donor_differences.png').exists():
            lines += ['![그림 9. 반복 모델 집합의 donor 단위 AUROC 차이](additional_validation/02_graph_reproducibility/pooled_donor_differences.png)', '']
        for text in summary.get('interpretation_ko', []):
            lines += [str(text), '']
        lines += ['[반복별 지표](additional_validation/02_graph_reproducibility/run_metrics.tsv) · '
            '[E1별 차이](additional_validation/02_graph_reproducibility/e1_paired_contrasts.tsv) · '
            '[E1×graph 차이](additional_validation/02_graph_reproducibility/e1_graph_contrasts.tsv) · '
            '[완료 검증](additional_validation/02_graph_reproducibility/summary.json)', '']
    lines += ['### 10.3 해석 범위', '',
        'E2 seed 3개를 먼저 평균하고 같은 E1 seed끼리 실제 연결−설명만을 비교한다. 실제 연결−셔플은 동일 E1의 셔플 그래프 세 개를 평균한 값과 비교하고 개별 그래프 결과도 보존한다. '
        '모든 반복 모델에 같은 donor bootstrap 가중치를 적용한다. 이 구간은 고정된 반복 모델 집합에 조건부이며 E1·graph·학습 전체의 불확실성을 완전히 포함하지 않는다.', '',
        '**E1 seed 3개·셔플 그래프 3개는 학습·그래프 변동을 기술하는 반복이다. 45개 독립 평가 cohort로 세지 않고, 셔플 그래프 3개로 그래프 무작위화의 경험적 p값을 주장하지 않는다.** '
        '이미 확인한 test cohort에서 수행한 탐색적 검증이며 외부 일반화 검증은 아니다. 독립 데이터 검증은 이번 요청에서 제외했다.', '',
        '[반복 설정](../../configs/disease_prior_reproducibility_20261201.json) · '
        '[실행 상태](additional_validation/02_graph_reproducibility/status.json) · '
        '[원표·그림 위치](additional_validation/02_graph_reproducibility/)', '']
    return lines


def publish(root=ROOT):
    root = Path(root).resolve(); report = root / 'reports' / NAME
    path = report / 'report.md'; output = report / 'additional_validation'
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'report_update.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = path.read_text()
        if START in previous:
            before, tail = previous.split(START, 1)
            if END not in tail:
                raise ValueError('Existing appendix has no closing marker')
            _, after = tail.split(END, 1)
        else:
            before, after = previous.rstrip() + '\n\n', '\n'
        lines = [START, '', *render_mean(report), *render_repeats(root, report), END]
        updated = before + '\n'.join(lines) + after
        atomic(path, updated)
        receipt = {'updated_KST': now(), 'report': str(path),
            'earlier_report_prefix_sha256': hashlib.sha256(before.encode()).hexdigest(),
            'updated_report_sha256': sha(path), 'appendix_source_sha256': sha(__file__),
            'mean_AUROC_complete': read(output / '01_mean_auroc/manifest.json').get('complete', False),
            'graph_repeat_complete': read(output / '02_graph_reproducibility/summary.json').get('complete', False),
            'separate_research_report_created': False}
        atomic(output / 'report_update_manifest.json', json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(publish(args.root), ensure_ascii=False))


if __name__ == '__main__':
    main()
