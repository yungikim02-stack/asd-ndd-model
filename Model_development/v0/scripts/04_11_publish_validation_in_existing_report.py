"""Publish additional results ONLY inside the existing full-master report."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics

START='<!-- ADDITIONAL_VALIDATION_START -->'
END='<!-- ADDITIONAL_VALIDATION_END -->'
TITLES={'representation':'표현 보존·분포 거리·shift 재현성',
        'ablations':'Text·graph·SupCon 대조실험',
        'biology':'C3·C4·DEG·pathway', 'external':'외부 atlas 일반화'}


def load_rows(path):
    if not path.exists():return []
    with path.open() as stream:return list(csv.DictReader(stream,delimiter='\t'))


def md_table(header, rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def representation_section(root):
    data=root/'results/additional_validation_20261130/representation'
    report=root/'reports/additional_validation_20261130/representation'
    knn=load_rows(data/'knn_summary.tsv')
    selected=[r for r in knn if r['preprocessing']=='native' and r['query_split']=='test']
    rows=[[r['representation'],r['scope'],r['k'],f"{float(r['balanced_purity']):.3f}",r['query_cells'],r['canonical_donor_groups']]
          for r in selected]
    families=load_rows(data/'distance_family_summary.tsv')
    distances=load_rows(data/'matched_distance_tests.tsv')
    heldout=[r for r in distances if r['population']=='test_primary']
    support={}
    for r in heldout:
        support.setdefault(r['disease'],set()).add((r['dataset'],r['broad_cell_type'],r['coarse_region']))
    familyrows=[[r['representation'],r['population'],r['metric'],r['tests'],r['BH_q_lt_05']] for r in families]
    auc=[r for r in load_rows(data/'pairwise_disease_control_auroc.tsv') if r['score_definition']=='conditional_two_class_primary']
    aucrows=[[r['disease'],r['case_donor_groups'],r['control_donor_groups'],f"{float(r['auroc']):.3f}",
              f"{float(r['bootstrap_lower95']):.3f}–{float(r['bootstrap_upper95']):.3f}"] for r in auc]
    asw=[r for r in load_rows(data/'conditioned_batch_asw.tsv') if r['status']=='evaluated']
    aswrows=[]
    for batch in ['dataset','library_id']:
        for rep in ['E1','E2']:
            group=[float(r['equal_batch_donor_mean_asw']) for r in asw if r['batch_label']==batch and r['representation']==rep]
            if group:aswrows.append([batch,rep,len(group),f'{statistics.mean(group):.3f}'])
    projections=load_rows(data/'shift_reproducibility.tsv')
    projectionrows=[]
    for scope in sorted(set(r['axis_scope'] for r in projections)):
        for rep in ['E1','E2']:
            chosen=[r for r in projections if r['axis_scope']==scope and r['representation']==rep]
            if chosen:projectionrows.append([rep,scope,len(chosen),sum(float(r['q_value'])<.05 for r in chosen)])
    lines=['固定한原v0의E1readout과primaryE2를평가했다. **추가인코더학습없이** 전체20,610,023행의순서를확인하고 감독학습적격12,856,748세포를donor×출처×유형×영역의16,514그룹으로집계했다.'.replace('固定한原','고정한 원'),'',
        '#### kNN 순도와 조건부 batch ASW','',
        '균형추출 reference16,000세포·query4,000세포를사용했고, 같은canonicaldonor의모든세포를이웃에서제외했다. '
        '아래표는그중test query만의source·유형·donor균등평균이다. 전체2061만세포의모든쌍을계산한값은아니다. '
        'E1/E2의native cosine을primary로보고, train-only scaling민감도는원표에별도로보존했다.','',
        md_table(['표현','이웃후보','k','균형순도','Query세포','Donor그룹'],rows),'',
        '![교차 donor kNN 순도](knn_purity.png)','',
        '**k=30의전체출처test순도는E1 0.623→E2 0.524로감소했다.** 이수치는유형annotation의이웃구조보존을평가하며, 질환분류나질환shift자체의성능과같지않다.','',
        'Batch ASW는같은진단·broad type·영역안에서자료출처또는library를구분하는cosine silhouette다. '
        '**ASW는 train·validation·test를 포함한 전체 균형 표본의 기술적 평가이며, 앞의 test-only kNN 표와 평가 집단이 다르다.** '
        '아래는raw ASW를batch·donor균등평균한뒤지원stratum별평균한기술적수치다. 양수일수록batch별분리,0부근은분리약화를뜻하며1−|ASW|로변환한mixing점수가아니다. '
        '지원부족173건은미계산으로남겼다.','',
        md_table(['Batch기준','표현','평가stratum','평균raw ASW'],aswrows),'',
        '#### 질환분포거리: 같은출처·유형·영역안의donor비교','',
        '각질환과Control을맞추고각군3개이상의donor가있는조건만검정했다. Train-only scaler·kernel bandwidth·고정투영방향을사용하고, '
        '세포가아닌donor라벨을1,999회섞었다. BH군은 **표현×평가집단×거리종류**별로고정했다.','',
        md_table(['표현','집단','거리','가설수','BH q<0.05'],familyrows),'',
        '![질환분포거리와다중검정](matched_distance_fdr.png)','',
        '**Held-out집단에서는E1·E2의세거리모두BH-FDR유의결과가없었다(각61개비교).** '
        '전체supervised집단의유의결과는학습진단을본세포도포함한기술적결과이며독립재현성의근거로바꾸어해석하지않는다.','',
        'Held-out검정지원범위: '+', '.join(f'{name} {len(v)}개조건' for name,v in sorted(support.items()))+'. '
        '**ASD·ALS등나머지진단은각군최소3개test donor조건을만족하지못해미검정**이다. 이들을차이가없는군으로표시하지않는다.','',
        '#### Shift 재현성','',
        'Train donor에서만만든질환축을held-out donor에적용했다. 같은출처축과다른출처학습그룹에서만든축을구분했다. '
        '후자는축의출처간이전평가이며, encoder를새출처를제외하고재학습한leave-source-out검증은아니다. '
        'BH군은표현×axis scope별이다.','',
        md_table(['표현','축범위','검정수','BH q<0.05'],projectionrows),'',
        '유의한held-out투영차이는확인되지않았다. Donor순열은같은source/type/region안의교환가능성을가정하며나이·성별등의잔여교란까지제거하지는못한다.','',
        '#### 각질환대Control AUROC','',
        '기존14분류확률에서 `P(질환)/(P(질환)+P(Control))`를사용했다. 새2분류학습·threshold선택은없다. '
        '**각 질환의 비교 상대는 출처를 합친 전체 Control 74개 donor 그룹이다. 이 표는 같은 출처·세포 유형·영역으로 맞춘 비교가 아니며 출처 교란이 남을 수 있다.** '
        '앞의 matched 분포 거리·shift 재현성 검정과 모집단·평가 질문이 다르므로, 높은 AUROC를 그 검정의 독립 재현성 근거로 바꾸어 해석하지 않는다. '
        '구간은고정모델의같은test cohort에조건부인donor층화bootstrap1,999회다.','',
        md_table(['질환','Case그룹','Control그룹','AUROC','Bootstrap95%구간'],aucrows),'',
        '![질환별Control대비AUROC](pairwise_disease_control_auroc.png)','',
        '희소군에서bootstrap구간이1–1로보여도모집단불확실성이없다는뜻이아니다. 관측된소수donor를재추출한구간의한계다. '
        '표본의유형annotation과canonical/source donor그룹의실제사람독립성도계속제한으로남는다.','',
        f'원표·설계·독립감사: `{data}`. 원모델·metadata·readout·embedding의stat불변과별도statsmodels BH재계산을확인했다.']
    return '\n'.join(lines),report


def rewrite_links(text, source, destination):
    def change(match):
        target=match.group(2)
        if '://' in target or target.startswith('#'):return match.group(0)
        path=Path(target)
        if not path.is_absolute():path=source/path
        return match.group(1)+os.path.relpath(path,destination)+match.group(3)
    return re.sub(r'(!?\[[^\]]*\]\()([^)]+)(\))',change,text)


def publish(root, state):
    parent=root/'reports/additional_validation_20261130'
    canonical=root/'reports/full_master_20261126/report.md'
    original=canonical.read_text()
    base=original.split(START)[0].rstrip()
    status_rows=[]
    sections=[]
    converted=[]
    for i,(name,title) in enumerate(TITLES.items(),1):
        folder=parent/name
        component=state['components'][name]
        stage=component.get('stage') or '-'
        status_rows.append([title,component['status'],stage])
        section_file=folder/'component_section.json'
        old_report=folder/'report.md'
        if old_report.exists():
            payload={'title':title,'markdown':old_report.read_text(),'source_base':str(folder)}
            if not section_file.exists():section_file.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
            converted.append(old_report)
        if component['status']!='complete':continue
        if name=='representation':
            text,source=representation_section(root)
        elif section_file.exists():
            payload=json.loads(section_file.read_text())
            text=payload['markdown'];source=Path(payload.get('source_base',str(folder)))
            text=re.sub(r'^# [^\n]+\n','',text,count=1)
            text=re.sub(r'^(#{2,5}) ',r'##\1 ',text,flags=re.M)
        else:
            text=f'결과계산완료. 표·그림의세부설명을통합중이다. 원기록: `{folder}`.';source=folder
        text=rewrite_links(text,source,canonical.parent)
        sections += [f'### 11.{i}. {title}','',''+text,'']
    completion=state['complete']
    lines=[START,'## 11. 추가 검증과 대조실험 결과','',f"갱신: {state['updated_KST']} · **{state['completed_components']}/4개 분석 완료**",'',
        '추가결과도이기존보고서에이어적는다. 표·그림·실행기록만 `additional_validation_20261130/`에보관한다. '
        '원v0의test결과를확인한뒤설계한후속검증이므로새로운독립cohort에서의확증실험으로취급하지않는다.','',
        md_table(['분석','상태','현재단계'],status_rows),'']
    if not completion:
        lines += ['잠정전체완료범위: **2026-11-30 13:00–14:00 KST**. Count읽기·NAS전송·검정조건수에따라바뀔수있다.','']
    lines += ['```bash',f"/usr/bin/python3 '{root/'scripts/watch_additional_validation.py'}'",'```','']+sections+[END,'']
    progress=state['components']
    replacements={
        'kNN 순도·batch ASW·분포 거리·shift 재현성':('추가 검증 완료. Held-out와학습포함결과를분리해11.1절에보고' if progress['representation']['status']=='complete' else '추가 검증 실행 중;11.1절에보고'),
        '텍스트 없음/섞음·graph 없음/연결 섞음·CE-only 대조':('추가 대조실험 완료;11.2절에보고' if progress['ablations']['status']=='complete' else '고정전체자료·3seed·E2각2,580회대조실험진행중;11.2절에보고'),
        'C3 marker 양성 대조·C4 단일 유전자 perturbation':('추가 검증 완료;11.3절에보고' if progress['biology']['status']=='complete' else '추가 검증 실행 중;11.3절에보고'),
        'DEG·pathway·외부 atlas 일반화':f"DEG/pathway: {progress['biology']['status']}; 외부atlas: {progress['external']['status']}. 11.3–11.4절에보고"}
    for key,value in replacements.items():
        base=re.sub(r'^\| '+re.escape(key)+r' \|[^\n]+',f'| {key} | {value} |',base,flags=re.M)
    base=base.replace('## 9. 결론과 다음 검증','## 9. 원래 v0 실행의 결론과 다음 검증')
    base=base.replace('이 추가 학습·perturbation은 이번 보고서 보완 작업에서는 실행하지 않았다.',
                      '후속 추가 검증의 진행과 결과는11절에서 이어 보고한다.')
    text=base+'\n\n'+'\n'.join(lines)
    temporary=canonical.with_suffix('.md.partial');temporary.write_text(text);temporary.replace(canonical)
    # Only remove worker-created human reports after their content is retained
    # in the canonical report or its machine-readable assembly record.
    for path in converted:path.unlink(missing_ok=True)
    (parent/'report.md').unlink(missing_ok=True)
    for name in TITLES:
        marker=parent/name/'manifest.json'
        if marker.exists():
            manifest=json.loads(marker.read_text());manifest['report']=str(canonical)
            marker.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    main_marker=canonical.parent/'report_manifest.json'
    manifest=json.loads(main_marker.read_text())
    manifest['report_sha256']=hashlib.sha256(canonical.read_bytes()).hexdigest()
    manifest['additional_validation_complete']=completion
    manifest['additional_validation_status']=str(parent/'workflow_status.json')
    manifest['figures']=list(dict.fromkeys(str((canonical.parent/p).resolve()) for p in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',text)))
    manifest['figure_sha256']={os.path.relpath(p,canonical.parent):hashlib.sha256(Path(p).read_bytes()).hexdigest()
                              for p in manifest['figures'] if Path(p).is_file()}
    main_marker.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return canonical
