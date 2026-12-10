"""Reader-oriented main reports from already finalized benchmark artifacts.

Only report.md, technical_details.md and the separately named overview figures
are rendered. No fitting, resampling, encoder inference or statistics write is
performed. Original tables and figures are hash-checked before/after refresh.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
LAYOUT = "gnn_main_reader_v1"
MARKER = f"<!-- gnn-main-report-layout: {LAYOUT} -->"
DETAIL_MARKER = f"<!-- gnn-main-technical-layout: {LAYOUT} -->"
RUNTIME_START = "<!-- gnn-preserved-runtime:start -->"
RUNTIME_END = "<!-- gnn-preserved-runtime:end -->"
VERSIONS = {"P1": "p1_native_loss_v1", "P2": "p2_diagnosis_loss_v1"}
MODELS = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp")
GNNS = MODELS[:4]
LABELS = {"scnet": "scNET", "scgnn": "scGNN 2.0", "scgae": "scGAE", "cgc": "CGCompass",
          "gcn": "GCN baseline", "mlp": "MLP baseline", "pca50": "PCA50 reference"}
DATASETS = ("velmeshev", "perez")
DATA_NAMES = {"velmeshev": "Velmeshev · 사후 뇌 PFC", "perez": "Perez · 150 DIV 피질 오가노이드"}
GENES = {"velmeshev": (("CHD8", "SHANK3", "SYNGAP1", "ARID1B"), (.25, .5)),
         "perez": (("UBE3A", "GABRB3", "GABRA5", "GABRG3"), (1.5, 2.0))}
BACKUP = ROOT / "Common/provenance/gnn_main_report_refresh_20261112"


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def _number(value, digits=4):
    return f"{float(value):.{digits}f}" if pd.notna(value) and np.isfinite(float(value)) else "NA"


def _interval(low, high, digits=4):
    return f"[{_number(low, digits)}, {_number(high, digits)}]"


def _link(path, label, destination):
    return f"[{label}]({os.path.relpath(path, destination)})"


def _table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def _snapshot(summary, pca):
    paths = [p for p in (summary / "tables").rglob("*") if p.is_file()]
    paths += [p for p in (summary / "figures").rglob("*") if p.is_file()
              and "_model_overview." not in p.name]
    paths += [item["path"] for item in pca.values()]
    return {str(p): _sha(p) for p in paths}


def _load(pipeline, run_id):
    summary = ROOT / "GNN_pilot" / pipeline / "results/benchmarks" / VERSIONS[pipeline] / run_id / "summary"
    names = ("model_comparison", "c3_summary", "c4_summary", "c4_query_status", "input_audit",
             "c3_input_audit", "job_status", "runtime", "runtime_by_backend")
    tables = {name: pd.read_csv(summary / f"tables/{name}.tsv", sep="\t") for name in names}
    comparison = tables["model_comparison"]
    if comparison.duplicated(["dataset", "model"]).any():
        raise ValueError("Duplicate main comparison rows.")
    expected = 36 if pipeline == "P1" else 216
    jobs = tables["job_status"]
    qualified = jobs.main_qualified.astype(str).str.lower().isin(["true", "1"])
    complete = (len(jobs) == expected and jobs.status.eq("complete").all() and qualified.all()
                and jobs.completed_updates.eq(3000).all() and len(comparison) == 12
                and comparison.status.eq("complete").all() and comparison.complete_seeds.eq(3).all())
    pca, cohorts, umap = {}, {}, {}
    for dataset in DATASETS:
        reference = ROOT / "Common/reports/gnn_benchmark/pca50" / run_id / dataset
        completion = _json(reference / "completion.json")
        if completion["status"] != "complete":
            raise ValueError("PCA reference has not completed.")
        evaluation = _json(reference / "metrics/evaluation.json")
        for key in ("macro_auroc", "macro_balanced_accuracy", "knn_purity_k30"):
            if completion["evaluation"][key] != evaluation[key]:
                raise ValueError(f"PCA completion and stored evaluation disagree: {dataset}/{key}")
        pca[dataset] = {"path": reference / "completion.json", "folder": reference,
                        "completion": completion, "evaluation": evaluation}
        cohorts[dataset] = _json(ROOT / "Common/data/metadata/gnn_benchmark_v1" / dataset / "manifest.json")
        umap_path = summary / "tables/umap" / dataset / "manifest.json"
        value = _json(umap_path) if umap_path.exists() else None
        umap[dataset] = value if value and value.get("status") == "complete" else None
    return {"pipeline": pipeline, "run_id": run_id, "summary": summary, "tables": tables,
            "complete": bool(complete), "expected_jobs": expected,
            "completed_jobs": int(jobs.status.eq("complete").sum()), "pca": pca,
            "cohorts": cohorts, "umap": umap}


def _comparison_table(data, dataset):
    neural = data["tables"]["model_comparison"].loc[lambda p: p.dataset.eq(dataset)].set_index("model")
    headers = ["모델", "질환 AUROC 평균 ± seed SD"]
    if dataset == "velmeshev":
        headers += ["조건부 95% 구간"]
    headers += ["질환 BA", "Cell-type kNN 순도 · k30"]
    rows = []
    for model in MODELS:
        row = neural.loc[model]
        values = [LABELS[model], f"{_number(row.macro_auroc)} ± {_number(row.seed_auroc_sd)}"]
        if dataset == "velmeshev":
            values += [_interval(row.conditional_ci_low, row.conditional_ci_high)]
        values += [_number(row.macro_balanced_accuracy), _number(row.knn_purity_k30)]
        rows.append(values)
    pca = data["pca"][dataset]["evaluation"]
    values = [LABELS["pca50"], f"{_number(pca['macro_auroc'])} · SD=NA"]
    if dataset == "velmeshev":
        ci = pca["conditional_ci"]
        values += [_interval(ci["low"], ci["high"])]
    values += [_number(pca["macro_balanced_accuracy"]), _number(pca["knn_purity_k30"])]
    rows.append(values)
    return _table(headers, rows)


def _best_rows(data, dataset):
    frame = data["tables"]["model_comparison"].loc[lambda p: p.dataset.eq(dataset)]
    best_gnn = frame.loc[frame.model.isin(GNNS)].sort_values("macro_auroc", ascending=False).iloc[0]
    baseline = frame.loc[frame.model.isin(["gcn", "mlp"])].sort_values("macro_auroc", ascending=False).iloc[0]
    pca = data["pca"][dataset]["evaluation"]
    best_reference = (LABELS[baseline.model], float(baseline.macro_auroc))
    if pca["macro_auroc"] > best_reference[1]:
        best_reference = (LABELS["pca50"], float(pca["macro_auroc"]))
    return best_gnn, best_reference


def _c3(data, dataset):
    table = data["tables"]["c3_summary"].loc[lambda p: p.dataset.eq(dataset) & p.normalization.eq("library_fixed")].set_index("model")
    rows = []
    for model in MODELS:
        row = table.loc[model]
        rows.append([LABELS[model], _number(row.c3_effect, 6),
                     _interval(row.conditional_ci_low, row.conditional_ci_high, 6),
                     f"{int(row.positive_donors)}/{int(row.donors)}"])
    pca = data["pca"][dataset]["completion"]["perturbation"]
    return [_table(["모델", "Marker−대조 효과", "저장된 조건부 95% 구간", "양의 효과 donor/line"], rows), "",
            f"PCA50 고정 참조의 **저장된 평균 효과는 {_number(pca['c3_mean_donor_effect'], 6)}**, 양의 효과는 {pca['c3_positive_donors']}/{pca['c3_donors']} donor/line이다. 이는 `completion.json`의 기존 평균이며 새 CI나 seed SD를 계산하지 않았다."]


def _same_or_named(values):
    if len(set(values.values())) == 1:
        return str(next(iter(values.values())))
    return "; ".join(f"{LABELS[k]} {v}" for k, v in values.items())


def _c4(data, dataset):
    ranks = data["tables"]["c4_summary"].loc[lambda p: p.dataset.eq(dataset) & p.normalization.eq("library_fixed")]
    status = data["tables"]["c4_query_status"].loc[lambda p: p.dataset.eq(dataset) & p.normalization.eq("library_fixed")]
    audit = data["tables"]["input_audit"].loc[lambda p: p.dataset.eq(dataset) & p.normalization.eq("library_fixed")]
    genes, factors = GENES[dataset]
    rows, coverage = [], []
    for gene in genes:
        for factor in factors:
            part = ranks.loc[ranks.gene.eq(gene) & ranks.factor.eq(factor)].set_index("model")
            rows.append([gene, f"×{factor:g}"] + [_number(part.loc[model, "rank_conditional_on_valid"]) if model in part.index else "NA" for model in MODELS])
            local = status.loc[status.gene.eq(gene) & status.factor.eq(factor)]
            by_model = {model: local.loc[local.model.eq(model)].set_index("status").query_conditions.to_dict() for model in MODELS}
            total = {model: int(sum(counts.values())) for model, counts in by_model.items()}
            column = lambda name: {model: int(by_model[model].get(name, 0)) for model in MODELS}
            inspected = audit.loc[audit.gene.eq(gene) & audit.factor.eq(factor)]
            changed = inspected.loc[inspected.actual_delta_count_audit.ne(0)]
            no_bin_change = int(changed.input_audit_status.eq("input_transform_no_change").sum())
            donors = part.valid_donors.astype(int)
            donor_text = str(donors.iloc[0]) if donors.nunique() == 1 else f"{donors.min()}–{donors.max()}"
            coverage.append([gene, f"×{factor:g}", _same_or_named(total), _same_or_named(column("computed")),
                             _same_or_named(column("zero_input_change")), _same_or_named(column("insufficient_controls")),
                             donor_text, f"{no_bin_change}/{len(changed)}"])
    return [_table(["유전자", "입력 배수"] + [LABELS[m] for m in MODELS], rows), "",
            "**분모와 실제 입력 변화** — 아래 query-condition 수는 모델당 값이다. Fold·유형·query·학습 seed가 반복된 계산 항목이며 독립 donor 수가 아니다.", "",
            _table(["유전자", "배수", "전체 q", "유효 q", "원 count 변경0", "대조 부족", "유효 donor/line", "CGC bin 불변/raw 변경>0"], coverage), "",
            "유효 donor/line은 세 유형·세 training seed·반복 fold를 통틀어 한 번 이상 유효한 q가 있었던 고유 그룹 수다. 각 seed에서 항상9명/3 line 모두 유효했다는 뜻은 아니다.", "",
            "주순위는 원 count가 실제로 바뀌고 대조가 충분했던 q에 조건부다. CGCompass에서 raw count가 바뀌어도 51-quantile bin이 같을 수 있으며, 이런 q는 주순위에 그대로 포함된다. 마지막 열은 원 count가 바뀐 모든 audit q를 분모로 하므로 주순위의 유효 q 분모와 다르다."]


def _runtime_text(summary):
    report = summary / "report.md"
    current = report.read_text() if report.exists() else ""
    start = current.find("## 실행 장치와 비용의 해석")
    end = current.find("## velmeshev 모델 비교", start)
    if MARKER not in current and start >= 0 and end > start:
        return current[start:end].rstrip()
    technical = summary / "technical_details.md"
    if technical.exists():
        value = technical.read_text()
        if RUNTIME_START in value and RUNTIME_END in value:
            return value.split(RUNTIME_START, 1)[1].split(RUNTIME_END, 1)[0].strip()
    return "원 runtime 전체 표는 [backend별 비용 요약](tables/runtime_by_backend.tsv)과 [run별 기록](tables/runtime.tsv)을 참고한다."


def _technical(data, runtime):
    summary, pipeline = data["summary"], data["pipeline"]
    relative_report = summary.relative_to(ROOT) / "report.md"
    backup_report = BACKUP / "documents_before" / relative_report
    backend = ROOT / "Common/docs/gnn_execution_backends_20261111.md"
    lines = [DETAIL_MARKER, f"# {pipeline} · 실행 환경과 기술 기록", "",
             "[주보고서](report.md)는 결과와 해석을 중심으로 정리했다. 이 문서는 기존 실행 장치·runtime·backend·정정 이력과 세부 제약을 보존한다. 표의 값은 원 저장 자료를 그대로 읽었다.", "",
             "## 실행 환경", "",
             _table(["항목", "실제 환경"], [
                 ["서버", "d6"], ["학습", f"`{ROOT}/.envs/gnn/` · Python3.10.22 · PyTorch2.0.1 · TensorFlow-CPU2.15.1 · Spektral0.6.2 · PyG2.5.3"],
                 ["평가·표·추가 보고서", f"`{ROOT}/.envs/analysis/` · Python3.10.22 · NumPy1.26.4 · SciPy1.14.1 · scikit-learn1.5.2"],
                 ["결과 절대경로", f"`{summary}`"], ["평가 계약", "shared_supported128_v2; CPU canonical readout와 frozen raw-count 재입력"]]), "",
             "학습은 CPU·공유 GPU·메모리 제한·재개 경로가 섞여 있다. `.envs/gnn`은 기존 환경에 의존성을 보강한 overlay이며 원 환경을 전면 교체한 별도 학습 궤적이라고 표현하지 않는다.", "",
             "## 입력·분할·학습 범위", "",
             "공통22,838 gene symbol 매핑 뒤 원본 전체 library 크기를 분모로 logCP10K를 계산했다. 실제 학습은 HVG variance와 사전 지정 C4 표적8개를 포함한512유전자다. CGCompass는 이 중128 gene+CLS를 사용하며 공식 text/TF/염색체 prior와 전체 주분석 cohort에서 label-free로 계산한 공발현 edge를 결합했다.", "",
             "PCA15 첫 축 순서의256-cell 고정 context를 쓴다. Tail filler는 graph context에만 참여하고 loss·최종 cell 출력에서 제외한다. ScGAE는 full-cohort label-free 평균·표본 표준편차(ddof1)를 고정해 gene-wise scaling하며 교란 후에도 같은 통계를 쓴다.", "",
             "Neural 표현은 CGCompass64차원, 다른 다섯 조건32차원이고 PCA 참조는50차원이다. Update3,000회가 모델별 계산량·수렴·dropout/재개 궤적의 동등성을 보장하지 않는다. 원논문 전체 graph·폭·일정의 정확한 수치 재현 실험이 아니다.", "",
             "P1은 모델별 representation loss·stage를 보존한 compact 방법 비교다. P2는 해당 encoder를 훈련 donor label 기반 BCE+logit ranking의 공통 진단 목표로 학습했다. P1/P2 사이에는 loss 외에도 stage·head·optimizer·backend 차이가 있어 loss-only 인과효과 비교가 아니다.", "",
             "## 평가 수식과 집계", "",
             "질환 점수는 같은 cell type 안에서 donor/line 평균 표현을 만들고, 훈련 donor에서만 fit한 scaler·고정 logistic probe로 heldout donor를 평가한 값이다. 원래 fold 평균→세 유형 동일가중→training seed 평균 순서를 유지했다. AUROC seed SD는 세 checkpoint 사이의 변동이며 donor 신뢰구간과 다르다.", "",
             "Velmeshev의 저장 구간은 고정 checkpoint/probe 예측에 조건부인 donor-block bootstrap1000회다. Perez의 반복되는6 line에서는 질환 AUROC 신뢰구간을 제시하지 않았다. 별도로 저장된 Perez C3 구간은6 line의 탐색적 조건부 구간이다.", "",
             "주 kNN 순도는 cosine k30, 같은 donor를 이웃 후보에서 뺀 기존 reference panel 결과다. 추가 분석1의 train reference/heldout query 순도와 후보 풀·가중치가 다르므로 수치를 섞지 않는다.", "",
             "C3는 훈련 세포에서 정한 목표 유형 marker10개에 원 library1%만큼 RNA를 추가하고 같은 총 RNA를 바꾼 대조와 비교했다. C4는 대조군의 raw input 표적값을 바꾸고 train donor에서 만든 질환 축에 투영했다. Marker·대조 후보는 모든 모델이 함께 지원하는128 gene이며 query cap2/group/type·대조20개다. 주표는 library_fixed, 재정규화 민감도 결과는 원 TSV에 보존한다.", "",
             "C4 rank는 대조 투영 대비 상대 순위다. Rank0.5는 대조 중앙이고 rank>0.5가 축 투영의 양수·생물학적 성공·인과적 유전자 반응을 뜻하지 않는다. 축 투영의 부호와 원 count·bin 변경 상태를 각각 읽어야 한다. 입력값 교란은 측정된 유전자 perturbation 반응을 예측해 검증한 실험이 아니다.", "",
             "## 원 실행 장치·정정 이력", "", RUNTIME_START, runtime, RUNTIME_END, "",
             "## 원자료와 보존 기록", "",
             f"- {_link(backend, 'backend와 CPU 평가 경로', summary)}",
             "- [Run별 runtime·optimizer·architecture](tables/runtime.tsv) · [Backend별 비용](tables/runtime_by_backend.tsv)",
             "- [C3 양성 대조 원집계](tables/c3_summary.tsv) · [C4 rank 원집계](tables/c4_summary.tsv) · [C4 상태 분모](tables/c4_query_status.tsv)",
             "- [CGCompass count→bin audit](tables/input_audit.tsv) · [C3 marker 지원 audit](tables/c3_input_audit.tsv)",
             f"- {_link(BACKUP / 'before.json', '이번 문서 편집 전 원파일 SHA', summary)}"]
    if backup_report.exists():
        lines.append(f"- {_link(backup_report, '편집 전 주보고서 원본', summary)}")
    lines += ["", "이 문서의 preserved-runtime 구간은 최초 주보고서에서 한 번 가져와 유지한다. 같은 renderer를 다시 실행해도 이력·백업 내용을 뒤에 중복 추가하지 않는다.", ""]
    return "\n".join(lines)


def _umap_lines(data, dataset):
    pipeline, umap = data["pipeline"], data["umap"][dataset]
    lines = ["### 4. UMAP · 같은 세포를 일곱 표현으로 보기", ""]
    if umap is None:
        return lines + ["이 실행의 UMAP은 아직 생성되지 않았다. 학습·주지표·C3/C4 완료와 UMAP 생성은 별도 단계다. 다음 명령으로 기존 임베딩의 시각화를 만들 수 있다.", "",
                        "```bash", f"cd '{ROOT}'",
                        f".envs/analysis/bin/python Common/scripts/97_plot_gnn_umap_panels.py --run-id {data['run_id']} --pipeline {pipeline} --dataset {dataset}",
                        "```", ""]
    lines += [f"![{pipeline} {dataset} seven-model UMAP](figures/umap/{dataset}_seven_model_umap.png)", "",
              "각 열은 별도로 fit한 cosine UMAP이며 열 안의 cell type·condition 두 행은 같은 좌표다. 모델 간 축·회전·군집 간 거리는 정렬되지 않았다. 이 그림의 질환 분리가 정량 AUROC나 독립 shift 검증을 대신하지 않는다.", "",
              f"학습 seed20261111의 `{'all_splits' if pipeline == 'P1' else umap['selected_encoder_split']}` 한 표현을 고정했다. 이 그림은 {umap['cells']:,}개 전체 주분석 세포를 포함하므로 훈련 세포도 들어 있다. UMAP 설정은 cosine·k30·min_dist0.3·seed20261112다.", ""]
    if pipeline == "P2":
        lines += [f"[Heldout {umap['heldout_cells']:,}세포 보조 그림](figures/umap/{dataset}_seven_model_umap_heldout.png)은 같은 전체-cohort 좌표와 축에서 heldout 세포만 표시했다. UMAP을 다시 fit한 새 donor 검증 그림이 아니다.", ""]
    return lines + [f"[UMAP PDF](figures/umap/{dataset}_seven_model_umap.pdf) · [세포별 좌표](tables/umap/{dataset}/coordinates.tsv.gz) · [입력 SHA·분할·설정](tables/umap/{dataset}/manifest.json)", ""]


def _main(data):
    pipeline, summary = data["pipeline"], data["summary"]
    title = "기존 학습 목표로 비교한 GNN 파일럿" if pipeline == "P1" else "공통 진단 학습 목표로 비교한 GNN 파일럿"
    purpose = ("모델별 기존 representation loss를 사용했을 때, 어떤 방법의 표현이 질환 구분과 세포 유형·입력 변화 정보를 함께 보존하는지 확인했다."
               if pipeline == "P1" else
               "네 GNN encoder를 같은 진단 label 기반 BCE+ranking 목표로 학습했을 때, 어떤 표현이 heldout donor의 질환을 구분하며 세포 유형과 입력 변화에도 반응하는지 확인했다.")
    lines = [MARKER, f"# {pipeline} · {title}", "",
             "서버: **d6** · 분석 자료: **Velmeshev·Perez singlets** · 실행: **`" + data["run_id"] + "`**  ",
             "학습: **`.envs/gnn/`** · 평가·보고서: **`.envs/analysis/`**  ",
             f"결과 절대경로: **{summary}**  ",
             f"상태: **학습·평가·C3/C4 {data['completed_jobs']}/{data['expected_jobs']}개 완료**, 세 training seed와 전체 지정 fold를 포함한다. PCA50은 별도의 고정 참조다.", "",
             purpose, "",
             "## 먼저 볼 결과", ""]
    for dataset in DATASETS:
        best, baseline = _best_rows(data, dataset)
        lines.append(f"- **{DATA_NAMES[dataset]}:** 평균 AUROC가 가장 높은 GNN은 **{LABELS[best.model]}**이었다({_number(best.macro_auroc)} ± {_number(best.seed_auroc_sd)}). 보조 기준선 중 최고 평균은 **{baseline[0]}**에서 관찰됐다({_number(baseline[1])}).")
    if pipeline == "P1":
        lines += ["", "자료에 따라 GNN의 순서가 달랐고, 두 자료 모두 더 단순한 기준선이 최고 GNN보다 높았다. 이번 결과만으로 GNN의 추가 이득이나 한 구조의 우월성이 입증된 것은 아니다.", ""]
    else:
        lines += ["", "scGNN 2.0의 질환 점수는 높았지만 cell-type kNN 순도와 marker 양성 대조 반응은 함께 높지 않았다. 질환 분류 점수 하나만으로 생물학적으로 가장 좋은 표현이라고 결론내리지 않는다. 두 자료 모두 기준선의 최고 평균이 최고 GNN보다 높았다.", ""]
    lines += ["## 분석 방법과 범위", "",
              _table(["항목", "Velmeshev", "Perez"], [
                  ["조직·조건", "사후 뇌 PFC · ASD/control", "피질 오가노이드150 DIV · Dup15q/control"],
                  ["이번 주분석", "12,608세포 · L2/3·L4·L5/6", "10,148세포 · L2-3·L4·L5-6"],
                  ["독립 비교 단위", "21 donor · ASD12/control9", "6 iPSC line · 조건별3"],
                  ["고정 분할", "Donor 단위3-fold", "9개 leave-pair-out · 같은6 line 반복"],
                  ["유전자·표현", "512 gene; CGCompass128+CLS", "512 gene; CGCompass128+CLS"],
                  ["학습 예산", "조건별3,000 update ×3seed", "조건별3,000 update ×3seed"]]), "",
              "세포 수가 많아도 비교의 반복 단위는 donor/line이다. 이번 자료는 원 singlet 전체의 모든 영역·DIV·cell type을 포함하지 않는다. Perez의6 line은 분석 그룹으로 처리했으며 서로 다른6명에게서 유래했는지는 확인되지 않았다. 반복 fold나 학습 seed를 독립 환자 수로 늘려 세지 않는다.", "",
              "각 모델의 cell embedding을 같은 유형 안에서 donor별로 평균내고, 같은 train/test donor 분할과 고정 logistic probe로 질환을 평가했다. Probe의 scaler·분류기 fitting에는 훈련 donor만 사용했다. AUROC는 무작위 순위0.5를 기준으로 보고, BA는 두 조건의 recall을 같은 비중으로 평균한 진단 분류 점수다.", "",
              "주 AUROC는 fold 평균→세 cell type 동일가중→세 training seed 평균이다. 표의 ±는 세 seed의 표본SD다. **Velmeshev의 조건부 구간은 고정 checkpoint·probe 예측을 전제로 한 donor-block bootstrap1000회**이며 seed SD와 다르다. Perez 질환 AUROC에는6 line의 반복 pair를 독립으로 취급한 신뢰구간을 붙이지 않았다.", "",
              "전체 주분석 cohort의 발현으로 만든 feature·graph·encoder를 사용하는 **transductive 평가**다. 진단 label의 학습·평가는 donor로 분리했다. " +
              ("P2 encoder의 진단 loss와 downstream probe 모두 heldout donor label을 사용하지 않았다. " if pipeline == "P2" else
               "P1 encoder는 진단 label을 사용하지 않고 표현을 학습했다. ") +
              "다만 test donor의 발현은 feature·graph·context에 포함되므로 새 donor 발현까지 제외한 encoder 일반화 검증은 아니다. 256-cell 고정 context·compact 폭을 사용했고, 원 논문 전체 모델을 재현한 실험도 아니다.", ""]
    for dataset in DATASETS:
        best, baseline = _best_rows(data, dataset)
        lines += [f"## {DATA_NAMES[dataset]}", "", "### 1. 질환 구분과 세포 유형 보존", "",
                  "질환 AUROC/BA와 cell-type kNN은 서로 다른 질문이다. kNN 순도가 높다는 것은 가까운 이웃의 유형이 잘 맞는다는 뜻이며, 질환 shift를 가장 잘 잡는다는 뜻까지 포함하지 않는다.", "",
                  "<!-- gnn-main-number-table: model_comparison + fixed_pca_completion -->",
                  _comparison_table(data, dataset), "",
                  f"네 GNN 중 관찰된 평균 AUROC가 가장 높은 모델은 **{LABELS[best.model]}**이었다. 이는 이 cohort·예산에서 얻은 순서이며 유의한 우승이나 구조만의 효과를 확정하지 않는다.", "",
                  f"![{pipeline} {dataset} seven-model overview](figures/{dataset}_model_overview.png)", "",
                  "**그림 읽기:** 왼쪽은 일곱 모델의 질환 AUROC와 세 seed SD, 오른쪽은 기존 cross-donor kNN 순도 평균이다. PCA50에는 seed SD가 없고, kNN 오류막대도 새로 추정하지 않았다. 위 표의 Velmeshev 조건부 구간과 AUROC 그림의 seed 오류막대는 다르다.", "",
                  f"[Overview PDF](figures/{dataset}_model_overview.pdf) · [기존 AUROC 그림](figures/{dataset}_auroc.png) · [저장된 비교표](tables/model_comparison.tsv)", "",
                  "### 2. C3 · Marker 양성 대조", "",
                  "훈련 donor에서 정한 목표 유형 marker10개의 발현을 높였을 때, 같은 총 RNA 양을 바꾼 대조 유전자보다 목표 유형 중심에 더 가까워지는지 확인했다. 표는 marker의 cosine 거리 개선에서 대조의 개선을 뺀 값이다. 양수이면 이 양성 대조 방향으로 더 반응한 것이다.", "",
                  f"![{pipeline} {dataset} marker positive control](figures/{dataset}_c3.png)", "",
                  "주표는 `library_fixed` 조건이다. 효과 크기와 양의 효과를 보인 독립 donor/line 수를 함께 읽는다.", ""]
        lines += _c3(data, dataset)
        lines += ["", "저장된 C3 구간은 seed·유형쌍을 donor 안에서 먼저 묶은 뒤 진단별 donor 블록을 재표집한 조건부 구간이다. Perez C3의6 line 구간은 탐색적이며, 위 질환 AUROC 표에 Perez 신뢰구간을 제시하지 않은 것과 구별한다.", "",
                  "### 3. C4 · 단일 유전자 입력 변화", "",
                  "Heldout 대조군 세포에서 표적 하나의 raw count를 바꾸고, 임베딩 이동을 훈련 donor에서 만든 질환 축에 투영했다. 같은 실제 count 변경량을 맞춘 대조 유전자20개와 비교한 상대 순위를 제시한다.", "",
                  f"![{pipeline} {dataset} single-gene input sensitivity](figures/{dataset}_c4.png)", "",
                  "**0.5는 대조 중앙이다. 높은 rank는 생물학적 성공 확률이 아니며, rank>0.5가 질환 축의 양의 방향이라는 뜻도 아니다.** 축 투영 부호와 대조 대비 순위는 별개다. 아래는 원 count 변경과 대조가 유효했던 경우에만 조건부인 저장 rank다.", ""]
        lines += _c4(data, dataset)
        if dataset == "perez":
            lines += ["", "Perez의 유효 독립 대조군 line은 각 표적에서3개뿐이다. 유효 q가 적은 행은 특히 조심해서 읽어야 하며, 반복된9 LPO와 세 seed가 독립 line 수를 늘려 주지 않는다."]
        else:
            lines += ["", "여기서 유효 donor는 대조군9명이다. 반복된 유형·배수·seed·query를 별도 donor로 세지 않는다."]
        lines += ["", "원 count 변경0은 입력 변화가 없었던 경우이므로 유전자 효과를 검정한 사례가 아니다. 대조 부족은 rank 계산에서 제외됐고, bin 불변은 CGCompass의 입력 변환 민감도 한계로 구별한다.", "",
                  "[유전자·배수별 rank 원집계](tables/c4_summary.tsv) · [모든 상태 분모](tables/c4_query_status.tsv) · [Count→bin audit](tables/input_audit.tsv)", ""]
        lines += _umap_lines(data, dataset)
    lines += ["## 최종 결론과 남은 판단", ""]
    if pipeline == "P1":
        lines += ["P1에서는 Velmeshev의 scNET, Perez의 scGAE가 네 GNN 중 질환 AUROC 평균이 높았다. 하나의 GNN이 두 자료에서 일관되게 가장 높지는 않았고, PCA50·MLP 같은 기준선의 우위도 확인됐다. 이번 조건에서 복잡한 graph 구조의 추가 이득이 입증됐다고 결론내리기 어렵다.", "",
                  "차용할 구조는 질환 AUROC 순서와 함께 cell type 보존·C3 양성 대조·C4 실제 입력 변경 coverage를 보고 좁혀야 한다. Marker 반응이 좋다는 사실이나 특정 표적 rank가 높다는 사실 하나만으로 질환 모델을 선정하지 않는다.", ""]
    else:
        lines += ["P2에서는 scGNN 2.0이 두 자료 모두 네 GNN 중 질환 AUROC 평균이 가장 높았다. 다만 낮은 cell-type kNN 순도와 작거나 음수인 C3 반응을 함께 고려해야 한다. 진단 감독학습에 유용한 표현이라는 결과와, 세포의 생물학적 상태를 폭넓게 보존한다는 결론은 구별한다.", "",
                  "기준선을 포함하면 Velmeshev는 PCA50, Perez는 MLP가 최고 GNN보다 AUROC 평균이 높았다. 현재의 관찰 순서만으로 GNN 구조의 우월성이나 scGNN 구조 차용의 최종 결정을 확정하지 않는다.", ""]
    lines += ["- P1/P2 사이에는 loss뿐 아니라 학습 stage·head·optimizer·backend 차이도 있다. 두 보고서의 차이를 loss 하나의 인과효과로 읽지 않는다.",
              "- 512유전자·256-cell context의 compact variants이며 CGCompass는128 gene+CLS다. Neural readout도32차원과64차원이 다르다. 원논문 전체 방법의 수치 재현이나 구조 하나만 바꾼 대조 실험이 아니다.",
              "- 전체 cohort 발현을 사용하는 transductive 평가다. Perez의6 line, 재사용 fold와 세 seed를 독립 환자로 세지 않는다.",
              "- C3/C4는 frozen 모델의 입력 민감도 검사다. 실제 유전자 perturbation을 측정해 예측 정확도를 검증하거나 질환의 인과 기전을 확인한 결과는 아니다.",
              "- 진단 label을 사용한 전체 pipeline을 다시 학습하는 순열검정은 수행하지 않았다. 저장된 조건부 구간을 모델 우승의 p/q값으로 바꾸어 해석하지 않는다.", "",
              "## 추가 분석과 검증 자료", "",
              "조건 내 cell type 보존과 공변량 대비 추가 설명력은 별도 post-hoc 분석으로 저장했다. 표본·reference pool·평가 질문이 달라 이 보고서의 main 수치에 섞지 않았다.", ""]
    extra = ROOT / "GNN_pilot" / pipeline / "results/extra_exp"
    independent = ROOT / "Common/reports/gnn_benchmark" / f"{pipeline.lower()}_complete_independent_review_20261112"
    for label, path in [("추가 분석 안내", extra / "README.md"),
                        ("추가1 · 조건 내 세포 유형 보존", extra / "01_cell_type_preservation/report.md"),
                        ("추가2 · 공변량 대비 추가 설명력", extra / "02_covariate_increment/report.md"),
                        ("학습·runtime·backend·정정 이력", summary / "technical_details.md"),
                        ("최종 독립 검토", independent / "report.md"),
                        ("독립 검증 원기록", independent / "validation.json"),
                        ("주집계 채택 조건과 완료표", summary / "tables/job_status.tsv"),
                        ("원래 실행 계약", ROOT / "Common/reports/gnn_execution_20261111" / data["run_id"] / "execution_contract.json")]:
        if path.exists() or path.name == "technical_details.md":
            lines.append("- " + _link(path, label, summary))
    if pipeline == "P1":
        evidence = _json(independent / "summary.json")
        lines += ["", f"P1 독립 검토는36개 완료 실행과 {evidence['checks']:,}개 검사를 확인했다. 이번 문서 갱신은 저장 수치와 기존 그림을 다시 배열한 작업이며 학습·평가·bootstrap을 반복하지 않았다.", ""]
    else:
        evidence = _json(independent / "validation.json")
        lines += ["", f"P2 독립 검토는216개 완료 실행과 {evidence['total_serialized_checks']:,}개 직렬화된 검사를 확인했다. 이번 문서 갱신은 저장 수치와 기존 그림을 다시 배열한 작업이며 학습·평가·bootstrap을 반복하지 않았다.", ""]
    return "\n".join(lines)


def _overview_cached(pipeline, run_id):
    proof_path = BACKUP / "figure_validation.json"
    if not proof_path.exists():
        return False
    proof = _json(proof_path)
    saved = proof.get("pipelines", {}).get(pipeline)
    if proof.get("run_id") != run_id or not saved:
        return False
    module = ROOT / "Common/src/asd_ndd/gnn_benchmark/main_report_figures.py"
    if proof.get("module_sha256") != _sha(module):
        return False
    for path, digest in saved["inputs_sha256"].items():
        if not Path(path).exists() or _sha(path) != digest:
            return False
    for dataset in DATASETS:
        for path, digest in saved["datasets"][dataset]["figure_sha256"].items():
            if not Path(path).exists() or _sha(path) != digest:
                return False
    return True


def _check_links(text, destination, future=()):
    missing = []
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if "://" in target or target.startswith("#"):
            continue
        path = (destination / target.split("#", 1)[0]).resolve()
        if not path.exists() and path not in future:
            missing.append(str(path))
    if missing:
        raise FileNotFoundError(f"Missing report links: {missing}")


def _atomic_text(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def refresh_main_reports(run_id="run_20261111", pipelines=("P1", "P2"), figures=True):
    """Refresh only completed P1/P2 reader reports and separately named figures."""
    refreshed, skipped = [], []
    for pipeline in pipelines:
        if pipeline not in VERSIONS:
            raise ValueError("Unknown pipeline; expected P1/P2.")
        data = _load(pipeline, run_id)
        if not data["complete"]:
            skipped.append({"pipeline": pipeline, "reason": "not_all_main_qualified_jobs_complete"})
            continue
        summary = data["summary"]
        before = _snapshot(summary, data["pca"])
        if figures and not _overview_cached(pipeline, run_id):
            from .main_report_figures import render_overview_figures
            render_overview_figures(pipeline, run_id)
        for dataset in DATASETS:
            for extension in ("png", "pdf"):
                if not (summary / f"figures/{dataset}_model_overview.{extension}").exists():
                    raise FileNotFoundError("Overview is missing; use figures=True once.")
        runtime = _runtime_text(summary)
        technical, main = _technical(data, runtime), _main(data)
        _check_links(technical, summary, future={(summary / "report.md").resolve()})
        _check_links(main, summary, future={(summary / "technical_details.md").resolve()})
        if main.count(MARKER) != 1 or technical.count(RUNTIME_START) != 1 or technical.count(RUNTIME_END) != 1:
            raise ValueError("Report markers are not unique.")
        _atomic_text(summary / "technical_details.md", technical)
        _atomic_text(summary / "report.md", main)
        for path, digest in before.items():
            if _sha(path) != digest:
                raise ValueError(f"A protected existing table/figure changed: {path}")
        refreshed.append({"pipeline": pipeline, "report": str(summary / "report.md"),
                          "technical_details": str(summary / "technical_details.md"),
                          "completed_jobs": data["completed_jobs"],
                          "protected_files_verified": len(before), "statistics_recomputed": False,
                          "main_sha256": _sha(summary / "report.md"),
                          "technical_sha256": _sha(summary / "technical_details.md")})
    return {"status": "complete" if not skipped else "partial_or_skipped", "layout": LAYOUT,
            "refreshed": refreshed, "skipped": skipped}
