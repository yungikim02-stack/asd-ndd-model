"""Describe an already computed train-only coexpression graph.

This module reads saved graph files and summary counts. It does not open RNA,
fit a network, modify existing v4 results, or start any model training.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo


def _path(root, value):
    value = Path(value)
    return value if value.is_absolute() else root / value


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _json(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   default=_json_default, allow_nan=False) + "\n")
    temporary.replace(path)


def _table(rows, columns):
    lines = ["| " + " | ".join(label for _, label in columns) + " |",
             "|" + "---|" * len(columns)]
    for row in rows:
        values = []
        for key, _ in columns:
            value = row[key]
            if isinstance(value, (int, float)) and float(value).is_integer():
                value = f"{int(value):,}"
            values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _link(report, target, label):
    return f"[{label}]({Path(os.path.relpath(target, report)).as_posix()})"


def _figures(report, rows, union, degree, train_donors, train_cells, nodes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    import numpy as np

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white"})
    target = report / "figures"
    target.mkdir(parents=True, exist_ok=True)
    outputs = {}

    def save(figure, name):
        for extension in ("png", "pdf"):
            figure.savefig(target / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(figure)
        outputs[name] = f"figures/{name}.png"

    fig, ax = plt.subplots(figsize=(13, 5.1))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    ax.text(.02, .98, "Train-only gene coexpression graph", fontsize=18,
            color="#193a50", weight="bold", va="top")
    descriptions = [
        ("Raw RNA counts", f"{train_donors:,} training donors\n{train_cells:,} training cells"),
        ("Pseudobulk profiles", "Donor x study x region\nSeparate cell types"),
        ("Nuisance adjustment", "Study-region; age; log(age+1)\nSex; equal donor weights"),
        ("Donor profiles", "Average adjusted profiles\nOne row per donor / cell type"),
        ("Sparse correlations", "Mutual top-10; r >= 0.4\nStudy consistency\nDonor bootstrap"),
    ]
    xpositions = np.linspace(.02, .82, len(descriptions))
    for index, ((title, text), xpos) in enumerate(zip(descriptions, xpositions)):
        box = FancyBboxPatch((xpos, .38), .16, .32, boxstyle="round,pad=.01",
                             facecolor="#edf5f6", edgecolor="#2c7d88", linewidth=1.3)
        ax.add_patch(box)
        ax.text(xpos+.08, .63, title, ha="center", va="center", fontsize=10,
                weight="bold", color="#193a50")
        ax.text(xpos+.08, .51, text, ha="center", va="center", fontsize=8.2,
                linespacing=1.5)
        if index < len(descriptions)-1:
            ax.add_patch(FancyArrowPatch((xpos+.166, .54), (xpositions[index+1]-.012, .54),
                arrowstyle="-|>", mutation_scale=13, color="#53727e", linewidth=1.3))
    ax.text(.02, .23, f"Retain all {nodes:,} gene nodes; unsupported genes remain isolated.",
            color="#193a50", fontsize=11)
    ax.text(.02, .12, "Validation/test donors, diagnosis labels, and SysVI embeddings are not graph inputs.",
            color="#52616b", fontsize=10)
    ax.text(.02, .045, "Node text features and disease-gene prior stay unchanged. No model is retrained here.",
            color="#52616b", fontsize=10)
    save(fig, "graph_pipeline")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(rows)); width = .24
    for offset, key, label, color in (
        (-1, "mutual_candidates", "Mutual top-k candidates", "#bacbd0"),
        (0, "study_consistent_candidates", "After study consistency", "#68a7b0"),
        (1, "edges", "After donor bootstrap", "#146b78")):
        values = [int(row[key]) for row in rows]
        bars = ax.bar(x + offset*width, values, width, label=label, color=color)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{value:,}",
                    ha="center", va="bottom", fontsize=8, rotation=0)
    ax.set(xticks=x, xticklabels=[f"{row['cell_type']}\n{row['donors']} donors" for row in rows],
           ylabel="Undirected gene pairs", title="Graph filtering within each cell type")
    ax.margins(y=.18); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "cell_type_edge_counts")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    positive = degree[degree > 0]
    if len(positive):
        upper = max(2, int(positive.max())+1)
        bins = np.unique(np.r_[1, np.geomspace(1, upper, 25), upper])
        axes[0].hist(positive, bins=bins, color="#2c7d88", edgecolor="white")
        axes[0].set_xscale("log")
    else:
        axes[0].text(.5, .5, "No retained edges", transform=axes[0].transAxes,
                     ha="center", va="center")
    axes[0].set(xlabel="Degree among connected genes (log scale)", ylabel="Gene count",
                title="Union graph degree")
    values = [int((degree>0).sum()), int((degree==0).sum())]
    bars = axes[1].bar(["Connected", "Isolated"], values, color=["#2c7d88", "#cbd3d8"])
    for bar, value in zip(bars, values):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                     f"{value:,}\n({100*value/nodes:.1f}%)", ha="center", va="bottom")
    axes[1].set(ylabel="Gene count", title=f"All {nodes:,} input genes retained")
    axes[1].margins(y=.2); fig.tight_layout(); save(fig, "gene_degree_and_isolates")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    overlap = int(union["overlap_edges"])
    values = [int(union["mapkg_edges"])-overlap, overlap, int(union["edges"])-overlap]
    bars = ax.bar(["MAP-KG only", "Shared gene pairs", "Coexpression only"], values,
                  color=["#acb9c8", "#146b78", "#61a6ad"])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{value:,}",
                ha="center", va="bottom")
    ax.set(ylabel="Undirected gene pairs", title="Overlap with the existing MAP-KG gene graph")
    ax.margins(y=.2); fig.tight_layout(); save(fig, "mapkg_edge_overlap")
    return outputs


def write_report(root, settings, summary):
    """Render graph construction evidence, without fitting or training anything."""
    import numpy as np
    import pandas as pd

    root = Path(root).resolve()
    report = _path(root, settings.get("report", "reports/coexpression_20261202")).resolve()
    assets = _path(root, settings.get("assets", settings.get("asset", "assets/coexpression_20261202"))).resolve()
    output = _path(root, settings.get("output", "results/coexpression_20261202")).resolve()
    if root.name != "v4" or not report.is_relative_to(root):
        raise ValueError("The new graph report must remain inside v4")
    if report.name != "coexpression_20261202":
        raise ValueError("Refusing to overwrite a report outside the new coexpression experiment")
    report.mkdir(parents=True, exist_ok=True)
    tables = report / "tables"; tables.mkdir(parents=True, exist_ok=True)
    node_path, edge_path = assets / "nodes.tsv", assets / "edges.tsv"
    node_table = pd.read_csv(node_path, sep="\t", keep_default_na=False)
    edges = pd.read_csv(edge_path, sep="\t", keep_default_na=False)
    nodes = int(summary["nodes"])
    union = summary["union"]
    rows = [dict(row) for row in summary["cell_type_stats"]]
    if len(node_table) != nodes or len(edges) != int(union["edges"]):
        raise ValueError("Saved graph row counts do not match the completed summary")
    indices = edges[["source_index", "target_index"]].to_numpy(dtype=np.int64)
    if len(indices) and ((indices < 0).any() or (indices >= nodes).any()
                         or (indices[:,0] == indices[:,1]).any()):
        raise ValueError("Invalid saved gene edge endpoints")
    degree = np.bincount(indices.ravel(), minlength=nodes)
    if int((degree>0).sum()) != int(union["connected_genes"]) or int((degree==0).sum()) != int(union["isolates"]):
        raise ValueError("Saved graph connectivity does not match its summary")
    figures = _figures(report, rows, union, degree, int(summary["train_donors"]),
                        int(summary["train_cells"]), nodes)
    pd.DataFrame(rows).to_csv(tables / "cell_type_summary.tsv", sep="\t", index=False)
    pd.DataFrame({"gene_id":node_table.gene_id, "degree":degree}).to_csv(
        tables / "gene_degrees.tsv", sep="\t", index=False)
    _json(report / "graph_summary.json", summary)
    _json(report / "configuration.json", settings)
    protocol = summary.get("protocol_hash", summary.get("protocolhash", summary.get("execution_binding", "see graph manifest")))
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
    connected, isolated, total = (int(union[key]) for key in ("connected_genes", "isolates", "edges"))
    overlap, old_edges = int(union["overlap_edges"]), int(union["mapkg_edges"])
    proportion_new = overlap / total if total else 0.
    proportion_old = overlap / old_edges if old_edges else 0.
    columns = [("cell_type","세포 유형"),("donors","사용 donor"),
        ("units","pseudobulk 단위"),("cells","사용 세포")]
    if all("expression_eligible_genes" in row for row in rows):
        columns.append(("expression_eligible_genes","CPM 기준 통과 유전자"))
    columns += [("eligible_genes","CPM·잔차 변동 통과 유전자"),
        ("mutual_candidates","상호 top-k 후보"),("study_consistent_candidates","연구별 일관성 통과"),
        ("edges","최종 연결")]
    main_table = _table(rows, columns)
    overview = _table([dict(nodes=nodes, edges=total, connected=connected, isolated=isolated,
                           overlap=overlap)], [("nodes","전체 노드"),("edges","최종 연결"),
        ("connected","연결된 유전자"),("isolated","고립 유전자"),("overlap","MAP-KG 공통 연결")])
    evidence = sorted(output.glob("*/edges.tsv"))
    evidence_links = " · ".join(_link(report, path, path.parent.name) for path in evidence)
    no_edges = ("현재 사전 기준을 모두 통과한 연결은 없다. 근거가 부족한 연결을 강제로 추가하지 않았으며, "
                "이 자산으로 새로운 모델 성능이 개선되었다고 해석할 수 없다.\n\n") if not total else ""
    text = f"""# 통합 RNA 데이터 기반 유전자 공발현 그래프

작성: {stamp} · 학습 서버 · 그래프 구성 결과

**학습 donor {int(summary['train_donors']):,}명의 RNA에서 유전자–유전자 연결 {total:,}개를 구성했다.** 유전자 노드 {nodes:,}개를 모두 유지했고, 그중 {connected:,}개에 연결이 있으며 {isolated:,}개는 고립 노드다. 이번 작업은 그래프 자산 생성이며, E1·E2 또는 질환 분류기를 다시 학습한 결과가 아니다.

{no_edges}기존 유전자 노드 목록도 통합 데이터에서 왔다. 이번에는 MAP-KG의 유전자 관계 대신 같은 데이터에서 추정한 **공발현 관계**를 별도 자산으로 준비했다. 노드의 BioBERT 특징·질환 설명·질환–유전자 연결·기존 v4 결과는 변경하지 않는다.

## 입력과 독립 분석 단위

Velmeshev2019·Wamsley2024·Perez2025의 세 사후 뇌 자료에서 기존 제외 정책과 donor 분할을 유지했다. 통합본의 raw RNA counts를 사용하며 SysVI의 30차원 세포 embedding이나 UMAP 좌표는 그래프 입력으로 사용하지 않는다. 진단 라벨도 연결 구성이나 유전자 필터에 사용하지 않는다.

그래프 입력 후보는 train **{int(summary['train_donors']):,} donor·{int(summary['train_cells']):,}세포**다. Validation·test donor의 발현량은 유전자 선택·상관계수·연결 선택에 사용하지 않는다. **{int(settings.get('minimum_cells_per_unit',20))}세포 미만 단위**와 **{int(settings.get('minimum_donors_per_study_region',3))} donor 미만 연구–영역 조합**을 제외하므로, 유형별 실제 사용 수는 아래 표에 따로 기록한다. 이 제외는 그래프 추정에만 적용하며 기존 전체 데이터나 모델 평가 대상을 삭제하지 않는다.

{main_table}

단위는 donor×연구×세포 유형×영역이다. 여러 영역이나 연구에서 등장하는 같은 donor를 여러 독립 사람으로 세지 않는다. 연구가 둘 이상인 학습 donor 6명이 있어, 연구별 일관성을 확인해도 독립 외부 cohort에서 재현했다고 부르지 않는다.

![그림 1. 그래프 생성 파이프라인]({figures['graph_pipeline']})

그림 1. 세포 유형별 pseudobulk를 만든 뒤 donor의 총 기여가 같도록 보정하고, 최종 상관계수는 donor당 하나의 잔차 표현에서 계산한다. 모델 학습과 분리된 그래프 준비 과정이다.

## 연결을 선정한 방법

1. 같은 donor·연구·영역·세포 유형의 raw counts를 합산한다. {nodes:,}개 전체 유전자의 RNA 합을 분모로 CPM과 log2(CPM+1)을 계산한다.
2. 각 세포 유형에서 **CPM ≥1인 donor가 20% 이상**인 유전자를 선별한다. 이어서 아래 보정 후 donor 표현의 표준편차가 **{float(settings.get('minimum_residual_donor_std',.05)):g} log2(CPM+1) 이상**인 유전자만 실제 상관 계산에 사용한다. 거의 변하지 않는 잔차에서 수치적으로 큰 상관이 생기는 것을 줄이기 위한 사전 기준이다. 표의 `상관 계산` 범위는 두 기준을 모두 통과한 유전자이며, 대상에서 빠져도 노드는 삭제하지 않는다.
3. 연구×영역 고정효과, 나이, log1p(나이), 성별을 donor당 총 가중치가 같도록 가중 최소제곱으로 보정한다. 같은 donor의 보정 후 단위들을 평균해 donor당 하나의 표현을 만든다. 보정 가능한 관측 효과를 구분하는 단계이며 모든 교란요인이 제거되었다는 뜻은 아니다.
4. 양의 Pearson 상관계수 **r ≥0.4**인 유전자 쌍에서 서로가 상대방의 상위 10개 이웃인 쌍만 후보로 남긴다. 세포 유형별로 계산해 유형 간 평균 발현 차이가 연결을 지배하는 현상을 줄인다.
5. 평가 가능한 donor가 10명 이상인 연구 중 **2개 이상에서 r ≥0.2**인 후보를 남긴다. 이 단계는 연구별 일관성 진단이며 서로 완전히 독립된 자료의 검증은 아니다.
6. donor를 100회 재추출해 후보 쌍의 상관계수를 다시 계산한다. 유효 추출 비율 ≥95%, **r ≥0.3 지지율 ≥80%**, 상관계수 분포의 5백분위 >0인 쌍을 보존한다. 세 유형의 연결을 합칠 때 같은 유전자 쌍을 하나로 정리하고 유형별 근거를 보존한다.

이 관계는 **“발현이 함께 변한다”**는 무방향 관계다. 단백질의 물리적 결합, 직접 조절, 인과관계 또는 모든 뇌 세포에서 공통인 관계를 입증하지 않는다. 통합 그래프의 weight는 같은 쌍을 지지한 유형 중 가장 큰 원래 Pearson 상관계수이며, 보정된 신뢰 확률이 아니다. 유형별 상관 강도와 bootstrap 지지율은 별도 edge 근거표에 보존한다.

관련 방법인 [hdWGCNA 원논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC10326379/)은 세포를 집계하고 세포 집단별 공발현을 추정하는 접근을 설명한다. 이번 실행은 **hdWGCNA 패키지나 TOM을 실행한 결과가 아니다.** 여기서는 위에 명시한 pseudobulk·공변량 보정·Pearson·희소 후보·donor 재추출 절차를 구현했다.

![그림 2. 세포 유형별 연결 선정]({figures['cell_type_edge_counts']})

그림 2. 상호 top-k 후보에서 연구별 일관성과 donor 재추출 기준을 적용하며 남은 연결 수다. 서로 다른 유형에 같은 쌍이 있을 수 있어 최종 통합 연결 수는 유형별 합계와 다를 수 있다. 상관 계산 유전자 수와 실제 연결 유전자 수 역시 다르다.

## 생성한 그래프와 기존 그래프의 비교

{overview}

![그림 3. 유전자 연결 수와 고립 노드]({figures['gene_degree_and_isolates']})

그림 3. 왼쪽은 연결된 유전자의 degree 분포, 오른쪽은 연결·고립 유전자 수다. 희소 그래프의 근거가 없는 유전자는 이름·설명 특징과 노드 위치를 유지한 채 고립 노드로 남는다.

기존 MAP-KG 그래프는 같은 유전자 범위에서 **{old_edges:,}개 연결**, 새 공발현 그래프는 **{total:,}개 연결**이다. 공통 유전자 쌍은 **{overlap:,}개**로, 새 연결의 {proportion_new:.1%}, 기존 연결의 {proportion_old:.1%}다.

![그림 4. MAP-KG 연결과의 교집합]({figures['mapkg_edge_overlap']})

그림 4. 두 그래프에 모두 있는 유전자 쌍과 각 그래프에만 있는 쌍이다. MAP-KG의 물리적 상호작용 계열 관계와 RNA 공발현은 의미가 다르다. 교집합 비율을 새 그래프의 정확도나 생물학적 검증 비율로 해석하지 않는다.

## 해석 범위와 다음 비교에서 유지할 조건

Bootstrap은 **고정된 후보와 보정 후 표현에 조건부인 상관 지지율**이다. 전체 유전자 쌍의 다중검정 보정, 공변량 추정의 불확실성, 반복 top-k 선택 안정성 또는 독립 외부 재현성을 제공하지 않는다. 연결을 “FDR 유의 관계”로 표시하지 않으며, 공발현이 높은 쌍에도 우연 상관이나 남은 공통 원인이 있을 수 있다.

나이·성별·연구·영역의 관측 효과를 보정했지만, 표본 구성과 기술적 차이의 영향을 완전히 분리했다고 판단할 수는 없다. 진단별로 별도 그래프를 만들지 않았고 특히 적은 Dup15q donor 수로 질환별 네트워크를 확정하지 않는다.

이 자산을 E1에 연결하면 E1도 환자 RNA에서 유래한 연결 정보를 사용하게 된다. 기존 v4의 “외부 지식만 사용하는 E1”과 구분해야 한다. 이후 그래프 효과를 비교할 때는 노드·텍스트·질환–유전자 prior·학습 예산·donor 분할을 유지하고 연결 종류를 바꾼 조건을 평가한다. 현재 그래프의 연결 수나 기존 그래프와의 겹침만으로 질환 분류 성능 개선을 주장하지 않는다.

## 저장 위치와 검증

- 노드: {_link(report, node_path, 'nodes.tsv')}
- 통합 연결: {_link(report, edge_path, 'edges.tsv')}
- 세포 유형별 집계: [cell_type_summary.tsv](tables/cell_type_summary.tsv)
- 전체 유전자 degree: [gene_degrees.tsv](tables/gene_degrees.tsv)
- 그래프 요약·설정: [graph_summary.json](graph_summary.json) · [configuration.json](configuration.json)
- 유형별 연결 근거: {evidence_links or '유형별 결과 폴더의 edges.tsv'}
- 실행 바인딩: `{protocol}`

그림은 같은 이름의 PNG와 PDF를 함께 저장했다. 이 보고서 모듈은 저장된 그래프와 집계표만 읽으며 RNA를 다시 적합하거나 모델을 학습하지 않는다.
"""
    report_path = report / "report.md"
    temporary = report_path.with_name("report.md.partial")
    temporary.write_text(text)
    temporary.replace(report_path)
    return dict(report=str(report_path), figures=figures,
                table_paths=[str(tables/"cell_type_summary.tsv"),str(tables/"gene_degrees.tsv")],
                report_sha256=_sha(report_path), completed_KST=stamp,
                training_launched=False)


__all__ = ["write_report"]
