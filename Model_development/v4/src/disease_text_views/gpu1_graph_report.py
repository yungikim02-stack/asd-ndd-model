"""Report six fresh GPU1 graph-comparison runs without starting training.

The GPU0 R0--R4 experiment is an immutable reproducibility reference.  Reusing
the same donors, graphs and seeds on another device is not an external cohort.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

from . import reporting as base

ARMS = ("R2", "R3")
LABELS = {"R2": "MAP-KG + DG", "R3": "Coexpression + DG"}
METRICS = (*base.METRICS, "asd_vs_control_auroc", "dup15q_vs_control_auroc")


def _progress(callback, stage, **detail):
    if callback:
        callback(stage, **detail)


def _extended(frame):
    values = base.classification_metrics(frame.class_index,
        frame[[f"probability_{i}" for i in range(3)]])
    values["asd_vs_control_auroc"] = values["disease_vs_control_auc"]["ASD"]
    values["dup15q_vs_control_auroc"] = values["disease_vs_control_auc"]["Dup15q"]
    return values


def _table(frame, columns):
    result = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                value = f"{value:.3e}" if column == "max_abs_probability_difference" else f"{value:.4f}"
            cells.append(str(value).replace("|", "\\|"))
        result.append("| " + " | ".join(cells) + " |")
    return "\n".join(result)


def _inventory(root, settings):
    path = base.resolve(root, settings.get("graph_assets", settings.get("edge_assets",
        "assets/edge_screen_20261202"))) / "manifest.json"
    manifest = base.read_json(path)
    base.require(manifest.get("complete") is True and set(ARMS) <= set(manifest.get("arms", {})),
                 "The fixed R2/R3 graph assets must be complete")
    rows = []
    for arm in ARMS:
        record = manifest["arms"][arm]
        base.require(record.get("unit_edge_weights") is True, "Both graphs require unit edge weights")
        base.require(record["gg_edges"] == settings.get("gg_budget", 50000), "Equal GG budget changed")
        rows.append({"arm": arm, **{key: record[key] for key in (
            "gg_edges", "dg_edges", "connected_genes", "isolated_genes")}})
    base.require(rows[0]["dg_edges"] == rows[1]["dg_edges"], "DG prior differs")
    for name, expected in manifest.get("outputs_sha256", {}).items():
        base.require(base.sha(path.parent / name) == expected, f"Fixed graph asset changed: {name}")
    return pd.DataFrame(rows), manifest, path


def _old_device_comparison(root, settings, run_paths, inputs):
    rows = []
    old_root = settings.get("source_gpu0_results")
    if not old_root:
        return pd.DataFrame()
    old_root = base.resolve(root, old_root)
    for arm in ARMS:
        for seed in settings["seeds"]:
            for split in ("val", "test"):
                new_path = run_paths[(arm, int(seed))] / f"{split}_donor_predictions.tsv"
                old_path = old_root / arm / f"seed_{seed}" / f"{split}_donor_predictions.tsv"
                base.require(old_path.is_file(), f"GPU0 context prediction missing: {old_path}")
                new, old = base.donor_frame(new_path), base.donor_frame(old_path)
                p, _, _ = base.align_predictions([new, old])
                first, second = _extended(new), _extended(old)
                row = {"arm": arm, "seed": int(seed), "split": split,
                    "donors": len(new), "probabilities_exactly_equal": bool(np.array_equal(p[0], p[1])),
                    "max_abs_probability_difference": float(np.max(np.abs(p[0]-p[1]))),
                    "same_predicted_class_fraction": float(np.mean(p[0].argmax(1)==p[1].argmax(1))),
                    "interpretation": "same cohort, graphs and seeds; paired-device reproducibility only"}
                for metric in METRICS:
                    row[f"gpu1_{metric}"] = first[metric]
                    row[f"gpu0_{metric}"] = second[metric]
                    row[f"gpu1_minus_gpu0_{metric}"] = first[metric] - second[metric]
                rows.append(row); inputs[str(old_path)] = base.sha(old_path)
    return pd.DataFrame(rows)


def _figures(report, settings, metrics, predictions, labels, intervals,
             knn, coordinates, panel, run_paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    from sklearn.metrics import confusion_matrix

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    folder = report / "figures"
    figures = {}

    def save(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig); figures[name] = f"figures/{name}.png"

    fig, ax = plt.subplots(figsize=(13, 4.6)); ax.axis("off"); ax.set(xlim=(0,1), ylim=(0,1))
    ax.text(.02,.98,"v4 graph comparison on physical GPU1",fontsize=18,weight="bold",va="top",color="#183b52")
    boxes = [(.02,"Fixed graph inputs","R2: MAP-KG; R3: coexpression\n50,000 GG pairs; common DG\nUnit weights; same relation text"),
             (.27,"Fresh E1 priors","Frozen BioBERT features\nDisease name only; no GNN\n1,000 updates per arm / seed"),
             (.52,"Fresh E2 + classifier","RNA-weighted gene vectors\nFixed SysVI + same donor split\n2,580 updates; select by val CE"),
             (.77,"Donor evaluation","3 paired seeds; 6 pipelines\nVal ranking; exploratory test\nAUROC, kNN and UMAP")]
    for i,(x,title,body) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((x,.32),.20,.43,boxstyle="round,pad=.012",facecolor="#edf5f6",edgecolor="#297b88"))
        ax.text(x+.10,.67,title,ha="center",weight="bold",fontsize=10,color="#183b52")
        ax.text(x+.10,.50,body,ha="center",va="center",fontsize=8,linespacing=1.6)
        if i<3:ax.add_patch(FancyArrowPatch((x+.215,.53),(boxes[i+1][0]-.016,.53),arrowstyle="-|>",mutation_scale=13,color="#496c78"))
    ax.text(.02,.16,"93 retained donors / 69,740 cells; SysVI originally fit all96 donors and held fixed.",fontsize=10)
    ax.text(.02,.05,"GPU0 results are read-only context; GPU1 is a new execution of the same cohort and graph definitions.",fontsize=9,color="#52616b")
    save(fig,"pipeline")

    figure_metrics = ("auroc_ovr_macro","asd_vs_control_auroc","balanced_accuracy","macro_f1")
    fig, axes = plt.subplots(2,4,figsize=(15,7),constrained_layout=True)
    for row,split in enumerate(("val","test")):
        data=metrics.loc[metrics.split.eq(split)]
        for column,metric in enumerate(figure_metrics):
            ax=axes[row,column]
            for i,arm in enumerate(ARMS):
                values=data.loc[data.arm.eq(arm),metric].to_numpy()
                ax.bar(i,values.mean(),yerr=values.std(ddof=1),capsize=4,color=("#879eb7","#2b8190")[i],width=.6)
                ax.scatter(i+np.linspace(-.12,.12,len(values)),values,color="#17374c",s=20,zorder=3)
            ax.set(ylim=(0,1),xticks=range(2),xticklabels=ARMS,title=f"{split}: {metric}")
            if "auroc" in metric:ax.axhline(.5,ls="--",color="gray",lw=.8)
    save(fig,"classification_metrics")

    fig, axes=plt.subplots(1,2,figsize=(12,4.4),constrained_layout=True)
    for ax,split in zip(axes,("val","test")):
        data=intervals.loc[intervals.split.eq(split)]
        for i,metric in enumerate(base.METRICS):
            r=data.loc[data.metric.eq(metric)].iloc[0]
            ax.plot([r.ci_lower_95,r.ci_upper_95],[i,i],color="#2b8190",lw=2)
            ax.scatter(r.difference,i,color="#17374c",s=25)
        ax.axvline(0,color="gray",ls="--")
        ax.set(yticks=range(len(base.METRICS)),yticklabels=base.METRICS,
            title=split,xlabel="Coexpression - MAP-KG; paired donor 95% interval")
        ax.invert_yaxis()
    save(fig,"paired_intervals")

    primary=list(map(int,settings["seeds"])).index(int(settings["primary_seed"]))
    fig,axes=plt.subplots(2,2,figsize=(9,8),constrained_layout=True)
    for row,split in enumerate(("val","test")):
        for column,arm in enumerate(ARMS):
            ax=axes[row,column]
            cm=confusion_matrix(labels[split],predictions[split][arm][primary].argmax(1),labels=range(3))
            ax.imshow(cm/cm.sum(1,keepdims=True),cmap="Blues",vmin=0,vmax=1)
            for i in range(3):
                for j in range(3):ax.text(j,i,str(cm[i,j]),ha="center",va="center")
            ax.set(title=f"{split}: {LABELS[arm]}",xticks=range(3),yticks=range(3),
                xticklabels=base.CLASSES,yticklabels=base.CLASSES,xlabel="Predicted",ylabel="Diagnosis")
    save(fig,"confusion_matrices")

    if knn:
        fig,ax=plt.subplots(figsize=(7,4))
        ax.bar(range(len(knn)),[x["donor_mean_cell_type_purity"] for x in knn],color=["#879eb7","#2b8190"])
        ax.set(ylim=(0,1),xticks=range(len(knn)),xticklabels=[LABELS[x["arm"]] for x in knn],
            ylabel=f"Other-donor cell-type purity, k={settings.get('knn_k',30)}")
        save(fig,"knn_cell_type_purity")
    for key in ("diagnosis","broad_cell_type","dataset"):
        if not coordinates or key not in panel:continue
        categories=sorted(panel[key].astype(str).unique())
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        order=np.random.default_rng(0).permutation(len(panel))
        for ax,arm in zip(axes,ARMS):
            xy=coordinates[arm]
            for i,category in enumerate(categories):
                pick=order[panel[key].astype(str).to_numpy()[order]==category]
                ax.scatter(xy[pick,0],xy[pick,1],s=2,alpha=.55,linewidths=0,
                    color=plt.get_cmap("tab10")(i%10),label=category,rasterized=True)
            ax.set(title=LABELS[arm],xticks=[],yticks=[])
        handles,names=axes[0].get_legend_handles_labels()
        fig.legend(handles,names,loc="lower center",ncol=min(5,len(categories)),markerscale=4)
        fig.tight_layout(rect=(0,.08,1,1));save(fig,f"umap_{key}")
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for arm in ARMS:
        path=run_paths[(arm,int(settings["primary_seed"]))]
        history=pd.read_csv(path/"training.tsv",sep="\t")
        axes[0].plot(history["update"],history.loss.rolling(100,min_periods=1).mean(),label=LABELS[arm])
        validation=pd.DataFrame(base.read_json(path/"validation_history.json"))
        axes[1].plot(validation["update"],validation.macro_donor_class_ce,marker=".",label=LABELS[arm])
    axes[0].set(xlabel="E2 update",ylabel="Training CE + 0.1 SupCon (100-update mean)")
    axes[1].set(xlabel="E2 update",ylabel="Validation macro donor/class CE")
    axes[1].legend(fontsize=8);save(fig,"training_validation_curves")
    return figures


def _render(report,settings,metadata,summary,ranking,graphs,intervals,formal,
            figures,knn,old_device,source_only):
    best=str(ranking.arm.iloc[0])
    current=summary.loc[summary.split.eq("test")].set_index("arm")
    delta=float(current.loc["R3","auroc_ovr_macro_mean"]-current.loc["R2","auroc_ovr_macro_mean"])
    ci=intervals.loc[intervals.split.eq("test") & intervals.metric.eq("auroc_ovr_macro")].iloc[0]
    demographic=metadata[["donor_id","model_split","class_index"]].drop_duplicates()
    demographic["diagnosis"]=demographic.class_index.map(dict(enumerate(base.CLASSES)))
    population=demographic.groupby(["model_split","diagnosis"]).size().unstack(fill_value=0).reset_index()
    result=["# v4 · GPU1에서 수행한 MAP-KG·공발현 그래프 비교","",
        f"완료: {base.now()} · 학습 서버 · 모델 학습 **물리 GPU1** · 평가 후처리 CPU","",
        f"**R2(MAP-KG)·R3(공발현)를 각 세 seed에서 새로 학습한 총 6회 실행이다. Validation Macro AUROC 점추정 상위 조건은 {best}다.** "
        "같은 데이터·분할·그래프·seed의 기존 GPU0 실행은 읽기 전용 참고로 보존했다. 이번 실행은 GPU를 바꾼 재실행이며 독립적인 새 cohort 검증이 아니다.","",
        "## 비교 조건과 공통 입력","",
        _table(graphs,["arm","gg_edges","dg_edges","connected_genes","isolated_genes"]),"",
        "두 조건은 GG 쌍 50,000개, DG prior, 모든 edge 가중치 1, 동일한 일반 GG 관계 문장, 질환명만 사용하는 입력을 공유한다. "
        "BioBERT 특징과 SysVI를 고정하고 E1 1,000 update·E2 2,580 update를 조건·seed마다 새로 수행했다. "
        "GNN 메시지 전달은 없으며 연결은 관계 대조학습 쌍으로 쓰인다. 그래프 원본 전체를 사용한 비교가 아니라 고정 50,000쌍 비교다.","",
        f"![파이프라인]({figures['pipeline']})","",
        "## 데이터와 분할","",
        _table(population,["model_split",*base.CLASSES]),"",
        f"현재 {metadata.donor_id.nunique()} donor·{len(metadata):,}세포·30,031개 유전자를 유지했다. 혼합 진단 donor 세 명 제외 정책과 원래 donor 분할을 유지한다. "
        "표준화는 train만 사용하고 validation donor/type/region 전체 적격 세포의 CE로 checkpoint를 선택한다. Test 성능으로 checkpoint나 그래프를 고르지 않는다.","",
        "공발현 관계는 학습 donor 55명의 raw RNA에서만 추정했다. 이 조건의 E1은 환자 RNA에서 유래한 topology를 사용하므로 외부 지식만 사용하는 E1과 구분한다. "
        "**SysVI는 원래 96 donor 전체에 적합한 고정 표현을 재사용한다.** Test donor는 이전 분석에서도 사용했으며, 현재 test의 Dup15q donor는 2명이다. "
        "전처리부터 분리된 새 donor 일반화나 외부 확증 검증으로 해석하지 않는다.","",
        "## Validation 기준 순위","",
        _table(ranking,["validation_point_rank","arm","auroc_ovr_macro_mean","auroc_ovr_macro_std",
            "asd_vs_control_auroc_mean","balanced_accuracy_mean","macro_f1_mean"]),"",
        "세 seed는 같은 donor를 사용한다. 평균±seed 표준편차는 독립 cohort 세 개의 결과가 아니다. 점추정 순위는 통계적으로 입증된 우월성과 다르다.","",
        "## Test의 탐색적 결과","",
        _table(summary.loc[summary.split.eq("test")],["arm","auroc_ovr_macro_mean","auroc_ovr_macro_std",
            "asd_vs_control_auroc_mean","dup15q_vs_control_auroc_mean","balanced_accuracy_mean","macro_f1_mean","control_recall_mean"]),"",
        f"R3−R2의 test 평균 Macro AUROC 차이는 **{delta:+.4f}**, 대응 donor 95% 구간은 **[{ci.ci_lower_95:+.4f}, {ci.ci_upper_95:+.4f}]**다. " +
        ("이 개별 구간은 0을 포함하므로 현재 조건에서 어느 그래프가 우월한지 확정하기 어렵다." if ci.ci_lower_95<=0<=ci.ci_upper_95 else
         "이 구간은 재사용 cohort와 완료된 모델에 조건부인 개별 구간이며 독립 확증 검증의 근거가 아니다."),"",
        "Macro AUROC는 Control·ASD·Dup15q의 one-vs-rest AUROC 평균이다. 질환별 Control 대비 AUROC는 해당 두 진단의 3분류 확률을 다시 정규화한 추가 평가이며 새 이진 분류기를 학습한 값이 아니다.","",
        f"![질환 분류 지표]({figures['classification_metrics']})","",
        f"![Primary seed 혼동행렬]({figures['confusion_matrices']})","",
        "## 대응 비교와 검정","",
        _table(intervals.loc[intervals.metric.eq("auroc_ovr_macro")],["split","candidate","baseline","difference","ci_lower_95","ci_upper_95"]),"",
        f"![대응 차이]({figures['paired_intervals']})","",
        "진단별 donor 수를 유지하며 같은 donor 추출을 모든 조건·seed에 적용했다. 구간은 seed별 지표 차이의 평균에 대한 조건부 bootstrap 구간이며 "
        "동시 구간·새 학습·새 cohort의 불확실성을 포함하지 않는다. 아래 exact McNemar는 primary seed의 donor 정답/오답 차이를 검정한다. "
        "**AUROC 차이에 대한 p값이 아니다.** 각 split에는 하나의 사전 대조만 있어 해당 단일 가설의 BH 값은 p값과 같다. Test 검정은 탐색적이다.","",
        _table(formal,["split","baseline_only_correct","candidate_only_correct","p_exact_mcnemar","q_BH_single_comparison"]),"",
        "## 세포 유형·embedding","" ]
    if knn:
        result.extend([_table(pd.DataFrame(knn),["arm","test_cells","test_donors","k","donor_mean_cell_type_purity"]),"",
            f"![다른 donor 이웃 순도]({figures['knn_cell_type_purity']})","",
            "같은 test 세포에서 cosine 거리의 이웃을 찾되 같은 donor 이웃은 제외했다. 순도는 donor별 평균을 같은 비중으로 요약한다. "
            "순도가 높아도 질환 구분이 개선되었다는 뜻은 아니다.",""])
    for key,title in (("diagnosis","진단"),("broad_cell_type","세포 유형"),("dataset","연구 출처")):
        name=f"umap_{key}"
        if name in figures:result.extend([f"![UMAP: {title}]({figures[name]})","",
            f"{title} UMAP은 모든 조건에서 같은 최대 12,000개 세포 ID를 쓰고 조건별로 독립 적합했다. 모든 분할을 포함한 기술적 시각화이며 축·좌표·조건 간 거리값을 직접 비교하지 않는다.",""])
    result.extend([f"![학습·검증 곡선]({figures['training_validation_curves']})",""])
    if len(source_only):
        result.extend(["## 연구 출처만 사용하는 참고 분류","",
            _table(source_only,["split","auroc_ovr_macro","balanced_accuracy","macro_f1","control_recall"]),"",
            "연구 출처별 세포 비율만으로 진단을 어느 정도 구분할 수 있다면 질환 생물학과 연구 차이를 분리하기 어렵다. "
            "이 결과만으로 새 모델의 정보 누출이나 출처 의존을 입증하지 않는다.",""])
    if len(old_device):
        result.extend(["## 기존 GPU0 실행과의 재현성 참고","",
            _table(old_device,["arm","seed","split","max_abs_probability_difference","same_predicted_class_fraction",
                "gpu1_auroc_ovr_macro","gpu0_auroc_ovr_macro","gpu1_minus_gpu0_auroc_ovr_macro"]),"",
            "기존 GPU0의 동일 R2/R3·seed·donor 예측과 비교했다. 예측이 비슷하거나 같아도 독립 생물학적 재현성은 아니다. "
            "GPU0 실행을 이번 여섯 실행의 학습 결과로 대신 넣지 않았다.",""])
    result.extend(["## 해석 범위와 저장 위치","",
        "이 비교는 연결 수와 가중치 척도를 맞췄지만 연결 유전자 범위·degree 분포까지 같게 만들지는 않았다. "
        "공발현은 물리적 결합·직접 조절·인과관계를 입증하지 않는다. "
        "평가 대상이 작은 재사용 cohort이며 추가 실험·새 모델 선택을 자동으로 시작하지 않는다.","",
        "- 원 지표: [metrics.tsv](tables/metrics.tsv) · [seed_summary.tsv](tables/seed_summary.tsv)",
        "- Validation 순위: [validation_ranking.tsv](tables/validation_ranking.tsv)",
        "- 대응 비교: [paired_intervals.tsv](tables/paired_intervals.tsv) · [formal_tests.tsv](tables/formal_tests.tsv)",
        "- 그래프 구성: [graph_inventory.tsv](tables/graph_inventory.tsv)",
        "- 실행·그림·표 해시: [report_manifest.json](report_manifest.json)",
        "- 최종 검증: [final_verification.json](final_verification.json)",""])
    (report/"report.md").write_text("\n".join(result))


def evaluate(root, settings, progress=None):
    """Verify six completed GPU1 runs, recompute their metrics and write figures."""
    root=Path(root).resolve(); settings=dict(settings)
    base.require(root.name=="v4" and tuple(settings["arms"])==ARMS,
                 "Only the v4 R2/R3 GPU1 comparison is accepted")
    base.require(int(settings["physical_gpu"])==1 and len(settings["seeds"])==3 and len(set(settings["seeds"]))==3,
                 "Physical GPU1 and three distinct seeds are required")
    base.require(int(settings["primary_seed"]) in list(map(int,settings["seeds"])),"Primary seed absent")
    output=base.resolve(root,settings["output"]).resolve(); report=base.resolve(root,settings["report"]).resolve()
    base.require(report.is_relative_to(root) and report!=root and "gpu1" in report.name,
                 "Report must use a separate GPU1 folder inside v4")
    for p in (report,report/"figures",report/"tables"):p.mkdir(parents=True,exist_ok=True)
    base.atomic_json(report/"final_verification.json",{"complete":False,"stage":"evaluating_GPU1","started_KST":base.now()})
    metadata_path=base.resolve(root,settings.get("metadata_path",str(output/"metadata.tsv")))
    metadata=pd.read_csv(metadata_path,sep="\t",keep_default_na=False,dtype={"cell_id":str,"donor_id":str})
    required={"cell_id","donor_id","class_index","model_split","broad_cell_type"}
    base.require(required<=set(metadata) and metadata.cell_id.is_unique,"Invalid retained-cell metadata")
    base.require(metadata.groupby("donor_id").class_index.nunique().max()==1 and metadata.groupby("donor_id").model_split.nunique().max()==1,
                 "Ambiguous donor diagnosis or split leakage")
    manifest_path=output/"training_runs.json";manifest=base.read_json(manifest_path)
    base.require(manifest.get("complete") is True,"All six fresh GPU1 runs must finish")
    expected={(arm,int(seed)) for arm in ARMS for seed in settings["seeds"]};run_paths={}
    for record in manifest["runs"]:
        key=(record["arm"],int(record["seed"]));path=base.resolve(root,record["path"]).resolve()
        base.require(key not in run_paths and path.is_relative_to(output),"Duplicate or external GPU1 run path")
        run_paths[key]=path
    base.require(set(run_paths)==expected and len(run_paths)==6,"Expected exactly six R2/R3 runs")
    graphs,graph_manifest,graph_path=_inventory(root,settings)
    graphs.to_csv(report/"tables/graph_inventory.tsv",sep="\t",index=False)
    inputs={str(p):base.sha(p) for p in (metadata_path,manifest_path,graph_path,Path(__file__),Path(base.__file__))}
    rows=[];predictions={"val":{},"test":{}};ids={"val":None,"test":None};labels={"val":None,"test":None};source_rows=[]
    for arm in ARMS:
        frames={"val":[],"test":[]}
        for seed in settings["seeds"]:
            folder=run_paths[(arm,int(seed))];path=folder/"evaluation.json";record=base.read_json(path)
            base.require(record.get("complete") is True and record.get("test_used_for_selection") is False,
                         "Incomplete GPU1 run or test-selection contract violated")
            base.require(record.get("physical_gpu")==1,"GPU1 run metadata must verify physical_gpu=1")
            base.require(int(record["updates_completed"])==int(settings.get("E2_updates",2580)),"E2 budget differs")
            prior=folder/"prior/prior_manifest.json";e1=base.read_json(prior)
            base.require(e1.get("complete") is True and int(e1["updates"])==int(settings.get("first_encoder_updates",1000)),"E1 budget differs")
            inputs[str(path)]=base.sha(path);inputs[str(prior)]=base.sha(prior)
            for split in ("val","test"):
                path=folder/f"{split}_donor_predictions.tsv";frame=base.donor_frame(path)
                desired=metadata.loc[metadata.model_split.eq(split),["donor_id","class_index"]].drop_duplicates().sort_values("donor_id")
                base.require(frame.donor_id.tolist()==desired.donor_id.tolist() and np.array_equal(frame.class_index,desired.class_index),"Donor population or labels differ")
                metric=_extended(frame)
                rows.append({"arm":arm,"seed":int(seed),"split":split,"donors":metric["donors"],**{name:metric[name] for name in METRICS}})
                frames[split].append(frame);inputs[str(path)]=base.sha(path)
                source=record.get("source_only_baseline",{})
                if source.get("available") and split in source.get("splits",{}):
                    value=source["splits"][split];cm=np.asarray(value["confusion_matrix"])
                    source_rows.append({"split":split,"auroc_ovr_macro":value["auroc_ovr_macro"],
                        "balanced_accuracy":value["balanced_accuracy"],"macro_f1":value["macro_f1"],"control_recall":float(cm[0,0]/cm[0].sum())})
        for split in ("val","test"):
            array,ids[split],labels[split]=base.align_predictions(frames[split],reference_ids=ids[split],reference_labels=labels[split])
            predictions[split][arm]=array
    metrics=pd.DataFrame(rows);summary=[]
    for (split,arm),frame in metrics.groupby(["split","arm"],sort=False):
        row={"split":split,"arm":arm,"donors":int(frame.donors.iloc[0])}
        for metric in METRICS:row[metric+"_mean"]=float(frame[metric].mean());row[metric+"_std"]=float(frame[metric].std(ddof=1))
        summary.append(row)
    summary=pd.DataFrame(summary)
    ranking=summary.loc[summary.split.eq("val")].sort_values(["auroc_ovr_macro_mean","arm"],ascending=[False,True]).reset_index(drop=True)
    ranking.insert(0,"validation_point_rank",np.arange(1,len(ranking)+1))
    selection={"criterion":"validation mean of seed-wise donor 3-class Macro OVR AUROC","validation_point_top_arm":ranking.arm.iloc[0],
        "test_used_for_graph_selection":False,"point_rank_is_not_proven_superiority":True,"automatic_followup_experiments":False}
    base.atomic_json(report/"selection.json",selection)
    intervals=[];formal=[];primary=list(map(int,settings["seeds"])).index(int(settings["primary_seed"]))
    for split in ("val","test"):
        _progress(progress,"GPU1_paired_donor_bootstrap",split=split,candidate="R3",baseline="R2")
        counts=base.stratified_bootstrap_counts(labels[split],int(settings.get("bootstrap_replicates",1999)),20261202)
        for row in base.paired_interval(predictions[split]["R3"],predictions[split]["R2"],labels[split],counts):
            intervals.append({"split":split,"candidate":"R3","baseline":"R2",**row})
        row={"split":split,"candidate":"R3","baseline":"R2",**base.exact_mcnemar(labels[split],predictions[split]["R3"][primary],predictions[split]["R2"][primary])}
        row["q_BH_single_comparison"]=row["p_exact_mcnemar"];formal.append(row)
    intervals=pd.DataFrame(intervals);formal=pd.DataFrame(formal)
    old_device=_old_device_comparison(root,settings,run_paths,inputs)
    source_only=pd.DataFrame(source_rows)
    if len(source_only):
        for _,frame in source_only.groupby("split"):
            base.require(len(frame.drop_duplicates())==1,"Source-only reference changed across paired runs")
        source_only=source_only.drop_duplicates().sort_values("split")
    for name,table in (("metrics",metrics),("seed_summary",summary),("validation_ranking",ranking),
        ("paired_intervals",intervals),("formal_tests",formal),("gpu0_gpu1_reproducibility",old_device),("source_only_baseline",source_only)):
        table.to_csv(report/"tables"/f"{name}.tsv",sep="\t",index=False)
    knn,coordinates,panel=[],{},metadata.iloc[:0]
    if settings.get("make_geometry",True):
        knn,coordinates,panel=base.geometry(root,settings,metadata,run_paths,None,None,report,progress)
    figures=_figures(report,settings,metrics,predictions,labels,intervals,knn,coordinates,panel,run_paths)
    _render(report,settings,metadata,summary,ranking,graphs,intervals,formal,figures,knn,old_device,source_only)
    broken=[]
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',(report/"report.md").read_text()):
        if target.startswith(("http:","https:","#")) or target in ("report_manifest.json","final_verification.json"):continue
        if not (report/target.split("#")[0]).exists():broken.append(target)
    base.require(not broken,f"Broken GPU1 report links: {broken}")
    artifacts=base.report_artifact_hashes(report);artifacts["selection.json"]=base.sha(report/"selection.json")
    record={"complete":True,"completed_KST":base.now(),"physical_gpu":1,"arms":list(ARMS),"seeds":list(settings["seeds"]),
        "completed_training_runs_verified":6,"input_sha256":inputs,"output_sha256":artifacts,"figures":figures,"selection":selection,
        "graph_manifest":str(graph_path),"graph_binding":graph_manifest.get("binding"),"old_gpu0_context":settings.get("source_gpu0_results"),
        "same_cohort_device_rerun_not_external_validation":True,"test_cohort_previously_inspected":True,"evaluator_launched_training":False,
        "SysVI_fit_scope":"all original96 donors; frozen transductive integration reused"}
    base.atomic_json(report/"report_manifest.json",record)
    final={"complete":True,"completed_KST":base.now(),"physical_gpu":1,"runs_completed":6,"expected_runs":6,"figures":len(figures),
        "report":str(report/"report.md"),"report_links_broken":broken,"identical_donor_ids_and_labels":True,"validation_ranked":True,
        "validation_point_top_arm":selection["validation_point_top_arm"],"test_used_for_graph_selection":False,"source_data_modified":False,
        "old_gpu0_results_read_only":True,"evaluator_launched_training":False,"test_results_exploratory":True}
    base.atomic_json(report/"final_verification.json",final)
    _progress(progress,"GPU1_graph_report_complete",**final)
    return final


__all__=["evaluate","ARMS"]
