"""Consistent publication panels for saved LLM and full-cohort GNN metrics."""
from __future__ import annotations
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
PROFILES={
    "llm":{
        "models":["genept","scelmo","langcell","biolord","pca"],
        "labels":["GenePT-w","scELMo","LangCell","biolord","PCA"],
        "colors":["#5F91A2","#83ABB8","#087F8C","#9BABC0","#D3A63D"],
        "knn":"knn_purity_k30","auroc":"auroc_native_pooled_oof_macro",
        "stem":"knn_purity_vs_native_auroc",
        "knn_aggregation":"Balanced mean across query group, cell type and context; cosine, excluding same donor/line.",
        "AUROC_aggregation":"Fixed donor/line 3-fold pooled-OOF AUROC by cell type, equally averaged across cell types.",
    },
    "gnn_p2":{
        "models":["scnet","scgnn","scgae","cgc","gcn","mlp","pca50"],
        "labels":["scNET","scGNN 2.0","scGAE","CGCompass","GCN","MLP","PCA50"],
        "colors":["#789DB5","#087F8C","#A5BBD0","#6754A3","#A4ADB5","#D77A32","#D3A63D"],
        "knn":"kNN_k30","auroc":"AUROC",
        "stem":"knn_purity_vs_disease_auroc",
        "knn_aggregation":"Saved basic-evaluation context x cell-type mean cosine kNN; not pooled-all-only kNN or decomposition Euclidean kNN.",
        "AUROC_aggregation":"Full-cohort P2 context=all diagnosis AUROC; fold then cell-type then seed mean, with heldout donor/line labels.",
    },
}
COHORTS={"velmeshev":{"cells":99634,"groups":31,"contexts":["ACC","PFC"]},
         "perez":{"cells":97412,"groups":6,"contexts":["50 DIV","100 DIV","150 DIV"]}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure_font():
    folder=Path("/usr/share/fonts/opentype/noto")
    regular=folder/"NotoSansCJK-Regular.ttc"
    for name in ["NotoSansCJK-Regular.ttc","NotoSansCJK-Bold.ttc"]:
        font_manager.fontManager.addfont(folder/name)
    plt.rcParams.update({
        "font.family":font_manager.FontProperties(fname=regular).get_name(),
        "font.size":14,"axes.unicode_minus":False,"svg.fonttype":"none",
        "pdf.fonttype":42,"ps.fonttype":42,"figure.facecolor":"white",
        "savefig.facecolor":"white",
    })


def draw_metric_panel(source, output_dir, *, pilot="llm", dataset="velmeshev"):
    """Render saved point estimates, without training or recomputing metrics."""
    profile=PROFILES[pilot]
    source=Path(source).absolute();output_dir=Path(output_dir).absolute()
    source_sha=sha(source)
    frame=pd.read_csv(source,sep="\t")
    if pilot=="gnn_p2":
        if "full_cohort_followup_20261112/report" not in source.as_posix():
            raise ValueError("GNN panels require the audited full-cohort P2 source.")
        frame=frame.loc[frame.context.eq("all")]
    if frame.model.duplicated().any():raise ValueError("Expected one row per model")
    data=frame.set_index("model").loc[profile["models"]]
    configure_font()
    height=6.30 if len(profile["models"])==5 else 7.65
    fig=plt.figure(figsize=(18,height))
    specifications=[
        (profile["knn"],"세포 유형 kNN purity (k=30)",
         [0.105,0.028,0.368,0.750],0.035,"#142D45",False),
        (profile["auroc"],"질환 분류 AUROC (무작위 기준 0.5)",
         [0.582,0.028,0.353,0.750],0.510,"#252B32",True),
    ]
    values_audit=[]
    labels_audit=[]
    for column,title,position,title_x,title_color,is_auroc in specifications:
        values=data[column].to_numpy(float)
        if not np.isfinite(values).all() or np.any((values<0)|(values>1)):
            raise ValueError(f"Invalid probabilities in {column}")
        ax=fig.add_axes(position)
        y=np.arange(len(data))
        ax.barh(y,values,height=.62,color=profile["colors"],edgecolor="none",zorder=2)
        if is_auroc:
            reference=ax.axvline(.5,color="#696969",ls=(0,(5,4)),lw=1.35,zorder=3)
            reference.set_gid("auroc-chance-baseline-0.5")
        ax.set_xlim(0,1.10);ax.set_ylim(len(data)-.5,-.5)
        ax.set_yticks(y,profile["labels"])
        ax.set_xticks([0,.25,.50,.75,1.0],["0.00","0.25","0.50","0.75","1.00"])
        ax.xaxis.set_ticks_position("top")
        ax.tick_params(axis="x",which="both",length=0,pad=11,labelsize=13.5)
        ax.tick_params(axis="y",which="major",length=0,pad=15,labelsize=14)
        ax.set_yticks(np.arange(-.5,len(data),1),minor=True)
        ax.tick_params(axis="y",which="minor",length=4,width=.8,color="#858585")
        for side in ["bottom","right"]:ax.spines[side].set_visible(False)
        for side in ["top","left"]:
            ax.spines[side].set_color("#858585");ax.spines[side].set_linewidth(.8)
        ax.grid(False)
        for row,(model,value) in enumerate(zip(profile["models"],values)):
            label_x=float(value)+.018
            # Values near chance otherwise collide with the vertical baseline.
            if is_auroc and .42<=value<=.5:label_x=max(label_x,.525)
            label=ax.text(label_x,row,f"{value:.3f}",ha="left",va="center",
                          fontsize=15.5,color="black",zorder=4)
            labels_audit.append(label)
            values_audit.append({"model":model,"column":column,"value":float(value),
                                 "label":f"{value:.3f}","label_x":label_x})
        labels_audit.append(fig.text(title_x,.945,title,fontsize=23,fontweight="bold",
                                    color=title_color,ha="left",va="top"))
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for label_artist in labels_audit:
        bb=label_artist.get_window_extent(renderer)
        if bb.x0<0 or bb.y0<0 or bb.x1>fig.bbox.width or bb.y1>fig.bbox.height:
            raise ValueError(f"Text outside figure: {label_artist.get_text()}")
    output_dir.mkdir(parents=True,exist_ok=True)
    outputs=[]
    for suffix in ["png","svg","pdf"]:
        path=output_dir/(profile["stem"]+"."+suffix)
        fig.savefig(path,dpi=300)
        outputs.append(path)
    plt.close(fig)
    assert sha(source)==source_sha,"Original numeric results must stay unchanged"
    record={
        "created_at_KST":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "pilot":pilot,"dataset":dataset,"cohort":COHORTS[dataset],
        "source":str(source),"source_sha256":source_sha,
        "source_selection":{"context":"all"} if pilot=="gnn_p2" else {},
        "models":profile["models"],"colors":dict(zip(profile["models"],profile["colors"])),
        "values":values_audit,"figure_inches":[18,height],"png_dpi":300,
        "knn_aggregation":profile["knn_aggregation"],"AUROC_aggregation":profile["AUROC_aggregation"],
        "AUROC_chance_baseline":{"x":.5,"style":"dashed","svg_gid":"auroc-chance-baseline-0.5"},
        "svg_text_editable":True,"model_training":False,"metrics_recomputed":False,
        "analysis_values_unchanged":True,
        "outputs":{str(p):{"sha256":sha(p),"bytes":p.stat().st_size} for p in outputs},
    }
    (output_dir/(profile["stem"]+".json")).write_text(json.dumps(record,ensure_ascii=False,indent=2))
    return record
