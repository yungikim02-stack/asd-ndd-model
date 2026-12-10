"""Reporting-only interpretations of completed full-cohort P2 tables.

No encoder, input, inferential statistic, p-value or q-value is fitted here.
All numeric findings retain the unrounded saved table values in ``findings``;
Markdown formatting is only a display choice. Missing estimates remain NA.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50")
GNN = MODELS[:4]
LABELS = {"scnet":"scNET", "scgnn":"scGNN 2.0", "scgae":"scGAE", "cgc":"CGCompass",
          "gcn":"GCN baseline", "mlp":"MLP baseline", "pca50":"PCA50 reference"}
CONFIG = {
    "velmeshev":{"contexts":["all","ACC","PFC"],"targets":["CHD8","SHANK3","SYNGAP1","ARID1B"],
                  "factor":.5,"condition":"ASD","primary_types":17,"original_types":17},
    "perez":{"contexts":["all","50","100","150"],"targets":["UBE3A","GABRB3","GABRA5","GABRG3"],
             "factor":1.5,"condition":"Dup15q","primary_types":10,"original_types":11},
}
FAMILY_LABELS = {
    "target_nb_primary":"표적 발현 · 주 분석",
    "target_nb_adjusted_secondary":"표적 발현 · 공변량 보정",
    "heldout_macro_AUROC_primary":"모델 평균 AUROC · 주 분석",
    "heldout_type_AUROC_secondary":"유형별 AUROC · 보조 분석",
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(path, required):
    path=Path(path)
    frame=pd.read_csv(path,sep="\t",float_precision="round_trip")
    missing=set(required)-set(frame)
    if missing:
        raise ValueError(f"Reporting input lacks {sorted(missing)}: {path}")
    if "context" in frame:
        frame["context"]=frame.context.astype(str)
    return frame


def _finite(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError,ValueError):
        return False


def _num(value, signed=False):
    if not _finite(value):return "NA"
    value=float(value)
    if value==0:return "0"
    if 0<abs(value)<.001 or abs(value)>=10000:
        return f"{value:+.3e}" if signed else f"{value:.3e}"
    return f"{value:+.4g}" if signed else f"{value:.4g}"


def _auc(value):
    return f"{float(value):.4f}" if _finite(value) else "NA"


def _pct(value):
    return f"{100*float(value):.1f}" if _finite(value) else "NA"


def _int(value):
    return str(int(value)) if _finite(value) else "NA"


def _context(value):
    return "전체 context (주 분석)" if str(value)=="all" else f"{value} DIV" if str(value).isdigit() else str(value)


def _md(headers, rows):
    def clean(value):return str(value).replace("|","/").replace("\n"," ")
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)]+
                     ["| "+" | ".join(clean(v) for v in row)+" |" for row in rows])


def _rows(frame):
    def clean(value):
        if isinstance(value,(np.integer,)):return int(value)
        if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
        if isinstance(value,np.bool_):return bool(value)
        return value
    return [{str(k):clean(v) for k,v in row.items()} for row in frame.to_dict("records")]


def _one(frame, **criteria):
    selected=frame
    for key,value in criteria.items():selected=selected.loc[selected[key].eq(value)]
    if len(selected)>1:
        raise ValueError(f"Duplicate reporting aggregate: {criteria}")
    return selected.iloc[0] if len(selected) else None


def _get(row,key):return row.get(key,np.nan) if row is not None else np.nan


def _with_sd(row):
    value=_auc(_get(row,"AUROC"));sd=_get(row,"seed_SD")
    suffix=(f" ± {_auc(sd)}" if _finite(sd) else " (단일 고정 참조)"
            if _get(row,"model")=="pca50" else " (seed SD: NA)")
    return value+suffix


def _overview(core, formal):
    main=core.loc[core.context.eq("all")].copy()
    if main.model.duplicated().any():raise ValueError("Duplicate all-context model comparison.")
    available=main.loc[main.model.isin(GNN)&main.AUROC.map(_finite)]
    best=available.sort_values(["AUROC","model"],ascending=[False,True]).iloc[0] if len(available) else None
    rows=[]
    for model in MODELS:
        r=_one(main,model=model)
        rows.append([LABELS[model],_with_sd(r) if r is not None else "NA",_auc(_get(r,"kNN_k30"))])
    text=["전체 context를 합친 질환 분류 AUROC를 주 비교로 읽으면 다음과 같다.","",
          _md(["모델","질환 AUROC ± seed SD","평가 context 평균 kNN (cosine)"],rows)]
    if best is not None:
        name=LABELS[best.model]
        text.extend(["",f"네 GNN 중 AUROC 점추정이 가장 높은 모델은 **{name} ({_with_sd(best)})**였다."])
        mlp=_one(main,model="mlp");pca=_one(main,model="pca50")
        if mlp is not None and _finite(mlp.AUROC):
            difference=float(mlp.AUROC)-float(best.AUROC)
            relation="높았다" if difference>0 else "낮았다" if difference<0 else "같았다"
            text.append(f"MLP baseline은 {_with_sd(mlp)}로 이 GNN보다 AUROC가 {_auc(abs(difference))} {relation}." if difference else
                        f"MLP baseline의 AUROC는 {_with_sd(mlp)}로 이 GNN과 같은 점추정이었다.")
        if pca is not None:text.append(f"PCA50의 AUROC는 {_auc(pca.AUROC)}였다.")
    text.extend(["","Seed SD는 학습 seed 사이의 변동이며 donor 신뢰구간이 아니다. "
                 "이 숫자는 현재 입력·prior·학습 조건의 비교이며 구조 자체의 인과적 우열을 검정한 결과는 아니다.",
                 "표의 kNN은 기본 평가 파일의 context×cell type 집계를 따른 cosine 지표다. "
                 "질환 AUROC의 pooled-all 범위와 완전히 같은 집계라고 가정하지 않으며, 아래 축 분해의 Euclidean·조건 내 kNN과 직접 차감하지 않는다."])
    return "\n".join(text),best,_rows(main)


def _contexts(core, formal, config):
    counts=formal.loc[formal.family.eq("heldout_type_AUROC_secondary")&formal.p.notna()].groupby("context").cell_type.nunique().to_dict()
    rows=[]
    for model in MODELS:
        row=[LABELS[model]]
        for context in config["contexts"]:
            r=_one(core,model=model,context=context)
            row.append(_with_sd(r) if r is not None else "NA")
        rows.append(row)
    text=["아래 영역/DIV별 값은 주 분석을 나눠 보는 보조 결과다. 서로 다른 context의 임베딩을 새로 합쳐 평가한 값은 아니다.","",
          _md(["모델",*[_context(c)+f" · {counts.get(c,'NA')}유형" for c in config["contexts"]]],rows)]
    findings=[]
    for context in config["contexts"][1:]:
        local=core.loc[core.context.eq(context)&core.model.isin(GNN)&core.AUROC.map(_finite)]
        if len(local):
            r=local.sort_values(["AUROC","model"],ascending=[False,True]).iloc[0]
            findings.append(f"{_context(context)}에서는 {LABELS[r.model]} {_with_sd(r)}")
    if findings:text.extend(["","GNN 중 context별 최고 점추정은 "+" · ".join(findings)+"였다."])
    return "\n".join(text)


def _decomposition(frame,best):
    main=frame.loc[frame.context.eq("all")].copy();rows=[]
    for model in MODELS:
        original=_one(main,model=model,representation="original");orth=_one(main,model=model,representation="orthogonal")
        rows.append([LABELS[model],f"{_auc(_get(original,'cell_type_BA'))} → {_auc(_get(orth,'cell_type_BA'))}",
                     f"{_auc(_get(original,'kNN_k30'))} → {_auc(_get(orth,'kNN_k30'))}",
                     f"{_auc(_get(original,'diagnosis_AUROC'))} → {_auc(_get(orth,'diagnosis_AUROC'))}",
                     _pct(_get(original,"parallel_energy_fraction"))+"%"])
    text=["같은 분해 평가 안에서 원본 표현과 질환 축에 직교하는 잔여 표현을 비교했다.","",
          _md(["모델","유형 분류 BA · 원본 → 직교","조건 내 kNN · 원본 → 직교","질환 AUROC · 원본 → 직교","선형 축 좌표 에너지 비율"],rows)]
    if best is not None:
        o=_one(main,model=best.model,representation="original");q=_one(main,model=best.model,representation="orthogonal")
        if o is not None and q is not None:
            text.extend(["",f"{LABELS[best.model]}의 유형 BA는 {_auc(o.cell_type_BA)}에서 {_auc(q.cell_type_BA)}로, "
                         f"조건 내 kNN은 {_auc(o.kNN_k30)}에서 {_auc(q.kNN_k30)}로 변했다. "
                         f"같은 분해 평가의 질환 AUROC는 {_auc(o.diagnosis_AUROC)}에서 {_auc(q.diagnosis_AUROC)}로 변했다.",
                         f"균형 panel의 좌표 제곱합 중 질환 축 방향 비율은 {_pct(o.parallel_energy_fraction)}%였다. "
                         "이 비율은 선형 좌표 에너지의 비율이며 전체 생물학적 정보나 모든 비선형 질환 정보의 비율이 아니다."])
            if (all(_finite(v) for v in [o.cell_type_BA,q.cell_type_BA,o.kNN_k30,q.kNN_k30])
                    and abs(q.cell_type_BA-o.cell_type_BA)<=.02 and q.kNN_k30-o.kNN_k30>.05):
                text.append("유형 BA의 변화는 0.02 이내이고 kNN은 0.05 이상 증가했다. "
                            "이 패턴은 유형 정보가 전부 사라졌다기보다 거리 구조 변화가 함께 기여한 결과와 맞는다. "
                            "모든 유형이나 비선형 정보가 보존되었다는 증명은 아니다.")
    text.extend(["","이 표의 kNN은 훈련 reference만 사용한 표준화 공간의 Euclidean·조건 내 평가다. "
                 "원본과 직교 성분을 이 표 안에서 비교한다. 축을 제거한 뒤 AUROC가 0.5보다 높은 점추정이 남더라도, "
                 "그 차이에 별도의 공식 p-value를 계산한 결과는 아니다."])
    return "\n".join(text),_rows(main)


def _status_counts(value):
    if isinstance(value,dict):return {str(k):int(v) for k,v in value.items()}
    if pd.isna(value) or not str(value).strip():return {}
    parsed=json.loads(str(value))
    return {str(k):int(v) for k,v in parsed.items()}


def _coverage(frame):
    main=frame.loc[frame.context.eq("all")]
    records=[]
    for model in MODELS:
        part=main.loc[main.model.eq(model)];record={"model":model,"registered_strata":len(part),
            "computed_strata":int(part.status.eq("computed").sum()),"stratum_reasons":dict(Counter(part.reason.dropna().astype(str)))}
        for kind,column in [("C3prime","C3prime_status_counts"),("C4","C4_status_counts")]:
            counter=Counter()
            for value in part[column]:counter.update(_status_counts(value))
            record[kind]={"total_requests":sum(counter.values()),"status_counts":dict(counter)}
        records.append(record)
    return records


def _coverage_table(records,kind):
    rows=[]
    for r in records:
        info=r[kind];status=info["status_counts"];total=info["total_requests"]
        other={k:v for k,v in status.items() if k not in {"computed","zero_input_change"}}
        rows.append([LABELS[r["model"]],f"{r['computed_strata']}/{r['registered_strata']}",
                     f"{status.get('computed',0)}/{total}",str(status.get("zero_input_change",0)),
                     "; ".join(f"{k}: {v}" for k,v in sorted(other.items())) or "없음"])
    return _md(["모델","계산된 stratum / 등록 stratum","계산된 요청 / 전체 요청","실제 입력 변경 0","기타 미계산 상태"],rows)


def _c3(frame,coverage,best):
    main=frame.loc[frame.context.eq("all")&frame.dose.eq("primary")].copy();rows=[];aligned=[];paired=0
    for model in MODELS:
        f=_one(main,model=model,orientation="forward");r=_one(main,model=model,orientation="reverse")
        rows.append([LABELS[model],_num(_get(f,"signed_projection_delta"),True),_num(_get(f,"projection_minus_matched_control"),True),
                     _pct(_get(f,"matched_control_percentile")),_int(_get(f,"computed_cell_types")),
                     _num(_get(r,"signed_projection_delta"),True),_num(_get(r,"projection_minus_matched_control"),True),
                     _pct(_get(r,"matched_control_percentile")),_int(_get(r,"computed_cell_types"))])
        if _finite(_get(f,"projection_minus_matched_control")) and _finite(_get(r,"projection_minus_matched_control")):
            paired+=1
            if f.projection_minus_matched_control>0 and r.projection_minus_matched_control<0:aligned.append(model)
    text=["기본 dose의 전체-context 질환 marker signature 결과다. 정방향은 훈련에서 질환군에 높은 marker를 올리고 낮은 marker를 내린 경우다.","",
          _md(["모델","정방향 Δ","정방향 대조차","정방향 백분위","계산 유형 합집합","역방향 Δ","역방향 대조차","역방향 백분위","계산 유형 합집합"],rows),"",
          f"두 방향의 대조차를 모두 계산한 {paired}개 모델 중 정방향 양수·역방향 음수인 모델은 {len(aligned)}개였다: "+
          (", ".join(LABELS[m] for m in aligned) if aligned else "없음")+"."]
    if best is not None:
        f=_one(main,model=best.model,orientation="forward");r=_one(main,model=best.model,orientation="reverse")
        if f is not None and r is not None:
            text.append(f"{LABELS[best.model]}은 정방향 대조차 {_num(f.projection_minus_matched_control,True)}, "
                        f"역방향 {_num(r.projection_minus_matched_control,True)}였고, 대조군 대비 백분위는 각각 "
                        f"{_pct(f.matched_control_percentile)}·{_pct(r.matched_control_percentile)}였다.")
    text.extend(["","백분위 50은 대조의 중앙 수준이며 백분위는 p-value가 아니다. "
                 "Δ와 대조차는 모델 고유 임베딩 단위이므로 raw 크기로 모델 성능 순위를 정하지 않는다. "
                 "계산 유형 수는 type/seed 집계 뒤의 **유형 합집합**이며 donor 수나 모든 seed의 성공을 뜻하지 않는다.","",
                 "계산 범위도 함께 확인한다. 다음 요청 수는 전체 context의 기본·보조 dose와 두 정규화를 모두 포함한다. "
                 "stratum은 fold×seed×유형 집계 단위이며 독립 표본 수가 아니다.","",_coverage_table(coverage,"C3prime")])
    return "\n".join(text),_rows(main)


def _c4(frame,coverage,best,config):
    factor=config["factor"]
    main=frame.loc[frame.context.eq("all")&np.isclose(pd.to_numeric(frame.factor,errors="coerce"),factor)].copy()
    rows=[]
    for model in MODELS:
        for gene in config["targets"]:
            r=_one(main,model=model,target=gene)
            rows.append([LABELS[model],gene,_num(_get(r,"signed_projection_delta"),True),
                         _num(_get(r,"projection_minus_matched_control"),True),_pct(_get(r,"matched_control_percentile")),
                         _int(_get(r,"computed_cell_types"))])
    wording="원래의 50%로 낮춘" if factor==.5 else "원래의 1.5배로 높인"
    text=[f"아래는 표적 입력을 **{wording}** 전체-context 기본 C4 결과다. library-fixed 정규화의 저장된 요약값을 사용했다.","",
          _md(["모델","표적","signed Δ","대조 대비 차이","대조 대비 백분위","계산된 유형(합집합)"],rows)]
    if best is not None:
        findings=[]
        for gene in config["targets"]:
            r=_one(main,model=best.model,target=gene)
            if r is not None:
                findings.append(f"{gene} {_num(r.projection_minus_matched_control,True)} ({_pct(r.matched_control_percentile)}백분위)")
        if findings:text.extend(["",f"{LABELS[best.model]}의 대조 대비 차이는 "+"; ".join(findings)+"였다."])
    unions=[]
    for gene in config["targets"]:
        values=pd.to_numeric(main.loc[main.target.eq(gene),"computed_cell_types"],errors="coerce").dropna()
        if len(values):
            low,high=int(values.min()),int(values.max())
            unions.append(f"{gene} {low}"+(f"–{high}" if high!=low else "")+"유형")
    if unions:text.extend(["","모델별 계산 유형 합집합 범위: "+"; ".join(unions)+"."])
    text.extend(["","이 평균은 계산 가능한 유형·seed·대조 조건에 한정된다. 같은 유형 합집합 수여도 모든 seed와 donor가 계산되었다고 보장하지 않는다. "
                 "대조 유전자는 실제 RNA 증감량을 맞췄지만 표적에 무작위 배정한 생물학적 실험은 아니다. "
                 "양수는 훈련에서 정한 질환 축 방향이며, 실제 질환의 악화나 유전자 변이의 인과 효과를 뜻하지 않는다. "
                 "모델마다 raw 단위가 다르므로 이 표의 크기는 모델 순위로 쓰지 않는다.","",
                 "다음 C4 coverage 요청 수는 기본·보조 배수와 두 정규화를 합친 수다. 입력 0과 대조 유전자 부족을 계산된 반응과 구분한다.","",
                 _coverage_table(coverage,"C4")])
    return "\n".join(text),_rows(main)


def _pseudobulk(frame,config,dataset):
    main=frame.loc[frame.family.eq("target_nb_primary")].copy();rows=[]
    for gene in config["targets"]:
        part=main.loc[main.gene_symbol.eq(gene)];estimated=part.loc[part.pvalue.notna()]
        rows.append([gene,f"{len(estimated)}/{len(part)}",str(int(estimated.log2FoldChange.gt(0).sum())),
                     str(int(estimated.log2FoldChange.lt(0).sum())),str(int(part.q_BH.le(.05).sum())),str(int(part.q_BY.le(.05).sum()))])
    text=["원본 count의 donor/line×유형×영역/DIV pseudobulk에서 실제 질환/대조군 발현 차이를 확인했다. "
          "다중검정 결과는 사전에 지정한 표적 4개 전체의 주 분석 검정군 안에서 읽는다.","",
          _md(["표적","추정 가능 / 예정","증가 log2FC","감소 log2FC","BH q≤0.05","BY q≤0.05"],rows)]
    significant=main.loc[main.q_BH.le(.05)|main.q_BY.le(.05)].sort_values(["q_BH","gene_symbol","context","cell_type"])
    if len(significant):
        rows=[]
        for _,r in significant.iterrows():
            rows.append([r.gene_symbol,_context(r.context),r.cell_type,"증가" if r.log2FoldChange>0 else "감소",
                         _num(r.log2FoldChange,True),_num(r.q_BH),_num(r.q_BY)])
        text.extend(["","보정 기준을 통과한 구체적인 유형·context는 다음과 같다.","",
                     _md(["표적","Context","세포 유형","관측 방향","log2FC","BH q","BY q"],rows)])
    else:text.extend(["","BH·BY q≤0.05 기준을 통과한 표적×유형×context 조합은 없었다."])
    text.extend(["",f"주 분석에서 p-value를 계산한 조합은 {int(main.pvalue.notna().sum())}/{len(main)}개였다. "
                 "증가·감소 건수는 추정 가능한 조합에서 관측된 방향을 센 것이며 그 자체가 유의한 조합 수는 아니다. "
                 "관측 RNA 방향은 유전자의 기능 손실 방향이나 C4 입력 변경의 생물학적 정답을 정해 주지 않는다."])
    if dataset=="perez":text.append("Perez의 모델 기반 p-value에는 6개 iPSC line의 독립성 가정이 필요하며, 서로 다른 6명에 해당하는지는 확인되지 않았다.")
    return "\n".join(text),_rows(main),_rows(significant)


def _formal(frame,dataset):
    rows=[];counts=[]
    for family,label in FAMILY_LABELS.items():
        part=frame.loc[frame.family.eq(family)]
        row={"family":family,"planned":len(part),"estimable":int(part.p.notna().sum()),
             "NA":int(part.p.isna().sum()),"BH_significant":int(part.q_BH.le(.05).sum()),"BY_significant":int(part.q_BY.le(.05).sum())}
        counts.append(row);rows.append([label,row["planned"],row["estimable"],row["NA"],row["BH_significant"],row["BY_significant"]])
    text=[_md(["사전 검정군","예정 가설","p 계산","NA","BH q≤0.05","BY q≤0.05"],rows),"",
          "계산 불가 가설도 예정 검정군 분모에 남겼다. 보정 내부에서만 p=1을 넣고, 원표의 p/q는 NA로 유지했다. "
          "BH의 의존성 가정과 더 보수적인 BY 결과를 함께 확인한다."]
    adjusted=next((r for r in counts if r["family"]=="target_nb_adjusted_secondary"),None)
    if adjusted and adjusted["planned"]>0 and adjusted["estimable"]==0:
        text.extend(["","공변량 보정 NB는 모두 NA여서, 교란요인을 보정한 뒤에도 발현 차이가 유지된다는 결론은 이번 자료에서 확인하지 못했다. "
                     "이는 저장된 설계 식별성·표본 요건에 따른 계산 불가이며, 검정군 처리 자체가 미완료라는 뜻은 아니다."])
    missing=frame.loc[frame.p.isna()].copy()
    if len(missing):
        reasons=missing.groupby(["family","reason"],dropna=False).size().reset_index(name="count")
        text.extend(["","주요 NA 사유는 다음과 같다.","",
                     _md(["검정군","저장된 사유","건수"],[[FAMILY_LABELS.get(r.family,r.family),str(r.reason) if pd.notna(r.reason) else "사유 미기록",int(r['count'])] for _,r in reasons.iterrows()])])
    if dataset=="perez":
        held=frame.loc[frame.family.str.startswith("heldout")&frame.p.notna()]
        all_one=bool(len(held) and held.p.eq(1).all())
        text.extend(["",f"Perez에서 계산 가능한 heldout AUROC 가설은 {len(held)}개였고, "+
                     ("모두 p=1이었다. " if all_one else "p=1인 가설은 "+str(int(held.p.eq(1).sum()))+"개였다. ")+
                     "기존 조건 기반 9개 LPO와 나머지 훈련 라벨을 보존하면 각 fold에 합법적인 라벨 배치가 관측 배치 하나만 남는다. "
                     "따라서 이 조건부 검정은 판별력이 없다. p=1을 AUROC=0.5, 모델 동등성 또는 질환 신호 부재의 증거로 해석하지 않는다."])
    else:
        held=frame.loc[frame.family.str.startswith("heldout")]
        text.extend(["",f"Velmeshev의 heldout AUROC 검정에서 BH q≤0.05 조합은 {int(held.q_BH.le(.05).sum())}개, "
                     f"BY 기준은 {int(held.q_BY.le(.05).sum())}개였다. "
                     "평균 AUROC의 점추정과 조건부 검정의 통과 여부를 구분해 읽는다."])
    text.append("이 AUROC p-value는 현재 fold의 훈련 정보·선택 조건에 고정한 평가 라벨 관련성 검정이다. "
                "전체 cross-validation 평균의 재학습 전역 귀무가설이나 두 모델 간 우열의 p-value는 아니다. "
                "C3′·C4와 축 분해에는 비무작위 유전자 대조·fold·seed를 독립 환자로 세는 추가 검정을 붙이지 않았다.")
    return "\n".join(text),counts


def build_interpretations(dataset,tables_root,formal_root):
    """Return concrete Korean Markdown and exact saved numeric findings.

    ``tables_root`` is ``report/{dataset}/tables``. ``formal_root`` accepts
    either ``04_formal_tests`` or its ``tables`` subdirectory. Nothing is saved.
    """
    if dataset not in CONFIG:raise ValueError("dataset must be velmeshev or perez")
    config=CONFIG[dataset];tables_root=Path(tables_root);formal_root=Path(formal_root)
    formal_path=formal_root/"hypothesis_tests.tsv"
    if not formal_path.exists():formal_path=formal_root/"tables/hypothesis_tests.tsv"
    paths={"core":tables_root/"core_model_comparison.tsv","decomposition":tables_root/"decomposition_summary.tsv",
           "C3prime":tables_root/"C3prime_summary.tsv","C4":tables_root/"C4_summary.tsv",
           "coverage":tables_root/"perturbation_coverage.tsv.gz","pseudobulk":tables_root/"target_directions.tsv","formal":formal_path}
    frames={
        "core":_load(paths["core"],["model","context","AUROC","seed_SD","kNN_k30"]),
        "decomposition":_load(paths["decomposition"],["model","context","representation","cell_type_BA","kNN_k30","diagnosis_AUROC","parallel_energy_fraction"]),
        "C3prime":_load(paths["C3prime"],["model","context","dose","orientation","signed_projection_delta","projection_minus_matched_control","matched_control_percentile","computed_cell_types"]),
        "C4":_load(paths["C4"],["model","context","factor","target","signed_projection_delta","projection_minus_matched_control","matched_control_percentile","computed_cell_types"]),
        "coverage":_load(paths["coverage"],["model","context","status","reason","C3prime_status_counts","C4_status_counts"]),
        "pseudobulk":_load(paths["pseudobulk"],["family","gene_symbol","context","cell_type","pvalue","log2FoldChange","q_BH","q_BY"]),
        "formal":_load(paths["formal"],["family","model","context","cell_type","p","q_BH","q_BY","reason"]),
    }
    sections={};findings={}
    sections["overview"],best,findings["primary_core"]=_overview(frames["core"],frames["formal"])
    findings["best_GNN_model"]=str(best.model) if best is not None else None
    sections["context"]=_contexts(frames["core"],frames["formal"],config)
    sections["decomposition"],findings["primary_decomposition"]=_decomposition(frames["decomposition"],best)
    findings["coverage"]=_coverage(frames["coverage"])
    sections["c3prime"],findings["primary_C3prime"]=_c3(frames["C3prime"],findings["coverage"],best)
    sections["c4"],findings["primary_C4"]=_c4(frames["C4"],findings["coverage"],best,config)
    sections["pseudobulk"],findings["primary_pseudobulk"],findings["significant_pseudobulk"]=_pseudobulk(frames["pseudobulk"],config,dataset)
    sections["formal"],findings["formal_counts"]=_formal(frames["formal"],dataset)
    total=len(frames["formal"]);BH=int(frames["formal"].q_BH.le(.05).sum());BY=int(frames["formal"].q_BY.le(.05).sum())
    sections["conclusion"]=(f"이번 결과의 공식 검정군은 총 {total}개이며 BH 기준 {BH}개, BY 기준 {BY}개가 q≤0.05였다. "
        +(f"네 GNN 중 전체-context AUROC가 높은 {LABELS[best.model]}을 구조 분석 후보로 검토할 수 있다. " if best is not None else "GNN 주 분석 AUROC는 계산 가능한 원표를 확인해야 한다. ")+
        "후보 선택에는 유형 정보 보존과 질환 분류의 점추정, marker 방향 반응, 단일 표적의 대조 대비 효과와 계산 범위를 함께 사용한다. "
        "그래프 구조의 추가 가치는 공통 입력·목표에서 모듈별 대조로 확인해야 하며, 이번 입력 변경만으로 생물학적 유전자 교란 예측을 검증했다고 결론 내리지 않는다.")
    sections["conclusion"]+=("\n\n이전 P2 부분집합과 이번 전체 자료의 점수 차이는 cohort 확장에 따른 조건 변화까지 포함한다. "
        +("Velmeshev는 PFC 12,608세포·3유형·21 donor에서 ACC/PFC 99,634세포·17유형·31 donor로 확대되었다. "
          if dataset=="velmeshev" else
          "Perez는 150 DIV 10,148세포·3유형에서 50·100·150 DIV 97,412세포·11유형 보존·10유형 질환 평가로 확대되었다. ")+
        "입력 규격·모델 폭·3,000 update를 유지했어도 cohort·유형·분할 조건이 달라졌다. "
        "이전 대비 수치 차이를 같은 조건에서 얻은 순수한 성능 향상 또는 저하로 해석하지 않는다.")
    sections["scope"]=("전체 context 결과가 주 분석이고 영역/DIV별 결과는 보조 분석이다. "
        f"원래 {config['original_types']}개 세포 유형의 표현을 보존했으며, pooled 질환 비교의 적격 유형은 {config['primary_types']}개다. "
        "C3′·C4의 계산된 유형 수는 합집합이며 독립 donor 수를 뜻하지 않는다. "
        f"[미계산 사유·전체 coverage]({paths['coverage'].resolve()}) · [공식 가설 원표]({formal_path.resolve()})")
    return {"dataset":dataset,"sections":sections,"findings":findings,
            "sources":{name:{"path":str(path.resolve()),"sha256":_sha(path)} for name,path in paths.items()},
            "reporting_only":True,"new_statistical_tests":False,"unrounded_findings_preserved":True,
            "primary_context":"all","primary_C4_factor":config["factor"]}
