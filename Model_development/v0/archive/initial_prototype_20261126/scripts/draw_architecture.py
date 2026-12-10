#!/usr/bin/env python3
"""Export the agreed model and gradient flow as original scientific diagrams."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

HERE=Path(__file__).resolve().parents[1]
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
    'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False})
C={'ink':'#203C54','frozen':'#E8EDF2','learn':'#D9EEE8','disease':'#FBE9D3',
   'head':'#EBE2F5','loss':'#F8DDDC','line':'#6C879A','grad':'#B34842'}
fig,ax=plt.subplots(figsize=(18,10));ax.set(xlim=(0,18),ylim=(0,11.2));ax.axis('off')


def box(x,y,w,h,text,color='frozen',size=13):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.09',facecolor=C[color],edgecolor='#C1CDD5',lw=1))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color=C['ink'])


def arrow(a,b,gradient=False):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=16,lw=1.8,
        linestyle='--' if gradient else '-',color=C['grad'] if gradient else C['line']))


ax.text(.3,10.85,'BioBERT–Graph 질환 모델 v1',fontsize=23,weight='bold',color=C['ink'])
ax.text(.3,10.35,'단계 A · 질환 라벨 없이 첫 번째 인코더 사전학습',fontsize=17,weight='bold',color=C['ink'])
box(.4,8.65,2.2,1.05,'유전자별 기능·문헌 설명')
box(3.05,8.65,2.2,1.05,'BioBERT\n항상 고정')
box(6.1,8.65,2.5,1.05,'첫 번째 GNN 인코더','learn')
box(6.1,7.8,2.5,.55,'확인된 유전자 관계',size=12)
box(9.1,8.65,1.55,1.05,'유전자 표현 H','learn')
box(11.25,9.05,2.4,.75,'관계 예측 모듈','head')
box(11.25,7.8,2.4,.75,'설명 복원 모듈','head')
box(14.3,9.05,3.1,.75,'숨긴 관계 복원 loss','loss')
box(14.3,7.8,3.1,.75,'설명 정보 보존 loss','loss')
for a,b in [((2.6,9.18),(3.05,9.18)),((5.25,9.18),(6.1,9.18)),((7.35,8.35),(7.35,8.65)),((8.6,9.18),(9.1,9.18)),((10.65,9.18),(11.25,9.43)),((10.65,9.0),(11.25,8.17)),((13.65,9.43),(14.3,9.43)),((13.65,8.17),(14.3,8.17))]:arrow(a,b)
ax.text(9.0,7.10,'업데이트: 첫 번째 GNN + 두 사전학습 모듈\n완료 후 GNN을 고정하고 사전학습 모듈은 제외',ha='center',fontsize=13,color=C['grad'])
ax.axhline(6.55,color='#D8E1E8',lw=1)
ax.text(.3,6.05,'단계 B · 첫 번째 인코더 고정 후 질환 대조학습 + 3분류 공동학습',fontsize=17,weight='bold',color=C['ink'])
box(.4,4.15,2.2,.85,'고정된 유전자 표현 H')
box(.4,2.70,2.2,.85,'세포별 raw counts x')
box(3.05,3.35,2.35,1.15,'발현량 가중 결합\n세포별 prior 표현')
box(6.0,3.35,2.35,1.15,'두 번째 인코더\n세포 표현 h','disease')
box(9.0,3.35,2.4,1.15,'donor 대표 표현\n같은 유형·영역 평균','disease')
box(12.0,4.45,2.3,.85,'대조학습 projection','head')
box(12.0,2.55,2.3,.85,'질환 분류 decoder\nControl / ASD / Dup15q','head',12)
box(14.9,4.45,2.55,.85,'donor SupCon loss','loss')
box(14.9,2.55,2.55,.85,'3분류 CE loss','loss')
for a,b in [((2.6,4.58),(3.05,4.0)),((2.6,3.12),(3.05,3.9)),((5.4,3.92),(6.0,3.92)),((8.35,3.92),(9.0,3.92)),((11.4,4.05),(12.0,4.87)),((11.4,3.7),(12.0,2.97)),((14.3,4.87),(14.9,4.87)),((14.3,2.97),(14.9,2.97))]:arrow(a,b)
ax.text(5.65,3.0,'gradient 차단',ha='center',fontsize=11,color=C['grad'])
arrow((17.45,4.875),(17.75,4.875),True);arrow((17.45,2.975),(17.75,2.975),True)
arrow((17.75,4.875),(17.75,1.7),True)
arrow((17.75,1.7),(7.15,1.7),True);arrow((7.15,1.7),(7.15,3.25),True)
ax.text(11.5,1.85,'두 loss 모두 두 번째 인코더로 전달',ha='center',fontsize=12,color=C['grad'])
ax.text(.4,.75,'대조쌍: 같은 세포 유형·영역, 서로 다른 donor · 같은 진단은 positive · 다른 진단은 negative',fontsize=13,color=C['ink'])
ax.text(.4,.24,'BioBERT·그래프 연결은 항상 고정 | 실제 데이터 본학습 전 구현·합성 검증 단계 | 2026-11-26',fontsize=10.5,color='#62798B')
out=HERE/'reports'/'architecture';out.mkdir(parents=True,exist_ok=True)
for suffix in ['svg','pdf','png']:fig.savefig(out/f'architecture_v1_20261126.{suffix}',dpi=180,bbox_inches='tight',facecolor='white')
plt.close(fig)
print(out)
