#!/usr/bin/env python3
"""Publish current P2 navigation after numerical validation and report creation."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.gnn_benchmark.data import write_json


def rewrite(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value.rstrip()+"\n")
    temporary.replace(path)


def absolute_links(value, parent):
    def replace(match):
        target = match.group(1)
        if target.startswith(("/", "http", "#", "mailto:")):
            return match.group(0)
        return "](" + str(Path(parent) / target) + ")"
    return re.sub(r"\]\(([^)]+)\)", replace, value)


def publish(run_id="run_20261112_perez_all_div"):
    provenance = ROOT / "Common/provenance/p2_perez_full_20261112"
    gate = json.loads((provenance / "final_validation.json").read_text())
    if not (gate.get("passed") is True and gate.get("run_id") == run_id):
        raise ValueError("Independent validation must pass before publishing navigation.")
    run = ROOT / "GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1" / run_id
    report = json.loads((run / "report_completion.json").read_text())
    if report.get("status") != "passed" or not report.get("published_documents"):
        raise ValueError("The validated main reports must be published first.")
    summary = run / "summary"
    extra = ROOT / "GNN_pilot/P2/results/extra_exp/perez_all_div_20261112"
    paths = []
    completion_date = dt.datetime.now(ZoneInfo("Asia/Seoul")).date().isoformat()
    completed = (f"> **{completion_date} · Perez P2 전체 DIV 재분석 완료.** "
                 "50·100·150 DIV의 원본 singlet 97,412개와 원래 11개 유형을 보존했고, "
                 "고정 10개 유형의 진단 평가·C3/C4·UMAP·추가 분석 1/2와 독립 검증을 완료했다. "
                 "P1과 Velmeshev는 다시 학습하지 않았다. "
                 f"[새 Perez 결과]({summary / 'report.md'}) · "
                 f"[검증]({provenance / 'final_validation.json'}).")
    notes = [ROOT / name for name in ("README.md", "GNN_pilot/README.md", "Common/data/README.md",
             "GNN_pilot/P2/README.md", "Common/handoffs/Research_Master_Handoff.md", "GNN_pilot/docs/p2_diagnosis_loss.md")]
    for path in notes:
        if not path.exists():
            continue
        value = path.read_text()
        for marker in ("p2-perez-full-rerun-current", "p2-perez-full-rerun-status"):
            value = re.sub(r"(<!-- " + marker + r" -->\n)>[^\n]*(?:\n(?!\n)[^\n]+)*", lambda m: m.group(1)+completed, value)
        rewrite(path, value)
        paths.append(path)
    results = ROOT / "GNN_pilot/P2/results"
    rewrite(results / "README.md", "\n".join([
        "# P2 분석 결과", "", "**Perez 전체 DIV 재분석을 반영한 현재 결과다.** Velmeshev의 기존 결과와 P1은 유지했다.", "",
        "| 자료 | 실행과 범위 |", "|---|---|",
        "| Velmeshev | 기존 run_20261111 · PFC 12,608세포 · 세 뉴런 유형 · 21 donor |",
        f"| Perez | {run_id} · 50·100·150 DIV 전체 97,412세포 · 원래 11유형 표현 / 진단 10유형 · 6 line |", "",
        "| 확인할 내용 | 바로 열기 |", "|---|---|",
        "| 두 자료의 현재 결과 | [통합 보고서](benchmarks/p2_diagnosis_loss_v1/run_20261111/summary/report.md) |",
        f"| Perez 상세 지표·C3/C4·DIV별 결과 | [새 보고서]({summary / 'report.md'}) |",
        f"| Perez 7개 모델 UMAP | [그림·설정·해석]({summary / 'umap.md'}) |",
        f"| Perez 실행 환경 | [기술 기록]({summary / 'technical_details.md'}) |",
        f"| Perez 추가 분석 1·2 | [extra_exp 안내]({extra / 'README.md'}) |",
        "| Velmeshev·Perez 추가 분석 통합 | [추가 분석 탐색](extra_exp/README.md) |",
        f"| 전체 재검증 | [독립 검증]({provenance / 'final_validation.json'}) |",
        "| 과거 점검·철회 결과 | [보관 안내](archive/README.md) |", "",
        "새 실행과 원래 150 DIV 실행은 benchmarks의 서로 다른 run 폴더에 보존했다. 새 보고서가 참조하는 수치·그림은 해당 데이터 범위의 실제 실행 경로를 따른다. 이전 폴더의 TSV·JSON·PNG·체크포인트를 새 결과로 덮어쓰지 않았다.", "",
        f"[전체 DIV 실행 설계]({ROOT / 'GNN_pilot/docs/p2_perez_all_div_20261112.md'}) · [감독 상태]({ROOT / 'Common/reports/p2_perez_full_20261112/status.json'})"]))
    paths.append(results / "README.md")
    # Preserve the old Velmeshev sections byte-for-byte in content, rebasing
    # links only; replace every reader-facing Perez supplement with the new run.
    definitions = [("01_cell_type_preservation", "조건 내 세포 유형 보존"),
                   ("02_covariate_increment", "공변량을 넘는 진단 예측 정보")]
    for folder, title in definitions:
        target = results / "extra_exp" / folder / "report.md"
        backup = provenance / "documents_before" / target.relative_to(ROOT)
        if target.exists() and not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup)
        original = backup.read_text()
        archive_reader = provenance / "readable_archives" / target.relative_to(ROOT)
        archive_reader.parent.mkdir(parents=True, exist_ok=True)
        rewrite(archive_reader, absolute_links(original, target.parent))
        vel = "## velmeshev" + original.split("## velmeshev", 1)[1].split("## perez", 1)[0]
        vel = absolute_links(vel, target.parent)
        perez_path = extra / folder / "report.md"
        perez = absolute_links(perez_path.read_text(), perez_path.parent)
        perez = re.sub(r"(?m)^# ", "## Perez · ", perez, count=1)
        rewrite(target, "\n".join([
            "# P2 · " + title, "",
            "Velmeshev는 기존 PFC·세 뉴런 유형의 결과를 유지하고, Perez는 전체 50·100·150 DIV·97,412세포 표현에서 고정 10개 유형을 평가한 새 결과로 갱신했다. AST도 원래 임베딩과 전체 시각화에 유지했다.", "",
            "같은 line의 모든 DIV를 같은 분할에 두었다. 후단 분류기의 전처리와 fitting에는 훈련 그룹만 사용한다. 모든 표현은 전체 cohort 발현에 조건부인 transductive 표현이며, 공변량 추가 가치나 같은 조건의 세포 유형 보존이 질환 기전의 인과적 증거는 아니다.", "",
            vel.rstrip(), "", perez.rstrip(), "",
            f"[새 Perez 원문]({perez_path}) · [이전 150 DIV 포함 보고서]({archive_reader}) · [원문 보존본]({backup})"]))
        paths.append(target)
    rewrite(results / "extra_exp/README.md", "\n".join([
        "# P2 추가 분석", "", "Velmeshev는 기존 결과, Perez는 전체 DIV 재분석 결과를 사용한다.", "",
        "- [1 · 조건 내 세포 유형 보존](01_cell_type_preservation/report.md)",
        "- [2 · 공변량을 넘는 진단 예측 정보](02_covariate_increment/report.md)",
        f"- [Perez 전체 DIV 전용 결과]({extra / 'README.md'})", "",
        "기존 150 DIV의 원표·그림·검증 기록은 과거 실행으로 보존한다. 위 통합 보고서에서 현재 Perez 수치와 이전 범위를 구분한다."]))
    paths.append(results / "extra_exp/README.md")
    missing = []
    for path in paths:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if target.startswith(("http", "#", "mailto:")):
                continue
            target = target.split("#", 1)[0]
            actual = Path(target) if target.startswith("/") else path.parent / target
            if not actual.exists():
                missing.append({"document": str(path), "target": str(actual)})
    record = {"status": "passed" if not missing else "failed", "run_id": run_id,
              "documents": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
              "missing_links": missing, "finished_at_unix": time.time()}
    write_json(provenance / "navigation_validation.json", record)
    if missing:
        raise ValueError(f"Missing navigation links: {missing[:4]}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="run_20261112_perez_all_div")
    args = parser.parse_args()
    result = publish(args.run_id)
    print(json.dumps({"status": result["status"], "documents": len(result["documents"])}))


if __name__ == "__main__":
    main()
