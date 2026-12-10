#!/usr/bin/env python3
"""Join two completed, compatible SysVI evaluations without refitting anything.

Four representations retain explicit gene-version and embedding identities.
All original evaluation artifact hashes and fixed-panel support are verified
before the combined Korean report is written. Numerical libraries are loaded
only when a function is called, never during module import.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo


ARMS = (("hvg3000", "발현 변동 유전자 3,000개"),
        ("disease3000", "질환 관련 유전자 3,000개"))
REPRESENTATIONS = (("PCA30", "pca30", "보정 전 PCA30"),
                   ("SysVI30", "sysvi30", "보정 후 SysVI30"))
FIXED_SETTINGS = ("seed", "threads", "knn_k", "perplexity", "lisi_permutations",
                  "minimum_batch_cells", "batch_asw_max_cells", "cell_type_asw_max_cells",
                  "umap_max_cells", "probe_minimum_cells", "skip_diagnosis_stratified_mixing")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def clean(value):
    import math
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def table(path):
    import pandas as pd
    try:
        return pd.read_csv(path, sep="\t", keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def canonical_rows(frame, columns=None):
    import pandas as pd
    selected = list(frame.columns) if columns is None else list(columns)
    require(set(selected) <= set(frame), f"Missing support columns: {sorted(set(selected) - set(frame))}")
    values = frame[selected].where(pd.notna(frame[selected]), "").astype(str)
    return sorted(tuple(row) for row in values.itertuples(index=False, name=None))


def compare_table(left, right, filename, columns=None, optional=False):
    a, b = left / filename, right / filename
    if optional and not a.exists() and not b.exists():
        return {"checked": False, "reason": "not produced by either evaluation"}
    require(a.is_file() and b.is_file(), f"Missing compatible support artifact: {filename}")
    x, y = table(a), table(b)
    if x.empty and y.empty:
        return {"checked": True, "rows": 0}
    require(set(x.columns) == set(y.columns) if columns is None else True,
            f"Support column sets differ: {filename}")
    selected = sorted(x.columns) if columns is None else columns
    require(canonical_rows(x, selected) == canonical_rows(y, selected),
            f"Evaluations do not use identical support: {filename}")
    return {"checked": True, "rows": len(x), "columns": list(selected)}


def verified_evaluation(path):
    path = Path(path).resolve()
    require(path.is_dir(), f"Missing evaluation directory: {path}")
    verification = read(path / "evaluation_verification.json")
    require(verification.get("complete") is True and verification.get("same_panel_both_methods") is True
            and verification.get("source_inputs_unchanged") is True,
            f"Evaluation did not complete input/panel verification: {path}")
    artifacts = verification.get("artifacts_sha256", {})
    mandatory = ("summary.json", "evaluation_protocol.json", "report.md", "mixing_strata.tsv",
                 "mixing_support.tsv", "biology_metrics.tsv", "diagnosis_class_support.tsv",
                 "diagnosis_donor_predictions.tsv", "umap_master_rows.npy", "umap_coordinates.tsv.gz",
                 "umap_before_after.png", "cell_type_asw_master_rows_PCA30.npy",
                 "cell_type_asw_master_rows_SysVI30.npy")
    require(set(mandatory) <= set(artifacts), "Evaluation manifest lacks required numerical/panel artifacts")
    for relative, digest in artifacts.items():
        target = (path / relative).resolve()
        require(target.is_relative_to(path) and target.is_file(), f"Invalid/missing evaluation artifact: {relative}")
        require(sha(target) == digest, f"Evaluation artifact checksum mismatch: {target}")
    summary, protocol = read(path / "summary.json"), read(path / "evaluation_protocol.json")
    require(summary.get("complete") is True, f"Incomplete evaluation summary: {path}")
    require(set(protocol.get("embedding_inputs", {})) == {"PCA30", "SysVI30"},
            "Explicit PCA30/SysVI30 provenance is required; file names are not inferred")
    require({row["method"] for row in summary["biology"]} == {"PCA30", "SysVI30"}
            and {row["method"] for row in summary["diagnosis_probe"]} == {"PCA30", "SysVI30"},
            "Expected exactly the two explicitly named representations")
    before = protocol["embedding_inputs"]["PCA30"]
    after = protocol["embedding_inputs"]["SysVI30"]
    require(before["path"] != after["path"], "PCA30 and SysVI30 cannot point to the same source file")
    for name, evidence in protocol["embedding_inputs"].items():
        require(evidence.get("selected_shape") == [summary["panel"]["cells"], 30]
                and len(evidence.get("selected_array_sha256", "")) == 64,
                f"Missing selected-panel array identity: {name}")
    panel = protocol["panel_metadata"]
    require(len(panel.get("sha256", "")) == 64, "Missing fixed metadata hash")
    source = Path(panel["path"])
    if source.exists():
        require(sha(source) == panel["sha256"], "The frozen panel metadata changed after evaluation")
    return {"path": path, "summary": summary, "protocol": protocol,
            "verification": verification, "verification_sha256": sha(path / "evaluation_verification.json"),
            "artifact_count": len(artifacts)}


def compatibility(left, right):
    import numpy as np
    a, b = left["protocol"], right["protocol"]
    require(a["panel_metadata"]["sha256"] == b["panel_metadata"]["sha256"],
            "Gene versions must use byte-identical fixed-panel metadata")
    require(a["code_sha256"] == b["code_sha256"], "Evaluator code versions differ")
    for key in FIXED_SETTINGS:
        require(key in a["settings"] and key in b["settings"]
                and a["settings"][key] == b["settings"][key], f"Metric/sampling configuration differs: {key}")
    for key in ("panel", "integration_scope", "evaluation_scope", "metric_geometry", "mixing_aggregation", "ilisi_null"):
        require(left["summary"].get(key) == right["summary"].get(key), f"Evaluation population/definitions differ: {key}")
    reference_a, reference_b = a.get("reference_class_support"), b.get("reference_class_support")
    require((reference_a is None) == (reference_b is None), "Only one arm has original diagnosis support provenance")
    if reference_a:
        require(reference_a["sha256"] == reference_b["sha256"], "Original diagnosis support references differ")
    lpath, rpath = left["path"], right["path"]
    checks = {}
    checks["mixing_support"] = compare_table(lpath, rpath, "mixing_support.tsv")
    mixing_cols = ["method", "scope", "batch_key", "broad_cell_type", "coarse_region", "cells", "batches",
                   "known_donor_knn_cells", "batch_asw_cells"]
    if "class_label" in table(lpath / "mixing_strata.tsv"):
        mixing_cols.append("class_label")
    checks["mixing_metric_support"] = compare_table(lpath, rpath, "mixing_strata.tsv", mixing_cols)
    bio_cols = ["method", "known_type_region_cells", "knn_train_cells", "knn_test_cells",
                "knn_test_donors", "cell_type_asw_cells"]
    checks["biology_support"] = compare_table(lpath, rpath, "biology_metrics.tsv", bio_cols)
    checks["diagnosis_class_support"] = compare_table(lpath, rpath, "diagnosis_class_support.tsv")
    checks["diagnosis_donor_support"] = compare_table(lpath, rpath, "diagnosis_donor_predictions.tsv",
        ["donor_id", "class_label", "model_split", "panel_cells", "studies", "method"])
    checks["cell_type_queries"] = compare_table(lpath, rpath, "cell_type_knn_predictions.tsv.gz",
        ["master_row", "cell_id", "donor_id", "broad_cell_type", "method"], optional=True)
    checks["umap_cell_labels"] = compare_table(lpath, rpath, "umap_coordinates.tsv.gz",
        ["master_row", "cell_id", "study_id", "dataset", "broad_cell_type", "coarse_region", "class_label", "method"])
    for name in ("umap_master_rows.npy", "cell_type_asw_master_rows_PCA30.npy", "cell_type_asw_master_rows_SysVI30.npy"):
        x = np.load(lpath / name, allow_pickle=False)
        y = np.load(rpath / name, allow_pickle=False)
        require(x.ndim == y.ndim == 1 and len(np.unique(x)) == len(x) and np.array_equal(x, y),
                f"Fixed visualization/ASW row identities differ: {name}")
        checks[name] = {"checked": True, "cells": len(x), "array_sha256": sha(lpath / name)}
    for evaluation in (left, right):
        path = evaluation["path"]
        require(np.array_equal(np.load(path / "cell_type_asw_master_rows_PCA30.npy", allow_pickle=False),
                               np.load(path / "cell_type_asw_master_rows_SysVI30.npy", allow_pickle=False)),
                "Before/after cell-type ASW samples differ within a gene version")
    for method, _, _ in REPRESENTATIONS:
        x = unique_record(left["summary"]["diagnosis_probe"], method)
        y = unique_record(right["summary"]["diagnosis_probe"], method)
        for key in ("trained_classes", "reference_classes", "minimum_panel_cells_per_donor", "estimator"):
            require(x.get(key) == y.get(key), f"Diagnosis probe definitions/classes differ: {method}/{key}")
        for split in ("val", "test"):
            a_split, b_split = x.get("splits", {}).get(split, {}), y.get("splits", {}).get(split, {})
            for key in ("donors", "observed_classes", "auroc_supported_classes", "auroc_unavailable_classes",
                        "unseen_train_class_donors"):
                require(a_split.get(key) == b_split.get(key), f"Diagnosis metric support differs: {method}/{split}/{key}")
    return {"complete": True, "identical_panel_metadata_sha256": a["panel_metadata"]["sha256"],
            "same_evaluator_code_sha256": a["code_sha256"],
            "same_fixed_metric_settings": {key: a["settings"][key] for key in FIXED_SETTINGS},
            "support_checks": checks}


def unique_record(rows, method, **conditions):
    selected = [row for row in rows if row["method"] == method
                and all(row.get(key) == value for key, value in conditions.items())]
    require(len(selected) <= 1, f"Duplicate metric record: {method}/{conditions}")
    return selected[0] if selected else {}


def metric_rows(evaluations):
    rows, provenance = [], {}
    for arm, arm_label in ARMS:
        evaluation = evaluations[arm]
        summary = evaluation["summary"]
        for method, suffix, label in REPRESENTATIONS:
            key = f"{arm}_{suffix}"
            mixing = unique_record(summary["mixing"], method, scope="type_region", batch_key="study_id")
            biology = unique_record(summary["biology"], method)
            probe = unique_record(summary["diagnosis_probe"], method)
            test = probe.get("splits", {}).get("test", {})
            rows.append({"representation_key": key, "gene_version": arm, "gene_version_label": arm_label,
                "representation": method, "representation_label": label,
                "mixing_cells": mixing.get("cells", 0), "mixing_strata": mixing.get("strata", 0),
                "study_ilisi_normalized": mixing.get("ilisi_normalized"),
                "study_ilisi_null_ratio": mixing.get("ilisi_null_ratio"),
                "study_same_batch_excess": mixing.get("same_batch_excess"),
                "study_batch_asw": mixing.get("batch_asw_score"),
                "cell_type_knn_accuracy": biology.get("cell_type_knn_accuracy"),
                "cell_type_knn_macro_f1": biology.get("cell_type_knn_macro_f1"),
                "cell_type_donor_mean_accuracy": biology.get("cell_type_knn_donor_mean_accuracy"),
                "cell_type_asw": biology.get("cell_type_asw_scaled"),
                "cell_type_test_cells": biology.get("knn_test_cells", 0),
                "diagnosis_test_donors": test.get("donors", 0),
                "diagnosis_auroc_supported_classes": test.get("auroc_supported_classes", 0),
                "diagnosis_macro_auroc_supported_classes": test.get("macro_ovr_auroc_supported_classes"),
                "diagnosis_balanced_accuracy": test.get("balanced_accuracy"),
                "diagnosis_macro_f1_present_classes": test.get("macro_f1_present_true_classes"),
                "diagnosis_control_recall": test.get("control_recall")})
            provenance[key] = {"gene_version": arm, "representation": method,
                "evaluation_directory": str(evaluation["path"]),
                **evaluation["protocol"]["embedding_inputs"][method]}
    require(len(rows) == len(provenance) == 4, "Exactly four explicit representation identities are required")
    return clean(rows), provenance


def deltas(rows):
    result = []
    numeric = ("study_ilisi_normalized", "study_ilisi_null_ratio", "study_same_batch_excess", "study_batch_asw",
               "cell_type_knn_accuracy", "cell_type_knn_macro_f1", "cell_type_donor_mean_accuracy", "cell_type_asw",
               "diagnosis_macro_auroc_supported_classes", "diagnosis_balanced_accuracy",
               "diagnosis_macro_f1_present_classes", "diagnosis_control_recall")
    for arm, label in ARMS:
        before = next(row for row in rows if row["representation_key"] == f"{arm}_pca30")
        after = next(row for row in rows if row["representation_key"] == f"{arm}_sysvi30")
        result.append({"gene_version": arm, "gene_version_label": label,
                       "difference": "after_SysVI30_minus_before_PCA30",
                       **{key: after[key] - before[key] if after[key] is not None and before[key] is not None else None
                          for key in numeric}})
    return result


def gene_overlap_provenance(path):
    import pandas as pd
    value = read(path)
    require(value.get("complete") is True and set(value.get("versions", [])) == {arm for arm, _ in ARMS},
            "Gene-selection comparison is incomplete or has different arm names")
    require(value.get("genes_per_version") == 3000, "Exactly 3000 selected genes per version are required")
    for key in ("same_normalization_denominator", "same_cell_order", "same_validation_rows", "same_discovery_PCA_reference"):
        require(value.get(key) is True, f"Gene versions do not share the expected controlled preparation: {key}")
    genes, files = {}, []
    require(set(value.get("gene_tables", {})) == {arm for arm, _ in ARMS}, "Missing named gene tables")
    for arm, _ in ARMS:
        item = value["gene_tables"][arm]
        source = Path(item["path"]).resolve()
        require(source.is_file() and sha(source) == item["sha256"], f"Gene table checksum mismatch: {arm}")
        frame = pd.read_csv(source, sep="\t", keep_default_na=False)
        require("gene_id" in frame and len(frame) == 3000 and frame.gene_id.is_unique
                and frame.gene_id.astype(str).str.strip().ne("").all(), f"Invalid 3000-gene table: {arm}")
        genes[arm] = set(frame.gene_id.astype(str))
        files.append(source)
    overlap = len(genes["hvg3000"] & genes["disease3000"])
    require(value.get("overlap") == overlap and value.get("unique_per_version") == 3000 - overlap,
            "Reported gene overlap differs from the verified gene tables")
    require(value.get("common_gene_pool", 0) >= len(genes["hvg3000"] | genes["disease3000"]),
            "The selected gene union exceeds the declared shared measured pool")
    return {**value, "verified_gene_table_overlap": True, "fraction_of_each_version": overlap / 3000,
            "jaccard": overlap / (6000 - overlap)}, files, genes


def disease_provenance(paths, selected_genes):
    records = []
    for path in paths:
        if path.suffix.lower() != ".json":
            continue
        value = read(path)
        if not {"candidate_unique_genes", "selected_genes", "supported_disease_classes"} <= set(value):
            continue
        require(value.get("complete") is True and value["selected_genes"] == 3000,
                "Incomplete disease-gene selection provenance")
        for key in ("patient_expression_read", "patient_diagnoses_used", "patient_differential_expression_read",
                    "validation_or_test_data_used", "HVG_fill_used"):
            require(value.get(key) is False, f"Disease-gene selection violated the declared external-only policy: {key}")
        for item in value.get("files", {}).values():
            source = Path(item["path"])
            require(source.is_file() and sha(source) == item["sha256"], f"Disease-gene provenance artifact changed: {source}")
        if selected_genes:
            source = table(value["gene_file"])
            require("gene_id" in source and set(source.gene_id.astype(str)) == selected_genes["disease3000"],
                    "Disease-gene provenance and actual model gene table contain different genes")
        records.append({"path": str(path), "candidate_unique_genes": value["candidate_unique_genes"],
            "selected_genes": value["selected_genes"], "supported_disease_classes": value["supported_disease_classes"],
            "unsupported_disease_classes": value.get("unsupported_disease_classes", []),
            "patient_expression_read": False, "patient_diagnoses_used": False,
            "external_source": value.get("external_source"), "allowed_datasources": value.get("allowed_datasources"),
            "limitations": value.get("limitations", [])})
    return records


def link(path, output):
    relative = os.path.relpath(Path(path).resolve(), output.resolve())
    return f"<{relative}>" if any(char.isspace() for char in relative) else relative


def write_report(output, summary, evaluations, extra_paths):
    def f(value):
        return "측정 불가" if value is None else f"{value:.4f}"
    rows = summary["representations"]
    lines = ["# 유전자 선택 두 방식의 SysVI 배치 보정 전후 비교", "",
        f"동일 고정 패널: **{summary['panel']['cells']:,}개 세포**, {summary['panel']['studies']}개 연구, {summary['panel']['datasets']}개 데이터 묶음.", "",
        "발현 변동 유전자 3,000개(HVG3000)와 질환 관련 유전자 3,000개(disease3000)를 사용한 두 실행을 비교했다. "
        "각 유전자 집합에서 보정 전 PCA30와 보정 후 SysVI30를 평가해 네 표현을 구분했다. "
        "두 실행의 패널 메타데이터 해시, 지표 설정, 혼합도 공통 지지, 공여자·진단 지원 수와 UMAP·ASW 세포 ID가 같은지 먼저 확인했다.", "",
        "## 임베딩 내보내기 범위와 평가 범위", "",
        "아래 파일 크기는 완료한 평가의 입력 배열 형상에서 확인한 범위다. "
        "전체 세포의 임베딩을 내보내는 것과 그 전체에서 지표를 계산하는 것은 다르다. "
        "본 보고서의 혼합도·생물학·진단 지표는 동일 고정 평가 패널과 지표별 공통 지지 부분집합에만 해당한다.", "",
        "| 유전자 선택 | 입력 SysVI 임베딩 파일 형상 | 선택한 평가 패널 형상 | 행 선택 방식 |",
        "| --- | --- | --- | --- |"]
    for arm, label in ARMS:
        scope = summary["embedding_export_scope"][arm]
        full = " × ".join(f"{value:,}" for value in scope["sysvi_file_shape"])
        selected = " × ".join(f"{value:,}" for value in scope["selected_panel_shape"])
        lines.append(f"| {label} | {full} | {selected} | `{scope['selection_layout']}` |")
    lines += ["", "전체 배열을 제공한 경우 원래 `master_row`로 패널 행만 선택했다. "
        "정확한 임베딩 파일 경로와 선택된 배열의 해시는 비교 요약의 `selected_arrays`와 `embedding_export_scope`에 기록했다.", "",
        "## 유전자 집합의 정의", ""]
    overlap = summary.get("gene_overlap")
    if overlap:
        lines += [f"두 집합은 각 3,000개 유전자이며, **{overlap['overlap']:,}개({100 * overlap['fraction_of_each_version']:.2f}%)가 겹친다.** "
                  f"각 방식에만 있는 유전자는 {overlap['unique_per_version']:,}개다. "
                  f"두 방식 모두 {overlap['common_gene_pool']:,}개의 공통 측정 유전자 풀에서 선택했다.", "",
                  "같은 원시 RNA, 공통 측정 유전자 합을 사용한 정규화 분모, 세포 순서, 검증 행과 PCA 발견 표본을 공유했는지 확인했다. "
                  "PCA는 같은 발견 세포에서 각 유전자 집합에 별도로 적합했다.", ""]
    for source in summary["disease_selection_provenance"]:
        supported = len(source["supported_disease_classes"])
        unsupported = ", ".join(source["unsupported_disease_classes"]) or "없음"
        lines += [f"질환 관련 집합은 동결한 외부 직접 유전학 연관 근거의 **{source['candidate_unique_genes']:,}개 후보 중 3,000개**를 선택했다. "
                  f"직접 후보를 제공한 질환은 {supported}개이고, 후보를 제공하지 못한 질환은 {unsupported}다. "
                  "환자 발현·환자 진단·환자 차등발현·검증 또는 테스트 점수를 선택에 사용하지 않았으며 HVG로 빈자리를 채우지 않았다.", ""]
        if "MS" in source["unsupported_disease_classes"]:
            lines += ["MS는 동결한 원자료의 정확한 질환 온톨로지 매핑 누락으로 직접 후보 기여가 0이었다. "
                      "이는 MS 관련 유전자가 없다는 근거가 아니다. 상세 질환별 포함 범위는 선택 출처 기록을 참조한다.", ""]
    lines += [
        "## 배치 혼합과 세포 유형 보존", "",
        "| 유전자 선택 | 표현 | 정규화 iLISI | 순열 기준 혼합도 비율 | 동일 연구 kNN 초과 비율 | 배치 ASW 점수 | 세포 유형 kNN 정확도 | 세포 유형 Macro F1 | 세포 유형 ASW 점수 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['gene_version_label']} | {r['representation_label']} | {f(r['study_ilisi_normalized'])} | {f(r['study_ilisi_null_ratio'])} | {f(r['study_same_batch_excess'])} | {f(r['study_batch_asw'])} | {f(r['cell_type_knn_accuracy'])} | {f(r['cell_type_knn_macro_f1'])} | {f(r['cell_type_asw'])} |")
    lines += ["", "연구 혼합도는 주석이 알려진 세포 유형×뇌 영역 안에서만 계산했다. "
        "정규화 iLISI는 `(iLISI−1)/(해당 층 연구 수−1)`이고, 순열 기준 비율은 같은 이웃 가중치에서 연구 라벨만 섞은 기준에 대한 값이다. "
        "순열 비율의 1은 해당 패널 구성의 무작위 혼합 기준이며 p값이 아니다. "
        "동일 연구 kNN 초과 비율은 같은 공여자를 이웃에서 제외한 관측 비율에서 무작위 기대 비율을 뺀 값이다. "
        "혼합도 상승만으로 질환·세포 생물학의 손실이 없다고 판단하지 않는다.", "",
        "| 표현 식별자 | 혼합도 평가 세포 | 공통 지지 층 | 세포 유형 테스트 질의 세포 |",
        "| --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| `{r['representation_key']}` | {r['mixing_cells']:,} | {r['mixing_strata']} | {r['cell_type_test_cells']:,} |")
    lines += ["", "## 진단 신호의 고정 선형 분류 탐색", "",
        "| 유전자 선택 | 표현 | 테스트 공여자 | AUROC 지원 진단 수 | 지원 진단 Macro AUROC | 균형 정확도 | Macro F1 | 대조군 재현율 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['gene_version_label']} | {r['representation_label']} | {r['diagnosis_test_donors']} | {r['diagnosis_auroc_supported_classes']} | {f(r['diagnosis_macro_auroc_supported_classes'])} | {f(r['diagnosis_balanced_accuracy'])} | {f(r['diagnosis_macro_f1_present_classes'])} | {f(r['diagnosis_control_recall'])} |")
    lines += ["", "원래 공여자 단위 학습·검증·테스트 분할과 진단 적격 여부를 유지했다. "
        "학습 공여자만으로 표준화와 고정 로지스틱 회귀(C=1)를 적합했으며, 하이퍼파라미터 탐색이나 v1/E2 진단 모델 재학습을 하지 않았다. "
        "AUROC는 학습에 존재하고 테스트에서 양성·음성이 모두 있는 진단만 평균한다. "
        "지원 진단 수와 공여자 수를 함께 확인해야 하며, 임상 성능이나 독립 외부 검증을 뜻하지 않는다.", "",
        "## 같은 유전자 집합 안에서의 전후 변화", "",
        "모든 차이는 **보정 후 SysVI30 − 보정 전 PCA30**다. 같은 지표의 기술적 차이를 정리한 값이며, "
        "유의성 검정이나 신뢰구간을 새로 계산하지 않았다.", "",
        "| 유전자 선택 | 순열 기준 혼합도 비율 변화 | 세포 유형 Macro F1 변화 | 세포 유형 ASW 변화 | 지원 진단 Macro AUROC 변화 |",
        "| --- | --- | --- | --- | --- |"]
    for r in summary["within_gene_version_deltas"]:
        lines.append(f"| {r['gene_version_label']} | {f(r['study_ilisi_null_ratio'])} | {f(r['cell_type_knn_macro_f1'])} | {f(r['cell_type_asw'])} | {f(r['diagnosis_macro_auroc_supported_classes'])} |")
    lines += ["", "**유전자 선택의 영향과 보정 전후 차이를 구분해야 한다.** "
        "HVG-PCA30와 질환-PCA30의 차이부터 선택한 유전자 집합의 영향을 포함한다. "
        "두 SysVI30 사이 차이에는 유전자 선택과 통합 학습의 영향이 함께 들어간다. "
        "한 집합 안에서도 PCA와 SysVI는 표현 학습 방식이 다르므로, 전후 차이를 배치 제거만의 독립적인 인과 효과로 단정하지 않는다. "
        "네 표현을 하나의 총점으로 합치거나 테스트 지표로 유전자 집합을 선택하지 않았다.", "",
        "## 같은 세포의 UMAP 비교", "",
        "두 그림은 같은 세포 ID와 같은 메타데이터 범례를 사용한다. 각 그림의 위 행은 PCA30, 아래 행은 SysVI30다. "
        "각 행·유전자 집합에서 UMAP을 독립 적합했으므로 그림 사이 좌표축, 방향이나 점 사이 거리를 직접 비교하지 않는다.", ""]
    for arm, label in ARMS:
        source = evaluations[arm]["path"]
        lines += [f"### {label}", "", f"![{label}의 보정 전후 UMAP]({link(source / 'umap_before_after.png', output)})", "",
                  f"[해당 실행의 상세 한글 보고서]({link(source / 'report.md', output)}) · "
                  f"[층별 지표와 진단 지원 원자료]({link(source / 'summary.json', output)})", ""]
    lines += ["## 유전자 선택과 실행 출처", "",
        "네 표현의 이름과 입력 배열의 경로·행 선택 방식·선택된 값의 해시를 [비교 요약](summary.json)에 각각 보존했다. "
        "원래 파일 이름으로 PCA와 SysVI를 추정하지 않고, 완료한 평가의 명시적 `PCA30`·`SysVI30` 입력 계약을 사용했다.", ""]
    identical = [name for name, equal in summary["cross_gene_version_equal_arrays"].items() if equal]
    if identical:
        lines += ["두 유전자 선택 실행에서 선택 패널 배열의 값이 완전히 동일한 표현: " + ", ".join(identical) + ". "
                  "이 값의 동일성과 각 입력 경로를 비교 요약에 명시했다.", ""]
    for path in extra_paths:
        lines.append(f"- [{path.name}]({link(path, output)})")
    if not extra_paths:
        lines.append("유전자 목록의 중복도·선정 근거는 각 원래 통합 실행의 유전자 선택 기록을 참조한다.")
    lines += ["", "## 해석의 한계", "",
        "- SysVI 통합에는 테스트 공여자가 포함된다. 공여자 분할을 유지한 선형 분류 평가도 통합 단계까지 분리한 독립 검증은 아니다.",
        "- 고정 최대 100,000개 세포 패널과 지표별 공통 지지 부분집합에 대한 결과다. 원래 전체 세포에 직접 계산한 지표로 표현하지 않는다.",
        "- 연구 출처와 진단·뇌 영역·세포 구성의 연관, 원래 세포 주석과 공여자 연결의 불확실성을 계승한다.",
        "- 두 실행의 재구성 손실은 서로 다른 유전자 공간에 대해 계산되므로 유전자 선택 방식 사이의 우열 지표로 비교하지 않았다.",
        "- 이 비교기는 두 완료 평가의 수치와 동일 표본 여부를 검증해 정리한다. 추가 통합 학습·진단 모델 최적화·새 통계적 우위 주장을 수행하지 않는다.", ""]
    (output / "report.md").write_text("\n".join(lines))


def run(args):
    import pandas as pd
    output = args.output.resolve()
    hvg, disease = args.hvg_evaluation.resolve(), args.disease_evaluation.resolve()
    require(hvg != disease, "Two distinct gene-version evaluation directories are required")
    require(not output.is_relative_to(hvg) and not output.is_relative_to(disease),
            "Combined output must not write into an original evaluation directory")
    evaluations = {"hvg3000": verified_evaluation(hvg), "disease3000": verified_evaluation(disease)}
    checks = compatibility(evaluations["hvg3000"], evaluations["disease3000"])
    rows, arrays = metric_rows(evaluations)
    extra_paths = ([args.gene_overlap.resolve()] if args.gene_overlap else []) + [p.resolve() for p in args.gene_provenance]
    require(all(path.is_file() for path in extra_paths), "A requested gene provenance artifact is missing")
    overlap, gene_sets = None, None
    if args.gene_overlap:
        overlap, gene_tables, gene_sets = gene_overlap_provenance(args.gene_overlap)
        extra_paths.extend(gene_tables)
    extra_paths = list(dict.fromkeys(extra_paths))
    disease_sources = disease_provenance([p.resolve() for p in args.gene_provenance], gene_sets)
    generated = {output / name for name in ["comparison_protocol.json", "input_verification.json", "metrics.tsv",
        "within_gene_version_deltas.tsv", "mixing_all_scopes.tsv", "summary.json", "report.md", "comparison_verification.json"]}
    require(not (generated & set(extra_paths)), "Combined output would overwrite gene provenance")
    sources = {arm: {"path": str(item["path"]), "verification_sha256": item["verification_sha256"],
                     "verified_artifacts": item["artifact_count"]} for arm, item in evaluations.items()}
    protocol = {"schema_version": 1, "code_sha256": sha(__file__), "evaluations": sources,
                "panel_metadata_sha256": checks["identical_panel_metadata_sha256"],
                "gene_provenance_sha256": {str(path): sha(path) for path in extra_paths}}
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "comparison_protocol.json"
    if protocol_path.exists():
        require(read(protocol_path) == protocol, "Combined output belongs to different code/inputs; use a new output")
    else:
        save(protocol_path, protocol)
    summary = {"complete": True, "completed_KST": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        "panel": evaluations["hvg3000"]["summary"]["panel"], "input_evaluations": sources,
        "representations": rows, "selected_arrays": arrays,
        "embedding_export_scope": {arm: {
            "sysvi_file_shape": value["protocol"]["embedding_inputs"]["SysVI30"]["full_shape"],
            "selected_panel_shape": value["protocol"]["embedding_inputs"]["SysVI30"]["selected_shape"],
            "selection_layout": value["protocol"]["embedding_inputs"]["SysVI30"]["layout"],
            "source_array_path": value["protocol"]["embedding_inputs"]["SysVI30"]["path"]}
            for arm, value in evaluations.items()},
        "within_gene_version_deltas": deltas(rows), "compatibility": checks,
        "gene_provenance": [{"path": str(path), "sha256": sha(path)} for path in extra_paths],
        "gene_overlap": overlap, "disease_selection_provenance": disease_sources,
        "cross_gene_version_equal_arrays": {
            method: arrays[f"hvg3000_{suffix}"]["selected_array_sha256"] == arrays[f"disease3000_{suffix}"]["selected_array_sha256"]
            for method, suffix, _ in REPRESENTATIONS},
        "additional_model_fits": 0, "additional_statistical_tests": 0,
        "scope": "Descriptive comparison of feature-selection and within-feature-set representation changes; no external validation claim"}
    pd.DataFrame(rows).to_csv(output / "metrics.tsv", sep="\t", index=False)
    pd.DataFrame(summary["within_gene_version_deltas"]).to_csv(output / "within_gene_version_deltas.tsv", sep="\t", index=False)
    full_mixing = [dict(gene_version=arm, **row) for arm, value in evaluations.items()
                   for row in value["summary"]["mixing"]]
    pd.DataFrame(full_mixing).to_csv(output / "mixing_all_scopes.tsv", sep="\t", index=False)
    save(output / "summary.json", summary)
    save(output / "input_verification.json", {"complete": True, "input_evaluations": sources, "compatibility": checks})
    write_report(output, summary, evaluations, extra_paths)
    artifacts = ("comparison_protocol.json", "input_verification.json", "metrics.tsv",
                 "within_gene_version_deltas.tsv", "mixing_all_scopes.tsv", "summary.json", "report.md")
    for item in evaluations.values():
        require(sha(item["path"] / "evaluation_verification.json") == item["verification_sha256"],
                "A source evaluation manifest changed during comparison")
    result = {"complete": True, "four_explicit_representations": True, "same_panel_and_support_verified": True,
              "source_evaluations_modified": False, "additional_model_fits": 0,
              "artifacts_sha256": {name: sha(output / name) for name in artifacts},
              "completed_KST": summary["completed_KST"]}
    save(output / "comparison_verification.json", result)
    print(json.dumps({"complete": True, "output": str(output), "representations": 4,
                      "panel_cells": summary["panel"]["cells"]}, ensure_ascii=False), flush=True)
    return result


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--hvg-evaluation", type=Path, required=True)
    value.add_argument("--disease-evaluation", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--gene-overlap", type=Path)
    value.add_argument("--gene-provenance", type=Path, action="append", default=[])
    return value


def main(argv=None):
    run(parser().parse_args(argv))


if __name__ == "__main__":
    main()
