#!/usr/bin/env python3
"""Frozen, common KD50 gene-risk evaluation for HJL v0 and v1.

Prepare uses expression and metadata only. Each arm is evaluated independently
after its minimum-validation-MSE checkpoint is final. No training file changes.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score

V1 = Path(__file__).resolve().parents[1]
HJL = V1.parent
DEFAULT_REPORT = V1 / "reports/v0_vs_v1"
PRIMARY_LABEL = "KD50 발현 매칭 대조 유전자 macro AUROC"
AP_LABEL = "KD50 발현 매칭 대조 유전자 macro AP"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def fraction_down(x, gene, fraction=.5):
    """Change one coordinate in log1p-normalized expression, without renorm."""
    import torch
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0,1]")
    result = x.clone()
    if fraction:
        result[:, gene] = torch.log1p(torch.expm1(x[:, gene].float()) * (1 - fraction)).to(x.dtype)
    return result


def matched_pairs(X, genes, genes_table, train_rows):
    """Original greedy expression match, with train-only means and stable ties."""
    gt = genes_table.set_index("ensembl_id") if "ensembl_id" in genes_table else genes_table
    gt = gt.loc[list(genes)]
    mean = np.asarray(X[np.asarray(train_rows)].mean(0)).ravel()
    risks = np.flatnonzero(gt.risk227.to_numpy(dtype=bool))
    remaining = set(np.flatnonzero((gt.hvg_fill & ~gt.risk227 & ~gt.shi_target & ~gt.igvf_target).to_numpy()).tolist())
    if len(remaining) < len(risks):
        raise ValueError("Not enough eligible expression-matched control genes")
    result = []
    for risk in sorted(risks, key=lambda g: (-float(mean[g]), str(genes[g]))):
        control = min(remaining, key=lambda g: (abs(float(mean[g]) - float(mean[risk])), str(genes[g])))
        remaining.remove(control)
        result.append((risk, control))
    return np.asarray(result, dtype=np.int64).reshape(-1, 2)


def pure_rows(metadata, fold):
    donor, diagnosis = np.asarray(metadata["donor"]), np.asarray(metadata["diagnosis"])
    mixed = [d for d in np.unique(donor) if len(np.unique(diagnosis[donor == d])) > 1]
    return np.flatnonzero((np.asarray(metadata["fold"]) == fold) & np.isin(diagnosis, [0, 1]) & ~np.isin(donor, mixed))


def select_cells(metadata, fold=0, cap=20, seed=0):
    eligible = pure_rows(metadata, fold)
    donor, ct = np.asarray(metadata["donor"]), np.asarray(metadata["cell_type"])
    rng = np.random.default_rng(seed)
    chosen = []
    for d in np.unique(donor[eligible]):
        for c in np.unique(ct[eligible]):
            rows = eligible[(donor[eligible] == d) & (ct[eligible] == c)]
            if len(rows):
                chosen.extend(rows if len(rows) <= cap else rng.choice(rows, cap, replace=False))
    return np.sort(np.asarray(chosen, dtype=np.int64))


def _expression_counts(X, metadata, selected_rows, n_types):
    ct = np.asarray(metadata["cell_type"])
    return np.stack([np.asarray((X[selected_rows[ct[selected_rows] == c]] > 0).sum(0)).ravel()
                     for c in range(n_types)])


def common_panel(X, metadata, selected_rows, pairs, n_types=3, min_expressing=20):
    counts = _expression_counts(X, metadata, np.asarray(selected_rows), n_types)
    return (counts[:, pairs[:, 0]] >= min_expressing).all(0) & (counts[:, pairs[:, 1]] >= min_expressing).all(0)


def _macro(risk, control):
    y = np.r_[np.ones(len(risk)), np.zeros(len(control))]
    scores = np.concatenate((risk, control), axis=0)
    return {"auroc": float(np.mean([roc_auc_score(y, scores[:, c]) for c in range(scores.shape[1])])),
            "ap": float(np.mean([average_precision_score(y, scores[:, c]) for c in range(scores.shape[1])]))}


def paired_bootstrap(risk_scores_v0, ctrl_scores_v0, risk_scores_v1, ctrl_scores_v1,
                     n_bootstrap=1999, seed=20261203):
    arrays = [np.asarray(x, dtype=np.float64) for x in
              (risk_scores_v0, ctrl_scores_v0, risk_scores_v1, ctrl_scores_v1)]
    if (not arrays[0].ndim == 2 or len({x.shape for x in arrays}) != 1 or
            not len(arrays[0]) or arrays[0].shape[1] != 3):
        raise ValueError("All scores must have the same nonempty pair-by-three-celltypes shape")
    if not all(np.isfinite(x).all() for x in arrays) or n_bootstrap < 1:
        raise ValueError("Finite scores and a positive bootstrap count are required")
    a, b = _macro(*arrays[:2]), _macro(*arrays[2:])
    rng = np.random.default_rng(seed)
    differences = {key: [] for key in a}
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(arrays[0]), size=len(arrays[0]))
        old, new = _macro(*(x[indices] for x in arrays[:2])), _macro(*(x[indices] for x in arrays[2:]))
        for key in differences:
            differences[key].append(new[key] - old[key])
    return {key: {"baseline_v0": a[key], "modified_v1": b[key], "delta": b[key] - a[key],
                  "ci95_lower": float(np.quantile(differences[key], .025)),
                  "ci95_upper": float(np.quantile(differences[key], .975))}
            for key in differences}


def _cache():
    cache = HJL / "v0/monitor/cache_eval"
    manifest = read(cache / "manifest.json")
    if not manifest.get("complete"):
        raise ValueError("The shared RNA cache is incomplete")
    for name, expected in manifest["files"].items():
        path = cache / name
        if sha(path) != expected["sha256"]:
            raise ValueError(f"Shared cache hash changed: {name}")
    X = sparse.load_npz(cache / "expression.npz").tocsr()
    with np.load(cache / "metadata.npz", allow_pickle=False) as archive:
        metadata = {k: archive[k] for k in archive.files}
    return X, metadata, read(cache / "genes.json"), read(cache / "names.json"), manifest


def prepare_roster(report_dir=DEFAULT_REPORT):
    """Freeze the roster before inspecting either model's KD scores."""
    report_dir = Path(report_dir)
    if any((report_dir / "kd" / arm / "complete.json").exists() for arm in ("v0", "v1")):
        raise ValueError("A completed arm already exists; do not replace its frozen roster")
    X, metadata, genes, names, cache_manifest = _cache()
    if names["cell_type"] != ["L2/3 IT", "L4-5 IT", "Pvalb"]:
        raise ValueError("Expected the original three fixed HJL cell types")
    gt_path = HJL / "comparisons/v2_vs_v0_20261203/inputs/genes_table.tsv"
    gt = pd.read_csv(gt_path, sep="\t")
    train_rows, selected = pure_rows(metadata, 2), select_cells(metadata)
    pairs = matched_pairs(X, genes, gt, train_rows)
    keep = common_panel(X, metadata, selected, pairs)
    primary_pairs, pair_ids = pairs[keep], np.flatnonzero(keep)
    mean = np.asarray(X[train_rows].mean(0)).ravel()
    counts = _expression_counts(X, metadata, selected, 3)
    table = pd.DataFrame({"pair_id": np.arange(len(pairs)), "risk_idx": pairs[:, 0], "control_idx": pairs[:, 1],
        "risk_gene": [genes[i] for i in pairs[:, 0]], "control_gene": [genes[i] for i in pairs[:, 1]],
        "train_risk_mean": mean[pairs[:, 0]], "train_control_mean": mean[pairs[:, 1]],
        "absolute_mean_distance": abs(mean[pairs[:, 0]] - mean[pairs[:, 1]]), "primary_panel": keep})
    for c in range(3):
        table[f"risk_expressing_type{c}"] = counts[c, pairs[:, 0]]
        table[f"control_expressing_type{c}"] = counts[c, pairs[:, 1]]
    kd = report_dir / "kd"
    kd.mkdir(parents=True, exist_ok=True)
    table.to_csv(kd / "roster_pairs.tsv", sep="\t", index=False)
    pd.DataFrame({"cell_index": selected, **{key: values[selected] for key, values in metadata.items()}}).to_csv(
        kd / "selected_cells.tsv", sep="\t", index=False)
    np.savez(kd / "panel.npz", pairs=primary_pairs, pair_ids=pair_ids, all_pairs=pairs,
             selected_rows=selected, train_rows=train_rows)
    with np.load(HJL / "v0/assets/knowledge.npz", allow_pickle=False) as knowledge:
        asd_links = set(knowledge["dg_gene"][knowledge["dg_disease"] == 0].tolist())
    roster_genes = np.r_[primary_pairs[:, 0], primary_pairs[:, 1]]
    exposures = int((X[selected][:, roster_genes] > 0).sum())
    gt_indexed = gt.set_index("ensembl_id").loc[genes]
    protocol = {
        "complete": True, "status": "metadata_and_expression_roster_frozen_before_KD_scoring",
        "roster_frozen_KST": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        "assumption": {"user_confirmation_pending": True,
            "interpretation": "matched controls means KD50 known-risk genes versus expression-matched HVG controls; clinical donor AUROC/AP remain supplemental"},
        "primary": {"label": PRIMARY_LABEL}, "main_secondary": {"label": AP_LABEL},
        "primary_definition": {
            "비교 대상": "질환 위험 유전자와 발현량을 맞춘 HVG 대조 유전자의 KD50 예측 변화; 환자 진단 AUROC가 아니다.",
            "고정 표본": "test 17명·991개 세포; donor×세포유형당 최대20개, seed0. 위험/대조188쌍을 두 모델과 세 유형에 공통 사용한다.",
            "매칭과 축": "순수 ASD/Control train51명·37,328개 세포만 사용한다. 발현 평균의 최근접 greedy 1:1 매칭; 축은 donor평균 ASD−Control 단위벡터다.",
            "매칭 품질": "188쌍의 발현 평균 차이 중앙값0.2200·최댓값1.6846(logCP10k); 완벽하게 발현량이 일치하는 대조군은 아니다.",
            "개입과 정밀도": "logCP10k 단일 유전자 좌표를 log1p(0.5×expm1(x))로 변경하며 라이브러리를 재정규화하지 않는다. FP32·autocast/TF32 off·고정 B128/padding. baseline cache는 전체991세포 두 순열 재인코딩의 최대절대오차≤1e-6 검증 후 사용한다.",
            "점수": "Δz·train질환축의 발현 세포 평균. 값이 클수록 위험 유전자라고 예측하며 평가 점수를 보고 방향을 뒤집지 않는다.",
            "주지표": "세포유형별 유전자 AUROC를 세 유형에 동일 가중하여 평균한다. AP도 같은 방식이며 위험/대조균형 패널의 AP 기준선은0.5다.",
            "95% 구간": "고정된 test세포·학습모델·train축에 조건부인 matched유전자쌍 bootstrap이다(1,999회,seed20261203). 같은 쌍을 두 모델과 세 유형에 함께 재표집한다. donor 또는 학습seed 불확실성 구간이 아니다.",
            "학습 중복": "주패널 위험119/188·대조11/188개가 ASD DG학습 연결과 겹친다. 새 유전자 일반화 또는 실험적 KD 검증 성능이 아니다.",
        },
        "matching": "Train-only pure ASD/Control cell-weighted mean logCP10k; risk order descending mean then Ensembl ID; nearest eligible unused HVG by absolute mean difference then Ensembl ID.",
        "gene_counts": {"risk_available": len(pairs), "eligible_HVG_pool": int((gt_indexed.hvg_fill & ~gt_indexed.risk227 & ~gt_indexed.shi_target & ~gt_indexed.igvf_target).sum()),
                        "primary_pairs": len(primary_pairs), "primary_genes": 2 * len(primary_pairs)},
        "train_cells_for_matching_and_axes": len(train_rows), "train_donors": len(np.unique(metadata["donor"][train_rows])),
        "test_cells": len(selected), "test_donors": len(np.unique(metadata["donor"][selected])),
        "cell_types": names["cell_type"], "cap_per_donor_celltype": 20, "cell_seed": 0,
        "fraction": .5, "library_renormalization_after_KD": False,
        "primary_expressing_cell_gene_pairs": exposures,
        "backend": {"dtype": "float32", "autocast": False, "TF32": False,
                    "default_policy": "cached_baseline_audited", "fixed_full_inference_batch_size": 128,
                    "padding": "repeat last row and discard padded outputs",
                    "baseline_cache_audit": "all991 cells; two deterministic permutations; max_abs_delta_z<=1e-6"},
        "bootstrap": {"unit": "matched gene pair; same sampled IDs across both models and all three types",
                      "replicates": 1999, "seed": 20261203, "interval": "percentile 95% of v1-minus-v0 differences"},
        "limitations": ["Gene-risk ranking is a surrogate; no measured perturbation ground truth.",
            "Prior-supervision overlaps these risk labels; this is not new-gene generalization.",
            "Test cells, selected models and train axes are conditioned on; pair bootstrap does not measure donor or training-seed uncertainty.",
            "Controls are nearest available HVGs; some pairs remain imperfectly matched in expression.",
            "Balanced risk/control panel has AP chance baseline .5; this is not clinical precision."],
        "ASD_training_link_overlap": {"all_risk": sum(int(i) in asd_links for i in pairs[:, 0]),
            "all_matched_controls": sum(int(i) in asd_links for i in pairs[:, 1]),
            "primary_risk": sum(int(i) in asd_links for i in primary_pairs[:, 0]),
            "primary_controls": sum(int(i) in asd_links for i in primary_pairs[:, 1])},
        "matching_distance_quantiles": {"quantiles": [0., .25, .5, .75, 1.],
            "all_pairs": np.quantile(abs(mean[pairs[:, 0]] - mean[pairs[:, 1]]), [0., .25, .5, .75, 1.]).tolist(),
            "primary_panel": np.quantile(abs(mean[primary_pairs[:, 0]] - mean[primary_pairs[:, 1]]), [0., .25, .5, .75, 1.]).tolist()},
        "source_sha256": {"kd_evaluator": sha(__file__), "genes_table": sha(gt_path),
            "cache_manifest": sha(HJL / "v0/monitor/cache_eval/manifest.json"),
            **{f"kd/{name}": sha(kd / name) for name in ("panel.npz", "roster_pairs.tsv", "selected_cells.tsv")}},
        "shared_cache_identity": cache_manifest["identity"],
    }
    if (len(pairs), len(primary_pairs), len(train_rows), len(selected)) != (226, 188, 37328, 991):
        raise ValueError("Observed cohort counts differ from the reviewed fixed KD50 protocol")
    write(report_dir / "protocol.json", protocol)
    return protocol


def _plan(report_dir):
    report_dir = Path(report_dir)
    protocol = read(report_dir / "protocol.json")
    for name, expected in protocol["source_sha256"].items():
        path = Path(__file__) if name == "kd_evaluator" else (HJL / "comparisons/v2_vs_v0_20261203/inputs/genes_table.tsv" if name == "genes_table"
            else HJL / "v0/monitor/cache_eval/manifest.json" if name == "cache_manifest" else report_dir / name)
        if sha(path) != expected:
            raise ValueError(f"Frozen KD evaluation input changed: {name}")
    with np.load(report_dir / "kd/panel.npz", allow_pickle=False) as archive:
        panel = {key: archive[key] for key in archive.files}
    return protocol, panel


def amend_execution(report_dir=DEFAULT_REPORT, gpu_uuid=None, gpu_memory_fraction=None,
                    device=None, cpu_threads=None, inference_batch_size=None):
    """Amend execution only; never rematch or rewrite frozen roster artifacts."""
    report_dir = Path(report_dir)
    if any((report_dir / "kd" / arm / "complete.json").exists() for arm in ("v0", "v1")):
        raise ValueError("Do not amend execution after actual arm evaluation")
    protocol = read(report_dir / "protocol.json")
    for name in ("panel.npz", "roster_pairs.tsv", "selected_cells.tsv"):
        if sha(report_dir / "kd" / name) != protocol["source_sha256"][f"kd/{name}"]:
            raise ValueError("Frozen metadata/expression roster changed")
    previous_backend = protocol["backend"]
    selected_device = device or previous_backend.get("device", "cuda")
    if selected_device not in ("cpu", "cuda"):
        raise ValueError("Evaluation device must be cpu or cuda")
    threads = cpu_threads or (16 if selected_device == "cpu" else 4)
    batch_size = inference_batch_size or (8 if selected_device == "cpu" else 128)
    if threads < 1 or batch_size < 2 or batch_size % 2:
        raise ValueError("Positive threads and an even inference batch size are required")
    protocol["backend"] = {"dtype": "float32", "autocast": False, "TF32": False,
        "device": selected_device, "cpu_threads": threads,
        "mha_fastpath": selected_device != "cpu",
        "default_policy": "cached_baseline_audited", "fixed_full_inference_batch_size": batch_size,
        "padding": "repeat last row and discard padded outputs",
        "baseline_cache_audit": "all991 cells reencoded in two deterministic permutations; maximum absolute delta-z <=1e-6 required",
        "strict_paired_fallback": "explicit --strict-paired; both arms must use the same execution policy"}
    if selected_device == "cuda":
        selected_uuid = gpu_uuid or previous_backend.get("evaluation_gpu_uuid") or read(_arm_files("v0")[1] / "protocol.json")["configuration"]["gpu_uuid"]
        fraction = gpu_memory_fraction if gpu_memory_fraction is not None else previous_backend.get("gpu_memory_fraction", .3)
        if not str(selected_uuid).startswith("GPU-") or not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("A GPU UUID and a memory fraction in (0,1] are required")
        protocol["backend"].update(evaluation_gpu_uuid=selected_uuid, gpu_memory_fraction=fraction,
            minimum_free_MiB=8000)
    if selected_device == "cpu":
        protocol["backend"].update(OMP_DYNAMIC=False, MKL_DYNAMIC=False, nice=19)
    protocol["primary_definition"]["개입과 정밀도"] = (f"logCP10k 단일좌표 KD50, 라이브러리 재정규화 없음. {selected_device.upper()} FP32·autocast/TF32 off·고정 B{batch_size}/padding·CPU threads{threads}. "
        "원본991세포 baseline cache는 전체세포의 두 순열 재인코딩과 최대절대오차≤1e-6 검증 후 사용한다. CPU는 MHA fastpath off(SDPA), 모든 축·cache·KD를 동일 backend로 새 계산한다.")
    protocol["execution_amended_KST"] = datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
    protocol["roster_unchanged_by_execution_amendment"] = True
    protocol["source_sha256"]["kd_evaluator"] = sha(__file__)
    write(report_dir / "protocol.json", protocol)
    _plan(report_dir)
    return protocol


def fixed_batch_encode(encode, rows, batch_size):
    """Encode cells independently with one fixed full batch shape, including tail."""
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows) or batch_size < 1:
        raise ValueError("Nonempty rows and positive batch_size are required")
    results = []
    for start in range(0, len(rows), batch_size):
        selected = rows[start:start + batch_size]
        padded = np.r_[selected, np.repeat(selected[-1], batch_size - len(selected))]
        encoded = np.asarray(encode(padded))
        if encoded.shape[0] != batch_size:
            raise ValueError("Encoder changed the fixed batch row count")
        results.append(encoded[:len(selected)])
    return np.concatenate(results)


def audit_baseline_cache(encode, rows, baseline, batch_size, seed=20261203):
    """Every selected cell is reencoded under two different batch permutations."""
    if not np.isfinite(baseline).all():
        raise FloatingPointError("Nonfinite FP32 baseline embeddings")
    rng = np.random.default_rng(seed)
    maximum = 0.
    for _ in range(2):
        order = rng.permutation(len(rows))
        repeated = fixed_batch_encode(encode, np.asarray(rows)[order], batch_size)
        if repeated.shape != baseline.shape or not np.isfinite(repeated).all():
            raise FloatingPointError("Invalid reencoded FP32 baseline embeddings")
        maximum = max(maximum, float(np.max(np.abs(repeated - baseline[order]))))
    if maximum > 1e-6:
        raise FloatingPointError(f"FP32 baseline-cache audit failed ({maximum}); use strict paired policy")
    return maximum


def _arm_files(arm):
    if arm not in ("v0", "v1"):
        raise ValueError("arm must be v0 or v1")
    directory = HJL / arm
    config = read(directory / f"configs/{arm}_transformer_raw.json")
    return directory, directory / config["output"]


def evaluation_gpu_settings(training_uuid, backend, gpu_uuid=None, gpu_memory_fraction=None):
    """Resolve evaluation-only device settings, without touching a CUDA handle."""
    expected_uuid = backend.get("evaluation_gpu_uuid", training_uuid)
    expected_fraction = backend.get("gpu_memory_fraction", .3)
    selected_uuid = gpu_uuid or expected_uuid
    fraction = expected_fraction if gpu_memory_fraction is None else gpu_memory_fraction
    if selected_uuid != expected_uuid or fraction != expected_fraction:
        raise ValueError("Evaluation GPU override differs from frozen execution protocol; amend execution first")
    if not str(selected_uuid).startswith("GPU-") or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Invalid evaluation GPU UUID or memory fraction")
    return selected_uuid, float(fraction)


def query_evaluation_gpu(gpu_uuid, minimum_free_MiB=8000):
    """Query only the selected UUID; an unhealthy unrelated GPU is untouched."""
    observed = subprocess.check_output(["nvidia-smi", f"--id={gpu_uuid}",
        "--query-gpu=uuid,memory.free,memory.total,name", "--format=csv,noheader,nounits"], text=True).strip().split(",", 3)
    if len(observed) != 4 or observed[0].strip() != gpu_uuid:
        raise RuntimeError("Selected evaluation GPU UUID does not match its NVML handle")
    if float(observed[1]) < minimum_free_MiB:
        raise RuntimeError("Selected evaluation GPU has less than the required free memory")
    return {"uuid": gpu_uuid, "free_MiB": float(observed[1]), "total_MiB": float(observed[2]), "name": observed[3].strip()}


def _model(arm, metadata, names, wait=False, backend=None, gpu_uuid=None, gpu_memory_fraction=None):
    directory, output = _arm_files(arm)
    while not (output / "metrics.json").exists() or not read(output / "metrics.json").get("complete"):
        if not wait:
            raise ValueError(f"{arm} training/export is not complete")
        print(json.dumps({"stage": "waiting_training_completion", "arm": arm}), flush=True)
        time.sleep(10)
    protocol, metrics = read(output / "protocol.json"), read(output / "metrics.json")
    config = protocol["configuration"]
    backend = backend or {}
    selected_device = backend.get("device", "cuda")
    threads = backend.get("cpu_threads", 16 if selected_device == "cpu" else 4)
    if selected_device not in ("cpu", "cuda") or not isinstance(threads, int) or threads < 1:
        raise ValueError("Invalid evaluation device or CPU thread count")
    selected_uuid = memory_fraction = observed_gpu = None
    previous_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if selected_device == "cuda":
        selected_uuid, memory_fraction = evaluation_gpu_settings(config["gpu_uuid"], backend, gpu_uuid, gpu_memory_fraction)
        observed_gpu = query_evaluation_gpu(selected_uuid, backend.get("minimum_free_MiB", 8000))
        os.environ["CUDA_VISIBLE_DEVICES"] = selected_uuid
    else:
        if gpu_uuid is not None or gpu_memory_fraction is not None:
            raise ValueError("A CPU evaluation must not supply GPU overrides")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = str(threads)
        os.environ["OMP_DYNAMIC"] = os.environ["MKL_DYNAMIC"] = "FALSE"
        if os.nice(0) < 19:
            os.nice(19 - os.nice(0))
    import torch
    handle_uuid = None
    if selected_device == "cuda":
        if torch.cuda.is_initialized() and previous_mask != selected_uuid:
            raise RuntimeError("Use a fresh evaluation process when selecting a different GPU UUID")
        if not torch.cuda.is_available():
            raise RuntimeError("KD evaluation requires the selected healthy GPU")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != selected_uuid or torch.cuda.device_count() != 1:
            raise RuntimeError("The evaluation process must expose exactly the selected GPU UUID")
        properties = torch.cuda.get_device_properties(0)
        if properties.name != observed_gpu["name"] or abs(properties.total_memory / 1024 ** 2 - observed_gpu["total_MiB"]) > 1024:
            raise RuntimeError("CUDA device handle does not match the selected NVML device")
        handle_uuid = str(getattr(properties, "uuid", ""))
        if handle_uuid and handle_uuid.removeprefix("GPU-").lower() != selected_uuid.removeprefix("GPU-").lower():
            raise RuntimeError("CUDA device UUID differs from the evaluation UUID")
        torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(backend.get("mha_fastpath", selected_device != "cpu"))
    torch.set_float32_matmul_precision("highest")
    runtime_device = torch.device("cuda:0" if selected_device == "cuda" else "cpu")
    for relative, expected in protocol["source_code_sha256"].items():
        if sha(directory / relative) != expected:
            raise ValueError(f"Frozen {arm} training source changed: {relative}")
    for v in ("v0", "v1"):
        sys.path.insert(0, str(HJL / v / "src"))
    package = "hjl_edit" if arm == "v0" else "hjl_v1"
    bootstrap = importlib.import_module(package + ".bootstrap")
    bootstrap.activate_vendor()
    workflow = importlib.import_module(package + ".workflow")
    from types import SimpleNamespace
    data = SimpleNamespace(names=names, **{key: value for key, value in metadata.items() if key != "fold"})
    knowledge_path = directory / config["knowledge"]
    if sha(knowledge_path) != protocol["knowledge_sha256"]:
        raise ValueError("Selected model knowledge identity changed")
    with np.load(knowledge_path, allow_pickle=False) as archive:
        knowledge = {key: archive[key] for key in archive.files}
    model = workflow.build_model(config, knowledge, data, str(runtime_device)).float()
    selected = torch.load(output / "best.pt", map_location=runtime_device, weights_only=False)
    if selected["identity_sha256"] != protocol["identity_sha256"]:
        raise ValueError("Selected checkpoint provenance differs")
    epochs = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines() if line]
    chosen = min(epochs, key=lambda row: row["validation"]["reconstruction_MSE"])
    if (selected["epoch"], selected["step"]) != (chosen["epoch"], chosen["step"]) or selected["epoch"] != metrics["selected_epoch"]:
        raise ValueError("Checkpoint is not the recorded minimum-validation-MSE model")
    model.load_state_dict(selected["model"], strict=True)
    model.eval()
    with torch.no_grad(), torch.autocast(selected_device, enabled=False):
        prior = model.prior().detach()
    identity = {"checkpoint_sha256": sha(output / "best.pt"), "training_protocol_sha256": sha(output / "protocol.json"),
        "selected_epoch": selected["epoch"], "selected_step": selected["step"], "gpu_uuid": selected_uuid,
        "training_gpu_uuid": config["gpu_uuid"], "evaluation_gpu_uuid": selected_uuid,
        "evaluation_device": observed_gpu if selected_device == "cuda" else {"kind": "cpu", "machine": os.uname().machine},
        "cuda_handle_uuid": handle_uuid, "process_nice": os.nice(0),
        "device": selected_device, "cpu_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "mha_fastpath": torch.backends.mha.get_fastpath_enabled(),
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "dtype": "float32", "autocast": False, "TF32": False, "gpu_memory_fraction": memory_fraction}
    identity.update(knowledge_sha256=protocol["knowledge_sha256"], source_h5ad=protocol["source_h5ad"],
                    source_split_sha256=protocol["source_split_sha256"])
    return torch, model, prior, identity


def _conditions(torch, metadata, rows, device):
    return {key: torch.as_tensor(metadata[key][rows], device=device) for key in
            ("age", "sex", "region", "species", "dataset")}


def _train_axes(torch, model, prior, X, metadata, rows, batch_size):
    device = prior.device
    with torch.inference_mode(), torch.autocast(device.type, enabled=False):
        def encode(selected):
            x = torch.as_tensor(X[selected].toarray(), device=device, dtype=torch.float32)
            return model.embed(x, _conditions(torch, metadata, selected, device), prior).cpu().numpy()
        embeddings = fixed_batch_encode(encode, rows, batch_size)
    axes = np.zeros((3, 64), dtype=np.float32)
    for ct in range(3):
        centers = {}
        for dx in (0, 1):
            mask = (metadata["cell_type"][rows] == ct) & (metadata["diagnosis"][rows] == dx)
            donors = np.unique(metadata["donor"][rows][mask])
            if len(donors) < 2:
                raise ValueError("A train disease axis lacks two donors per diagnosis")
            centers[dx] = np.mean([embeddings[mask & (metadata["donor"][rows] == donor)].mean(0) for donor in donors], axis=0)
        axis = centers[1] - centers[0]
        axes[ct] = axis / (np.linalg.norm(axis) + 1e-8)
    return axes


def _work_items(X, selected_rows, pairs):
    genes = np.r_[pairs[:, 0], pairs[:, 1]]
    positive = (X[selected_rows][:, genes] > 0).tocsc()
    cell_positions = positive.indices.copy()
    gene_slots = np.repeat(np.arange(len(genes)), np.diff(positive.indptr))
    return genes, gene_slots, cell_positions


def memory_metrics(torch, device):
    return {"peak_gpu_MiB": torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else None,
            "peak_RSS_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def run_arm(arm, report_dir=DEFAULT_REPORT, pair_batch_size=64, wait=False,
            benchmark=False, max_batches=None, cache_baseline=True, inference_batch_size=None,
            gpu_uuid=None, gpu_memory_fraction=None, device=None, cpu_threads=None):
    report_dir = Path(report_dir)
    protocol, panel = _plan(report_dir)
    if pair_batch_size < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("Batch counts must be positive")
    if max_batches is not None and not benchmark:
        raise ValueError("Partial runs are benchmark-only and cannot produce evaluation results")
    backend = protocol["backend"]
    if device is not None and device != backend.get("device", "cuda"):
        raise ValueError("Device differs from execution protocol; amend execution first")
    if cpu_threads is not None and cpu_threads != backend.get("cpu_threads", 4):
        raise ValueError("CPU threads differ from execution protocol; amend execution first")
    inference_batch_size = inference_batch_size or backend.get("fixed_full_inference_batch_size", 2 * pair_batch_size)
    if inference_batch_size < 2 or inference_batch_size % 2:
        raise ValueError("Fixed inference batch size must be a positive even number")
    if not benchmark and inference_batch_size != backend["fixed_full_inference_batch_size"]:
        raise ValueError("Full evaluation batch size differs from the frozen execution protocol")
    pair_batch_size = inference_batch_size // 2
    policy = "cached_baseline_audited" if cache_baseline else "strict_paired"
    X, metadata, genes, names, _ = _cache()
    torch, model, prior, identity = _model(arm, metadata, names, wait, protocol["backend"], gpu_uuid, gpu_memory_fraction)
    runtime_device = prior.device
    cache_identity = protocol["shared_cache_identity"]
    if identity["knowledge_sha256"] != cache_identity["knowledge_sha256"] or identity["source_h5ad"] != cache_identity["sources"]["source_h5ad"]:
        raise ValueError("Selected model and frozen KD input source identities differ")
    if identity["source_split_sha256"] != sha(cache_identity["sources"]["source_split"]["path"]):
        raise ValueError("Selected model and frozen KD donor split differ")
    directory = report_dir / "kd" / arm
    directory.mkdir(parents=True, exist_ok=True)
    status = directory / ("benchmark_status.json" if benchmark else "status.json")
    if not benchmark and (directory / "complete.json").exists():
        previous = read(directory / "complete.json")
        if (previous["checkpoint_sha256"] == identity["checkpoint_sha256"] and
                previous["plan_sha256"] == sha(report_dir / "protocol.json")):
            return previous
        raise ValueError("A different completed checkpoint already occupies this arm")
    write(status, {"stage": "benchmarking_forward" if benchmark else "encoding_FP32_train_axes", "complete": False,
                   "arm": arm, "pid": os.getpid(), "pair_batch_size": pair_batch_size,
                   "inference_batch_size": inference_batch_size, "execution_policy": policy})
    axes = np.zeros((3, 64), dtype=np.float32) if benchmark else _train_axes(
        torch, model, prior, X, metadata, panel["train_rows"], inference_batch_size)
    if not benchmark:
        np.save(directory / "train_axes_FP32.npy", axes)
    roster, slots, positions = _work_items(X, panel["selected_rows"], panel["pairs"])
    count_genes = len(roster)
    totals = np.zeros((count_genes, 3, 4), dtype=np.float64)  # proj,norm,cos,count
    donor_totals = np.zeros((count_genes, 3, len(names["donor"]), 2), dtype=np.float64)
    exposures_per_batch = inference_batch_size if cache_baseline else pair_batch_size
    total_batches = math.ceil(len(slots) / exposures_per_batch)
    n_batches = min(total_batches, max_batches or 5) if benchmark else total_batches
    baseline = None
    if cache_baseline:
        with torch.inference_mode(), torch.autocast(runtime_device.type, enabled=False):
            def encode(selected):
                tensor = torch.as_tensor(X[selected].toarray(), device=runtime_device, dtype=torch.float32)
                return model.embed(tensor, _conditions(torch, metadata, selected, runtime_device), prior).cpu().numpy()
            baseline = fixed_batch_encode(encode, panel["selected_rows"], inference_batch_size)
            no_op_max_abs = audit_baseline_cache(encode, panel["selected_rows"], baseline, inference_batch_size)
        if not benchmark:
            np.save(directory / "baseline_z_FP32.npy", baseline)
    # Strict fallback checks original/original pairs in the same full batch.
    warm_rows = panel["selected_rows"][positions[:pair_batch_size]]
    warm_rows = np.r_[warm_rows, np.repeat(warm_rows[-1], pair_batch_size - len(warm_rows))]
    x = torch.as_tensor(X[warm_rows].toarray(), device=runtime_device, dtype=torch.float32)
    cond = _conditions(torch, metadata, warm_rows, runtime_device)
    with torch.inference_mode(), torch.autocast(runtime_device.type, enabled=False):
        for _ in range(2):
            no_op = model.embed(torch.cat((x, x)), {key: torch.cat((value, value)) for key, value in cond.items()}, prior)
        strict_no_op_max = float((no_op[len(x):] - no_op[:len(x)]).abs().max())
        no_op_max_abs = max(no_op_max_abs, strict_no_op_max) if cache_baseline else strict_no_op_max
    if no_op_max_abs > 1e-6:
        raise FloatingPointError(f"Paired FP32 no-op drift is too large: {no_op_max_abs}")
    if runtime_device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with torch.inference_mode(), torch.autocast(runtime_device.type, enabled=False):
        axis_tensor = torch.as_tensor(axes, device=runtime_device)
        for batch in range(n_batches):
            selection = slice(batch * exposures_per_batch, (batch + 1) * exposures_per_batch)
            batch_slots = slots[selection]
            cell_rows = panel["selected_rows"][positions[selection]]
            ct, donors = metadata["cell_type"][cell_rows], metadata["donor"][cell_rows]
            valid_count = len(cell_rows)
            padded_rows = np.r_[cell_rows, np.repeat(cell_rows[-1], exposures_per_batch - valid_count)]
            padded_slots = np.r_[batch_slots, np.repeat(batch_slots[-1], exposures_per_batch - valid_count)]
            x = torch.as_tensor(X[padded_rows].toarray(), device=runtime_device, dtype=torch.float32)
            kd = x.clone()
            target_genes = torch.as_tensor(roster[padded_slots], device=runtime_device)
            row_idx = torch.arange(len(x), device=runtime_device)
            kd[row_idx, target_genes] = torch.log1p(torch.expm1(x[row_idx, target_genes]) * .5)
            cond = _conditions(torch, metadata, padded_rows, runtime_device)
            if cache_baseline:
                z = model.embed(kd, cond, prior)
                original_z = torch.as_tensor(baseline[positions[selection]], device=runtime_device)
                delta = z[:valid_count] - original_z
            else:
                z = model.embed(torch.cat((x, kd)), {key: torch.cat((value, value)) for key, value in cond.items()}, prior)
                delta = z[len(x):len(x) + valid_count] - z[:valid_count]
            norm = delta.norm(dim=-1)
            projection = (delta * axis_tensor[torch.as_tensor(ct, device=runtime_device)]).sum(-1)
            values = torch.stack((projection, norm, projection / norm.clamp_min(1e-12)), dim=-1).cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite FP32 knockdown scores")
            np.add.at(totals, (batch_slots, ct, np.s_[:3]), values)
            np.add.at(totals[:, :, 3], (batch_slots, ct), 1)
            np.add.at(donor_totals[:, :, :, 0], (batch_slots, ct, donors), values[:, 0])
            np.add.at(donor_totals[:, :, :, 1], (batch_slots, ct, donors), 1)
            if batch % 250 == 0 or batch + 1 == n_batches:
                elapsed = time.monotonic() - started
                record = {"stage": "benchmarking_forward" if benchmark else "evaluating_KD50", "complete": False,
                    "arm": arm, "pid": os.getpid(), "batch": batch + 1, "total_batches": n_batches,
                    "pair_batch_size": pair_batch_size, "elapsed_seconds": elapsed,
                    "inference_batch_size": inference_batch_size, "execution_policy": policy,
                    "ETA_seconds": elapsed / (batch + 1) * (n_batches - batch - 1),
                    **memory_metrics(torch, runtime_device)}
                write(status, record)
                print(json.dumps(record), flush=True)
    if runtime_device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    if benchmark:
        result = {"complete": False, "benchmark_only": True, "arm": arm, "batches": n_batches,
            "pair_batch_size": pair_batch_size, "elapsed_seconds": elapsed,
            "inference_batch_size": inference_batch_size, "execution_policy": policy,
            "seconds_per_batch": elapsed / n_batches, "full_KD_batches": total_batches,
            "projected_KD_seconds": elapsed / n_batches * total_batches,
            "train_axis_work_not_included": True, **memory_metrics(torch, runtime_device),
            "no_op_max_abs_delta_z": no_op_max_abs,
            **identity}
        write(directory / "benchmark.json", result)
        return result
    if (totals[:, :, 3] < 20).any():
        raise ValueError("A frozen primary-panel gene failed its expression coverage criterion")
    rows = []
    n_pairs = len(panel["pairs"])
    for slot, gene in enumerate(roster):
        pair_position, role = slot % n_pairs, "risk" if slot < n_pairs else "control"
        for ct in range(3):
            projection, norm, cosine, count = totals[slot, ct]
            rows.append({"pair_id": int(panel["pair_ids"][pair_position]), "pair_position": pair_position,
                "role": role, "gene_idx": int(gene), "gene": genes[gene], "cell_type_idx": ct,
                "cell_type": names["cell_type"][ct], "n": int(count), "projection": projection / count,
                "norm": norm / count, "mean_cell_cosine": cosine / count,
                "mean_projection_over_mean_norm": projection / max(norm, 1e-12)})
    pd.DataFrame(rows).to_csv(directory / "scores.tsv", sep="\t", index=False)
    donor_rows = []
    for slot, ct, donor in np.argwhere(donor_totals[:, :, :, 1] > 0):
        total, count = donor_totals[slot, ct, donor]
        donor_rows.append({"pair_id": int(panel["pair_ids"][slot % n_pairs]), "role": "risk" if slot < n_pairs else "control",
            "gene": genes[roster[slot]], "cell_type": names["cell_type"][ct], "donor": names["donor"][donor],
            "n": int(count), "projection": total / count})
    pd.DataFrame(donor_rows).to_csv(directory / "donor_scores.tsv", sep="\t", index=False)
    result = {"complete": True, "arm": arm, "panel_pairs": n_pairs, "cell_gene_exposures": len(slots),
        "KD_forward_batches": total_batches, "pair_batch_size": pair_batch_size, "KD_seconds": elapsed,
        "inference_batch_size": inference_batch_size, "execution_policy": policy,
        "baseline_cache_audit_permutations": 2 if cache_baseline else 0,
        "no_op_max_abs_delta_z": no_op_max_abs,
        "plan_sha256": sha(report_dir / "protocol.json"), "source_sha256": protocol["source_sha256"],
        "scores_sha256": sha(directory / "scores.tsv"), **identity}
    result["axes_sha256"] = sha(directory / "train_axes_FP32.npy")
    if cache_baseline:
        result["baseline_cache_sha256"] = sha(directory / "baseline_z_FP32.npy")
    write(directory / "complete.json", result)
    write(status, {"stage": "complete", **result})
    return result


def combine(report_dir=DEFAULT_REPORT):
    report_dir = Path(report_dir)
    protocol, panel = _plan(report_dir)
    arrays, arms = [], {}
    gene_names = read(HJL / "v0/monitor/cache_eval/genes.json")
    for arm in ("v0", "v1"):
        directory = report_dir / "kd" / arm
        record = read(directory / "complete.json")
        if not record.get("complete") or record["plan_sha256"] != sha(report_dir / "protocol.json") or record["scores_sha256"] != sha(directory / "scores.tsv"):
            raise ValueError(f"{arm} results are incomplete or have different provenance")
        _, training_output = _arm_files(arm)
        if record["checkpoint_sha256"] != sha(training_output / "best.pt") or record["training_protocol_sha256"] != sha(training_output / "protocol.json"):
            raise ValueError(f"{arm} selected checkpoint or training protocol changed")
        if record["axes_sha256"] != sha(directory / "train_axes_FP32.npy"):
            raise ValueError(f"{arm} train axes changed")
        if record.get("execution_policy") == "cached_baseline_audited" and record.get("baseline_cache_sha256") != sha(directory / "baseline_z_FP32.npy"):
            raise ValueError(f"{arm} baseline cache changed")
        if record["dtype"] != "float32" or record["autocast"] or record["TF32"] or record["no_op_max_abs_delta_z"] > 1e-6:
            raise ValueError(f"{arm} does not satisfy the common FP32/no-op protocol")
        table = pd.read_csv(directory / "scores.tsv", sep="\t")
        expected = {(int(pair_id), role, ct) for pair_id in panel["pair_ids"] for role in ("risk", "control") for ct in range(3)}
        actual = set(zip(table.pair_id.astype(int), table.role, table.cell_type_idx.astype(int)))
        if len(table) != len(expected) or actual != expected:
            raise ValueError("Arms do not contain the same frozen gene-pair-by-type panel")
        expected_gene = {(int(pair_id), role): int(genes[index]) for pair_id, genes in zip(panel["pair_ids"], panel["pairs"])
                         for index, role in enumerate(("risk", "control"))}
        for row in table.itertuples():
            index = expected_gene[(int(row.pair_id), row.role)]
            if int(row.gene_idx) != index or row.gene != gene_names[index] or int(row.n) < 20:
                raise ValueError("Score gene identity or coverage differs from its frozen pair/role")
        for role in ("risk", "control"):
            values = table[table.role == role].pivot(index="pair_id", columns="cell_type_idx", values="projection")
            arrays.append(values.loc[panel["pair_ids"], range(3)].to_numpy())
        arms[arm] = record
    if any(arms["v0"][key] != arms["v1"][key] for key in ("device", "cpu_threads", "cpu_interop_threads", "cpu_capability", "torch_version", "numpy_version", "mha_fastpath", "pair_batch_size", "inference_batch_size", "execution_policy", "gpu_uuid", "evaluation_gpu_uuid", "gpu_memory_fraction", "dtype", "autocast", "TF32")):
        raise ValueError("The two arms used different FP32 evaluation backends or batch sizes")
    estimates = paired_bootstrap(*arrays)
    by_type = {}
    for c, name in enumerate(protocol["cell_types"]):
        a, b = _macro(arrays[0][:, c:c + 1], arrays[1][:, c:c + 1]), _macro(arrays[2][:, c:c + 1], arrays[3][:, c:c + 1])
        by_type[name] = {key: {"baseline_v0": a[key], "modified_v1": b[key], "delta": b[key] - a[key]} for key in a}
    result = {"complete": True, "primary": {"label": PRIMARY_LABEL, **estimates["auroc"]},
        "main_secondary": {"label": AP_LABEL, **estimates["ap"]},
        "primary_definition": protocol["primary_definition"],
        "assumption": protocol["assumption"], "details": {"by_celltype": by_type, "arms": arms,
            "panel_pairs": len(panel["pairs"]), "test_cells": protocol["test_cells"],
            "bootstrap": protocol["bootstrap"], "limitations": protocol["limitations"]},
        "source_sha256": {}}
    result["details"].update({key: protocol[key] for key in
        ("matching_distance_quantiles", "ASD_training_link_overlap", "gene_counts", "train_cells_for_matching_and_axes", "train_donors", "test_donors")})
    sources = [Path(__file__), report_dir / "protocol.json",
        HJL / "comparisons/v2_vs_v0_20261203/inputs/genes_table.tsv",
        HJL / "v0/monitor/cache_eval/manifest.json",
        *[report_dir / "kd" / name for name in ("panel.npz", "roster_pairs.tsv", "selected_cells.tsv")]]
    for arm in ("v0", "v1"):
        _, training_output = _arm_files(arm)
        sources.extend([training_output / "best.pt", training_output / "protocol.json"])
        sources.extend(report_dir / "kd" / arm / name for name in
            ("scores.tsv", "complete.json", "train_axes_FP32.npy", "donor_scores.tsv"))
        if arms[arm]["execution_policy"] == "cached_baseline_audited":
            sources.append(report_dir / "kd" / arm / "baseline_z_FP32.npy")
    result["source_sha256"] = {str(path.resolve()): sha(path) for path in sources}
    write(report_dir / "primary_evaluation.json", result)
    return result


def backend_smoke(device="cpu", report_dir=DEFAULT_REPORT, cpu_threads=None,
                  inference_batch_size=None, gpu_uuid=None, gpu_memory_fraction=None):
    """Actual frozen v0, one selected full batch; forward/no-op only, no KD metric."""
    report_dir = Path(report_dir)
    batch_size = inference_batch_size or (8 if device == "cpu" else 128)
    backend = {"device": device, "cpu_threads": cpu_threads or (16 if device == "cpu" else 4),
               "mha_fastpath": device != "cpu"}
    if gpu_uuid is not None:
        backend["evaluation_gpu_uuid"] = gpu_uuid
    if gpu_memory_fraction is not None:
        backend["gpu_memory_fraction"] = gpu_memory_fraction
    frozen = read(report_dir / "protocol.json")
    if sha(report_dir / "kd/panel.npz") != frozen["source_sha256"]["kd/panel.npz"]:
        raise ValueError("Frozen roster changed before backend smoke")
    with np.load(report_dir / "kd/panel.npz", allow_pickle=False) as panel:
        rows = panel["selected_rows"][:batch_size]
    X, metadata, _, names, _ = _cache()
    torch, model, prior, identity = _model("v0", metadata, names, backend=backend,
        gpu_uuid=gpu_uuid, gpu_memory_fraction=gpu_memory_fraction)
    started = time.monotonic()
    with torch.inference_mode(), torch.autocast(prior.device.type, enabled=False):
        def encode(indices):
            values = torch.as_tensor(X[indices].toarray(), device=prior.device, dtype=torch.float32)
            return model.embed(values, _conditions(torch, metadata, indices, prior.device), prior).cpu().numpy()
        baseline = fixed_batch_encode(encode, rows, batch_size)
        drift = audit_baseline_cache(encode, rows, baseline, batch_size)
    result = {"benchmark_only": True, "complete": False, "actual_KD_metrics_computed": False,
        "selected_cells": len(rows), "inference_batch_size": batch_size,
        "baseline_and_two_permutation_max_abs_delta_z": drift,
        "elapsed_seconds": time.monotonic() - started,
        **memory_metrics(torch, prior.device), **identity}
    write(report_dir / f"{device}_backend_smoke.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run-arm", choices=("v0", "v1"))
    action.add_argument("--combine", action="store_true")
    action.add_argument("--benchmark", choices=("v0", "v1"))
    action.add_argument("--amend-execution", action="store_true")
    action.add_argument("--backend-smoke", choices=("cpu", "cuda"))
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--pair-batch-size", type=int, default=64,
                        help="Legacy half-batch size; full inference batch is twice this")
    parser.add_argument("--inference-batch-size", type=int,
                        help="Fixed full inference batch; default128")
    parser.add_argument("--cache-baseline", action="store_true", help="Default: audit/cache991 original cell embeddings")
    parser.add_argument("--strict-paired", action="store_true", help="Fallback: original+KD in the same forward batch")
    parser.add_argument("--gpu-uuid", help="Evaluation-only override; must match the amended execution protocol")
    parser.add_argument("--gpu-memory-fraction", type=float, help="Evaluation-only memory cap, independent of training")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Evaluation-only backend; amend before full execution")
    parser.add_argument("--cpu-threads", type=int, help="Evaluation CPU threads (CPU16, CUDA4 by default)")
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        result = prepare_roster(args.report_dir)
    elif args.amend_execution:
        result = amend_execution(args.report_dir, args.gpu_uuid, args.gpu_memory_fraction,
                                 args.device, args.cpu_threads, args.inference_batch_size)
    elif args.backend_smoke:
        result = backend_smoke(args.backend_smoke, args.report_dir, args.cpu_threads,
                               args.inference_batch_size, args.gpu_uuid, args.gpu_memory_fraction)
    elif args.combine:
        result = combine(args.report_dir)
    else:
        result = run_arm(args.run_arm or args.benchmark, args.report_dir, args.pair_batch_size,
                         args.wait, bool(args.benchmark), args.max_batches,
                         not args.strict_paired, args.inference_batch_size,
                         args.gpu_uuid, args.gpu_memory_fraction, args.device, args.cpu_threads)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
