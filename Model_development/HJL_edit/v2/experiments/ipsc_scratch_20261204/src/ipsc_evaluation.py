"""Native-head donor classification for the iPSC-only scratch experiment.

Cell embeddings are averaged within donor/time/type before the trained native
head. Types then times receive equal weight. Test is explicitly locked until
the all-epoch validation selection is immutable. No probe replaces the head.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
TIMES = (0, 1, 2)
CELL_TYPES = (0, 1, 2)


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def binding(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def eligibility(metadata):
    result = np.isin(metadata["cell_type"], CELL_TYPES)
    for key in ("diagnosis_eligible", "supervised_eligible"):
        if key in metadata:
            result &= np.asarray(metadata[key], dtype=bool)
            break
    return result


def diagnosis_weights(metadata, minimum_cells=3):
    """Global train-mean-one weights: equal class/donor/time/type contributions."""
    train = np.asarray(metadata["fold"]) == 2
    valid = train & eligibility(metadata) & np.isin(metadata["diagnosis"], [0, 1])
    frame = pd.DataFrame({key: np.asarray(metadata[key]) for key in
                          ("donor", "condition", "cell_type", "diagnosis")})
    part = frame.loc[valid]
    if part.groupby("donor").diagnosis.nunique().max() != 1:
        raise ValueError("A training donor has conflicting diagnoses")
    groups = [(key, np.asarray(rows, dtype=np.int64)) for key, rows in
        part.groupby(["donor", "condition", "cell_type"], sort=True).groups.items()
        if len(rows) >= minimum_cells]
    if not groups:
        raise ValueError("No eligible native-classifier training groups")
    donor_dx = {int(d): int(frame.loc[rows[0], "diagnosis"]) for (d, _, _), rows in groups}
    donors_class = {label: sum(dx == label for dx in donor_dx.values()) for label in (0, 1)}
    if min(donors_class.values()) < 2:
        raise ValueError("Each class needs at least two training donors")
    times_donor = {d: len({t for (dd, t, _), _rows in groups if dd == d}) for d in donor_dx}
    types_bag = {(d, t): len({ct for (dd, tt, ct), _rows in groups if (dd, tt) == (d, t)})
                 for (d, t, _), _rows in groups}
    weights = np.zeros(len(frame), dtype=np.float64)
    for (donor, condition, _), rows in groups:
        probability = 1. / (2 * donors_class[donor_dx[int(donor)]] * times_donor[int(donor)]
                            * types_bag[(donor, condition)] * len(rows))
        weights[rows] = probability
    if not np.isclose(weights.sum(), 1., atol=1e-12):
        raise AssertionError("Balanced diagnosis probability mass differs from one")
    weights *= int(train.sum())
    return weights.astype(np.float32), {"train_rows": int(train.sum()),
        "eligible_rows": int((weights > 0).sum()), "groups": len(groups),
        "donors_per_class": {str(k): int(v) for k, v in donors_class.items()},
        "normalization": "global mean over all train rows equals1; weighted CE uses batch mean"}


def classification_metrics(labels, probability):
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probability, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Binary donor labels and one SCZ probability per donor required")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid native donor probabilities")
    prediction = (p > .5).astype(np.int64)  # argmax([1-p,p]) breaks exact ties to Control.
    matrix = confusion_matrix(y, prediction, labels=[0, 1])
    both = len(np.unique(y)) == 2
    return {"donors": len(y), "n_Control": int((y == 0).sum()), "n_SCZ": int((y == 1).sum()),
        "AUROC": float(roc_auc_score(y, p)) if both else None,
        "AP": float(average_precision_score(y, p)) if both else None,
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "macro_F1": float(f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, prediction)), "confusion_matrix": matrix.tolist(),
        "Control_recall": float(matrix[0, 0] / matrix[0].sum()) if matrix[0].sum() else None,
        "SCZ_recall": float(matrix[1, 1] / matrix[1].sum()) if matrix[1].sum() else None,
        "AP_definition": "noninterpolated sklearn average_precision_score, SCZ=1",
        "threshold": .5, "axis_or_probability_sign_flipped": False}


def donor_predictions(embedding, rows, metadata, names, native_head, *, split,
                      allow_test=False, minimum_cells=3):
    """Mean raw z -> native trained head -> mean types -> mean times."""
    if split == 0 and not allow_test:
        raise ValueError("Test diagnosis evaluation requires a frozen validation selection")
    rows = np.asarray(rows, dtype=np.int64)
    z = np.asarray(embedding, dtype=np.float32)
    if z.shape[0] != len(rows) or not np.isfinite(z).all():
        raise ValueError("Embedding rows are not finite/aligned")
    if not (np.asarray(metadata["fold"])[rows] == split).all():
        raise ValueError("A different split entered native diagnosis scoring")
    keep = eligibility(metadata)[rows]
    data = pd.DataFrame({key: np.asarray(metadata[key])[rows] for key in
        ("donor", "condition", "cell_type", "diagnosis", "split_group")})
    data["embedding_row"] = np.arange(len(rows))
    groups = []
    head = deepcopy(native_head).cpu().float().eval()
    with torch.inference_mode():
        for (donor, condition, cell_type), frame in data.loc[keep].groupby(
                ["donor", "condition", "cell_type"], sort=True):
            if len(frame) < minimum_cells:
                continue
            diagnoses = frame.diagnosis.unique()
            components = frame.split_group.unique()
            if len(diagnoses) != 1 or diagnoses[0] not in (0, 1) or len(components) != 1:
                raise ValueError("Donor diagnosis/component identity differs")
            # Explicit float64 accumulation then native FP32 head, unchanged
            # across all validation candidates and the selected test model.
            mean_z = z[frame.embedding_row.to_numpy()].mean(axis=0, dtype=np.float64).astype(np.float32)
            probability = float(head(torch.from_numpy(mean_z)[None]).softmax(1)[0, 1])
            groups.append({"donor": int(donor), "condition": int(condition),
                "cell_type": int(cell_type), "diagnosis": int(diagnoses[0]),
                "split_group": int(components[0]), "cells": len(frame), "SCZ_probability": probability})
    grouped = pd.DataFrame(groups)
    if grouped.empty:
        raise ValueError("No native diagnostic groups satisfy minimum cells")
    times = grouped.groupby(["donor", "condition"], sort=True).agg(
        diagnosis=("diagnosis", "first"), split_group=("split_group", "first"),
        SCZ_probability=("SCZ_probability", "mean"), types=("cell_type", "nunique")).reset_index()
    donors = times.groupby("donor", sort=True).agg(diagnosis=("diagnosis", "first"),
        split_group=("split_group", "first"), SCZ_probability=("SCZ_probability", "mean"),
        times=("condition", "nunique")).reset_index()
    donors["donor_id"] = [names["donor"][int(d)] for d in donors.donor]
    metrics = classification_metrics(donors.diagnosis, donors.SCZ_probability)
    metrics.update({"split": {2: "train", 1: "val", 0: "test"}[split],
        "components": int(donors.split_group.nunique()), "eligible_cells": int(grouped.cells.sum()),
        "min_cells_per_donor_time_type": minimum_cells,
        "aggregation": "native-head probabilities from donor/time/type mean raw z; equal type then time means"})
    per_time = {names["condition"][int(t)]: classification_metrics(part.diagnosis, part.SCZ_probability)
                for t, part in times.groupby("condition")}
    per_type = {}
    for ct, part in grouped.groupby("cell_type"):
        reduced = part.groupby("donor").agg(diagnosis=("diagnosis", "first"), SCZ_probability=("SCZ_probability", "mean"))
        per_type[names["cell_type"][int(ct)]] = classification_metrics(reduced.diagnosis, reduced.SCZ_probability)
    return {"metrics": metrics, "donors": donors, "groups": grouped, "times": times,
            "per_time": per_time, "per_type": per_type}


def encode(model, X, metadata, rows, destination, identity, progress=None, *, batch_size=16,
           masked_reconstruction=False, mask_ratio=.15):
    """Resumable raw FP32 embeddings, with durable prefix checks every200 batches."""
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows):
        raise ValueError("Cannot encode an empty cohort")
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    path = destination / "embeddings_FP32.npy"; row_path = destination / "rows.npy"
    cursor_path = destination / "cursor.json"
    identity = {**identity, "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "shape": [len(rows), model.diagnosis_head.in_features], "batch_size": batch_size,
        "dtype": "float32", "masked_reconstruction": masked_reconstruction, "mask_ratio": mask_ratio}
    identity_sha = binding(identity)
    if cursor_path.exists():
        cursor = read(cursor_path)
        if cursor["identity_sha256"] != identity_sha or not np.array_equal(np.load(row_path), rows):
            raise ValueError("Encoding checkpoint/backend/row identity changed")
        array = np.lib.format.open_memmap(path, mode="r+")
        done = int(cursor["cells_completed"])
        if array.shape != tuple(identity["shape"]) or array.dtype != np.float32 or done < 0 or done > len(rows):
            raise ValueError("Invalid encoding cursor/array")
        if not cursor.get("complete") and done % batch_size:
            raise ValueError("Partial encoding must end at a batch boundary")
        if hashlib.sha256(np.asarray(array[:done]).tobytes()).hexdigest() != cursor["prefix_sha256"]:
            raise ValueError("Committed encoding prefix changed")
        if cursor.get("complete"):
            if done != len(rows) or sha(path) != cursor["embeddings_sha256"]:
                raise ValueError("Completed encoding changed")
            return np.load(path, mmap_mode="r"), cursor
    else:
        np.save(row_path, rows)
        array = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=tuple(identity["shape"]))
        done = 0
        cursor = {"identity_sha256": identity_sha, "identity": identity, "started_KST": now(),
            "cells_completed": 0, "elapsed_seconds": 0., "complete": False,
            "reconstruction_sum_squared_error": 0., "reconstruction_masked_values": 0}
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(0)
    # A private generator makes RNA masks independent of training RNG. Advance
    # exactly the previously committed padded shapes before an interrupted resume.
    if masked_reconstruction:
        for _ in range(done // batch_size):
            torch.rand((batch_size, X.shape[1]), device=device, generator=generator)
    initial = done; started = time.monotonic(); last_commit = started
    previous_elapsed = float(cursor["elapsed_seconds"])
    model.eval()
    with torch.inference_mode():
        prior = model.prior().detach()
        while done < len(rows):
            actual = rows[done:done + batch_size]
            padded = np.r_[actual, np.repeat(actual[-1], batch_size - len(actual))]
            x = torch.from_numpy(X[padded].toarray()).to(device=device, dtype=torch.float32)
            cond = {key: torch.as_tensor(metadata[key][padded], device=device)
                    for key in ("age", "sex", "region", "species", "dataset")}
            output = model(x, cond, None, prior)
            values = output["z"].float().cpu().numpy()[:len(actual)]
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite cell embeddings")
            array[done:done + len(actual)] = values
            if masked_reconstruction:
                mask = torch.rand(x.shape, device=device, generator=generator) < mask_ratio
                reconstructed = model(x, cond, mask, prior)["recon"]
                error = (reconstructed[:len(actual)].float() - x[:len(actual)]).square()
                valid = mask[:len(actual)]
                cursor["reconstruction_sum_squared_error"] += float(error[valid].sum())
                cursor["reconstruction_masked_values"] += int(valid.sum())
            done += len(actual)
            if (done // batch_size) % 200 == 0 or done == len(rows) or time.monotonic() - last_commit >= 20:
                array.flush()
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
                elapsed = previous_elapsed + time.monotonic() - started
                cursor.update(cells_completed=done, updated_KST=now(), elapsed_seconds=elapsed,
                    complete=done == len(rows), prefix_sha256=hashlib.sha256(np.asarray(array[:done]).tobytes()).hexdigest())
                if done == len(rows):
                    cursor["embeddings_sha256"] = sha(path)
                    cursor["rows_sha256"] = sha(row_path)
                write(cursor_path, cursor)
                last_commit = time.monotonic()
                if progress:
                    rate = (time.monotonic() - started) / max(1, done - initial)
                    progress("encoding", cells_completed=done, total_cells=len(rows),
                        elapsed_seconds=elapsed, seconds_per_cell=rate, ETA_seconds=rate * (len(rows) - done))
    return np.load(path, mmap_mode="r"), cursor


def save_scored(directory, scored):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    for key in ("donors", "groups", "times"):
        scored[key].to_csv(directory / f"{key}.tsv", sep="\t", index=False)
    write(directory / "native_metrics.json", {key: scored[key] for key in ("metrics", "per_time", "per_type")})


def cluster_bootstrap(donors, replicates=999, seed=20261204):
    """Conditional component bootstrap of a fixed selected model; 3 test groups."""
    components = donors.split_group.unique()
    generator = np.random.default_rng(seed); auc, ap = [], []
    groups = {g: donors.loc[donors.split_group == g] for g in components}
    for _ in range(replicates):
        sample = pd.concat([groups[g] for g in generator.choice(components, len(components), replace=True)], ignore_index=True)
        if sample.diagnosis.nunique() != 2:
            continue
        auc.append(roc_auc_score(sample.diagnosis, sample.SCZ_probability))
        ap.append(average_precision_score(sample.diagnosis, sample.SCZ_probability))
    return {"replicates": replicates, "valid_replicates": len(auc), "seed": seed,
        "unit": "co-culture connected component", "components": len(components),
        "AUROC_95_percentile": np.percentile(auc, [2.5, 97.5]).tolist() if auc else None,
        "AP_95_percentile": np.percentile(ap, [2.5, 97.5]).tolist() if ap else None,
        "scope": "fixed trained model and small previously seen test; no training-seed uncertainty"}


def sequencing_batch_reference(metadata, names, *, include_age_sex=False):
    """A fresh train-donor metadata-only baseline, evaluated after selection."""
    from sklearn.linear_model import LogisticRegression
    eligible = eligibility(metadata)
    donors = np.unique(metadata["donor"])
    batches = np.unique(metadata["dataset"][metadata["fold"] == 2])
    features, labels, folds, identities = [], [], [], []
    for donor in donors:
        selected = eligible & (metadata["donor"] == donor)
        if not selected.any():
            continue
        diagnosis = np.unique(metadata["diagnosis"][selected])
        split = np.unique(metadata["fold"][selected])
        if len(diagnosis) != 1 or len(split) != 1 or diagnosis[0] not in (0, 1):
            raise ValueError("Metadata baseline has inconsistent donor identities")
        observed = set(metadata["dataset"][selected].tolist())
        feature = [float(value in observed) for value in batches]
        if include_age_sex:
            # Age was already standardized from one age per train donor.
            # Sex indicators retain reserved unknown0 without held-out fitting.
            feature += [float(np.mean(metadata["age"][selected], dtype=np.float64))]
            feature += [float(np.mean(metadata["sex"][selected] == code)) for code in (0, 1, 2)]
        features.append(feature)
        labels.append(int(diagnosis[0])); folds.append(int(split[0])); identities.append(int(donor))
    features = np.asarray(features); labels = np.asarray(labels); folds = np.asarray(folds)
    classifier = LogisticRegression(C=1., max_iter=2000, class_weight="balanced", random_state=20261203)
    classifier.fit(features[folds == 2], labels[folds == 2])
    probability = classifier.predict_proba(features[folds == 0])[:, 1]
    return {"metrics": classification_metrics(labels[folds == 0], probability),
        "input": ("sequencing-batch presence plus train-standardized age and sex indicators per donor"
                  if include_age_sex else "sequencing-batch presence per donor; vocabulary from training only"),
        "fit_split": "train", "C": 1., "class_weight": "balanced",
        "test_donor_ids": [names["donor"][identities[i]] for i in np.flatnonzero(folds == 0)],
        "test_SCZ_probability": probability.tolist(), "coefficients": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(), "test_used_for_selection": False}


def render_report(settings):
    output = ROOT / settings["output"]; report = ROOT / settings["report"]
    selection = read(report / "selection.json")
    test_path = report / "test_completed.json"
    if not test_path.exists():
        raise ValueError("Final reporting requires completed native test scores")
    completed = read(test_path)
    test = completed["test"]
    epoch_rows = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines() if line]
    rna = min(epoch_rows, key=lambda row: (row["validation"]["RNA_MSE"], row["epoch"]))
    architecture = read(report / "architecture.json")
    metadata_manifest = read(ROOT / settings["data_manifest"])
    batch = read(report / "sequencing_batch_reference.json")
    metadata_reference = read(report / "metadata_only_reference.json")
    bootstrap = read(report / "test_cluster_bootstrap.json")
    path = ROOT / "reports/report.md"
    lines = ["# iPSC-only HJL v2: 처음부터 학습한 SCZ–Control 분류", "",
        f"학습·평가 완료: {now()}. 기존 뇌 RNA와 기존 HJL 가중치를 사용하지 않고 iPSC에서 모든 학습 파라미터와 native 질병 분류기를 새로 학습했다. 선택 epoch는 **{selection['selected_epoch']}**다.", "",
        f"Test donor AUROC는 **{test['AUROC']:.4f}**, AP는 **{test['AP']:.4f}**다. Test는 {test['donors']} donor·{test['components']} 공동배양 연결 성분이며 단일 seed의 탐색적 결과다.", "",
        "## 입력과 모델", "",
        "전체 iPSC 651,012세포·원본 36,601유전자의 raw RNA를 사용했다. 원본 전체 library size로 CP10k·log1p를 계산한 뒤, train 세포에서만 분산으로 선택한 3,000개 유전자를 모델 입력으로 쓴다. scVI 보정이나 기존 v3 readout을 사용하지 않는다.", "",
        "기존 iPSC donor·공동배양 분할 train69/validation21/test10을 유지했다. 같은 donor의 0·1·6시간과 연결된 공동배양 성분을 같은 분할에 둔다. 연령 통계와 범주 사전도 train에서만 계산한다. 알려진 GABA·NEFM+ glut·NEFM- glut을 감독학습에 사용하고, 모호한 유형은 RNA 학습과 전체 세포 embedding에 보존한다.", "",
        "외부 유전자 설명·SCZ 설명의 고정 LangCell 256차원 특징과 외부 GG/SCZ–gene 관계만 prior 입력으로 사용한다. Prior projector, 4층 Transformer, 발현값·metadata embedding, RNA 복원 헤드, 세포 유형 헤드 및 Linear64→2 질병 헤드는 모두 무작위 초기화 후 iPSC로 학습한다. GNN은 없다.", "",
        f"유전자 설명이 있는 유전자는 {architecture['gene_text_present']:,}개이며, 설명이 없는 {architecture['gene_text_missing']:,}개는 공유 학습 벡터를 사용한다. 외부 GG는 {architecture['external_GG_pairs']:,}쌍, SCZ 연결 positive는 {architecture['SCZ_DG_positive_genes']:,}개다.", "",
        "설명이 없는 유전자의 공유 no-text 벡터도 seed를 고정한 Normal(0, 0.02)로 새로 초기화해 GG cosine의 초기 0 벡터 gradient 문제를 피한다. GG 손실 공식은 유지하고 D–G 정규화 분모 하한은 0.1을 사용한다.", "",
        "학습 목적함수는 masked RNA MSE + cell-type CE + GG MAP 대조손실 + SCZ→gene multi-positive CE + native diagnosis CE다. Diagnosis CE는 train class→donor→시간→유형을 균형화한 세포 가중치를 사용하며, 모호한 세포 유형과 test 진단 라벨은 감독학습에 사용하지 않는다.", "",
        "## 선택과 donor 평가", "",
        "각 epoch의 FP32 무마스킹 embedding을 donor×시간×유형 안에서 평균하고, 학습한 native 질병 헤드에 통과시킨다. 유형별 SCZ 확률을 동일 가중 평균한 뒤 시간별 결과도 동일 가중 평균한다. 분류기 대체용 probe를 새로 적합하지 않는다. 그룹당 최소 3개 세포를 요구한다.", "",
        "Validation donor AUROC 최대 checkpoint를 선택하며 1e-12 이내 동률은 가장 이른 epoch를 택한다. AP는 보고만 한다. 8개 validation을 모두 계산하고 선택을 고정한 뒤에만 test를 계산했다. RNA MSE 최소 checkpoint는 별도 보관한다.", "",
        "| Epoch | Validation AUROC | Validation AP | Validation RNA MSE |", "|---:|---:|---:|---:|"]
    for row in epoch_rows:
        val = row["validation"]
        lines.append(f"| {row['epoch']} | {val['AUROC']:.6f} | {val['AP']:.6f} | {val['RNA_MSE']:.6f} |")
    lines += ["", f"진단 선택 epoch: **{selection['selected_epoch']}**. RNA 선택 epoch: **{rna['epoch']}**.", "",
        "| Test 지표 | 값 |", "|---|---:|"]
    for key in ("AUROC", "AP", "balanced_accuracy", "macro_F1", "accuracy", "Control_recall", "SCZ_recall"):
        lines.append(f"| {key} | {test[key]:.6f} |")
    lines += ["", "![학습과 validation](figures/training_validation.png)", "",
        "![Test ROC와 혼동행렬](figures/test_roc_confusion.png)", "",
        "## 해석과 비교 범위", "",
        f"Train donor의 sequencing-batch 정보만 적합한 참고 분류기의 Test AUROC는 **{batch['metrics']['AUROC']:.4f}**다. 질환과 batch가 겹칠 수 있어 native AUROC만으로 생물학적 질환 신호를 확정하지 않는다.", "",
        f"같은 train donor에서 age·sex·sequencing batch만 적합한 metadata-only 참고 분류기의 Test AUROC는 **{metadata_reference['metrics']['AUROC']:.4f}**다. 두 참고 분류기는 고정 C=1인 logistic regression이며 test로 설정을 선택하지 않았다. 본 모델도 age·sex·batch 조건 토큰을 사용하므로 RNA 이외 정보의 구분력을 함께 확인한다.", "",
        f"고정된 모델에서 공동배양 성분을 재추출한 AUROC 95% percentile 구간은 {bootstrap['AUROC_95_percentile']}다. 유효 재추출은 {bootstrap['valid_replicates']}/{bootstrap['replicates']}이며 test 성분은 3개뿐이다. 이 구간은 학습 seed의 불확실성을 포함하지 않는다.", "",
        "같은 iPSC 분할의 기존 별도 v3 실험은 Test AUROC 0.651 ± 0.055(3개 seed)를 보고했다. 이번 실험은 gene 선택·prior 학습·세포 인코더·native head·학습 예산이 달라 순수 구조 ablation이 아니다. 이전에 v3의 test 결과를 확인한 뒤 진행한 후속 실험이므로 새로운 독립 확증 평가로 해석하지 않는다. 현재 test를 보고 epoch나 분류 임계값을 바꾸지 않는다.", "",
        "원본 제공 데이터의 doublet 제거 여부는 확인되지 않았으며 추가 singlet 선별은 적용하지 않았다.", "",
        "## 산출물", "",
        f"- [진단 checkpoint]({selection['best_diagnosis_path']}) · [RNA checkpoint]({output / 'best_RNA.pt'})",
        f"- [선택 기록]({report / 'selection.json'}) · [Test 상세]({test_path})",
        f"- [Train-only 입력 manifest]({ROOT / settings['data_manifest']}) · [외부 지식 manifest]({ROOT / settings['knowledge_manifest']})",
        f"- [학습 업데이트]({output / 'steps.jsonl'}) · [과학적 계획]({ROOT / settings['scientific_plan']})",
        f"- 전체 원래 행 순서 embedding: `{output / 'all_cells/embeddings_FP32.npy'}`", ""]
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text("\n".join(lines) + "\n")
    _figures(output, report, ROOT / "reports/figures")
    return {"report": str(path), "complete": True, "selected_epoch": selection["selected_epoch"],
        "test_AUROC": test["AUROC"], "test_AP": test["AP"]}


def _figures(output, report, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from sklearn.metrics import roc_curve
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    steps = pd.read_json(output / "steps.jsonl", lines=True)
    epochs = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines() if line]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key in ("RNA_MSE", "celltype_CE", "diagnosis_CE", "GG_CL", "DG_KL"):
        axes[0].plot(steps.step, steps[key], label=key)
    axes[0].set(xlabel="Training update", ylabel="Loss", title="iPSC-only fresh HJL v2 training")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=.2)
    for key in ("AUROC", "AP"):
        axes[1].plot([row["epoch"] for row in epochs], [row["validation"][key] for row in epochs], marker="o", label=key)
    axes[1].set(xlabel="Epoch", ylabel="Validation donor metric", ylim=(0, 1)); axes[1].legend(); axes[1].grid(alpha=.2)
    fig.tight_layout(); fig.savefig(destination / "training_validation.png", dpi=180); fig.savefig(destination / "training_validation.pdf"); plt.close(fig)
    donors = pd.read_csv(output / "test/donors.tsv", sep="\t")
    fpr, tpr, _ = roc_curve(donors.diagnosis, donors.SCZ_probability)
    metrics = classification_metrics(donors.diagnosis, donors.SCZ_probability)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7))
    axes[0].plot(fpr, tpr, label=f"AUROC {metrics['AUROC']:.3f}"); axes[0].plot([0, 1], [0, 1], "--", color=".5")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="Native test donor ROC"); axes[0].legend()
    matrix = np.asarray(metrics["confusion_matrix"]); axes[1].imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(matrix[i, j]), ha="center", va="center")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Control", "SCZ"], yticklabels=["Control", "SCZ"], xlabel="Predicted", ylabel="Actual", title="Native head: threshold0.5")
    fig.tight_layout(); fig.savefig(destination / "test_roc_confusion.png", dpi=180); fig.savefig(destination / "test_roc_confusion.pdf"); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv); settings = read(args.config)
    from ipsc_protocol import verify_plan
    plan = verify_plan()
    from ipsc_training import configure, load_inputs, paths, Progress, freeze_selection
    output, report = paths(settings)
    if args.report_only:
        print(json.dumps(render_report(settings), ensure_ascii=False)); return
    progress = Progress(report / "evaluation_status.json")
    protocol = read(output / "protocol.json")
    if protocol["scientific_plan_identity_sha256"] != plan["identity_sha256"]:
        raise ValueError("Training differs from the pre-training scientific plan")
    if not read(output / "training_complete.json").get("complete"):
        raise ValueError("Test requires completed full training")
    selection = freeze_selection(output, report, protocol, settings["epochs"])
    selection_sha = sha(report / "selection.json")
    backend = configure(settings)
    if backend != protocol["backend"]:
        raise ValueError("Native test backend differs from validation")
    # Only this point unlocks held-out diagnosis labels.
    progress("loading_selected_classifier", selected_epoch=selection["selected_epoch"])
    X, metadata, names, knowledge = load_inputs(settings, allow_test=True)
    from ipsc_model import build_model
    model = build_model(settings, knowledge, metadata, "cuda:0").float()
    selected = torch.load(selection["best_diagnosis_path"], map_location="cpu", weights_only=False)
    if sha(selection["best_diagnosis_path"]) != selection["checkpoint_sha256"] or selected["identity_sha256"] != protocol["identity_sha256"]:
        raise ValueError("Selected classifier identity changed")
    model.load_state_dict(selected["model"], strict=True); model.eval()
    test_rows = np.flatnonzero(metadata["fold"] == 0)
    directory = output / "test"
    identity = {"protocol_identity_sha256": protocol["identity_sha256"],
        "checkpoint_sha256": selection["checkpoint_sha256"], "selection_sha256": selection_sha,
        "backend": backend, "split": "test"}
    values, cursor = encode(model, X, metadata, test_rows, directory, identity,
        lambda stage, **facts: progress("test_" + stage, selected_epoch=selection["selected_epoch"], **facts),
        batch_size=settings["validation_batch_size"])
    scored = donor_predictions(values, test_rows, metadata, names, model.diagnosis_head,
        split=0, allow_test=True, minimum_cells=settings["classification_min_cells"])
    if (scored["metrics"]["donors"], scored["metrics"]["n_Control"], scored["metrics"]["n_SCZ"], scored["metrics"]["components"]) != (10, 7, 3, 3):
        raise ValueError("Original iPSC test donor/component support changed")
    save_scored(directory, scored)
    artifacts = ["embeddings_FP32.npy", "rows.npy", "cursor.json", "donors.tsv", "groups.tsv", "times.tsv", "native_metrics.json"]
    completed = {"complete": True, "selected_epoch": selection["selected_epoch"],
        "selection_sha256": selection_sha, "checkpoint_sha256": selection["checkpoint_sha256"],
        "scientific_plan_identity_sha256": plan["identity_sha256"], "test": scored["metrics"],
        "per_time": scored["per_time"], "per_type": scored["per_type"],
        "test_used_for_selection": False, "completed_KST": now(),
        "artifact_sha256": {name: sha(directory / name) for name in artifacts}}
    write(report / "test_completed.json", completed)
    write(report / "test_cluster_bootstrap.json", cluster_bootstrap(scored["donors"], settings["bootstrap_replicates"]))
    write(report / "sequencing_batch_reference.json", sequencing_batch_reference(metadata, names))
    write(report / "metadata_only_reference.json", sequencing_batch_reference(metadata, names, include_age_sex=True))
    if settings.get("export_all_cell_embeddings", True):
        progress("exporting_all_cells", test_complete=True, test_AUROC=scored["metrics"]["AUROC"], test_AP=scored["metrics"]["AP"])
        all_rows = np.arange(X.shape[0], dtype=np.int64)
        _, all_cursor = encode(model, X, metadata, all_rows, output / "all_cells",
            {**identity, "split": "all_after_selected_test"},
            lambda stage, **facts: progress("all_cells_" + stage, test_complete=True, **facts),
            batch_size=settings["validation_batch_size"])
        write(report / "all_cell_export.json", {"complete": True, "cells": X.shape[0],
            "shape": [X.shape[0], settings["d_z"]], "selection_sha256": selection_sha,
            "embeddings_sha256": all_cursor["embeddings_sha256"], "source_order_preserved": True})
    if sha(report / "selection.json") != selection_sha:
        raise ValueError("Validation selection changed during test/export")
    verify_plan()
    rendered = render_report(settings)
    metrics = {"complete": True, "training_complete": True,
        "evaluation_complete": True, "selected_epoch": selection["selected_epoch"],
        "validation_AUROC": selection["validation_AUROC"], "validation_AP": selection["validation_AP"],
        "test": scored["metrics"], "report": rendered["report"], "updated_KST": now(),
        "scientific_plan_identity_sha256": plan["identity_sha256"], "test_used_for_selection": False}
    write(output / "metrics.json", metrics)
    write(output / "evaluation_metrics.json", metrics)
    progress("complete", **rendered)


if __name__ == "__main__":
    main()
