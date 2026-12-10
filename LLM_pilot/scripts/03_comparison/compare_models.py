#!/usr/bin/env python
"""Compare five fixed singlet representations without changing their analyses."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "4"
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
import h5py
import numpy as np
import pandas as pd
import yaml
from anndata._io.specs import read_elem
from asd_ndd.evaluation import write_json, stable_seed, bh_adjust
from asd_ndd.metrics.neighborhood import knn_purity, batch_asw, balanced_panel
from asd_ndd.metrics.distribution import distribution_test
from asd_ndd.metrics.classification import heldout_classification


def digest(value):
    return hashlib.sha256(value).hexdigest()


def save_table(frame, path):
    frame.to_csv(path, sep="\t", index=False, na_rep="NA")


def mean_strata(frame, value, keys):
    if frame.empty or value not in frame:
        return np.nan
    return float(frame.groupby(keys, observed=True)[value].mean().mean())


def cohort_table(obs, dataset, context_key, min_cells):
    rows = obs.groupby([context_key, "cell_type", "donor_id", "condition"], observed=True).size().rename("cells").reset_index()
    rows = rows.rename(columns={context_key: "context"})
    rows["eligible"] = rows.cells >= min_cells
    return rows


def classification(z, obs, folds, settings, seed):
    context_key = settings["context_key"]
    primary = str(settings["primary_context"])
    scopes = {"all_contexts_pooled": np.ones(len(obs), bool),
              "primary_context": obs[context_key].astype(str).eq(primary).to_numpy()}
    metrics, predictions, counts = [], [], []
    for scope, selection in scopes.items():
        local_positions = np.flatnonzero(selection)
        local = obs.iloc[local_positions]
        for typ, part in local.groupby("cell_type", observed=True, sort=True):
            donor_ids, means, labels = [], [], []
            for donor, group in part.groupby("donor_id", observed=True, sort=True):
                positions = obs.index.get_indexer(group.index)
                counts.append({"scope": scope, "cell_type": str(typ), "donor_id": str(donor), "cells": len(group)})
                if len(group) < 20:
                    continue
                donor_ids.append(str(donor));means.append(z[positions].mean(0, dtype=float))
                labels.append(int(str(group.condition.iloc[0]) == settings["disease"]))
            y = np.asarray(labels)
            if len(y) == 0 or min(np.sum(y == 0), np.sum(y == 1)) < settings["min_groups"]:
                metrics.append({"scope": scope, "cell_type": str(typ), "scheme": "all", "status": "skipped", "reason": "Too few eligible groups"})
                continue
            group_z = np.stack(means)
            fold = np.asarray([folds[d] for d in donor_ids])
            schemes = ["shared_3fold", "lodo"] + (["lpo"] if settings["disease"] == "Dup15q" else [])
            for scheme in schemes:
                try:
                    result, pred = heldout_classification(group_z, y, donor_ids, fold, scheme, seed)
                    metrics.append({"scope": scope, "cell_type": str(typ), "scheme": scheme, "status": "completed", **result})
                    predictions.extend({"scope": scope, "cell_type": str(typ), "scheme": scheme, **p} for p in pred)
                except ValueError as error:
                    metrics.append({"scope": scope, "cell_type": str(typ), "scheme": scheme, "status": "skipped", "reason": str(error)})
    return pd.DataFrame(metrics), pd.DataFrame(predictions), pd.DataFrame(counts)


def distributions(z, obs, settings, config):
    metrics, nulls, statuses, samples = [], [], [], []
    context = settings["context_key"]
    selected = balanced_panel(obs, context, config["distribution"]["cap_per_group_type_context"], config["seed"])
    panel = obs.iloc[selected].copy()
    for (ctx, typ), positions in panel.groupby([context, "cell_type"], observed=True, sort=True).indices.items():
        part = panel.iloc[positions]
        donors = sorted(part.donor_id.astype(str).unique())
        condition = part.groupby("donor_id", observed=True).condition.first().astype(str)
        y = np.asarray([int(condition.loc[d] == settings["disease"]) for d in donors])
        tag = {"context": str(ctx), "cell_type": str(typ)}
        if min(np.sum(y == 0), np.sum(y == 1)) < settings["min_groups"]:
            statuses.append({**tag, "status": "skipped", "reason": "Too few groups with >=20 cells", "control_groups": int(np.sum(y == 0)), "disease_groups": int(np.sum(y == 1))})
            continue
        codes = pd.Categorical(part.donor_id.astype(str), categories=donors).codes
        actual = selected[np.asarray(positions)]
        print("  distribution",ctx,typ,len(part),"cells",len(donors),"groups",flush=True)
        try:
            rows, ns = distribution_test(z[actual], codes, y, config["permutations"], config["bootstrap"],
                config["distribution"]["projections"], stable_seed(config["seed"], f"{ctx}:{typ}"))
            metrics.extend({**tag, **r} for r in rows)
            nulls.extend({**tag, **r} for r in ns)
            samples.extend({**tag, "cell_id": str(obs.index[i]), "donor_id": str(obs.donor_id.iloc[i])} for i in actual)
            statuses.append({**tag, "status": "completed", "reason": "", "control_groups": int(np.sum(y == 0)), "disease_groups": int(np.sum(y == 1))})
        except ValueError as error:
            statuses.append({**tag, "status": "not_estimable", "reason": str(error)})
    return pd.DataFrame(metrics), pd.DataFrame(nulls), pd.DataFrame(statuses), pd.DataFrame(samples)


def run_milo(z, obs, settings, config, output):
    dest = output / "milo"
    dest.mkdir(exist_ok=True)
    if (dest / "milo_run.json").exists():
        return
    binary = dest / "embedding.float32.bin"
    np.asarray(z, dtype="<f4").tofile(binary)
    columns = ["donor_id", "condition", "cell_type", "batch_capture"]
    meta = obs[columns].copy()
    meta.insert(0, "cell_id", obs.index.astype(str))
    meta["context"] = obs[settings["context_key"]].astype(str).to_numpy()
    save_table(meta, dest / "metadata.tsv")
    job = {**config["milo"], "seed": config["seed"], "cells": len(z), "dimension": z.shape[1],
           "embedding": str(binary.resolve()), "metadata": str((dest / "metadata.tsv").resolve()),
           "output": str(dest.resolve()), "disease": settings["disease"],
           "min_groups": settings["min_groups"], "independent_unit": settings["independent_unit"]}
    write_json(dest / "job.json", job)
    command = [config["milo"]["rscript"], str(ROOT / "Common/scripts/03_evaluation/run_milo.R"), str((dest / "job.json").resolve())]
    with (dest / "execution.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    # This is an explicitly disposable export of an unchanged source embedding.
    binary.unlink()


def summarize(model, output, source, settings):
    evaluation = json.loads((source / "metrics/evaluation.json").read_text())
    native = pd.DataFrame(evaluation["classification"])
    shifts = pd.DataFrame(evaluation["shift"])
    purity = pd.read_csv(output / "knn_purity.tsv", sep="\t")
    batch = pd.read_csv(output / "batch_asw.tsv", sep="\t")
    distances = pd.read_csv(output / "distribution.tsv", sep="\t")
    classification = pd.read_csv(output / "classification.tsv", sep="\t")
    embedding = native[native.predictor == "embedding"]
    answer = {"model": model, "fit_scope": evaluation["representation_fit_scope"],
        "dimensions": evaluation["embedding_dimension"], "cells": evaluation["evaluated_cells"],
        "groups": evaluation["evaluated_donors"], "native_classified_types": len(embedding),
        "auroc_native_pooled_oof_macro": float(embedding.auroc.mean()),
        "balanced_accuracy_native_macro": float(embedding.balanced_accuracy.mean()),
        "auroc_covariates_only_macro": float(native[native.predictor == "covariates_only"].auroc.mean()),
        "auroc_residualized_macro": float(native[native.predictor == "embedding_residualized"].auroc.mean()),
        "shift_direction_cosine_native_macro": float(shifts.split_half_cosine_mean.mean())}
    for k in (10, 30, 50):
        answer[f"knn_purity_k{k}"] = mean_strata(purity[purity.k == k], "purity", ["context", "cell_type"])
    for bk in ("batch_capture", "batch_sequencing"):
        part = batch[(batch.batch_key == bk) & (batch.status == "completed")]
        answer[f"asw_{bk}"] = mean_strata(part, "asw", ["context", "cell_type", "condition"])
        answer[f"asw_{bk}_strata"] = len(part.groupby(["context", "cell_type", "condition"]))
    for scheme in ("shared_3fold", "lodo", "lpo"):
        for scope in ("all_contexts_pooled", "primary_context"):
            part = classification[(classification.scheme == scheme) & (classification.scope == scope) & (classification.status == "completed")]
            answer[f"auroc_{scheme}_{scope}_macro"] = float(part.auroc.mean())
            if scope == "primary_context":
                part = part[part.cell_type.isin(settings["primary_types"])]
                answer[f"auroc_{scheme}_primary_anchors_macro"] = float(part.auroc.mean()) if len(part) == len(settings["primary_types"]) else np.nan
    for metric in ("energy", "mmd", "sliced_wasserstein"):
        part = distances[distances.metric == metric]
        answer[f"{metric}_null_z_macro"] = float(part.null_z.mean())
        answer[f"{metric}_strata"] = len(part)
        if "q_bh" in part:
            answer[f"{metric}_q05_strata"] = int((part.q_bh < .05).sum())
    milo_path = output / "milo/milo_neighborhoods.tsv"
    if milo_path.exists():
        milo = pd.read_csv(milo_path, sep="\t")
        part = milo[milo.design == "condition"]
        answer["milo_neighborhoods"] = len(part)
        answer["milo_spatial_fdr_01_fraction"] = float((part.SpatialFDR < .1).mean())
    return answer


def make_report(output, summary, dataset, settings, config):
    report = [f"# {dataset} singlets: five-model evaluation", "",
        "기존 singlet embedding을 재사용한 관찰적 native-pipeline 비교다. 모델별 전처리·유전자·차원은 유지한다.",
        "개별 수치를 합산한 종합 순위는 만들지 않는다. 질환 예측·방향 재현성·공변량 민감도를 함께 해석한다.", "",
        "| Model | kNN purity k=30 ↑ | Batch ASW capture ↑ | Native donor AUC | LODO AUC | Energy null z | MMD null z | SW null z |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, row in summary.iterrows():
        values = [row.model] + [f"{row.get(key, np.nan):.3f}" for key in ["knn_purity_k30", "asw_batch_capture", "auroc_native_pooled_oof_macro", "auroc_lodo_all_contexts_pooled_macro", "energy_null_z_macro", "mmd_null_z_macro", "sliced_wasserstein_null_z_macro"]]
        report.append("| " + " | ".join(values) + " |")
    report += ["", "- Native AUC: 기존 전체 context donor 평균의 고정 3-fold pooled OOF AUC를 cell type별 동일 가중 평균.",
        "- 새 shared_3fold AUC는 fold 안의 AUC를 평균하며 native pooled OOF와 구분한다. LODO는 전체 OOF AUC이며 각 단일 donor test fold에 AUC를 부여하지 않는다.",
        "- kNN: cosine, 동일 donor/line 제외. Context 안에서 group×type당 reference 최대 80, query 최대 12개; k=10/30/50. Query group·type·context 균형 평균.",
        "- Batch ASW: 같은 cell type×condition×context 안의 Euclidean 1−|silhouette|. Group당 최대 40세포, 단일 batch인 층은 NA.",
        "- 분포: context×cell type 안에서 group당 최대 96세포. 조건 안에서 group 동일 가중치. Label-free pooled RMS scalar로만 스케일을 맞추며 cell별 L2나 UMAP을 강제하지 않는다.",
        "- Energy는 squared energy-distance convention. MMD는 0.5/1/2×pooled median RBF의 biased MMD². SW는 64개 고정 무작위 방향의 정확한 weighted W1 평균.",
        "- Distance z는 각 모델 내부의 donor-label null 기준 효과다. Raw 거리와 p값만으로 모델 순위를 정하지 않는다. 모든 거리 계산에 같은 cell ID와 group-label 배정을 사용한다.",
        "- 순열 1,000회, 가능한 balanced 배정이 1,000개 이하면 전수 정확 검정. Bootstrap 1,000회는 고정 표현·추출 세포에 조건부인 donor 재표집 구간이다.",
        "- BH family: 이 데이터셋의 모든 모델×context×cell type에 대한 Energy를 주 family로, MMD+SW를 합쳐 보조 family로 보정한다. 공변량 비층화 donor-label 교환을 가정하는 탐색 결과다.",
        "- 모든 표현은 condition label 없이 생성되었다. PCA/biolord는 전체 singlet에서 학습한 transductive 표현으로, downstream holdout AUC가 end-to-end 새 donor 일반화를 증명하지 않는다.",
        "- 단일 batch·표본 부족·설계행렬 rank 문제는 status 표에 기록한다. 추정 불가를 0점으로 대체하지 않는다.",
        "- Milo: 전체 세포를 사용하는 context별 MiloR/edgeR, k=30 Annoy 근사 이웃. Condition 단독 모형이 주분석, 추정 가능한 batch_capture+condition은 민감도 분석. Spatial FDR<0.1 이웃 비율은 모델 성능 점수가 아니다.",
        "- Sample나 cell을 독립 반복으로 세지 않는다. Capture/sequencing batch는 donor ID와 별개이며 batch ASW가 높다는 사실만으로 질환 보존을 인정하지 않는다."]
    if dataset == "perez":
        report += ["- Perez는 조건별 3개 iPSC line이며 독립된 사람과의 대응은 미확인이다. 3대3 대칭 거리 정확 검정 최소 p=0.1. LPO는 같은 split 안의 AUC를 9개 pair에 걸쳐 평균한다.",
                   "- 모든 DIV와 retained line의 원 주석을 포함했다. DIV별 결과와 pooled 결과는 다른 estimand다. 원 annotation·깊이 민감도는 해석의 한계다."]
    report += ["", "## Files", "", "`comparison.tsv`: 전체 비교 지표; `comparison_long.tsv`: 지표별 long table; `models/<model>/`: 세포 유형·context별 지표·예측·순열·Milo; `cohort_counts.tsv`: 표본 적격성; `manifest.json`: 입력·설정·코드 hash.", "", "## Sources", "",
        "- [scIB batch ASW](https://scib.readthedocs.io/en/latest/api/scib.metrics.silhouette_batch.html)",
        "- [MMD](https://www.jmlr.org/papers/v13/gretton12a.html)",
        "- [Milo](https://www.nature.com/articles/s41587-021-01033-z)",
        "- [Sliced Wasserstein](https://pythonot.github.io/gen_modules/ot.sliced.html)"]
    (output / "report.md").write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["velmeshev", "perez"])
    parser.add_argument("--config", type=Path, default=ROOT / "LLM_pilot/configs/evaluation_metrics_v1.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-milo", action="store_true", help="Development only; final comparison requires Milo.")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    settings = config["datasets"][args.dataset]
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("Use a new output folder, or --resume for an unchanged run.")
    output.mkdir(parents=True, exist_ok=True)
    copied = output / "config.yaml"
    if copied.exists() and copied.read_text() != args.config.read_text():
        parser.error("Resume configuration differs from the recorded run.")
    copied.write_text(args.config.read_text())
    with h5py.File(ROOT / settings["input"], "r") as f:
        obs = read_elem(f["obs"])
    reference_hash = digest("\n".join(obs.index.astype(str)).encode())
    counts = cohort_table(obs, settings, settings["context_key"], config["min_cells"])
    save_table(counts, output / "cohort_counts.tsv")
    group_primary = counts[(counts.context.astype(str) == str(settings["primary_context"])) & counts.cell_type.isin(settings["primary_types"])]
    group_primary = group_primary.pivot_table(index=["donor_id", "condition"], columns="cell_type", values="cells", fill_value=0, observed=True).reindex(columns=settings["primary_types"], fill_value=0)
    group_primary["eligible_all_primary_types"] = (group_primary >= config["min_cells"]).all(1)
    save_table(group_primary.reset_index(), output / "primary_group_eligibility.tsv")
    sources = []; start = time.monotonic(); folds_hash = None
    for model in config["models"]:
        print(args.dataset,model,"START",flush=True)
        source = ROOT / "LLM_pilot/results/analyses" / f"{settings['prefix']}_{model}"
        dest = output / 'models' / model
        dest.mkdir(parents=True, exist_ok=True)
        run = json.loads((source / "embeddings" / f"{model}.run.json").read_text())
        evaluation = json.loads((source / "metrics/evaluation.json").read_text())
        fold_frame = pd.read_csv(source / "tables/donor_folds.tsv", sep="\t")
        fold_bytes = (source / "tables/donor_folds.tsv").read_bytes()
        if folds_hash is not None and digest(fold_bytes) != folds_hash:
            raise ValueError("Models do not share donor folds.")
        folds_hash = digest(fold_bytes)
        folds = dict(zip(fold_frame.donor_id.astype(str), fold_frame.fold))
        with h5py.File(source / "embeddings" / f"{model}.h5ad", "r") as f:
            model_obs = read_elem(f["obs"])
            if not model_obs.index.equals(obs.index):
                raise ValueError("Models do not share ordered cell IDs.")
            for key in ["donor_id", "condition", "cell_type", settings["context_key"], "batch_capture", "batch_sequencing"]:
                if not np.array_equal(model_obs[key].astype(str), obs[key].astype(str)):
                    raise ValueError(f"Metadata differs: {key}")
            z = np.asarray(f["obsm"][run["obsm_key"]], dtype=np.float32)
        if not np.isfinite(z).all() or (np.linalg.norm(z, axis=1) == 0).any():
            raise ValueError("Invalid embeddings")
        sources.append({"model": model, "analysis": str(source), "embedding_matrix_sha256": digest(z.tobytes()),
                        "model_run_sha256": digest((source / "embeddings" / f"{model}.run.json").read_bytes()),
                        "fit_scope": evaluation["representation_fit_scope"], "cell_id_sha256": reference_hash})
        if not (dest / "core_completed.json").exists():
            print("  kNN",flush=True)
            purity, ref = knn_purity(z, obs, settings["context_key"],
                config["knn"]["reference_cap_per_group_type_context"], config["knn"]["query_cap_per_group_type_context"], config["knn"]["ks"], config["seed"])
            save_table(purity, dest / "knn_purity.tsv")
            save_table(pd.DataFrame({"cell_id": obs.index[ref]}), dest / "knn_reference_cells.tsv")
            print("  batch ASW",flush=True)
            save_table(batch_asw(z, obs, settings["context_key"], config["batch_asw"]["cap_per_group_type_context"], config["seed"]), dest / "batch_asw.tsv")
            print("  classification",flush=True)
            cl, pred, cn = classification(z, obs, folds, settings, config["seed"])
            save_table(cl, dest / "classification.tsv");save_table(pred, dest / "heldout_predictions.tsv")
            save_table(cn, dest / "classification_group_counts.tsv")
            print("  distribution tests",flush=True)
            dt, null, statuses, sample = distributions(z, obs, settings, config)
            save_table(dt, dest / "distribution.tsv");save_table(null, dest / "distribution_null.tsv")
            save_table(statuses, dest / "distribution_status.tsv");save_table(sample, dest / "distribution_cells.tsv")
            write_json(dest / "core_completed.json", {"status": "completed", "cell_hash": reference_hash, "seed": config["seed"]})
        if not args.skip_milo:
            print("  Milo",flush=True)
            run_milo(z, obs, settings, config, dest)
        del z
        print(args.dataset,model,"DONE",flush=True)
    distances = []
    for model in config["models"]:
        d = pd.read_csv(output / 'models' / model / "distribution.tsv", sep="\t")
        d["model"] = model;distances.append(d)
    distances = pd.concat(distances, ignore_index=True)
    distances["q_bh"] = np.nan
    for mask in [distances.metric.eq("energy"), ~distances.metric.eq("energy")]:
        distances.loc[mask, "q_bh"] = bh_adjust(distances.loc[mask, "p"])
    for model in config["models"]:
        save_table(distances[distances.model == model].drop(columns="model"), output / 'models' / model / "distribution.tsv")
    save_table(distances, output / "distribution_all_models.tsv")
    summary = pd.DataFrame([summarize(model, output / 'models' / model,
        ROOT / "LLM_pilot/results/analyses" / f"{settings['prefix']}_{model}", settings) for model in config["models"]])
    save_table(summary, output / "comparison.tsv")
    save_table(summary.melt(id_vars=["model", "fit_scope"], var_name="metric", value_name="value"), output / "comparison_long.tsv")
    make_report(output, summary, args.dataset, settings, config)
    code = [Path(__file__), ROOT / "Common/scripts/03_evaluation/run_milo.R", *sorted((ROOT / "Common/src/asd_ndd/metrics").glob("*.py"))]
    write_json(output / "manifest.json", {"status": "completed" if not args.skip_milo else "core_only_development",
        "dataset": args.dataset, "input": str(ROOT / settings["input"]), "cell_id_sha256": reference_hash,
        "fold_sha256": folds_hash, "config_sha256": digest(args.config.read_bytes()), "sources": sources,
        "code_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in code},
        "runtime_seconds_this_invocation": time.monotonic()-start,
        "independent_unit": settings["independent_unit"], "seed": config["seed"]})
    print("COMPLETE",output,flush=True)


if __name__ == "__main__":
    main()
