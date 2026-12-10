"""LLM-specific execution, model dispatch and frozen LangCell reuse."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import time
import traceback
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from .evaluation import write_json
from .model_io import CountReader, normalize_counts
from .pilot_protocol import ROOT, CommonGeneReader, sha256
from .pilot_protocol_evaluation import evaluate_primary
from .representations import file_sha256

def reuse_frozen_langcell(plan, source, target, checkpoint=None):
    """Reuse a per-cell encoder only when counts, vocabulary and weights are fixed."""
    source, target = Path(source).expanduser().resolve(), Path(target)
    record = json.loads(source.with_suffix(".run.json").read_text())
    required = {"model": "langcell", "fit_scope": "frozen_no_target_training",
                "normalization": "official_library_size_and_pretrained_gene_median_rank_tokenization",
                "max_tokens_including_CLS": 2048, "representation_output": "L2_normalized_projected_CLS"}
    if any(record.get(k) != v for k, v in required.items()) or record.get("disease_labels_used") is not False:
        raise ValueError("Reuse requires the matching frozen, label-free LangCell encoder recipe.")
    fingerprint = record.get("prepared_input_sha256")
    if not fingerprint or file_sha256(plan.input_path) != fingerprint:
        raise ValueError("Input count/annotation file hash differs from the frozen LangCell source.")
    checkpoint = Path(checkpoint).expanduser().resolve() if checkpoint else ROOT / "LLM_pilot/assets/LangCell/ckpt"
    names = ["cell_bert/config.json", "cell_bert/pytorch_model.bin", "cell_proj.bin"]
    expected = record.get("checkpoint_sha256", {})
    if any(expected.get(name) != file_sha256(checkpoint / name) for name in names):
        raise ValueError("LangCell checkpoint differs from the frozen source.")
    data = ad.read_h5ad(source)
    if not data.obs_names.is_unique or not plan.selected_obs.index.isin(data.obs_names).all():
        raise ValueError("Frozen source does not contain the unique requested cell IDs.")
    selected = data[plan.selected_obs.index].copy()
    for key in [plan.setting[k] for k in ["group_key", "condition_key", "cell_type_key", "context_key"]]:
        if not selected.obs[key].astype(str).equals(plan.selected_obs[key].astype(str)):
            raise ValueError(f"Frozen LangCell metadata differs: {key}")
    z = np.asarray(selected.obsm[record["obsm_key"]], dtype=np.float32)
    if z.shape[1] != 256 or record.get("embedding_dimension") != 256 or not np.isfinite(z).all() or not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4):
        raise ValueError("Reused LangCell output is not finite and L2-normalized.")
    output = ad.AnnData(z, obs=plan.selected_obs.copy(), var=selected.var.copy())
    output.obsm[record["obsm_key"]] = output.X
    report = {**record, "input": str(plan.input_path), "output": str(target.resolve()),
              "source_embedding": str(source), "source_embedding_sha256": file_sha256(source),
              "output_cells": len(z), "input_cells": len(plan.obs), "cell_selection": "protocol_primary_cohort",
              "cell_id_sha256": hashlib.sha256("\n".join(output.obs_names).encode()).hexdigest(),
              "execution_mode": "verified_frozen_cell_subset", "encoder_reexecuted": False,
              "pilot_protocol": plan.provenance("langcell"), "runtime_seconds": None,
              "original_extraction_runtime_seconds": record.get("original_extraction_runtime_seconds", record.get("runtime_seconds"))}
    output.uns["model_run_json"] = json.dumps(report)
    output.write_h5ad(target, compression="gzip")
    write_json(target.with_suffix(".run.json"), report)
    shutil.copy2(source.with_suffix(".genes.tsv"), target.with_suffix(".genes.tsv"))
    return output, report


def run_protocol_analysis(plan, args, output):
    started = time.perf_counter()
    output = Path(output)
    if args.batch_size is not None and args.batch_size < 1 or args.epochs < 1:
        raise ValueError("Batch size and epochs must be positive.")
    if args.model not in {"genept", "scelmo"} and args.asset is not None:
        raise ValueError("--asset applies only to GenePT/scELMo.")
    if args.model != "langcell" and args.checkpoint is not None:
        raise ValueError("--checkpoint applies only to LangCell.")
    reuse = getattr(args, "reuse_embedding", None)
    if reuse is not None and args.model != "langcell":
        raise ValueError("--reuse-embedding is restricted to frozen LangCell protocol references.")
    if output.suffix.lower() == ".h5ad" or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("Choose a new/empty analysis directory for protocol results.")
    for name in ["embeddings", "figures", "tables", "metrics", "logs", "artifacts"]:
        (output / name).mkdir(parents=True, exist_ok=True)
    application = plan.provenance(args.model, args.preprocessing_condition)
    plan.snapshot(output / "protocol", args.model, args.preprocessing_condition)
    manifest = {"status": "running_protocol", "model": args.model, "input": str(plan.input_path), "protocol": application}
    write_json(output / "run_manifest.json", manifest)
    try:
        if args.model == "pca":
            reader = CommonGeneReader(CountReader(plan.input_path, plan.spec["preprocessing"]["raw_counts_layer"]),
                                      plan.symbols, plan.setting["gene_symbol_key"])
            try:
                blocks = []
                for start in range(0, len(plan.rows), args.batch_size or 1024):
                    counts, library = reader.block_with_library(plan.rows[start:start + (args.batch_size or 1024)])
                    blocks.append(normalize_counts(counts, "log1p_cp10k", plan.spec["preprocessing"]["normalize_target"], library_sizes=library))
                expression = sparse.vstack(blocks).tocsr()
            finally:
                reader.close()
            result = evaluate_primary(plan, expression=expression, output=output)
            fit_scope = "training_groups_only_per_split_HVG_and_PCA"
        elif reuse is not None:
            embedding = output / "embeddings/langcell.h5ad"
            data, provenance = reuse_frozen_langcell(plan, reuse, embedding, args.checkpoint)
            fit_scope = provenance["fit_scope"]
            result = evaluate_primary(plan, z=np.asarray(data.X), output=output)
        else:
            python = ROOT / ".envs" / ("models" if args.model in {"langcell", "biolord"} else "analysis") / "bin/python"
            if args.model == "langcell" and args.device == "cpu" and (ROOT / ".envs/langcell_cpu/bin/python").exists():
                python = ROOT / ".envs/langcell_cpu/bin/python"
            embedding = output / "embeddings" / f"{args.model}.h5ad"
            command = [str(python), str(ROOT / "LLM_pilot/scripts/20_run_model.py"), "--model", args.model,
                       "--protocol", str(plan.config_path), "--dataset", plan.dataset,
                       "--protocol-metadata", str(plan.metadata), "--output", str(embedding),
                       "--device", args.device, "--epochs", str(args.epochs)]
            for flag in ["asset", "checkpoint", "batch_size", "preprocessing_condition"]:
                value = getattr(args, flag)
                if value is not None:
                    command.extend(["--" + flag.replace("_", "-"), str(Path(value).expanduser().resolve()) if flag in {"asset", "checkpoint"} else str(value)])
            write_json(output / 'logs/model_command.json', command)
            environment = os.environ.copy()
            environment.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", MPLBACKEND="Agg")
            with (output / 'logs/model.log').open("w") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=environment, check=True)
            data = ad.read_h5ad(embedding)
            if not data.obs_names.equals(plan.selected_obs.index):
                raise ValueError("Protocol embedding cell order differs from the frozen cohort.")
            provenance = json.loads(embedding.with_suffix(".run.json").read_text())
            fit_scope = provenance["fit_scope"]
            result = evaluate_primary(plan, z=np.asarray(data.X), output=output)
        result.update(status="completed_primary_protocol_evaluation", model=args.model, protocol=application,
                      representation_fit_scope=fit_scope, full_protocol_implemented=False,
                      runtime_seconds=time.perf_counter() - started,
                      not_implemented=["paired_conditional_bootstrap", "group_label_shift_permutations", "QC_only_and_norm_only_controls",
                                       "cell_type_prediction", "predeclared_shift_FDR_and_decision_rules"])
        write_json(output / "metrics/evaluation.json", result)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        table = pd.read_csv(output / "tables/anchor_metrics.tsv", sep="\t")
        fig, ax = plt.subplots(figsize=(7, 4))
        table.pivot(index="anchor", columns="seed", values="auroc").plot.bar(ax=ax)
        ax.axhline(.5, color="black", linestyle="--", linewidth=.8)
        ax.set(ylim=(0, 1), ylabel="Mean within-split AUROC", title=f"{plan.dataset} / {args.model}: primary anchors")
        ax.legend(title="Split seed", fontsize=6)
        fig.tight_layout();fig.savefig(output / "figures/primary_anchor_auroc.png", dpi=160);plt.close(fig)
        lines = ["# 공통 전처리·주분석 평가", "", f"- 데이터: {plan.dataset}; 모델: {args.model}; 조건: {application['condition']}.",
                 f"- 세포 {len(plan.rows):,}개, 공통 symbol {len(plan.symbols):,}개, split {len(plan.splits)}개.",
                 f"- Gene track: {application['gene_track']}; representation fit scope: {fit_scope}.",
                 "- 중복 symbol의 raw count를 먼저 합산하고, 원래 전체 feature의 library size로 CP10K·log1p를 계산한다.",
                 "  LangCell은 동일 cohort에서 원래 count·공식 Ensembl tokenizer를 유지하는 native 참조다.",
                 f"- Primary macro within-split AUROC: {result['primary_macro_within_split_auroc']:.3f}.",
                 f"- Primary macro balanced accuracy: {result['primary_macro_balanced_accuracy']:.3f}.",
                 "- 모든 split과 세 primary anchor를 같은 가중치로 집계하며, pooled OOF AUROC로 대체하지 않는다.",
                 "- PCA의 HVG·loading은 split별 훈련 그룹에서만 fit한다. Biolord는 전체 cohort 학습 표현에 조건부인 탐색 결과다.",
                 "- 세 anchor는 계통 대응 후보이며 뇌·오가노이드의 같은 성숙도나 외부 재현성을 의미하지 않는다.",
                 "- 공통 전처리 적용과 주 AUROC/BA 실행 경로를 구현했다. 전체 제안 프로토콜을 완료한 결과는 아니다.",
                 "- paired CI·질환 shift 순열·QC-only/norm-only 대조·cell type prediction·최종 decision rule은 이 경로에서 계산하지 않는다.",
                 "- 본 보고서의 AUROC에는 유의성·모델 우위 판정이 포함되지 않는다.", "",
                 "![Primary anchor AUROC](figures/primary_anchor_auroc.png)", "",
                 "설정·세포·공통 유전자·그룹 분할 사본은 `protocol/`, split별 예측과 지표는 `tables/`에 저장했다."]
        (output / "report.md").write_text("\n".join(lines) + "\n")
        source_files = [ROOT / "Common/src/asd_ndd" / f for f in ["pilot_protocol.py", "pilot_protocol_evaluation.py", "model_io.py"]] + [ROOT / "LLM_pilot/src/asd_ndd/representations.py", Path(__file__)]
        write_json(output / "execution_metadata.json", {"code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_files},
                                                       "protocol": application})
        write_json(output / "run_manifest.json", {**manifest, "status": result["status"], "report": "report.md"})
        print(json.dumps({"status": result["status"], "report": str(output / "report.md"),
                          "primary_macro_within_split_auroc": result["primary_macro_within_split_auroc"]}, indent=2))
        return 0
    except Exception:
        (output / 'logs/error.txt').write_text(traceback.format_exc())
        write_json(output / "run_manifest.json", {**manifest, "status": "failed_protocol_analysis"})
        raise

