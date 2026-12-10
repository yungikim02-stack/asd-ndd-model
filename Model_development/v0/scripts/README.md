# v0 script index

Directory: `/workspace/asd-ndd-model/Model_development/v0/scripts`

Filenames follow **stage_order_name.py**. For example, `02_01_...py` is the first training script. Numbering groups files by role. Each experiment uses a subset of the scripts.

| Stage | Role |
|---|---|
| **00** | Check status |
| **01** | Prepare inputs, priors, and representations |
| **02** | Train models |
| **03** | Evaluate performance, representations, and biological associations |
| **04** | Produce figures, tables, and reports |
| **05** | Run multistage workflows |
| **06** | Shared support modules |

## Script catalog

Entry points can be run directly. Other scripts call the shared modules.

| Numbered file | Function | Invocation |
|---|---|---|
| [00_01_watch_progress.py](00_01_watch_progress.py) | Track full integrated run | Entry point |
| [00_02_watch_additional_validation.py](00_02_watch_additional_validation.py) | Track additional validation | Entry point |
| [01_01_prepare_prior.py](01_01_prepare_prior.py) | Prepare BioBERT and MAP-KG priors and E1 inputs | Entry point |
| [01_02_data_preparation.py](01_02_data_preparation.py) | Verify inputs and prepare donor splits and cell readouts | Entry point |
| [01_03_atlas_inputs.py](01_03_atlas_inputs.py) | Run RNA QC and prepare inputs for five atlases | Entry point |
| [01_04_atlas_prior.py](01_04_atlas_prior.py) | Prepare priors and E1 for the atlas gene universe | Entry point |
| [01_05_audit_jubao_rna_recovery_inputs.py](01_05_audit_jubao_rna_recovery_inputs.py) | Audit public inputs for Jubao donor recovery | Entry point |
| [01_06_jubao_preparation.py](01_06_jubao_preparation.py) | Prepare Jubao counts, metadata, and readouts | Entry point |
| [02_01_train_model.py](02_01_train_model.py) | Train E2 and classifier and evaluate on the held-out master split | Entry point |
| [02_02_atlas_training.py](02_02_atlas_training.py) | Train an atlas fold | Shared module |
| [02_03_jubao_diagnosis.py](02_03_jubao_diagnosis.py) | Train a Jubao diagnosis model and evaluate by time point | Entry point |
| [02_04_jubao_activation.py](02_04_jubao_activation.py) | Train on the Jubao KCl activation endpoint | Entry point |
| [03_01_validate_full_master_representation.py](03_01_validate_full_master_representation.py) | kNN, ASW, distribution distances, and shift reproducibility | Entry point |
| [03_02_validate_full_master_biology.py](03_02_validate_full_master_biology.py) | C3/C4, pseudobulk, DEG and pathway analysis | Entry point |
| [03_03_validate_full_master_external.py](03_03_validate_full_master_external.py) | Evaluate frozen v0 on an external SCZ atlas | Entry point |
| [03_04_compare_text_encoder_scores.py](03_04_compare_text_encoder_scores.py) | Compare donor predictions across three text encoders | Entry point |
| [03_05_compare_text_encoder_embeddings.py](03_05_compare_text_encoder_embeddings.py) | E1/E2 kNN and UMAP for three text encoders | Entry point |
| [03_06_compare_text_encoder_controls_scores.py](03_06_compare_text_encoder_controls_scores.py) | Compare donor predictions across five text and text-free conditions | Entry point |
| [03_07_compare_text_encoder_controls_embeddings.py](03_07_compare_text_encoder_controls_embeddings.py) | E1/E2 kNN and UMAP across five text and text-free conditions | Entry point |
| [04_01_write_report.py](04_01_write_report.py) | Create the baseline report from completed master training | Entry point |
| [04_02_summarize_full_master_results.py](04_02_summarize_full_master_results.py) | Summarize detailed metrics, tables, and figures | Entry point |
| [04_03_plot_full_master_embeddings.py](04_03_plot_full_master_embeddings.py) | Plot E1/E2 UMAP on a fixed cell panel | Entry point |
| [04_04_extend_full_master_report.py](04_04_extend_full_master_report.py) | Add detailed results to the master report | Entry point |
| [04_05_report_full_master_ablations.py](04_05_report_full_master_ablations.py) | Render results of completed component ablations | Entry point |
| [04_06_atlas_report.py](04_06_atlas_report.py) | Audit and report 48 runs across five atlases | Entry point |
| [04_07_text_encoder_ablation_report.py](04_07_text_encoder_ablation_report.py) | Render metrics for three text encoders | Shared module |
| [04_08_finish_text_encoder_ablation.py](04_08_finish_text_encoder_ablation.py) | Verify metrics and embedding geometry for three conditions and finalize the report | Entry point |
| [04_09_finish_text_encoder_controls.py](04_09_finish_text_encoder_controls.py) | Verify metrics and embedding geometry for five conditions and finalize the report | Entry point |
| [04_10_precompute_text_control_E1_umaps.py](04_10_precompute_text_control_E1_umaps.py) | Precompute optional E1 UMAP caches | Entry point |
| [04_11_publish_validation_in_existing_report.py](04_11_publish_validation_in_existing_report.py) | Add validation results to the master report | Shared module |
| [05_01_run_workflow.py](05_01_run_workflow.py) | Wait for inputs and run prior preparation, readout, training, and reporting | Entry point |
| [05_02_atlas_workflow.py](05_02_atlas_workflow.py) | Run gene selection, QC, readout, and training for five atlases | Entry point |
| [05_03_run_jubao_workflow.py](05_03_run_jubao_workflow.py) | Wait for clinical metadata and run Jubao preparation and training | Entry point |
| [05_04_run_full_master_ablations.py](05_04_run_full_master_ablations.py) | Run six text, graph, and SupCon ablation conditions | Entry point |
| [05_05_run_text_encoder_ablation.py](05_05_run_text_encoder_ablation.py) | Prepare, train, and report three text encoders | Entry point |
| [05_06_run_text_encoder_controls.py](05_06_run_text_encoder_controls.py) | Prepare, train, and report five text and text-free conditions | Entry point |
| [05_07_track_additional_validation.py](05_07_track_additional_validation.py) | Track additional validation and update the existing report | Entry point |
| [06_01_gpu0_lease.py](06_01_gpu0_lease.py) | Manage the GPU0 lock shared by workflows | Shared module |

## Previewing commands

Run these commands from the project root to inspect available stages, status, and exact commands without training.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py list --version v0
python3 Model_development/scripts/00_model.py 00_status --version v0
python3 Model_development/scripts/00_model.py run --version v0 --workflow text_controls --stage 02 --dry-run
```

Remove `--dry-run` to execute the selected `run` command. Pass workflow arguments after `--`. See the [shared launcher guide](../../scripts/README.md) for options.

**Stage 05 files are workflow entry points.** The full master, five-atlas experiments, Jubao clinical analysis, and text ablation use separate inputs and configurations. Choose the relevant workflow.

Unnumbered aliases support existing processes, Python imports, and earlier commands. Use the numbered filenames for new work. [Numbering map](../../scripts/numbering_map.json) · [Model and results](../README.md)
