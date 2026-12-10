# Pilot dependencies and inputs

Run these commands from the root of the exported ASD+NDD source tree. The folder layout is used by the workflow entry points.

| Upstream source | Revision | Local checkout |
|---|---|---|
| [GenePT](https://github.com/yiqunchen/GenePT.git) | `3602699e7425a7be577771f8f07e218db6c79b9f` | `LLM_pilot/models/GenePT` |
| [scELMo](https://github.com/HelloWorldLTY/scELMo.git) | `2bdbb6a80e5e184324209db0856e744dd784dcb5` | `LLM_pilot/models/scELMo` |
| [LangCell](https://github.com/PharMolix/LangCell.git) | `69e41ef2fae485b67703294b50f3150bb1d5bb9b` | `LLM_pilot/models/LangCell` |
| [biolord](https://github.com/nitzanlab/biolord.git) | `b7688790e49728d7f8d0906b980a629de484b19b` | `LLM_pilot/models/biolord` |
| [scNET](https://github.com/madilabcode/scNET.git) | `35ae4485cc411850c1b9c7335067f0b671fa38db` | `GNN_pilot/assets/source/scNET` |
| [scGNN 2.0](https://github.com/OSU-BMBL/scGNN2.0.git) | `aa96aad4668ecde094bad88658b1dfc917447209` | `GNN_pilot/assets/source/scGNN2` |
| [scGAE](https://github.com/ZixiangLuo1161/scGAE.git) | `70e512f8590155537efad8dd9f7c29adfab33232` | `GNN_pilot/assets/source/scGAE` |
| [CGCompass](https://github.com/epang-ucas/Cell-Graph-Compass.git) | `e3a959d143d2930da93c96752ede7940a440f0db` | `GNN_pilot/assets/source/CGCompass` |

1. Create the analysis environment with `bash Common/scripts/01_environment/bootstrap.sh analysis`. Fetch the LLM checkouts with `python LLM_pilot/scripts/01_assets/assets.py sources`, then create the model environment with `bash Common/scripts/01_environment/bootstrap.sh models`. The latter installs the pinned biolord and LangCell Geneformer packages from those checkouts.
2. Run `.envs/analysis/bin/python LLM_pilot/scripts/01_assets/assets.py download` and then the same command with `verify`. The asset manifest supplies the publisher links and expected paths for GenePT vectors, scELMo vectors and the LangCell checkpoint/tokenizer. Biolord learns a representation on the supplied dataset. [Asset manifest](../LLM_pilot/configs/model_assets.json)
3. For the GNN paths, clone each listed repository to its local checkout and run `git -C <checkout> checkout --detach <revision>`. The prior builder reads the scNET checkout's `scNET/Data/format_h_sapiens.csv` and CGCompass's official `scData/bioFeature_embs/{vocab.json,embeding.pickle,tf_tg_graph,chromo_graph}`. Obtain the CGCompass assets from its upstream README and place them under its checkout. Preparation calls `GNN_pilot/assets/prepare_priors.py` to derive the local priors.
4. Use the GNN environment for model training and prior preparation. The historical freeze specifies Python packages, including PyTorch 2.0.1, PyG 2.5.3, DGL 1.1.3 and the native P1 scGAE TensorFlow/Spektral backend. Select the matching PyG wheels for your CPU/CUDA platform. P2 pseudobulk has a separate PyDESeq2 environment. LLM Milo uses the R environment and the configured `Rscript` executable. [GNN freeze](../GNN_pilot/envs/runtime_freeze_20261111.txt) · [Milo environment](../Common/envs/milo.yml)

Historical-cohort reproduction uses analysis-ready singlets supplied by the researcher. Provide a raw-count H5AD with donor/line, condition, cell type and region/DIV metadata. The default paths are `Common/data/processed/velmeshev2019_singlets.h5ad` and `Common/data/processed/perez2025_organoid_singlets.h5ad`. The author-deposited original cohorts and the historical singlet subsets have different cell sets. Snapshot audits require independently retained original run manifests and artifacts.

### Workflow entry points

| Workflow | Entry point |
|---|---|
| LLM embedding or common-protocol fit | `LLM_pilot/scripts/02_embedding/run_analysis.py` |
| LLM native metrics and Milo | `LLM_pilot/scripts/03_comparison/compare_models.py` |
| LLM disease-axis and input sensitivity | `LLM_pilot/scripts/04_disease_signal/disease_signal.py` |
| GNN subset preparation | `GNN_pilot/scripts/01_prepare/prepare_gnn_data.py` |
| GNN P1 native loss and subset P2 common loss | `GNN_pilot/P1/scripts/train_native.py`, `GNN_pilot/P2/scripts/train_diagnosis.py` |
| Full-cohort P2 | `GNN_pilot/scripts/01_prepare/prepare_full.py --dataset <velmeshev|perez>`, then `GNN_pilot/P2/scripts/train_{velmeshev,perez}_full.py` |

The following synthetic tests use temporary inputs and verify core embedding and metric behavior without cohort files or external model assets.

```bash
PYTHONPATH=Common/src .envs/analysis/bin/python -m pytest -q LLM_pilot/tests/test_run_model.py Common/tests/test_embedding_metrics.py
```
