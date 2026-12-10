import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from merged_v0 import workflow as w


def test_exact_group_prediction_uses_mean_embedding_before_softmax():
    class FakeModel:
        prototype_head = torch.nn.Linear(2, 3, bias=False)
    model = FakeModel()
    with torch.no_grad():
        model.prototype_head.weight.copy_(torch.tensor([[1., 0.], [-1., 0.], [0., 0.]]))
    metadata = pd.DataFrame({"split": ["val", "val"], "donor_id": ["D", "D"],
                             "diagnosis": [0, 0], "cell_type": [0, 0], "region": [0, 0]})
    x = np.array([[8., 0.], [-2., 0.]], dtype=np.float32)
    result = w.grouped_probabilities(model, x, metadata, "cpu")
    expected = model.prototype_head(torch.tensor([[3., 0.]])).softmax(-1).detach().numpy()[0]
    np.testing.assert_allclose(result[list(w.PROBABILITIES)].to_numpy()[0], expected)
    wrong = model.prototype_head(torch.from_numpy(x)).softmax(-1).mean(0).detach().numpy()
    assert not np.allclose(expected, wrong)


def test_sampler_never_reads_validation_and_has_cross_donor_positives(tmp_path):
    data = w.synthetic_data(tmp_path)
    sampler = w.BagSampler(data["metadata"], cells_per_bag=2, donors_per_class=2)
    for method in (sampler.classification, sampler.contrastive):
        ids, bag, lab = method(np.random.default_rng(11))
        assert data["metadata"].iloc[ids].split.eq("train").all()
        assert len(ids) == len(bag)
        for dx in range(3):
            assert len(set(lab["donor"][lab["diagnosis"] == dx])) == 2
    _, _, lab = sampler.contrastive(np.random.default_rng(11))
    assert len(set(lab["cell_type"])) == len(set(lab["region"])) == 1


def test_validation_ce_is_macro_donor_then_macro_class():
    a = pd.DataFrame({"donor_id": ["A", "A", "B", "C"], "diagnosis": [0, 0, 0, 1],
                      "p_control": [.9, .8, .6, .3], "p_asd": [.1, .2, .4, .7],
                      "p_dup15q": [0., 0., 0., 0.]})
    control_a = (-np.log(.9) - np.log(.8)) / 2
    expected = ((control_a - np.log(.6)) / 2 - np.log(.7)) / 2
    assert w.macro_donor_class_ce(a) == pytest.approx(expected)


def test_paths_reject_external_outputs(tmp_path):
    cfg = dict(prepared="prepared", output="output", report="report", logs="logs")
    assert set(w.paths(tmp_path, cfg)) == set(cfg)
    with pytest.raises(ValueError, match="under"):
        w.paths(tmp_path, {**cfg, "output": "../elsewhere"})


def test_experiment_binding_rejects_changed_scientific_code(tmp_path):
    (tmp_path / "src").mkdir()
    source = tmp_path / "src" / "model.py"
    source.write_text("original = True\n")
    output = tmp_path / "run"
    output.mkdir()
    first = w.bind_experiment(tmp_path, {"seed": 1}, {"train_only": True}, output)
    assert first == w.bind_experiment(tmp_path, {"seed": 1}, {"train_only": True}, output)
    source.write_text("original = False\n")
    with pytest.raises(ValueError, match="changed"):
        w.bind_experiment(tmp_path, {"seed": 1}, {"train_only": True}, output)


def test_gpu_policy_ignores_other_gpu_and_rejects_unexpected_job(monkeypatch):
    allowed = {"pid": 11, "starttime_ticks": "1", "cmdline_sha256": "abc"}
    cfg = {"physical_gpu": 0, "physical_gpu_uuid": "GPU-zero", "allowed_external_process": allowed,
           "gpu_max_external_memory_mib": 2048, "gpu_min_free_memory_mib": 16000,
           "gpu_max_initial_utilization": 30}
    monkeypatch.setattr(w, "process_record", lambda pid: allowed if pid == 11 else {"pid": pid})
    def run(args):
        if "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu" in args:
            return "0, GPU-zero, 600, 23900, 0\n1, GPU-one, 23000, 1000, 100\n"
        return "11, GPU-zero\n22, GPU-one\n"
    assert w.gpu_probe(cfg, own_pid=99, runner=run)["available"]
    def unexpected(args):
        return run(args) + ("33, GPU-zero\n" if "--query-compute-apps=pid,gpu_uuid" in args else "")
    assert not w.gpu_probe(cfg, own_pid=99, runner=unexpected)["available"]


def test_gpu_query_failure_fails_closed():
    def fail(args):
        raise RuntimeError("not available")
    assert not w.gpu_probe({}, runner=fail)["available"]


def test_complete_synthetic_workflow_resumes_without_retraining(tmp_path):
    config = json.loads((w.ROOT / "configs/v0_pilot_20261203.json").read_text())
    config.update(name="synthetic_resume", prepared="prepared", output="runs", report="report", logs="logs",
                  seeds=[7], primary_seed=7, structure_pretrain_steps=2, head_steps=2, joint_steps=1,
                  validation_interval=1, checkpoint_interval=1, structure_pretrain_batch_size=8,
                  inference_batch_size=16, cells_per_bag=3, bootstrap_replicates=5,
                  knn_k=5, knn_query_cap=50, knn_reference_cap=100, amp=False, torch_threads=1)
    progress = w.Progress(tmp_path / "report", config)
    first = w.execute(tmp_path, config, progress, synthetic=True, device="cpu")
    checkpoints = {r["arm"]: w.sha(Path(r["run_dir"]) / "model.pt") for r in first}
    second = w.execute(tmp_path, config, w.Progress(tmp_path / "report", config), synthetic=True, device="cpu")
    assert len(first) == len(second) == 4
    assert w.read_json(tmp_path / "report/final_verification.json")["complete"]
    for record in second:
        folder = Path(record["run_dir"])
        assert w.sha(folder / "model.pt") == checkpoints[record["arm"]]
        assert len(pd.read_csv(folder / "training.tsv", sep="\t")) == 3


def test_interrupted_training_restores_optimizer_and_sampling_rng(tmp_path, monkeypatch):
    config = json.loads((w.ROOT / "configs/v0_scvi_20261203.json").read_text())
    config.update(head_steps=3, joint_steps=2, validation_interval=1, checkpoint_interval=1,
                  structure_pretrain_batch_size=8, cells_per_bag=3,
                  inference_batch_size=16, amp=False)
    torch.set_num_threads(1)
    data = w.synthetic_data(tmp_path / "data")
    w.set_seed(7)
    initial = w.make_model(data, "fusion_aux", "cpu").eval()
    structural = {k: v.detach().clone() for k, v in initial.structure.state_dict().items()}
    with torch.no_grad():
        cached = initial.structure.encode(torch.from_numpy(data["x"])).numpy()
    progress = lambda *args, **kwargs: None
    w.train_run(data, structural, cached, tmp_path / "reference", config,
                "fusion_aux", 7, "cpu", "fixture", progress)
    original_save = w.save_torch
    def interrupt_after_checkpoint(path, state):
        original_save(path, state)
        if Path(path).name == "last_state.pt" and state.get("phase") == "head" and state.get("step") == 2:
            raise InterruptedError("fixture interruption after durable checkpoint")
    monkeypatch.setattr(w, "save_torch", interrupt_after_checkpoint)
    with pytest.raises(InterruptedError):
        w.train_run(data, structural, cached, tmp_path / "resumed", config,
                    "fusion_aux", 7, "cpu", "fixture", progress)
    monkeypatch.setattr(w, "save_torch", original_save)
    w.train_run(data, structural, cached, tmp_path / "resumed", config,
                "fusion_aux", 7, "cpu", "fixture", progress)
    reference = torch.load(tmp_path / "reference/model.pt", map_location="cpu", weights_only=False)
    resumed = torch.load(tmp_path / "resumed/model.pt", map_location="cpu", weights_only=False)
    assert reference["selected_phase"] == resumed["selected_phase"]
    assert reference["selected_step"] == resumed["selected_step"]
    for key in reference["state_dict"]:
        torch.testing.assert_close(reference["state_dict"][key], resumed["state_dict"][key], rtol=0, atol=0)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "reference/training.tsv", sep="\t"),
                                  pd.read_csv(tmp_path / "resumed/training.tsv", sep="\t"))


def test_evaluate_only_finishes_status_without_overwriting_training_verification(tmp_path, monkeypatch):
    from merged_v0 import data as data_module
    from merged_v0 import evaluate as evaluation_module

    config = {"name": "evaluation_fixture", "prepared": "prepared", "output": "runs",
              "report": "report", "logs": "logs", "arms": ["knowledge"], "seeds": [17],
              "knn_k": 1, "knn_query_cap": 2, "knn_reference_cap": 2}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    folders = w.paths(tmp_path, config)
    run = folders["output"] / "knowledge" / "seed_17"
    run.mkdir(parents=True)
    (run / "export_complete.json").write_text('{"complete": true}\n')
    verification = folders["report"] / "final_verification.json"
    original = b'{"complete": true, "training_evidence": "preserve exactly"}\n'
    verification.write_bytes(original)
    monkeypatch.setattr(data_module, "prepare_data", lambda *args, **kwargs: {})
    monkeypatch.setattr(data_module, "load_prepared", lambda *args, **kwargs: {"metadata": pd.DataFrame(), "manifest": {}})
    monkeypatch.setattr(evaluation_module, "evaluate_run", lambda folder, metadata, **kwargs:
                        {"arm": kwargs["arm"], "seed": kwargs["seed"], "run_dir": str(folder)})
    def summarize(records, report, manifest, settings):
        assert len(records) == 1
        (report / "report.md").write_text("Evaluation fixture\n")
        return {"complete": True}
    monkeypatch.setattr(evaluation_module, "summarize_runs", summarize)
    def no_training(*args, **kwargs):
        raise AssertionError("Evaluation-only must not acquire CUDA or train")
    monkeypatch.setattr(w, "execute", no_training)
    monkeypatch.setattr(w, "gpu_lease", no_training)

    w.main(["--root", str(tmp_path), "--config", str(config_path), "--evaluate-only"])
    status = json.loads((folders["report"] / "status.json").read_text())
    assert status["complete"] is True
    assert status["stage"] == "complete"
    assert status["completed_runs"] == status["total_runs"] == 1
    assert status["evaluation_only"] is True
    assert verification.read_bytes() == original
