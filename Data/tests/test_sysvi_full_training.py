"""Bounded-memory full-master coverage, resume, and official model export."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/train_sysvi_full_master.py"
spec = importlib.util.spec_from_file_location("sysvi_full_training_under_test", SCRIPT)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def check_no_singleton_or_dropped_tail():
    for n in [2, 3, 4, 5, 9, 16, 17]:
        chunks = list(worker.batch_slices(n, 4))
        assert all(b - a >= 2 for a, b in chunks)
        assert [i for a, b in chunks for i in range(a, b)] == list(range(n))


def check_full_epoch_coverage_validation_exclusion_and_resume():
    settings = worker.training_settings({"training": {"block_rows": 7, "blocks_per_buffer": 3, "batch_size": 4}})
    mask = np.ones(91, dtype=bool)
    validation = np.array([3, 12, 27, 60, 81])
    mask[validation] = False
    batches = []
    for group, blocks in worker.epoch_groups(len(mask), settings, epoch=2):
        rows, order = worker.buffer_rows(blocks, mask, settings, epoch=2, group=group)
        batches.extend(rows[order[a:b]].tolist() for a, b in worker.batch_slices(len(order), 4))
    rows = [row for batch in batches for row in batch]
    assert sorted(rows) == np.flatnonzero(mask).tolist()
    assert len(rows) == len(set(rows))
    reconstructed = []
    for group, blocks in worker.epoch_groups(len(mask), settings, epoch=2):
        ids, order = worker.buffer_rows(blocks, mask, settings, epoch=2, group=group)
        reconstructed.extend(ids[order[a:b]].tolist() for a, b in worker.batch_slices(len(order), 4))
    assert reconstructed[5:] == batches[5:]


def make_fixture(path):
    rng = np.random.default_rng(11)
    n, g = 120, 16
    x = np.log1p(rng.poisson(2., (n, g))).astype(np.float32)
    codes = np.repeat(np.arange(3, dtype=np.int16), n // 3)
    np.save(path / "model_input.npy", x)
    np.save(path / "batch_codes.npy", codes)
    (path / "batch_categories.json").write_text(json.dumps(["a", "b", "c"]))
    (path / "genes.tsv").write_text("gene_id\n" + "\n".join(f"g{i}" for i in range(g)) + "\n")
    np.save(path / "init_rows.npy", np.array([0, 1, 40, 41, 80, 81]))
    np.save(path / "validation_rows.npy", np.array([5, 45, 85, 86]))
    return {"name": "synthetic_CPU_only", "training": {
        "max_epochs": 2, "batch_size": 8, "n_latent": 4, "n_hidden": 12,
        "n_layers": 1, "dropout_rate": 0., "n_prior_components": 3,
        "block_rows": 10, "blocks_per_buffer": 4, "checkpoint_every_steps": 2,
        "validation_every_steps": 6, "log_every_steps": 1,
        "export_batch_size": 8, "export_checkpoint_batches": 4,
        "torch_threads": 1}}


def check_real_official_sysvi_training_save_export_and_exact_resume(tmp_path):
    config = make_fixture(tmp_path)
    # Interrupt immediately after an actual durable optimizer/RNG/cursor checkpoint.
    class Interrupted(Exception):
        pass
    def interrupt(stage, **detail):
        if stage == "training" and detail["step"] == 2:
            raise Interrupted
    try:
        worker.train(config, tmp_path, device="cpu", progress=interrupt)
    except Interrupted:
        pass
    else:
        raise AssertionError("Expected the deliberate checkpoint interruption")
    saved = __import__("torch").load(tmp_path / "last_training_state.pt", weights_only=False)
    assert saved["state"]["step"] == 2
    training = worker.train(config, tmp_path, device="cpu")
    assert training["complete_epochs"] == 2
    assert training["training_cell_presentations"] == 2 * 116
    assert training["all_training_cells_seen_once_per_epoch"]
    def interrupt_export(stage, **detail):
        if stage == "exporting" and detail["processed_cells"] == 32:
            raise Interrupted
    try:
        worker.export(config, tmp_path, device="cpu", progress=interrupt_export)
    except Interrupted:
        pass
    else:
        raise AssertionError("Expected the deliberate latent checkpoint interruption")
    latent = worker.export(config, tmp_path, device="cpu")
    assert latent["shape"] == [120, 4]
    assert all(record["exact_equal"] for record in latent["official_model_reload_checks"])
    assert np.isfinite(np.load(tmp_path / "embeddings.npy")).all()
    assert worker.train(config, tmp_path, device="cpu") == training
    assert worker.export(config, tmp_path, device="cpu") == latent
    # A crash after the final array rename but before its completion marker
    # must finish verification without destroying an already exported array.
    (tmp_path / "latent_manifest.json").unlink()
    recovered_latent = worker.export(config, tmp_path, device="cpu")
    assert recovered_latent["embeddings_sha256"] == latent["embeddings_sha256"]
    baseline = tmp_path / "uninterrupted"
    baseline.mkdir()
    baseline_config = make_fixture(baseline)
    uninterrupted = worker.train(baseline_config, baseline, device="cpu")
    torch = __import__("torch")
    expected = torch.load(baseline / "last_training_state.pt", weights_only=False)["model_state"]
    actual = torch.load(tmp_path / "last_training_state.pt", weights_only=False)["model_state"]
    assert expected.keys() == actual.keys()
    assert all(torch.equal(actual[key], expected[key]) for key in expected)
    assert uninterrupted["selected_step"] == training["selected_step"]
    assert uninterrupted["best_validation_loss"] == training["best_validation_loss"]
    inputs = worker.load_inputs(config, tmp_path)
    initialized = worker.initialize(config, tmp_path, inputs, worker.training_settings(config))
    before = torch.get_rng_state().clone()
    value1 = worker.validate(initialized, inputs[0], inputs[1], inputs[5], worker.training_settings(config), "cpu")
    assert torch.equal(torch.get_rng_state(), before)
    value2 = worker.validate(initialized, inputs[0], inputs[1], inputs[5], worker.training_settings(config), "cpu")
    assert torch.equal(torch.get_rng_state(), before)
    assert value1 == value2


class FullSysVITrainingTests(unittest.TestCase):
    def test_no_singleton_or_dropped_tail(self):
        check_no_singleton_or_dropped_tail()

    def test_full_epoch_coverage_validation_exclusion_and_resume(self):
        check_full_epoch_coverage_validation_exclusion_and_resume()

    def test_real_official_sysvi_training_save_export_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as path:
            check_real_official_sysvi_training_save_export_and_exact_resume(Path(path))


if __name__ == "__main__":
    unittest.main()
