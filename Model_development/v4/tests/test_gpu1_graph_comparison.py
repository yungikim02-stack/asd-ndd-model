"""CPU fixtures for the fixed six-run GPU1 experiment boundary and launcher."""
from copy import deepcopy
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from disease_text_views import gpu1_graph_comparison as run
from disease_text_views import edge_screen, selected_gpu


def settings():
    return json.loads((ROOT / f"configs/{run.NAME}.json").read_text())


class SettingsTests(unittest.TestCase):
    def test_real_config_accepts_only_six_fresh_runs_on_gpu1(self):
        config = settings()
        run.validate_settings(config)
        self.assertEqual(len(config["arms"])*len(config["seeds"]), 6)
        self.assertEqual(config["physical_gpu"], 1)
        self.assertEqual(config["physical_gpu_uuid"], run.GPU_UUID)

    def test_changed_device_budget_or_old_output_paths_are_rejected(self):
        for changes in (
            {"physical_gpu":0}, {"physical_gpu_uuid":"GPU-wrong"},
            {"arms":["R0","R2","R3"]}, {"seeds":[20261126]},
            {"expected_runs":15}, {"gg_budget":99567}, {"E2_updates":3000},
            {"node_text_condition":"all"}, {"automatic_followup_experiments":True},
            {"output":"results/edge_screen_20261202"},
            {"report":"reports/disease_text_views_20261202"},
            {"logs":"logs/edge_screen_20261202"},
        ):
            with self.subTest(changes=changes):
                config = settings(); config.update(changes)
                with self.assertRaises(ValueError):run.validate_settings(config)


class ProgressTests(unittest.TestCase):
    def test_physical_device_budget_and_eta_stay_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            progress = run.Progress(temp)
            progress.completed_runs = 2
            progress.run_times = [50.,70.]
            with patch("builtins.print"):
                progress("E2_training", arm="R2", seed=20261126, elapsed_seconds=8.)
            record = json.loads((Path(temp)/"status.json").read_text())
            self.assertEqual(record["physical_gpu"],1)
            self.assertEqual(record["gpu_uuid"],run.GPU_UUID)
            self.assertEqual(record["logical_device"],"cuda:0")
            self.assertEqual(record["total_runs"],6)
            self.assertEqual(record["completed_runs"],2)
            self.assertEqual(record["training_elapsed_seconds"],8.)
            self.assertEqual(record["estimated_remaining_seconds"],240)
            self.assertIn("ETA_KST",record)


class LaunchTests(unittest.TestCase):
    def test_detached_worker_receives_gpu1_uuid_and_new_output_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"v4";root.mkdir()
            config = root/"configuration.json";config.write_text(json.dumps(settings()))
            child = SimpleNamespace(pid=918273)
            with patch.object(run.subprocess,"Popen",return_value=child) as popen,patch("builtins.print"):
                self.assertEqual(run.main(["--root",str(root),"--config",str(config),"--detach"]),0)
            argv = popen.call_args.args[0]
            kwargs = popen.call_args.kwargs
            self.assertIn("02_03_run_gpu1_graph_comparison.py",argv[2])
            self.assertIn("--worker",argv)
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"],run.GPU_UUID)
            self.assertEqual(kwargs["env"]["CUDA_DEVICE_ORDER"],"PCI_BUS_ID")
            self.assertTrue(kwargs["start_new_session"])
            launch = json.loads((root/"reports"/run.NAME/"launch.json").read_text())
            self.assertEqual(launch["physical_gpu"],1)
            self.assertEqual(launch["expected_runs"],6)
            self.assertTrue(launch["survives_disconnect"])
            self.assertFalse((root/"results/edge_screen_20261202").exists())


class ExecutionTests(unittest.TestCase):
    def fake_dependencies(self, initialized=False):
        return {"torch":SimpleNamespace(set_num_threads=Mock(),
                    cuda=SimpleNamespace(is_initialized=Mock(return_value=initialized))),
                "training":SimpleNamespace(require_gpu0=Mock(side_effect=AssertionError("old GPU0 guard called")))}

    def test_cpu_preflight_does_not_acquire_or_initialize_gpu(self):
        with tempfile.TemporaryDirectory() as temp:
            deps = self.fake_dependencies()
            with patch.object(run.shared,"dependencies",return_value=deps), \
                    patch.object(run,"prepare",return_value={}), \
                    patch.object(selected_gpu,"acquire_selected_gpu") as acquire, \
                    patch.object(run,"run_grid") as grid,patch("builtins.print"):
                self.assertEqual(run.execute(temp,settings(),prepare_only=True),0)
            acquire.assert_not_called();grid.assert_not_called()
            deps["training"].require_gpu0.assert_not_called()

    def test_gpu1_context_is_verified_before_training_and_old_guard_unused(self):
        with tempfile.TemporaryDirectory() as temp:
            deps = self.fake_dependencies()
            prepared = {"fixture":"read-only inputs"}
            events = []
            @contextmanager
            def acquire(root,index,uuid,progress,**kwargs):
                self.assertEqual(index,1);self.assertEqual(uuid,run.GPU_UUID)
                self.assertFalse(deps["torch"].cuda.is_initialized())
                events.append("lease_enter")
                try:yield SimpleNamespace()
                finally:events.append("lease_exit")
            def verify(index,uuid,torch_module):
                self.assertEqual(index,1);self.assertEqual(uuid,run.GPU_UUID)
                self.assertIs(torch_module,deps["torch"])
                events.append("verify")
                return {"physical_gpu":1,"uuid":uuid,"logical_device":"cuda:0"}
            def fit(*args):events.append("train")
            def evaluate(*args,**kwargs):
                events.append("report")
                return {"complete":True,"completed_runs":6,"physical_gpu":1}
            fake_report = SimpleNamespace(evaluate=evaluate)
            with patch.object(run.shared,"dependencies",return_value=deps), \
                    patch.object(run,"prepare",return_value=prepared), \
                    patch.object(selected_gpu,"acquire_selected_gpu",side_effect=acquire), \
                    patch.object(selected_gpu,"verify_selected_gpu",side_effect=verify), \
                    patch.object(edge_screen,"recheck_queued_sources") as recheck, \
                    patch.object(run,"run_grid",side_effect=fit), \
                    patch.dict(sys.modules,{"disease_text_views.gpu1_graph_report":fake_report}), \
                    patch("builtins.print"):
                self.assertEqual(run.execute(temp,settings()),0)
            recheck.assert_called_once_with(prepared)
            deps["training"].require_gpu0.assert_not_called()
            self.assertEqual(events,["lease_enter","verify","train","lease_exit","report"])

    def test_accidental_cuda_preparation_fails_before_device_lease(self):
        with tempfile.TemporaryDirectory() as temp:
            deps = self.fake_dependencies(initialized=True)
            with patch.object(run.shared,"dependencies",return_value=deps), \
                    patch.object(run,"prepare",return_value={}), \
                    patch.object(selected_gpu,"acquire_selected_gpu") as acquire:
                with self.assertRaisesRegex(RuntimeError,"CPU preparation"):
                    run.execute(temp,settings())
            acquire.assert_not_called()


if __name__ == "__main__":unittest.main()
