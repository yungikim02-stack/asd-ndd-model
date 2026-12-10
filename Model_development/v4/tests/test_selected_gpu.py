"""CPU-only tests for explicit GPU selection and separate physical leases."""
from pathlib import Path
import importlib.util
import json
import os
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "src/disease_text_views/selected_gpu.py"
SPEC = importlib.util.spec_from_file_location("selected_gpu_for_tests", SOURCE)
gpu = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gpu)

GPU0 = "GPU-00000000-0000-4000-8000-000000000001"
GPU1 = "GPU-00000000-0000-4000-8000-000000000002"


class Runner:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, command):
        self.calls.append(command)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def query(memory1=15, utilization1=0, uuid1=GPU1):
    return f"0, {GPU0}, 23000, 99\n1, {uuid1}, {memory1}, {utilization1}\n"


def identity():
    return f"0, {GPU0}\n1, {GPU1}\n"


def idle():
    return dict(available=True, physical_gpu=1, expected_uuid=GPU1,
                observed_uuid=GPU1, reason="idle", active_other_pids=[])


def busy():
    return dict(available=False, physical_gpu=1, expected_uuid=GPU1,
                observed_uuid=GPU1, reason="other_compute_processes", active_other_pids=[999])


class Probe:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeCuda:
    def __init__(self, *, available=True, devices=1, current=0, uuid=None):
        self.available, self.devices, self.current, self.uuid = available, devices, current, uuid
        self.calls = []

    def is_available(self):
        self.calls.append("is_available"); return self.available

    def device_count(self):
        self.calls.append("device_count"); return self.devices

    def current_device(self):
        self.calls.append("current_device"); return self.current

    def get_device_properties(self, index):
        self.calls.append(("properties", index)); return SimpleNamespace(uuid=self.uuid)

    def get_device_name(self, index):
        self.calls.append(("name", index)); return "RTX 3090 fixture"


class AvailabilityTests(unittest.TestCase):
    def test_busy_other_gpu_is_ignored(self):
        runner = Runner(query(), f"777, {GPU0}\n")
        result = gpu.inspect_availability(1, GPU1, runner=runner, own_pid=5)
        self.assertTrue(result["available"])
        self.assertEqual(result["physical_gpu"], 1)
        self.assertEqual(result["active_other_pids"], [])
        self.assertEqual(runner.calls, [gpu.GPU_QUERY, gpu.PROCESS_QUERY])

    def test_selected_process_blocks_even_when_device_is_inactive(self):
        result = gpu.inspect_availability(1, GPU1,
            runner=Runner(query(), f"888, {GPU1}\n"), own_pid=5)
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "other_compute_processes")
        self.assertEqual(result["active_other_pids"], [888])

    def test_own_pid_is_ignored_but_memory_and_utilization_still_guard(self):
        for memory, utilization, expected in ((256, 5, True), (257, 0, False), (15, 6, False)):
            result = gpu.inspect_availability(1, GPU1, runner=Runner(
                query(memory, utilization), f"5, {GPU1}\n"), own_pid=5)
            self.assertEqual(result["available"], expected)

    def test_changed_uuid_or_missing_device_is_never_available(self):
        changed = gpu.inspect_availability(1, GPU1, runner=Runner(query(uuid1=GPU0)))
        self.assertFalse(changed["available"])
        self.assertEqual(changed["reason"], "selected_physical_gpu_identity_changed")
        missing = gpu.inspect_availability(1, GPU1, runner=Runner(f"0, {GPU0}, 15, 0\n"))
        self.assertFalse(missing["available"])
        self.assertEqual(missing["reason"], "selected_physical_gpu_missing")

    def test_query_errors_and_malformed_processes_fail_closed(self):
        for responses in ((RuntimeError("private output"),),
                          (query(), "[N/A], not-known\n"),
                          (query(), RuntimeError("private output"))):
            result = gpu.inspect_availability(1, GPU1, runner=Runner(*responses))
            self.assertFalse(result["available"])
            self.assertNotIn("private output", str(result))

    def test_bad_other_gpu_metric_does_not_override_good_selected_device(self):
        raw = f"0, {GPU0}, [N/A], [N/A]\n1, {GPU1}, 15, 0\n"
        self.assertTrue(gpu.inspect_availability(1, GPU1, runner=Runner(raw, ""))["available"])

    def test_invalid_settings_are_not_available(self):
        for index, uuid, options in ((True, GPU1, {}), (-1, GPU1, {}),
                (1, "", {}), (1, GPU1, {"max_utilization": 101}),
                (1, GPU1, {"max_memory_mib": float("nan")})):
            self.assertFalse(gpu.inspect_availability(index, uuid, runner=Runner(), **options)["available"])


class LeaseTests(unittest.TestCase):
    def test_busy_device_waits_then_acquires_gpu1_lock_only(self):
        with tempfile.TemporaryDirectory() as temp:
            events, sleeps = [], []
            probe = Probe(busy(), idle(), idle())
            with gpu.acquire_selected_gpu(temp, 1, GPU1,
                    lambda stage, **details: events.append(stage), probe=probe,
                    sleep_fn=sleeps.append) as lease:
                self.assertFalse(lease.released)
                self.assertEqual(lease.physical_gpu, 1)
                self.assertEqual(lease.availability["observed_uuid"], GPU1)
                self.assertTrue(lease.fileno() >= 0)
                self.assertEqual(lease.path.name, "physical_gpu1_execution.lock")
                audit = json.loads(lease.path.read_text())
                self.assertEqual(audit["physical_gpu"], 1)
                self.assertEqual(audit["expected_uuid"], GPU1)
                self.assertFalse((Path(temp)/"reports/physical_gpu0_execution.lock").exists())
            self.assertTrue(lease.released)
            self.assertEqual(sleeps, [15, 2])
            self.assertEqual(probe.calls, 3)
            self.assertEqual(events, ["waiting_physical_gpu1_idle", "physical_gpu1_ready"])

    def test_occupancy_after_lock_releases_and_rechecks(self):
        with tempfile.TemporaryDirectory() as temp:
            sleeps, events = [], []
            probe = Probe(idle(), busy(), idle(), idle())
            with gpu.acquire_selected_gpu(temp, 1, GPU1,
                    lambda stage, **details: events.append(stage), probe=probe,
                    sleep_fn=sleeps.append) as lease:
                self.assertFalse(lease.released)
            self.assertEqual(sleeps, [2, 15, 2])
            self.assertEqual(events, ["physical_gpu1_busy_after_lease", "physical_gpu1_ready"])

    def test_contention_and_exception_release_real_flock(self):
        with tempfile.TemporaryDirectory() as temp:
            with gpu.acquire_selected_gpu(temp, 1, GPU1, lambda *a, **k: None,
                    probe=idle, sleep_fn=lambda _: None) as outer:
                def interrupt(_):
                    raise KeyboardInterrupt()
                events = []
                with self.assertRaises(KeyboardInterrupt):
                    with gpu.acquire_selected_gpu(temp, 1, GPU1,
                            lambda stage, **details: events.append(stage),
                            probe=idle, sleep_fn=interrupt):
                        self.fail("contending lease was acquired")
                self.assertEqual(events, ["waiting_physical_gpu1_lease"])
                self.assertFalse(outer.released)
            with self.assertRaisesRegex(RuntimeError, "training fixture failed"):
                with gpu.acquire_selected_gpu(temp, 1, GPU1, lambda *a, **k: None,
                        probe=idle, sleep_fn=lambda _: None) as failed:
                    raise RuntimeError("training fixture failed")
            self.assertTrue(failed.released)
            with gpu.acquire_selected_gpu(temp, 1, GPU1, lambda *a, **k: None,
                    probe=idle, sleep_fn=lambda _: None) as recovered:
                self.assertFalse(recovered.released)

    def test_interrupted_confirmation_releases_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            def interrupt(_):
                raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                with gpu.acquire_selected_gpu(temp, 1, GPU1, lambda *a, **k: None,
                        probe=idle, sleep_fn=interrupt):
                    self.fail("confirmation was interrupted")
            with gpu.acquire_selected_gpu(temp, 1, GPU1, lambda *a, **k: None,
                    probe=idle, sleep_fn=lambda _: None) as lease:
                self.assertFalse(lease.released)

    def test_wrong_probe_identity_waits_without_creating_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            wrong = dict(idle(), physical_gpu=0, observed_uuid=GPU0)
            def interrupt(_):
                raise KeyboardInterrupt()
            events = []
            with self.assertRaises(KeyboardInterrupt):
                with gpu.acquire_selected_gpu(temp, 1, GPU1,
                        lambda stage, **details: events.append(details),
                        probe=lambda: wrong, sleep_fn=interrupt):
                    self.fail("wrong physical GPU was acquired")
            self.assertEqual(events[0]["reason"], "gpu_probe_failed")
            self.assertFalse((Path(temp)/"reports/physical_gpu1_execution.lock").exists())


class VerificationTests(unittest.TestCase):
    def test_full_uuid_maps_selected_physical_gpu_to_only_cuda0(self):
        cuda = FakeCuda(uuid=GPU1)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": GPU1}):
            result = gpu.verify_selected_gpu(1, GPU1, SimpleNamespace(cuda=cuda), runner=Runner(identity()))
        self.assertEqual(result["physical_gpu"], 1)
        self.assertEqual(result["logical_device"], "cuda:0")
        self.assertEqual(result["uuid"], GPU1)
        self.assertTrue(result["runtime_uuid_verified"])

    def test_wrong_or_multi_gpu_visibility_rejected_before_cuda_setup(self):
        for visible in ("0", "0,1", "1,0", "", GPU0):
            cuda = FakeCuda()
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible}):
                with self.assertRaises(ValueError):
                    gpu.verify_selected_gpu(1, GPU1, SimpleNamespace(cuda=cuda), runner=Runner())
            self.assertEqual(cuda.calls, [])

    def test_physical_uuid_change_rejected_before_cuda_setup(self):
        cuda = FakeCuda()
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": GPU1}):
            with self.assertRaises(RuntimeError):
                gpu.verify_selected_gpu(1, GPU1, SimpleNamespace(cuda=cuda),
                    runner=Runner(f"0, {GPU0}\n1, GPU-wrong\n"))
        self.assertEqual(cuda.calls, [])

    def test_no_cpu_or_additional_device_fallback(self):
        for cuda in (FakeCuda(available=False), FakeCuda(devices=2), FakeCuda(current=1), FakeCuda(uuid=GPU0)):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": GPU1}):
                with self.assertRaises(RuntimeError):
                    gpu.verify_selected_gpu(1, GPU1, SimpleNamespace(cuda=cuda), runner=Runner(identity()))

    def test_exact_numeric_selection_is_supported_for_existing_launchers(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            result = gpu.verify_selected_gpu(1, GPU1, SimpleNamespace(cuda=FakeCuda()), runner=Runner(identity()))
        self.assertEqual(result["cuda_visible_devices"], "1")
        self.assertFalse(result["runtime_uuid_verified"])


if __name__ == "__main__":
    unittest.main()
