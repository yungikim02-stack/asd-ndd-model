"""CPU-only regression tests for external GPU occupancy and queue recovery."""
from pathlib import Path
import importlib.util
import subprocess
import sys
import unittest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Load the standalone helper rather than the package's legacy __init__, which
# eagerly imports model code. The queue itself must work before torch setup.
SPEC = importlib.util.spec_from_file_location("v4_gpu0_queue", SRC / "disease_text_views/gpu0_queue.py")
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


class Runner:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, command):
        self.calls.append(command)
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class Lease:
    def __init__(self):
        self.released = False

    def release(self):
        self.released = True


class Leases:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def try_acquire(self, owner):
        self.calls.append(owner)
        return self.answers.pop(0)


class Snapshots:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        result = self.answers.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


IDLE = {"available": True, "reason": "idle", "active_other_pids": []}
BUSY = {"available": False, "reason": "other_compute_processes",
        "active_other_pids": [2774450]}


class SnapshotTests(unittest.TestCase):
    def gpu(self, memory=38, utilization=0, uuid=queue.GPU0_UUID):
        return f"0, {uuid}, {memory}, {utilization}\n1, GPU-another, 18, 0\n"

    def test_clean_device_and_other_gpu_process(self):
        runner = Runner(self.gpu(), "99, GPU-another\n")
        result = queue.snapshot(runner=runner, own_pid=5)
        self.assertTrue(result["available"])
        self.assertEqual(result["observed_uuid"], queue.GPU0_UUID)
        self.assertEqual(result["active_other_pids"], [])
        self.assertEqual(runner.calls, [queue.GPU_QUERY, queue.PROCESS_QUERY])

    def test_occupied_process_blocks_even_when_utilization_is_zero(self):
        result = queue.snapshot(runner=Runner(self.gpu(100, 0),
            f"2774450, {queue.GPU0_UUID}\n"), own_pid=5)
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "other_compute_processes")
        self.assertEqual(result["active_other_pids"], [2774450])

    def test_own_pid_ignored_but_total_memory_guard_remains(self):
        processes = f"5, {queue.GPU0_UUID}\n"
        self.assertTrue(queue.snapshot(Runner(self.gpu(), processes), own_pid=5)["available"])
        result = queue.snapshot(Runner(self.gpu(1400), processes), own_pid=5)
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "memory_above_threshold")

    def test_usage_thresholds_are_inclusive(self):
        self.assertTrue(queue.snapshot(Runner(self.gpu(256, 5), ""))["available"])
        self.assertFalse(queue.snapshot(Runner(self.gpu(256.1, 5), ""))["available"])
        self.assertFalse(queue.snapshot(Runner(self.gpu(256, 5.1), ""))["available"])

    def test_bad_missing_duplicate_or_changed_gpu_records_fail_closed(self):
        variants = ["", "1, GPU-another, 38, 0\n", self.gpu(uuid="GPU-wrong"),
                    "0, gpu, 38\n", self.gpu() + self.gpu(),
                    self.gpu(memory="[N/A]"), self.gpu(utilization=101),
                    self.gpu(memory=-1)]
        for raw in variants:
            with self.subTest(raw=raw):
                self.assertFalse(queue.snapshot(Runner(raw, ""))["available"])

    def test_bad_process_records_fail_closed(self):
        for raw in ("[N/A], GPU-whatever\n", "0, GPU-whatever\n", "42\n", "42,\n"):
            with self.subTest(raw=raw):
                self.assertFalse(queue.snapshot(Runner(self.gpu(), raw))["available"])

    def test_query_errors_fail_closed_without_copying_arbitrary_output(self):
        for responses in ((FileNotFoundError("private command"),),
                          (self.gpu(), RuntimeError("private command"))):
            with self.subTest(responses=responses):
                result = queue.snapshot(Runner(*responses))
                self.assertFalse(result["available"])
                self.assertIn("error_type", result)
                self.assertNotIn("private command", str(result))

    def test_invalid_settings_fail_closed(self):
        for kwargs in ({"max_memory_mib": -1}, {"max_utilization": 101},
                       {"own_pid": 0}, {"own_pid": True}):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(queue.snapshot(Runner(), **kwargs)["available"])

    def test_completed_process_runner_supported_and_failure_is_closed(self):
        good = subprocess.CompletedProcess(queue.GPU_QUERY, 0, stdout=self.gpu())
        self.assertTrue(queue.snapshot(Runner(good, ""))["available"])
        bad = subprocess.CompletedProcess(queue.GPU_QUERY, 1, stdout=self.gpu())
        self.assertFalse(queue.snapshot(Runner(bad))["available"])


class QueueTests(unittest.TestCase):
    def test_busy_gpu_waits_without_acquiring_until_two_clean_snapshots(self):
        lease = Lease(); module = Leases(lease); probe = Snapshots(BUSY, IDLE, IDLE)
        sleeps = []; events = []
        result = queue.wait_for_gpu0(module, lambda stage, **r: events.append((stage, r)),
            probe=probe, sleep_fn=sleeps.append)
        self.assertIs(result, lease)
        self.assertFalse(lease.released)
        self.assertEqual(len(module.calls), 1)
        self.assertEqual(probe.calls, 3)
        self.assertEqual(sleeps, [30, 5])
        self.assertEqual(events[0][0], "waiting_physical_gpu0_idle")
        self.assertEqual(events[-1][0], "physical_gpu0_ready")

    def test_busy_lease_waits_without_confirming_unheld_device(self):
        lease = Lease(); module = Leases(None, lease); probe = Snapshots(IDLE, IDLE, IDLE)
        sleeps = []; events = []
        result = queue.wait_for_gpu0(module, lambda stage, **r: events.append(stage),
            probe=probe, sleep_fn=sleeps.append)
        self.assertIs(result, lease)
        self.assertEqual(events, ["waiting_physical_gpu0_lease", "physical_gpu0_ready"])
        self.assertEqual(sleeps, [30, 5])

    def test_device_occupied_after_lease_releases_then_retries(self):
        first = Lease(); second = Lease(); module = Leases(first, second)
        probe = Snapshots(IDLE, BUSY, IDLE, IDLE); sleeps = []; events = []
        result = queue.wait_for_gpu0(module, lambda stage, **r: events.append(stage),
            probe=probe, sleep_fn=sleeps.append)
        self.assertIs(result, second)
        self.assertTrue(first.released)
        self.assertFalse(second.released)
        self.assertEqual(sleeps, [5, 30, 5])
        self.assertIn("physical_gpu0_busy_after_lease", events)

    def test_transient_probe_failure_does_not_allow_acquisition(self):
        lease = Lease(); module = Leases(lease)
        probe = Snapshots(RuntimeError("nvidia temporarily unavailable"), IDLE, IDLE)
        sleeps = []; events = []
        self.assertIs(queue.wait_for_gpu0(module,
            lambda stage, **r: events.append((stage, r)), probe=probe,
            sleep_fn=sleeps.append), lease)
        self.assertEqual(events[0][1]["reason"], "gpu_probe_failed")
        self.assertEqual(sleeps, [30, 5])

    def test_invalid_probe_record_does_not_allow_acquisition(self):
        lease = Lease(); module = Leases(lease); events = []
        probe = Snapshots({"available": "yes"}, IDLE, IDLE)
        queue.wait_for_gpu0(module, lambda stage, **r: events.append(r),
            probe=probe, sleep_fn=lambda seconds: None)
        self.assertEqual(events[0]["reason"], "gpu_probe_failed")

    def test_confirmation_interruption_releases_lease(self):
        lease = Lease(); module = Leases(lease)
        def interrupt(seconds):
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            queue.wait_for_gpu0(module, lambda *a, **k: None,
                probe=Snapshots(IDLE), sleep_fn=interrupt)
        self.assertTrue(lease.released)

    def test_progress_failure_after_acquisition_releases_lease(self):
        lease = Lease(); module = Leases(lease)
        def bad_progress(*args, **kwargs):
            raise RuntimeError("progress file write failed")
        with self.assertRaisesRegex(RuntimeError, "progress file"):
            queue.wait_for_gpu0(module, bad_progress, probe=Snapshots(IDLE, IDLE),
                sleep_fn=lambda seconds: None)
        self.assertTrue(lease.released)

    def test_long_blocking_sleep_settings_are_rejected(self):
        for kwargs in ({"poll_seconds": 31}, {"poll_seconds": 0},
                       {"confirm_seconds": 31}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                queue.wait_for_gpu0(Leases(), lambda *a, **k: None, **kwargs)

    def test_helper_can_be_imported_without_cuda_or_torch(self):
        path = str(SRC / "disease_text_views/gpu0_queue.py")
        code = ("import sys,importlib.util;"
                "spec=importlib.util.spec_from_file_location('queue_helper'," + repr(path) + ");"
                "helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper);"
                "assert 'torch' not in sys.modules")
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
