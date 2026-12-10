"""Select and lease an explicitly requested physical GPU without touching others.

Availability checks do not import torch or initialize CUDA. A worker should set
CUDA_VISIBLE_DEVICES to the full requested GPU UUID before importing torch, then
verify_selected_gpu before creating model tensors. The selected physical device
is the worker's sole logical cuda:0; there is no CPU or alternate-GPU fallback.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime
import fcntl
import json
import math
from numbers import Integral
import os
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo


GPU_QUERY = ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"]
PROCESS_QUERY = ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                 "--format=csv,noheader"]
IDENTITY_QUERY = ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"]


def _selection(physical_index, expected_uuid):
    if isinstance(physical_index, bool) or not isinstance(physical_index, Integral) or physical_index < 0:
        raise ValueError("Physical GPU index must be a nonnegative integer")
    if (not isinstance(expected_uuid, str) or not expected_uuid.startswith("GPU-")
            or expected_uuid.strip() != expected_uuid or "," in expected_uuid
            or len(expected_uuid) <= 4):
        raise ValueError("Expected full physical GPU UUID is required")
    return int(physical_index), expected_uuid


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative finite number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a nonnegative finite number")
    return result


def _rows(command, runner=None):
    result = subprocess.check_output(command, text=True, timeout=10) if runner is None else runner(list(command))
    if hasattr(result, "stdout"):
        if getattr(result, "returncode", 0) != 0:
            raise RuntimeError("nvidia-smi query failed")
        result = result.stdout
    if not isinstance(result, str):
        raise ValueError("nvidia-smi must return text")
    return [row for row in csv.reader(result.splitlines()) if row and any(v.strip() for v in row)]


def _failure(physical_index, expected_uuid, reason, *, step=None, error=None):
    result = dict(available=False, physical_gpu=physical_index,
                  expected_uuid=expected_uuid, reason=reason, active_other_pids=[])
    if step is not None:
        result["failed_step"] = step
    if error is not None:
        result["error_type"] = type(error).__name__
    return result


def inspect_availability(physical_index, expected_uuid, *, max_memory_mib=256,
                         max_utilization=5, runner=None, own_pid=None):
    """Inspect only the selected GPU; query/identity failures fail closed.

    A busy GPU0 does not block an idle selected GPU1. The optional runner and
    own_pid allow CPU fixtures without nvidia-smi or CUDA initialization.
    """
    step = "validate_settings"
    try:
        physical_index, expected_uuid = _selection(physical_index, expected_uuid)
        maximum_memory = _number(max_memory_mib, "max_memory_mib")
        maximum_utilization = _number(max_utilization, "max_utilization")
        if maximum_utilization > 100:
            raise ValueError("GPU utilization cutoff must not exceed 100")
        own_pid = os.getpid() if own_pid is None else own_pid
        if isinstance(own_pid, bool) or not isinstance(own_pid, Integral) or own_pid <= 0:
            raise ValueError("Positive process ID required")
        step = "query_gpu"
        devices = {}
        for row in _rows(GPU_QUERY, runner):
            if len(row) != 4:
                raise ValueError("Expected GPU index, UUID, memory and utilization")
            index, uuid, memory, utilization = [s.strip() for s in row]
            if not index.isdecimal() or int(index) in devices or not uuid:
                raise ValueError("Invalid or duplicate GPU index/UUID")
            devices[int(index)] = (uuid, memory, utilization)
        if physical_index not in devices:
            return _failure(physical_index, expected_uuid, "selected_physical_gpu_missing", step=step)
        uuid, memory, utilization = devices[physical_index]
        if uuid != expected_uuid:
            result = _failure(physical_index, expected_uuid, "selected_physical_gpu_identity_changed", step=step)
            result["observed_uuid"] = uuid
            return result
        memory = _number(memory, "memory.used")
        utilization = _number(utilization, "utilization.gpu")
        if utilization > 100:
            raise ValueError("Invalid GPU utilization")
        step = "query_compute_processes"
        processes = set()
        for row in _rows(PROCESS_QUERY, runner):
            if len(row) != 2:
                raise ValueError("Expected PID and physical GPU UUID")
            pid, process_uuid = [s.strip() for s in row]
            if not pid.isdecimal() or int(pid) <= 0 or not process_uuid:
                raise ValueError("Invalid compute process record")
            if process_uuid == expected_uuid and int(pid) != int(own_pid):
                processes.add(int(pid))
        reasons = []
        if processes:
            reasons.append("other_compute_processes")
        if memory > maximum_memory:
            reasons.append("memory_above_threshold")
        if utilization > maximum_utilization:
            reasons.append("utilization_above_threshold")
        return dict(available=not reasons, physical_gpu=physical_index,
            expected_uuid=expected_uuid, observed_uuid=uuid, memory_mib=memory,
            utilization_percent=utilization, max_memory_mib=maximum_memory,
            max_utilization_percent=maximum_utilization,
            active_other_pids=sorted(processes), busy_reasons=reasons,
            reason=reasons[0] if reasons else "idle")
    except Exception as error:
        return _failure(physical_index, expected_uuid, "gpu_query_failed", step=step, error=error)


class SelectedGPULease:
    """A held per-physical-GPU advisory lock; close is deliberately idempotent."""

    def __init__(self, stream, path, physical_gpu, expected_uuid, availability):
        self._stream = stream
        self.path = Path(path)
        self.physical_gpu = physical_gpu
        self.expected_uuid = expected_uuid
        self.availability = availability

    def fileno(self):
        if self._stream.closed:
            raise ValueError("Selected GPU lease is already released")
        return self._stream.fileno()

    @property
    def released(self):
        return self._stream.closed

    def release(self):
        # Closing the final duplicate FD releases flock. Do not LOCK_UN: a child
        # inheriting this same open-file description may still hold the lease.
        if not self._stream.closed:
            self._stream.close()


@contextmanager
def acquire_selected_gpu(root, physical_index, expected_uuid, progress,
        poll_seconds=15, confirm_seconds=2, *, max_memory_mib=256,
        max_utilization=5, runner=None, probe=None, sleep_fn=None,
        owner="v4_graph_comparison"):
    """Yield a lease after two clean snapshots of the requested physical GPU.

    Waits never stop another process or initialize CUDA. Use ``with`` so errors
    in model preparation/training release the lease. Probe/sleep injections are
    solely for CPU tests. Every sleep is bounded by 30 seconds.
    """
    physical_index, expected_uuid = _selection(physical_index, expected_uuid)
    polling = _number(poll_seconds, "poll_seconds")
    confirmation = _number(confirm_seconds, "confirm_seconds")
    if not 0 < polling <= 30 or confirmation > 30:
        raise ValueError("Polling must be >0 and <=30 seconds; confirmation <=30")
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError("A nonempty GPU lease owner is required")
    sleeping = time.sleep if sleep_fn is None else sleep_fn
    if probe is None:
        probe = lambda: inspect_availability(physical_index, expected_uuid,
            max_memory_mib=max_memory_mib, max_utilization=max_utilization, runner=runner)
    path = Path(root).resolve() / "reports" / f"physical_gpu{physical_index}_execution.lock"
    path.parent.mkdir(parents=True, exist_ok=True)

    def snapshot():
        try:
            result = probe()
            if not isinstance(result, dict) or not isinstance(result.get("available"), bool):
                raise ValueError("Invalid selected GPU availability record")
            if (result.get("physical_gpu") != physical_index
                    or result.get("expected_uuid") != expected_uuid):
                raise ValueError("Availability record belongs to another GPU")
            if result["available"] and result.get("observed_uuid") != expected_uuid:
                raise ValueError("Unverified selected GPU identity")
            return result
        except Exception as error:
            return _failure(physical_index, expected_uuid, "gpu_probe_failed", error=error)

    lease = None
    while lease is None:
        before = snapshot()
        if not before["available"]:
            progress(f"waiting_physical_gpu{physical_index}_idle", **before)
            sleeping(polling)
            continue
        stream = path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            progress(f"waiting_physical_gpu{physical_index}_lease", **before)
            sleeping(polling)
            continue
        except BaseException:
            stream.close()
            raise
        candidate = SelectedGPULease(stream, path, physical_index, expected_uuid, before)
        try:
            stream.seek(0); stream.truncate()
            json.dump(dict(owner=owner, pid=os.getpid(), physical_gpu=physical_index,
                expected_uuid=expected_uuid,
                acquired_KST=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")), stream)
            stream.write("\n"); stream.flush()
            sleeping(confirmation)
            after = snapshot()
            if after["available"]:
                candidate.availability = after
                progress(f"physical_gpu{physical_index}_ready", **after)
                lease = candidate
            else:
                progress(f"physical_gpu{physical_index}_busy_after_lease", **after)
        except BaseException:
            candidate.release()
            raise
        if lease is None:
            candidate.release()
            sleeping(polling)
    try:
        yield lease
    finally:
        lease.release()


def verify_selected_gpu(physical_index, expected_uuid, torch_module=None, *, runner=None):
    """Verify physical identity and sole logical cuda:0; never silently fall back.

    Full UUID CUDA_VISIBLE_DEVICES is preferred because it avoids CUDA index
    ordering ambiguity. Exact numeric selection is also accepted for existing
    launchers. This verifier is for a worker that already holds its GPU lease.
    """
    physical_index, expected_uuid = _selection(physical_index, expected_uuid)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in (str(physical_index), expected_uuid):
        raise ValueError("CUDA_VISIBLE_DEVICES must select exactly the requested physical GPU")
    devices = {}
    for row in _rows(IDENTITY_QUERY, runner):
        if len(row) != 2:
            raise ValueError("Expected GPU index and UUID identity records")
        index, uuid = [s.strip() for s in row]
        if not index.isdecimal() or int(index) in devices or not uuid:
            raise ValueError("Invalid physical GPU identity query")
        devices[int(index)] = uuid
    if devices.get(physical_index) != expected_uuid:
        raise RuntimeError("Requested physical GPU UUID is missing or changed")
    if torch_module is None:
        import torch as torch_module
    cuda = torch_module.cuda
    if not cuda.is_available():
        raise RuntimeError("Requested GPU CUDA unavailable; CPU fallback disabled")
    if cuda.device_count() != 1:
        raise RuntimeError("The worker must see exactly one logical CUDA device")
    if cuda.current_device() != 0:
        raise RuntimeError("The selected physical GPU must map to logical cuda:0")
    properties = cuda.get_device_properties(0) if hasattr(cuda, "get_device_properties") else None
    runtime_uuid = getattr(properties, "uuid", None)
    if runtime_uuid is not None:
        if isinstance(runtime_uuid, bytes):
            runtime_uuid = runtime_uuid.decode()
        if str(runtime_uuid) not in (expected_uuid, expected_uuid.removeprefix("GPU-")):
            raise RuntimeError("CUDA runtime GPU UUID differs from the selected physical GPU")
    return dict(physical_gpu=physical_index, logical_device="cuda:0", uuid=expected_uuid,
                name=cuda.get_device_name(0), cuda_visible_devices=visible,
                runtime_uuid_verified=runtime_uuid is not None)


__all__ = ["inspect_availability", "acquire_selected_gpu", "verify_selected_gpu", "SelectedGPULease"]
