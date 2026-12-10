"""Wait for an idle physical GPU0 without initializing CUDA or stopping jobs.

The shared advisory lease coordinates this project's workers. Independently
checking nvidia-smi prevents overlap with jobs that do not use that lease.
Query errors are a reason to keep waiting, never permission to start training.
"""
from __future__ import annotations

import csv
import math
import os
import subprocess
import time


GPU0_UUID = "GPU-00000000-0000-4000-8000-000000000001"
GPU_QUERY = ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"]
PROCESS_QUERY = ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                 "--format=csv,noheader"]


def _failure(reason, *, step=None, error=None):
    result = {"available": False, "physical_gpu": 0,
              "expected_uuid": GPU0_UUID, "reason": reason,
              "active_other_pids": []}
    if step is not None:
        result["failed_step"] = step
    if error is not None:
        # Do not copy another process's command line or arbitrary raw output
        # into the user's execution log.
        result["error_type"] = type(error).__name__
    return result


def _nonnegative_number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _query(command, runner):
    if runner is None:
        output = subprocess.check_output(command, text=True, timeout=10)
    else:
        output = runner(list(command))
        if hasattr(output, "stdout"):
            if getattr(output, "returncode", 0) != 0:
                raise RuntimeError("nvidia-smi failed")
            output = output.stdout
    if not isinstance(output, str):
        raise ValueError("nvidia-smi output must be text")
    return [row for row in csv.reader(output.splitlines())
            if row and any(field.strip() for field in row)]


def snapshot(runner=None, own_pid=None, *, max_memory_mib=256,
             max_utilization=5):
    """Return physical GPU0 availability, failing closed on every query error.

    ``runner`` is an optional command-to-stdout callable for CPU-only tests.
    A worker's own PID can be ignored in the compute list, but the total-memory
    and utilization guards still apply. Workers call this before CUDA setup.
    """
    step = "validate_settings"
    try:
        maximum_memory = _nonnegative_number(max_memory_mib, "max_memory_mib")
        maximum_utilization = _nonnegative_number(max_utilization, "max_utilization")
        if maximum_utilization > 100:
            raise ValueError("max_utilization must not exceed 100")
        own_pid = os.getpid() if own_pid is None else own_pid
        if isinstance(own_pid, bool) or not isinstance(own_pid, int) or own_pid <= 0:
            raise ValueError("own_pid must be a positive integer")

        step = "query_gpu"
        rows = _query(GPU_QUERY, runner)
        if not rows:
            return _failure("gpu_query_empty", step=step)
        devices = {}
        for row in rows:
            if len(row) != 4:
                raise ValueError("GPU query must contain exactly four fields")
            index_text, uuid, memory_text, utilization_text = [s.strip() for s in row]
            if not index_text.isdecimal():
                raise ValueError("Invalid physical GPU index")
            index = int(index_text)
            if index in devices or not uuid:
                raise ValueError("Duplicate physical GPU index or empty UUID")
            memory = _nonnegative_number(memory_text, "memory.used")
            utilization = _nonnegative_number(utilization_text, "utilization.gpu")
            if utilization > 100:
                raise ValueError("Invalid GPU utilization")
            devices[index] = (uuid, memory, utilization)
        if 0 not in devices:
            return _failure("physical_gpu0_missing", step=step)
        uuid, memory, utilization = devices[0]
        if uuid != GPU0_UUID:
            value = _failure("physical_gpu0_identity_changed", step=step)
            value["observed_uuid"] = uuid
            return value

        step = "query_compute_processes"
        other_pids = set()
        for row in _query(PROCESS_QUERY, runner):
            if len(row) != 2:
                raise ValueError("Compute query must contain exactly two fields")
            pid_text, process_uuid = [s.strip() for s in row]
            if not pid_text.isdecimal() or int(pid_text) <= 0 or not process_uuid:
                raise ValueError("Invalid compute process record")
            pid = int(pid_text)
            if process_uuid == GPU0_UUID and pid != own_pid:
                other_pids.add(pid)
        reasons = []
        if other_pids:
            reasons.append("other_compute_processes")
        if memory > maximum_memory:
            reasons.append("memory_above_threshold")
        if utilization > maximum_utilization:
            reasons.append("utilization_above_threshold")
        return {"available": not reasons, "physical_gpu": 0,
                "expected_uuid": GPU0_UUID, "observed_uuid": uuid,
                "memory_mib": memory, "utilization_percent": utilization,
                "max_memory_mib": maximum_memory,
                "max_utilization_percent": maximum_utilization,
                "active_other_pids": sorted(other_pids), "busy_reasons": reasons,
                "reason": "idle" if not reasons else reasons[0]}
    except Exception as error:
        return _failure("gpu_query_failed", step=step, error=error)


def wait_for_gpu0(lease_module, progress, poll_seconds=30, confirm_seconds=5,
                  max_memory_mib=256, max_utilization=5, *, probe=None,
                  sleep_fn=None, owner="v4_edge_screen_20261202"):
    """Return a held shared lease only after two clean physical GPU snapshots.

    Waiting is cancellable with KeyboardInterrupt and every sleep is <=30s.
    A busy or unqueryable device is never acquired. A device becoming occupied
    after acquisition causes immediate lease release and another wait cycle.
    """
    polling = _nonnegative_number(poll_seconds, "poll_seconds")
    confirmation = _nonnegative_number(confirm_seconds, "confirm_seconds")
    if polling <= 0 or polling > 30 or confirmation > 30:
        raise ValueError("Polling must be >0 and <=30 seconds; confirmation <=30")
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError("A nonempty queue owner is required")
    sleep_fn = time.sleep if sleep_fn is None else sleep_fn
    if probe is None:
        probe = lambda: snapshot(max_memory_mib=max_memory_mib,
                                 max_utilization=max_utilization)

    def checked_probe():
        try:
            record = probe()
            if not isinstance(record, dict) or not isinstance(record.get("available"), bool):
                raise ValueError("Invalid GPU availability record")
            return record
        except Exception as error:
            return _failure("gpu_probe_failed", error=error)

    while True:
        before = checked_probe()
        if before["available"] is not True:
            progress("waiting_physical_gpu0_idle", **before)
            sleep_fn(polling)
            continue
        lease = lease_module.try_acquire(owner)
        if lease is None:
            progress("waiting_physical_gpu0_lease", **before)
            sleep_fn(polling)
            continue
        try:
            sleep_fn(confirmation)
            after = checked_probe()
            if after["available"] is True:
                progress("physical_gpu0_ready", **after)
                return lease
            progress("physical_gpu0_busy_after_lease", **after)
        except BaseException:
            lease.release()
            raise
        lease.release()
        sleep_fn(polling)


__all__ = ["GPU0_UUID", "snapshot", "wait_for_gpu0"]
