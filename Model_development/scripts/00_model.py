#!/usr/bin/env python3
"""Stage-based entry point for the existing, provenance-bound model workflows.

The catalogue and status viewer use only the standard library. No model code is
imported here. Commands retain their original script path and working directory,
using .envs/gnn (counts QC uses .envs/data_qc). Only an explicit `run` without
`--dry-run` executes a stage. Numbers 01–05 are aliases for the listed stages.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = Path(__file__).with_name("stages.json")
VERSIONS = ("v0", "v1", "v2", "v3", "v4", "v5")
STAGES = ("prepare", "train", "evaluate", "report", "run")
STAGE_LABELS = {stage: f"{number:02d}_{stage}" for number, stage in enumerate(STAGES, 1)}
STAGE_ALIASES = {alias: stage for number, stage in enumerate(STAGES, 1)
                 for alias in (stage, f"{number:02d}", STAGE_LABELS[stage])}
MAX_JSON_BYTES = 8 * 1024 * 1024


def load_catalog(path=CATALOG_PATH):
    value = json.loads(Path(path).read_text())
    if value.get("schema_version") != 1:
        raise ValueError("Unsupported stage catalogue schema")
    return value


def within(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def version_directory(project_root, version):
    if version not in VERSIONS:
        raise ValueError(f"Unknown version: {version}")
    return Path(project_root).resolve() / "Model_development" / version


def workflow(catalog, version, name):
    if version not in VERSIONS:
        raise ValueError(f"Unknown version: {version}")
    choices = catalog["versions"].get(version, {}).get("workflows", {})
    if name not in choices:
        raise ValueError(f"Unknown {version} workflow {name!r}; choose: {', '.join(choices)}")
    return choices[name]


def selected_task(catalog, version, name, stage, task=None):
    stage = STAGE_ALIASES.get(stage, stage)
    item = workflow(catalog, version, name)
    tasks = item.get("stages", {}).get(stage, {})
    if not tasks:
        raise ValueError(f"{version}/{name} has no standalone {stage} stage; use list/show")
    if task is None and len(tasks) == 1:
        task = next(iter(tasks))
    if task not in tasks:
        raise ValueError(f"Choose --task for {version}/{name}/{stage}: {', '.join(tasks)}")
    return task, tasks[task]


def command_for(catalog, project_root, version, name, stage, task=None, extra=()):
    """Build argv without importing, opening or modifying any model artefact."""
    stage = STAGE_ALIASES.get(stage, stage)
    task_name, spec = selected_task(catalog, version, name, stage, task)
    if not spec.get("script"):
        raise ValueError(spec["description"])
    root = version_directory(project_root, version)
    script = root / spec["script"]
    if not within(script.resolve(), root / "scripts") or script.suffix != ".py":
        raise ValueError("A stage must target a canonical script in its selected version")
    if not script.is_file():
        raise ValueError(f"Missing canonical script: {script}")
    item = workflow(catalog, version, name)
    values = {}
    if item.get("config"):
        config = root / item["config"]
        if not within(config.resolve(), root / "configs"):
            raise ValueError("Workflow configuration must belong to its selected version")
        settings = json.loads(config.read_text())
        values.update({key: value for key, value in settings.items()
                       if isinstance(value, (str, int, float))})
        values["config"] = str(config)
        if isinstance(settings.get("master_manifest"), str):
            values["master_manifest_parent"] = str(Path(settings["master_manifest"]).parent)
    values.update(version_root=str(root), project_root=str(Path(project_root).resolve()))
    try:
        arguments = [value.format_map(values) for value in spec.get("args", [])]
    except KeyError as error:
        raise ValueError(f"Missing configured command field: {error.args[0]}") from error
    environment = spec.get("environment", "gnn")
    if environment not in ("gnn", "data_qc"):
        raise ValueError(f"Unsupported execution environment: {environment}")
    interpreter = Path(project_root).resolve() / ".envs" / environment / "bin/python"
    return {"version": version, "workflow": name, "stage": stage, "task": task_name,
            "description": spec["description"], "cwd": str(root),
            "required_passthrough": spec.get("required_passthrough", []),
            "argv": [str(interpreter), "-u", str(script), *arguments, *extra]}


def read_record(path):
    """Report absent/in-progress JSON explicitly rather than treating it as done."""
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            return None, "too_large"
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            return None, "not_an_object"
        return value, "ok"
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError) as error:
        return None, f"unreadable: {error}"


def process_record(pid, root, proc_root=Path("/proc")):
    """Check a recorded PID against its command line, accounting for PID reuse."""
    try:
        number = int(pid)
        if number <= 0:
            raise ValueError("not positive")
    except (ValueError, TypeError):
        return None
    path = proc_root / str(number)
    result = {"pid": number, "active": False}
    try:
        command = (path / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
        state = fields[0]
        # Relative script arguments are also valid when the process has this cwd.
        matches = str(root) in command
        if not matches and "scripts/" in command:
            matches = (path / "cwd").resolve() == root
        result.update(active=matches and state not in ("Z", "X"), state=state,
                      identity_matches=matches,
                      reason="matching_model_process" if matches else "pid_belongs_to_another_process")
    except FileNotFoundError:
        result["reason"] = "not_running"
    except (OSError, ValueError, IndexError) as error:
        result.update(active=None, reason=f"cannot_inspect: {error}")
    return result


SUMMARY_FIELDS = (
    "status", "stage", "complete", "updated_KST", "updated_at_KST", "completed_KST",
    "finished_at_KST", "variant", "dataset", "seed", "update", "completed_updates",
    "target_updates", "max_updates", "processed_cells", "total_cells", "encoded_genes",
    "gene_count", "runs_completed", "expected_runs", "completed_runs", "total_runs",
    "arm", "elapsed_seconds", "estimated_remaining_seconds", "completed_components", "error",
    "successor", "reason", "training_ETA_reason", "ETA_KST", "estimated_finish_KST",
    "available", "physical_gpu", "memory_mib", "utilization_percent",
    "active_other_pids", "busy_reasons", "automatic_followup_experiments",
)


def summarize(value):
    detail = value.get("detail", {})
    merged = {**value, **(detail if isinstance(detail, dict) else {})}
    facts = {key: merged[key] for key in SUMMARY_FIELDS if key in merged}
    if isinstance(value.get("readiness"), dict):
        facts["blockers"] = value["readiness"].get("blockers", [])
    if isinstance(value.get("ETA"), dict):
        facts["ETA"] = value["ETA"]
    if isinstance(value.get("datasets"), dict):
        facts["datasets"] = value["datasets"]
    return facts


def last_log_event(path, root):
    # Only bounded local model logs; no raw RNA, remote data or arrays are opened.
    if not within(path.resolve(), root):
        return None
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - 65536))
            lines = handle.read(65536).decode(errors="replace").splitlines()
        for line in reversed(lines):
            try:
                value = json.loads(line)
                if isinstance(value, dict):
                    return summarize(value)
            except ValueError:
                continue
    except OSError:
        pass
    return None


def status_snapshot(catalog, project_root, version=None, name=None, proc_root=Path("/proc")):
    snapshots = []
    for ver in ([version] if version else VERSIONS):
        root = version_directory(project_root, ver)
        choices = catalog["versions"][ver]["workflows"]
        if name:
            workflow(catalog, ver, name)  # Reject an unsupported version/workflow pair.
            choices = {name: choices[name]}
        for key, item in choices.items():
            records = []
            for source in item.get("status", []):
                path = root / source["path"]
                if not within(path.resolve(), root):
                    raise ValueError(f"Status path leaves selected model version: {path}")
                value, read_status = read_record(path)
                row = {"name": source["name"], "path": str(path), "read_status": read_status}
                if value is not None:
                    row["facts"] = summarize(value)
                    row["file_updated_UTC"] = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
                    pids = [value.get("pid"), value.get("child_pid")]
                    for child in value.get("active_children", []):
                        if isinstance(child, dict):
                            pids.append(child.get("pid"))
                        elif isinstance(child, int):
                            pids.append(child)
                    processes = [process_record(pid, root, proc_root) for pid in pids]
                    row["processes"] = list({p["pid"]: p for p in processes if p}.values())
                    logfile = value.get("log")
                    if not logfile:
                        attempts = value.get("stages", [])
                        if isinstance(attempts, list):
                            active = [a for a in attempts if isinstance(a, dict)
                                      and a.get("stage") == value.get("stage") and a.get("log")]
                            logfile = active[-1]["log"] if active else None
                    if isinstance(logfile, str):
                        logpath = Path(logfile)
                        if not logpath.is_absolute():
                            logpath = root / logpath
                        row["log"] = str(logpath)
                        row["last_log_event"] = last_log_event(logpath, root)
                records.append(row)
            snapshots.append({"version": ver, "workflow": key, "description": item["description"],
                              "records": records})
    return {"observed_UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "observed_KST": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
            "read_only": True, "workflows": snapshots}


def render_status(snapshot):
    lines = [f"Observed: {snapshot['observed_KST']} KST (read only)"]
    for item in snapshot["workflows"]:
        lines.append(f"\n{item['version']}/{item['workflow']} — {item['description']}")
        for row in item["records"]:
            facts = row.get("facts", {})
            if row["read_status"] != "ok":
                lines.append(f"  {row['name']}: {row['read_status']} | {row['path']}")
                continue
            state = facts.get("status", "complete" if facts.get("complete") is True else "recorded")
            parts = [f"{row['name']}: {state}"]
            for field in ("stage", "variant", "arm", "dataset", "seed", "update", "target_updates",
                          "processed_cells", "total_cells", "runs_completed", "completed_runs",
                          "total_runs", "completed_components", "ETA_KST"):
                if field in facts:
                    parts.append(f"{field}={facts[field]}")
            lines.append("  " + " | ".join(parts))
            for process in row.get("processes", []):
                lines.append(f"    PID {process['pid']}: {process['reason']} | active={process['active']}")
            stamp = facts.get("updated_KST", facts.get("updated_at_KST", row["file_updated_UTC"]))
            lines.append(f"    updated={stamp} | source={row['path']}")
            for field in ("error", "blockers", "successor", "reason", "ETA", "datasets"):
                if field == "reason" and facts.get("complete") is True:
                    continue  # Some completed workflows retain their initial waiting reason.
                if field in facts:
                    lines.append(f"    {field}: {json.dumps(facts[field], ensure_ascii=False)}")
            if row.get("log"):
                lines.append(f"    log: {row['log']}")
            if row.get("last_log_event"):
                lines.append("    last log: " + json.dumps(row["last_log_event"], ensure_ascii=False))
    lines.append("\nStatus files record progress; a missing PID alone does not mean failure. Ctrl+C closes only this viewer.")
    return "\n".join(lines)


def parser_for():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    for command in ("list", "show", "run", "status"):
        child = sub.add_parser(command, aliases=["00_status", "00"] if command == "status" else [], help={"list": "List workflows grouped by stage",
            "show": "Print the selected canonical command; never execute",
            "run": "Explicitly dispatch one selected canonical command",
            "status": "Read local status/manifests and matching process information"}[command])
        child.add_argument("--version", choices=VERSIONS, required=command in ("show", "run"))
        child.add_argument("--workflow", required=command in ("show", "run"))
        if command in ("show", "run"):
            child.add_argument("--stage", choices=tuple(STAGE_ALIASES), required=True,
                               help="01_prepare, 02_train, 03_evaluate, 04_report, 05_run; short names/numbers also accepted")
            child.add_argument("--task", help="Required only when the selected stage has multiple tasks")
            if command == "run":
                child.add_argument("--dry-run", action="store_true", help="Print argv/cwd without starting a process")
            child.add_argument("--json", action="store_true")
        elif command == "status":
            child.add_argument("--json", action="store_true")
            child.add_argument("--watch", action="store_true", help="Refresh until Ctrl+C; never launch/restart work")
            child.add_argument("--interval", type=float, default=5, help="Refresh interval in seconds (1–60)")
    return parser


def main(argv=None, *, project_root=PROJECT_ROOT, catalog_path=CATALOG_PATH):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        index = argv.index("--")
        argv, extra = argv[:index], argv[index + 1:]
    parser = parser_for()
    args = parser.parse_args(argv)
    if args.command in ("00_status", "00"):
        args.command = "status"
    if args.command is None:
        parser.print_help()
        return 0
    if extra and args.command not in ("show", "run"):
        parser.error("Arguments after -- are supported only by show/run")
    if args.command in ("list", "status") and args.workflow and not args.version:
        parser.error("--workflow requires --version")
    try:
        catalog = load_catalog(catalog_path)
        if args.command == "list":
            for ver in ([args.version] if args.version else VERSIONS):
                items = catalog["versions"][ver]["workflows"]
                if args.workflow:
                    items = {args.workflow: workflow(catalog, ver, args.workflow)}
                for name, item in items.items():
                    print(f"{ver}/{name}: {item['description']}")
                    for stage in STAGES:
                        tasks = item.get("stages", {}).get(stage, {})
                        for task, spec in tasks.items():
                            print(f"  {STAGE_LABELS[stage]:13} {task:16} {spec['description']}")
            return 0
        if args.command == "status":
            if not 1 <= args.interval <= 60:
                parser.error("--interval must be between 1 and 60")
            try:
                while True:
                    value = status_snapshot(catalog, project_root, args.version, args.workflow)
                    if args.json:
                        print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)
                    else:
                        if args.watch and sys.stdout.isatty():
                            print("\033[2J\033[H", end="")
                        print(render_status(value), flush=True)
                    if not args.watch:
                        return 0
                    time.sleep(args.interval)
            except KeyboardInterrupt:
                return 0
        plan = command_for(catalog, project_root, args.version, args.workflow, args.stage, args.task, extra)
        if args.json:
            print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        else:
            print(f"{plan['description']}\ncwd: {plan['cwd']}\n{shlex.join(plan['argv'])}", flush=True)
            if plan["required_passthrough"]:
                print("Required after --: " + ", ".join(plan["required_passthrough"]), flush=True)
        if args.command == "show" or args.dry_run:
            return 0
        if "--help" not in extra and "-h" not in extra:
            missing = [option for option in plan["required_passthrough"]
                       if not any(value == option or value.startswith(option + "=") for value in extra)]
            if missing:
                parser.error("Required arguments after --: " + ", ".join(missing))
        if not Path(plan["argv"][0]).is_file():
            parser.error(f"Missing execution environment: {plan['argv'][0]}")
        # No shell, implicit environment change, detach, retry or extra work.
        return subprocess.run(plan["argv"], cwd=plan["cwd"]).returncode
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
