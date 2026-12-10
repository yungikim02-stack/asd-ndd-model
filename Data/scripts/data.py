#!/usr/bin/env python3
"""Stage-based entrypoint for data preparation; imports no scientific modules.

All worker implementations retain their original paths for reproducibility and
running jobs. Commands execute only the explicitly selected action. Use ``--``
to separate worker arguments, and ``--dry-run`` to inspect without execution.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


DATA_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = DATA_ROOT.parent
SCRIPTS = DATA_ROOT / "scripts"
PYTHON = WORKSPACE / ".envs/data_qc/bin/python"

# Only actual command-line workers belong here. Sibling modules such as
# common_qc/source_readers/merge_shards are shared libraries, not extra commands.
ACTIONS = {
    "acquisition": {
        "download": ("download_public_atlases.py", "공개 atlas manifest 다운로드·무결성 검증"),
        "monitor": ("monitor_atlas_collection.py", "atlas 확보 상태 기록·모니터링 (상태 파일 갱신)"),
    },
    "metadata": {
        "audit-captures": ("audit_geo_capture_metadata.py", "GEO capture·library 대응 감사"),
        "audit-overlap": ("audit_asd_core_distribution_overlap.py", "ASD 자료 간 donor·barcode 중복 근거 점검"),
    },
    "qc": {
        "h5ad": ("qc_h5ad_sources.py", "H5AD capture별 공통 QC"),
        "parallel-h5ad": ("parallel_h5ad_qc.py", "H5AD QC 계획·병렬 실행"),
        "geo": ("qc_geo_sources.py", "GEO capture별 공통 QC"),
        "non-geo": ("run_non_geo_pipeline.py", "비 GEO count 변환·capture별 QC"),
        "prepare-non-geo": ("prepare_non_geo_sources.py", "비 GEO 원자료를 count 입력으로 변환"),
        "validate-counts": ("validate_geo_h5ad_assets.py", "복원한 GEO H5AD의 전체 count 검증"),
    },
    "integration": {
        "finalize": ("finalize_integration.py", "QC 완료 확인·union gene count 병합"),
        "supervise": ("supervise_integration.py", "QC 재시도·통합 완료까지 감독"),
    },
    "maintenance": {
        "geo-retries": ("qc_geo_retry_queue.py", "GEO 실패 항목 재시도 계획·명시적 실행"),
        "resolve-geo": ("resolve_geo_status.py", "GEO 원 실행·재시도 상태 대조 및 기록"),
        "recover-mathys": ("resume_mathys_path_recovery.py", "Mathys 경로 교정·기존 QC 재개"),
        "recover-metadata": ("resume_master_metadata.py", "완료 count를 유지한 metadata 복구"),
    },
}

STAGE_NUMBERS = {stage: f"{index:02d}" for index, stage in enumerate(ACTIONS, 1)}
ALIASES = {"00": "status", "00_status": "status"}
for _stage, _number in STAGE_NUMBERS.items():
    ALIASES[_number] = _stage
    ALIASES[f"{_number}_{_stage}"] = _stage

FIXED_WORKERS = {
    "audit_geo_capture_metadata.py", "audit_asd_core_distribution_overlap.py",
    "validate_geo_h5ad_assets.py", "resolve_geo_status.py",
}

STATUS_FILES = {
    "integration": "reports/integration_manifest.json",
    "h5ad_qc": "reports/h5ad_qc_status_20261126.json",
    "geo_qc": "reports/geo_resolved_qc_status_20261126.json",
    "non_geo_qc": "reports/non_geo_qc_status_20261126.json",
    "supervisor": "reports/integration_supervisor_status_20261126.json",
}


def catalog() -> dict:
    return {
        stage: {
            action: {"script": str(SCRIPTS / script), "description": description}
            for action, (script, description) in actions.items()
        }
        for stage, actions in ACTIONS.items()
    }


def command_for(stage: str, action: str, worker_args: list[str]) -> list[str]:
    try:
        filename = ACTIONS[stage][action][0]
    except KeyError as exc:
        raise ValueError(f"알 수 없는 단계/작업: {stage} {action}") from exc
    if filename in FIXED_WORKERS and worker_args:
        raise ValueError(f"{stage} {action}은 추가 인자를 받지 않는 고정 작업입니다")
    target = SCRIPTS / filename
    if target.resolve().parent != SCRIPTS.resolve() or not target.is_file():
        raise ValueError(f"등록된 구현 스크립트를 찾을 수 없습니다: {target}")
    return [str(PYTHON), "-u", str(target), *worker_args]


def status_summary() -> dict:
    """Read only small status records; never open data files or write reports."""
    records = {}
    for label, relative in STATUS_FILES.items():
        path = DATA_ROOT / relative
        item = {"path": str(path)}
        try:
            size = path.stat().st_size
            if size > 32 * 1024 * 1024:
                raise ValueError("status record exceeds 32 MiB read limit")
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError("status record must be a JSON object")
            item["values"] = {
                key: value for key, value in record.items()
                if not isinstance(value, (list, dict))
            }
            item["modified_UTC"] = datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc
            ).isoformat()
        except (OSError, ValueError) as exc:
            item["error"] = str(exc)
        records[label] = item
    return {"data_root": str(DATA_ROOT), "read_only": True, "records": records}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Worker flags are opaque; they must not be consumed by this dispatcher.
    split = argv.index("--") if "--" in argv else len(argv)
    outer, forwarded = argv[:split], argv[split + 1:] if split < len(argv) else []
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="예: python3 Data/scripts/data.py --dry-run 03_qc h5ad -- --max-libraries 1",
    )
    parser.add_argument("stage", nargs="?", choices=["list", "status", *ACTIONS, *ALIASES])
    parser.add_argument("action", nargs="?", help="list로 각 단계의 작업 확인")
    parser.add_argument("--dry-run", action="store_true", help="실행할 명령만 출력")
    parser.add_argument("--json", action="store_true", help="list/status를 JSON으로 출력")
    args = parser.parse_args(outer)
    if args.stage is None:
        parser.print_help()
        return 0
    args.stage = ALIASES.get(args.stage, args.stage)
    if args.stage in {"list", "status"}:
        if args.action or forwarded or args.dry_run:
            parser.error("list/status에는 action·worker 인자·--dry-run을 사용하지 않습니다")
        payload = catalog() if args.stage == "list" else status_summary()
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        elif args.stage == "list":
            for stage, actions in payload.items():
                print(f"{STAGE_NUMBERS[stage]}_{stage}")
                for action, info in actions.items():
                    print(f"  {action:<20} {info['description']}")
        else:
            for label, item in payload["records"].items():
                values = item.get("values", {})
                state = values.get("status", item.get("error", "unknown"))
                details = [f"{key}={values[key]}" for key in (
                    "complete", "completed_libraries", "planned_libraries", "kept_cells",
                    "library_count", "master_file_bytes",
                ) if key in values]
                print(f"{label}: {state}" + ("; " + ", ".join(details) if details else ""))
        return 0
    if args.json:
        parser.error("--json은 list/status에 사용합니다")
    if args.action not in ACTIONS[args.stage]:
        parser.error(f"{args.stage} 작업: {', '.join(ACTIONS[args.stage])}")
    try:
        command = command_for(args.stage, args.action, forwarded)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(f"cd {shlex.quote(str(WORKSPACE))}")
        print(shlex.join(command))
        return 0
    if not PYTHON.is_file():
        parser.error(f"데이터 환경 Python이 없습니다: {PYTHON}")
    print(shlex.join(command), flush=True)
    return subprocess.call(command, cwd=WORKSPACE)


if __name__ == "__main__":
    raise SystemExit(main())
