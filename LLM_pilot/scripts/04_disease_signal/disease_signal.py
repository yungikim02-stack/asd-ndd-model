#!/usr/bin/env python3
"""Disease-signal stages: matched neighborhoods, axes, C3/C4, controls and reporting."""
from pathlib import Path
import argparse
import json
import os
import runpy
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"Common/src"))


def main():
    if "--list" in sys.argv[1:]:
        print("\n".join(['prepare', 'neighbors', 'axis', 'perturb', 'text-controls', 'report', 'verify', 'status', 'umap', 'run'])); return
    if "--dry-run" in sys.argv[1:]:
        print(json.dumps({"dry_run": True, "entrypoint": str(Path(__file__).resolve().relative_to(ROOT)), "arguments": [x for x in sys.argv[1:] if x != "--dry-run"], "note": "Routing preview only; no input validation, download, training or result writes."})); return
    stages = ["prepare", "neighbors", "axis", "perturb", "text-controls", "report", "verify", "status", "umap", "run"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser.print_help(); return
    stage = parser.parse_args(sys.argv[1:2]).stage
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    if stage in ["umap", "run"]:
        name = "draw_full_umap.py" if stage == "umap" else "run_disease_signal.py"
        runpy.run_path(str(Path(__file__).parent/name), run_name="__main__")
        return
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = "4"
    from asd_ndd.disease_signal.common import cli
    args, cfg = cli("Disease-signal stage: " + stage)
    if stage in ["neighbors", "axis", "perturb"]:
        import importlib
        module = {"neighbors":"neighborhoods", "axis":"axes", "perturb":"perturbations"}[stage]
        evaluate = importlib.import_module("asd_ndd.disease_signal."+module).evaluate
        for dataset in ([args.dataset] if args.dataset else cfg["datasets"]):
            for model in ([args.model] if args.model else cfg["models"]):
                evaluate(cfg, args.output, dataset, model)
    elif stage == "prepare":
        from asd_ndd.disease_signal.common import prepare
        prepare(cfg, args.output)
    elif stage == "text-controls":
        from asd_ndd.disease_signal.text_controls import audit
        audit(cfg, args.output)
    elif stage == "report":
        from asd_ndd.disease_signal.reporting import summarize
        summarize(cfg, args.output)
    elif stage == "verify":
        from asd_ndd.disease_signal.validation import validate
        validate(cfg, args.output)
    elif stage == "status":
        from asd_ndd.disease_signal.common import write_json
        items = []
        for dataset in cfg["datasets"]:
            for model in cfg["models"]:
                root = args.output/dataset/model
                row = {"dataset": dataset, "model": model}
                for name in ["neighborhood", "axes", "perturbation"]:
                    p = root/f"metrics/{name}.json"
                    row[name] = json.loads(p.read_text())["status"] if p.exists() else "pending_or_running"
                row["perturbation_group_chunks"] = len(list((root/"artifacts/perturbation_chunks").glob("*.check.json")))
                items.append(row)
        p = args.output/"validation.json"
        result = {"analyses": items, "validation": json.loads(p.read_text())["status"] if p.exists() else "pending"}
        write_json(args.output/"run_status.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
