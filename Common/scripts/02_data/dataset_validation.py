#!/usr/bin/env python
"""Validate an H5AD and write a named JSON report and donor folds table."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
import anndata as ad
from asd_ndd.validation import validate_obs, validate_count_block, make_donor_folds


def choose_path(value, prompt, option, parser):
    if value is None:
        try:
            value = input(prompt)
        except EOFError:
            parser.error(f"Missing {option}. Supply {option} PATH when running non-interactively.")
    value = str(value).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    if not value:
        parser.error(f"{option} must not be empty.")
    return Path(value).expanduser()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Input H5AD path; prompted for when omitted.")
    parser.add_argument("--counts-layer", default="counts", help="Use X only when X is proven raw counts.")
    parser.add_argument("--output", type=Path, help="Report filename/path; prompted for when omitted. Adds .json if there is no extension.")
    parser.add_argument("--donor-key", default="donor_id", help="Donor ID column in obs.")
    parser.add_argument("--condition-key", default="condition", help="Condition column in obs; condition names are unrestricted.")
    parser.add_argument("--cell-type-key", default="cell_type", help="Cell type column in obs.")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()
    args.input = choose_path(args.input, "입력 H5AD 파일 경로: ", "--input", parser)
    args.output = choose_path(args.output, "출력 JSON 파일 경로/이름: ", "--output", parser)
    if args.output.is_dir():
        parser.error(f"Output must be a filename, not a directory: {args.output}")
    if not args.output.suffix:
        args.output = args.output.with_suffix(".json")
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    if args.folds < 2:
        parser.error("--folds must be at least 2.")
    folds_path = args.output.with_suffix(".donor_folds.tsv")
    if args.output.resolve() == folds_path.resolve():
        parser.error("Report path conflicts with the derived donor folds filename; use a .json report name.")
    if any(path.resolve() == args.input.resolve() for path in [args.output, folds_path]):
        parser.error("Output files must not overwrite the input.")
    data = ad.read_h5ad(args.input, backed="r")
    try:
        report = validate_obs(data.obs, args.donor_key, args.condition_key, args.cell_type_key)
        if not data.var_names.is_unique:
            raise ValueError("Gene IDs must be unique; resolve mapping and duplicates explicitly.")
        if args.counts_layer != "X" and args.counts_layer not in data.layers:
            raise ValueError(f"Missing counts layer {args.counts_layer!r}. Set --counts-layer X only if X contains raw counts.")
        counts = data.X if args.counts_layer == "X" else data.layers[args.counts_layer]
        for start in range(0, data.n_obs, 1024):
            validate_count_block(counts[start : start + 1024])
        report.update(genes=data.n_vars, counts_layer=args.counts_layer, source=str(args.input.resolve()))
        report["metadata_columns"] = {"donor": args.donor_key, "condition": args.condition_key, "cell_type": args.cell_type_key}
        report["folds"] = args.folds
        report["seed"] = args.seed
        report["count_provenance"] = "Integer-valued check passed; provenance still requires source documentation."
        report["confounders_available"] = [key for key in ["batch", "brain_region", "age", "sex"] if key in data.obs]
        folds = make_donor_folds(
            data.obs, n_splits=args.folds, seed=args.seed,
            donor_key=args.donor_key, condition_key=args.condition_key, cell_type_key=args.cell_type_key,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        folds.to_csv(folds_path, sep="\t", index=False)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"검증 보고서: {args.output.resolve()}")
        print(f"Donor 분할: {folds_path.resolve()}")
    finally:
        data.file.close()


if __name__ == "__main__":
    main()
