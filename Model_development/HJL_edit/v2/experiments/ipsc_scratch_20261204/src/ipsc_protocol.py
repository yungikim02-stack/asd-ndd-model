"""Freeze the iPSC-only experiment before fitting any HJL model weights."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BASE_CODE = ROOT.parents[1]
CONFIG = ROOT / "config.json"
PLAN = ROOT / "reports/scientific_plan.json"


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def source_manifest():
    paths = [CONFIG]
    for area in ("src", "scripts"):
        paths.extend(path for path in (ROOT / area).rglob("*.py")
                     if "monitor" not in path.name)
    for area in (BASE_CODE / "src/hjl_v2", BASE_CODE / "vendor"):
        paths.extend(area.rglob("*.py"))
    return {str(path.resolve()): sha(path) for path in sorted(set(paths))}


def _ready_inputs(configuration):
    manifests = [ROOT / configuration["data_manifest"], ROOT / configuration["knowledge_manifest"]]
    for path in manifests:
        if not path.is_file() or not read(path).get("complete"):
            raise ValueError(f"Preparation has not completed: {path}")
    prepared = read(manifests[0])
    if prepared.get("source", {}).get("path") != configuration["source_h5ad"]:
        raise ValueError("The prepared RNA is not bound to the requested original iPSC source")
    if prepared.get("shape") != [configuration["source_expected_cells"], configuration["n_genes"]]:
        raise ValueError("The prepared iPSC RNA shape differs")
    if not prepared.get("no_brain_RNA_or_learned_model_used") or not prepared.get("train_only_feature_selection"):
        raise ValueError("iPSC-only RNA and train-only feature selection must be verified")
    required = [ROOT / "data/expression.npz", ROOT / "data/metadata.npz",
                ROOT / "data/names.json", ROOT / "data/genes.json",
                ROOT / configuration["knowledge"]]
    for path in required:
        if not path.is_file():
            raise ValueError(f"Prepared input is missing: {path}")
    import numpy as np
    genes = read(ROOT / "data/genes.json")
    if len(genes) != configuration["n_genes"] or len(set(genes)) != len(genes):
        raise ValueError("The selected iPSC gene order is not unique and complete")
    with np.load(ROOT / configuration["knowledge"], allow_pickle=False) as archive:
        if archive["genes"].astype(str).tolist() != genes:
            raise ValueError("Knowledge and iPSC expression gene orders differ")
        if archive["disease_labels"].astype(str).tolist() != ["SCZ"]:
            raise ValueError("The iPSC experiment must use the SCZ knowledge node")
        if archive["gene_text"].shape != (configuration["n_genes"], 256) or archive["disease_text"].shape != (1, 256):
            raise ValueError("The external knowledge must contain frozen LangCell 256-dimensional features")
    with np.load(ROOT / "data/metadata.npz", allow_pickle=False) as archive:
        fold, donor = archive["fold"], archive["donor"]
        if len(fold) != configuration["source_expected_cells"]:
            raise ValueError("All original iPSC cells must be retained")
        sizes = [len(np.unique(donor[fold == code])) for code in (2, 1, 0)]
        if sizes != [69, 21, 10]:
            raise ValueError(f"The original iPSC donor split differs: {sizes}")
        for key in ("donor", "split_group"):
            identifiers = archive[key]
            if any(len(np.unique(fold[identifiers == value])) != 1 for value in np.unique(identifiers)):
                raise ValueError(f"An iPSC {key} crosses train, validation or test")
    paths = manifests + required
    for area in ("data", "assets"):
        for path in (ROOT / area).iterdir():
            if (path.is_file() and path.suffix in (".json", ".npy", ".npz", ".tsv", ".gz")
                    and not any(word in path.name for word in ("progress", "status", "partial", "log", "launch"))):
                paths.append(path)
    return {str(path.resolve()): sha(path) for path in sorted(set(paths))}


def freeze_plan():
    configuration = read(CONFIG)
    if configuration["reuse_brain_RNA"] or configuration["reuse_trained_HJL_weights"]:
        raise ValueError("This experiment is iPSC-only fresh training")
    identity = {"schema_version": 1, "experiment": configuration["experiment"],
        "configuration": configuration, "source_sha256": source_manifest(),
        "input_sha256": _ready_inputs(configuration),
        "input_policy": "iPSC raw RNA only; train-only feature/statistic fitting; external knowledge only",
        "initialization": "fresh HJL parameters and native diagnosis classifier; no fitted HJL checkpoint",
        "test_policy": configuration["test_policy"],
        "selection": configuration["checkpoint_selection"]}
    if PLAN.exists():
        previous = read(PLAN)
        if previous["identity_sha256"] != binding(identity):
            raise ValueError("The frozen iPSC scientific plan differs")
        return previous
    if (ROOT / configuration["output"] / "protocol.json").exists():
        raise ValueError("The scientific plan must be frozen before full training")
    plan = {"frozen_KST": now(), "identity_sha256": binding(identity), **identity}
    write(PLAN, plan)
    return plan


def verify_plan():
    plan = read(PLAN)
    identity = {key: value for key, value in plan.items() if key not in ("frozen_KST", "identity_sha256")}
    if binding(identity) != plan["identity_sha256"]:
        raise ValueError("The frozen iPSC scientific plan was changed")
    if source_manifest() != plan["source_sha256"]:
        raise ValueError("Scientific code or configuration changed after freeze")
    for path, expected in plan["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError(f"Prepared iPSC input changed: {path}")
    return plan
