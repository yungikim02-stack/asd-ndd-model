#!/usr/bin/env python
"""Fetch the registered official files; never download expression pretraining corpora."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
import gdown
import requests
from asd_ndd.model_assets import digest_file

REGISTRY = json.loads((ROOT / "LLM_pilot/configs/model_assets.json").read_text())
MANIFEST = ROOT / "LLM_pilot/assets/manifest.json"


def google_file(identifier, path, expected_size=None):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        if expected_size and path.stat().st_size != expected_size:
            raise ValueError(f"Existing file has an unexpected size: {path}")
        if MANIFEST.exists():
            known = {item["path"]: item for item in json.loads(MANIFEST.read_text())["files"]}
            record = known.get(str(path.relative_to(ROOT)))
            if record and digest_file(path) != record["sha256"]:
                raise ValueError(f"Existing file differs from its recorded checksum: {path}")
        print("Present", path.relative_to(ROOT), flush=True)
        return
    print("Downloading", path.relative_to(ROOT), flush=True)
    result = gdown.download(id=identifier, output=str(path), quiet=True, resume=True, use_cookies=False)
    if result is None or (expected_size and path.stat().st_size != expected_size):
        raise ValueError(f"Incomplete download: {path}")


def genept(workers):
    spec = REGISTRY["GenePT"]
    archive = ROOT / spec["archive"]
    archive.parent.mkdir(parents=True, exist_ok=True)
    chunk_size, total = 8 * 1024 * 1024, spec["bytes"]
    temporary = ROOT / "Common/.cache/downloads/genept"
    temporary.mkdir(parents=True, exist_ok=True)

    def fetch(index):
        start, end = index * chunk_size, min(total, (index + 1) * chunk_size) - 1
        path = temporary / f"{index:04d}.chunk"
        if path.exists() and path.stat().st_size == end - start + 1:
            return
        for attempt in range(4):
            try:
                with requests.get(spec["url"], headers={"Range": f"bytes={start}-{end}"},
                                  stream=True, timeout=(25, 90)) as response:
                    if response.status_code == 429:
                        time.sleep(min(30, int(response.headers.get("Retry-After", "15"))))
                        continue
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                        raise ValueError("Server did not return the requested byte range.")
                    partial = path.with_suffix(".part")
                    with partial.open("wb") as handle:
                        for block in response.iter_content(1024 * 1024):
                            handle.write(block)
                    if partial.stat().st_size != end - start + 1:
                        raise ValueError("Truncated download range.")
                    partial.replace(path)
                print("GenePT range complete", index, flush=True)
                return
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(min(15, 2 ** attempt))
        raise RuntimeError("Rate limit retries exhausted.")

    if not archive.exists():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fetch, range(math.ceil(total / chunk_size))))
        partial = archive.with_suffix(".zip.assembled")
        with partial.open("wb") as sink:
            for index in range(math.ceil(total / chunk_size)):
                with (temporary / f"{index:04d}.chunk").open("rb") as source:
                    for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                        sink.write(block)
        if digest_file(partial, "md5") != spec["md5"]:
            raise ValueError("GenePT archive MD5 mismatch.")
        partial.replace(archive)
    if archive.stat().st_size != total or digest_file(archive, "md5") != spec["md5"]:
        raise ValueError("GenePT archive does not match the official MD5/size.")
    directory = ROOT / spec["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    known = {item["path"]: item for item in json.loads(MANIFEST.read_text())["files"]} if MANIFEST.exists() else {}
    with zipfile.ZipFile(archive) as packed:
        for entry in packed.infolist():
            if entry.is_dir() or "__MACOSX" in entry.filename:
                continue
            target = directory / Path(entry.filename).name
            if target.exists() and target.stat().st_size == entry.file_size:
                record = known.get(str(target.relative_to(ROOT)))
                if record:
                    if digest_file(target) != record["sha256"]:
                        raise ValueError(f"Extracted GenePT file differs from its recorded SHA-256: {target}")
                    continue
            with packed.open(entry) as source, target.open("wb") as sink:
                for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                    sink.write(block)  # ZIP CRC is checked at end of the member.
    print("GenePT official MD5 verified", flush=True)


def langcell():
    spec = REGISTRY["LangCell"]
    for item in spec["files"]:
        google_file(item["drive_id"], item["path"], item.get("bytes"))
    destination = ROOT / spec["tokenizer"]
    if not (destination / "vocab.txt").exists():
        # Tokenizer dependencies are already part of the isolated models environment.
        code = ("from transformers import BertTokenizer; "
                f"t=BertTokenizer.from_pretrained({spec['tokenizer_source']!r}); "
                "t.add_special_tokens({'bos_token':'[DEC]'}); "
                "t.add_special_tokens({'additional_special_tokens':['[ENC]']}); "
                f"t.save_pretrained({str(destination)!r})")
        subprocess.run([str(ROOT / ".envs/models/bin/python"), "-c", code], check=True)


def write_manifest():
    records = []
    for name in ["scELMo", "GenePT", "LangCell"]:
        folder = ROOT / "LLM_pilot/assets" / name
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.name.endswith((".part", ".assembled")):
                continue
            if path.name.startswith("."):
                continue
            if path.name == "asset_manifest.json":
                continue  # Preserve local notes; they are not downloaded model weights.
            records.append({"model": name, "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                            "sha256": digest_file(path), "official_source": REGISTRY[name]["source"]})
    MANIFEST.write_text(json.dumps({"recorded_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
                                    "files": records, "genept_published_md5": REGISTRY["GenePT"]["md5"],
                                    "biolord": {"pretrained_checkpoint": None, "requires_dataset_training": True}}, indent=2) + "\n")
    print("Recorded", len(records), "downloaded files in LLM_pilot/assets/manifest.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["all", "scelmo", "genept", "langcell"], default="all")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()
    if args.only in ["all", "scelmo"]:
        item = REGISTRY["scELMo"]
        google_file(item["drive_id"], item["path"], item.get("bytes"))
    if args.only in ["all", "genept"]:
        genept(args.workers)
    if args.only in ["all", "langcell"]:
        langcell()
    write_manifest()


if __name__ == "__main__":
    main()
