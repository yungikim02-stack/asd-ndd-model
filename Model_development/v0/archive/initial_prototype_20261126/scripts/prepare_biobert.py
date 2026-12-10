#!/usr/bin/env python3
"""Download the public BioBERT checkpoint at a pinned upstream revision."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import urllib.request

MODEL="dmis-lab/biobert-base-cased-v1.2"
REVISION="67c9c25b46986521ca33df05d8540da1210b3256"
HERE=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"assets/biobert_base_cased_v1_2")
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    api=f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true"
    with urllib.request.urlopen(api,timeout=60) as response:metadata=json.load(response)
    if metadata.get("sha")!=REVISION:raise RuntimeError("upstream checkpoint revision changed")
    records={entry["rfilename"]:entry for entry in metadata["siblings"]}
    result=[]
    for name in ["config.json","vocab.txt","pytorch_model.bin"]:
        target=args.output/name;entry=records[name];expected=entry.get("lfs",{}).get("sha256")
        expected_size=entry.get("size")
        if target.exists():
            if expected_size is not None and target.stat().st_size!=expected_size:raise RuntimeError(f"existing file has wrong size: {target}")
            actual=digest(target)
            if expected and actual!=expected:raise RuntimeError(f"existing checkpoint checksum mismatch: {target}")
        else:
            temporary=target.with_suffix(target.suffix+".partial")
            request=urllib.request.Request(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}",headers={"User-Agent":"ASD-NDD-research-model-preparation"})
            h=hashlib.sha256();size=0
            with urllib.request.urlopen(request,timeout=120) as response,temporary.open("wb") as stream:
                while True:
                    chunk=response.read(1024*1024)
                    if not chunk:break
                    stream.write(chunk);h.update(chunk);size+=len(chunk)
            actual=h.hexdigest()
            if expected_size is not None and size!=expected_size:raise RuntimeError(f"download size mismatch: {name}")
            if expected and actual!=expected:raise RuntimeError(f"download checksum mismatch: {name}")
            os.replace(temporary,target)
        result.append({"file":name,"bytes":target.stat().st_size,"sha256":actual,"upstream_lfs_sha256":expected})
        print(json.dumps(result[-1]),flush=True)
    manifest={"model":MODEL,"revision":REVISION,"files":result,"weights_modified":False,"training_performed":False}
    (args.output/"asset_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":main()
