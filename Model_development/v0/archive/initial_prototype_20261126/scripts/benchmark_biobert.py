#!/usr/bin/env python3
"""Time frozen BioBERT inference on a small random gene subset, CPU only."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel,AutoTokenizer

HERE=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nodes",type=Path,default=HERE/"assets/mapkg_20261126/nodes.tsv")
    p.add_argument("--model",type=Path,default=HERE/"assets/biobert_base_cased_v1_2")
    p.add_argument("--samples",type=int,default=128);p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--max-length",type=int,default=256)
    p.add_argument("--output",type=Path,default=HERE/"reports/biobert_cpu_benchmark_20261126.json")
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(args.threads)
    frame=pd.read_csv(args.nodes,sep="\t",dtype=str)
    chosen=np.random.default_rng(20261126).choice(len(frame),min(args.samples,len(frame)),replace=False)
    texts=frame.iloc[chosen].description.tolist()
    start=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True)
    model=AutoModel.from_pretrained(str(args.model),local_files_only=True).eval().requires_grad_(False)
    load_seconds=time.perf_counter()-start
    def encode(text):
        inputs=tokenizer(text,padding=True,truncation=True,max_length=args.max_length,return_tensors="pt")
        hidden=model(**inputs).last_hidden_state
        mask=inputs['attention_mask'].unsqueeze(-1).to(hidden.dtype)
        vector=(hidden*mask).sum(1)/mask.sum(1)
        if not torch.isfinite(vector).all():raise RuntimeError("nonfinite benchmark output")
    with torch.inference_mode():
        encode(texts[:args.batch_size])
        start=time.perf_counter()
        for first in range(0,len(texts),args.batch_size):encode(texts[first:first+args.batch_size])
        elapsed=time.perf_counter()-start
    report={"scope":"CPU-only small real-BioBERT inference benchmark; no parameter training",
        "actual_pretrained_BioBERT":True,"patient_expression_used":False,"device":"cpu",
        "threads":args.threads,"samples":len(texts),"node_population":len(frame),"batch_size":args.batch_size,
        "max_length":args.max_length,"load_seconds":load_seconds,"timed_encoding_seconds":elapsed,
        "genes_per_second":len(texts)/elapsed,"estimated_full_encoding_minutes":elapsed/len(texts)*len(frame)/60,
        "projection_is_estimate_not_a_completed_full_run":True}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":main()
