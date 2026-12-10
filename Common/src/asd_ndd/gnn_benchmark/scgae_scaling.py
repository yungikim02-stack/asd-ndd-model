"""Shared, label-free scGAE gene scaling for the P1/P2 preprocessing correction.

Statistics use full-cohort float64 arithmetic and unbiased variance (ddof=1).
Application reproduces the two float32 inplace rounds of Scanpy's native scale
path: subtract the frozen mean, then divide by the frozen standard deviation.
No clipping, extra cell filtering, gene reselection, or diagnostic labels occur.
"""
from __future__ import annotations

import numpy as np


def fit_gene_scaling(values):
    values=np.asarray(values)
    if values.ndim!=2 or len(values)<2:
        raise ValueError("Gene scaling needs a cell-by-gene matrix with at least two cells.")
    mean=np.mean(values,axis=0,dtype=np.float64)
    std=np.std(values,axis=0,ddof=1,dtype=np.float64)
    std[std==0]=1.
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
        raise ValueError("Invalid frozen gene-scaling statistics.")
    return mean,std


def scale_numpy(values,mean,std):
    result=np.array(values,dtype=np.float32,copy=True)
    result-=np.asarray(mean,dtype=np.float64)
    result/=np.asarray(std,dtype=np.float64)
    return result
