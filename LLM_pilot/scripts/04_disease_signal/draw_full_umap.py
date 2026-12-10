#!/usr/bin/env python
"""Optional full-cell UMAP. Fit once per dataset/model and reuse every coordinate."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[key]='4'
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Common/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import umap
from asd_ndd.disease_signal.common import cli,load_obs,load_representation,folder,save_table,write_json

if __name__=='__main__':
    args,cfg=cli('Optional full-cell UMAP; no sampling; diagnostic visualization only')
    for dataset in ([args.dataset] if args.dataset else cfg['datasets']):
        obs=load_obs(cfg,dataset)
        for model in ([args.model] if args.model else cfg['models']):
            dest=folder(args.output,dataset,model)
            coordinate_file=dest/'artifacts/full_umap_coordinates.tsv.gz'
            if coordinate_file.exists():
                stored=pd.read_csv(coordinate_file,sep='\t')
                assert np.array_equal(stored.cell_id.to_numpy(),obs.index.to_numpy()),'Existing coordinates belong to different cells; use a new run folder'
                coordinates=stored[['x','y']].to_numpy()
            else:
                z,_=load_representation(cfg,dataset,model,obs)
                x=PCA(n_components=min(50,z.shape[1]),random_state=cfg['seed']).fit_transform(z)
                coordinates=umap.UMAP(random_state=cfg['seed'],n_jobs=1).fit_transform(x)
                save_table(pd.DataFrame({'cell_id':obs.index,'x':coordinates[:,0],'y':coordinates[:,1]}),coordinate_file)
            for key in ['condition','cell_type','donor_id','batch_capture','batch_sequencing','context']:
                fig,ax=plt.subplots(figsize=(8,6))
                values=obs[key].astype('category');order=np.random.default_rng(cfg['seed']).permutation(len(obs))
                ax.scatter(coordinates[order,0],coordinates[order,1],c=values.cat.codes.to_numpy()[order],s=2,linewidths=0,cmap='tab20',vmin=0,vmax=max(1,len(values.cat.categories)-1),rasterized=True)
                handles=[plt.Line2D([],[],marker='o',ls='',ms=4,color=plt.get_cmap('tab20')(i/max(1,len(values.cat.categories)-1)),label=str(v)) for i,v in enumerate(values.cat.categories)]
                ax.legend(handles=handles,bbox_to_anchor=(1.02,1),loc='upper left',fontsize=6)
                ax.set_title(f'{dataset} / {model} / {key}: all {len(obs):,} cells')
                fig.tight_layout();fig.savefig(dest/f'figures/full_umap_{key}.png',dpi=180);plt.close(fig)
            write_json(dest/'metrics/full_umap.json',dict(cells=len(obs),point_size=2,coordinates_reused=True,metric_use=False))
