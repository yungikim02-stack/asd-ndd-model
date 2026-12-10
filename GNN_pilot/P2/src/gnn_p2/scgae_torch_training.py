"""Separate P2 native-Spektral-equations Torch backend; no core-file edits.

Reuse the P2 sampler, loss, optimizer/update loop via an explicit dispatch alias.
Copy encoder initialization from actual TensorFlow layers, then use PyTorch
AdamW/dropout RNG without claiming the legacy TF optimization trajectory.
"""
from __future__ import annotations
import hashlib,inspect,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from asd_ndd.gnn_benchmark.encoders import configuration,build_scgae_full
from asd_ndd.gnn_benchmark.execution import load_execution_data
from asd_ndd.gnn_benchmark.data import write_json,sha256_file
from asd_ndd.gnn_benchmark.scgae_torch import ScGAETorchEncoder,Spektral06GraphAttention,canonical_sparse_edges,segment_softmax
from asd_ndd.gnn_benchmark.scgae_scaling import fit_gene_scaling
from .runtime import FrozenPredictor
LEGACY_BACKEND='spektral_equations_torch_v1'
BACKEND='spektral_equations_torch_scaled_v2'
PREPROCESSING_BACKEND='scgae_global_zscore_v1'
DISPATCH_MODEL='scgae_torch'

def equation_sha256():
    text='\n'.join(inspect.getsource(v) for v in [canonical_sparse_edges,segment_softmax,Spektral06GraphAttention,ScGAETorchEncoder])
    return hashlib.sha256(text.encode()).hexdigest()

class ScGAETorchRuntime(nn.Module):
    def __init__(self,data,config=None,device='cpu',native_initialization=True):
        super().__init__()
        self.config=configuration(config);self.device_name=device;self.contexts=data['contexts']
        rows=np.stack([c['indices'] for c in self.contexts]);valid=np.stack([c['valid_mask'] for c in self.contexts])
        real=rows[valid];order=np.argsort(real)
        if not np.array_equal(real[order],np.arange(len(data['obs']))):raise ValueError('Every real cell must be output once.')
        self.n_genes=data['x'].shape[1];self.output_dim=int(self.config['latent_dim'])
        self.scaling_enabled=bool(self.config.get('scgae_scale',False))
        if self.scaling_enabled:
            mean,std=fit_gene_scaling(data['x'])
            self.register_buffer('scale_mean',torch.tensor(mean,dtype=torch.float64))
            self.register_buffer('scale_std',torch.tensor(std,dtype=torch.float64))
        if native_initialization:
            import tensorflow as tf
            tf.config.set_visible_devices([],'GPU')
            try:
                tf.config.threading.set_intra_op_parallelism_threads(int(self.config.get('tf_threads',2)))
                tf.config.threading.set_inter_op_parallelism_threads(1)
            except RuntimeError:pass
            # Keras's unseeded attention initializers also consume Python's RNG.
            # Seeding TensorFlow alone does not reproduce fresh-process weights.
            tf.keras.utils.set_random_seed(int(self.config.get('scgae_initialization_seed',20261111)))
            native=build_scgae_full(self.n_genes,len(rows[0]),self.config).encoder
            self.port=ScGAETorchEncoder.from_tensorflow(native)
            source_layers=[v for v in native.layers if type(v).__name__=='GraphAttention'];mapping=[]
            for i,(source,target) in enumerate(zip(source_layers,self.port.layers)):
                for name in ['kernel','attn_kernel_self','attn_kernel_neighs','bias']:
                    if getattr(target,name,None) is None:continue
                    a=np.asarray(getattr(source,name).numpy());b=getattr(target,name).detach().numpy()
                    if not np.array_equal(a,b):raise ValueError('Native initialization changed values.')
                    mapping.append({'parameter':f'layers.{i}.{name}','shape':list(a.shape),'sha256':hashlib.sha256(a.tobytes()).hexdigest(),'copied_bitwise_without_transposition':True})
            self.initialization_mapping={'source':'actually constructed native TensorFlow/Spektral encoder','seed':int(self.config.get('scgae_initialization_seed',20261111)),'seed_policy':'tf.keras.utils.set_random_seed: Python random + NumPy + TensorFlow; Torch seeded by common trainer','parameters':mapping,'all_bitwise_equal':True,'head_initializer':'torch.nn.Linear, as other P2 Torch models'}
        else:
            hidden=int(self.config['scgae_hidden'])
            self.port=ScGAETorchEncoder([Spektral06GraphAttention(self.n_genes,hidden,heads=1,dropout_rate=.5,activation='relu'),Spektral06GraphAttention(hidden,self.output_dim,heads=1,dropout_rate=.5,activation='linear')],input_dropout=.2)
            self.initialization_mapping={'source':'saved checkpoint; constructor values are overwritten'}
        edges=np.concatenate([np.asarray(c['edge_index'])+i*len(rows[0]) for i,c in enumerate(self.contexts)],axis=1)
        self.register_buffer('rows',torch.tensor(rows,dtype=torch.long));self.register_buffer('valid',torch.tensor(valid,dtype=torch.bool));self.register_buffer('order',torch.tensor(order,dtype=torch.long))
        self.register_buffer('edge_index',canonical_sparse_edges(torch.tensor(edges,dtype=torch.long),rows.size))
        for block,c in enumerate(self.contexts):self.register_buffer(f'context_edge_{block:03d}',canonical_sparse_edges(torch.tensor(c['edge_index'],dtype=torch.long),len(c['indices'])))
        self.to(device)
    def scale_input(self,x):
        if not self.scaling_enabled:return x
        # Scanpy scales a float32 matrix in-place: round after subtraction, then
        # after division. Retain both rounds, using its float64 fitted stats.
        centered=(x.to(torch.float64)-self.scale_mean).to(torch.float32)
        return (centered.to(torch.float64)/self.scale_std).to(torch.float32)
    def forward(self,x,indices=None):
        if not torch.is_tensor(x):x=torch.as_tensor(np.asarray(x).copy(),dtype=torch.float32,device=self.device_name)
        x=self.scale_input(x)
        z=self.port(x[self.rows].reshape(-1,self.n_genes),self.edge_index,canonical=True)
        z=z.reshape(*self.rows.shape,self.output_dim)[self.valid][self.order]
        return z if indices is None else z[indices]
    def encode_context(self,x,block):
        if not torch.is_tensor(x):x=torch.as_tensor(np.asarray(x).copy(),dtype=torch.float32,device=self.device_name)
        x=self.scale_input(x)
        return self.port(x,getattr(self,f'context_edge_{int(block):03d}'),canonical=True)

class PortPredictor(FrozenPredictor):
    backend=BACKEND
    model_name='scgae'
    def encode_all(self):
        self.encoder.eval()
        with torch.no_grad():return self.encoder(np.asarray(self.data['x'])).cpu().numpy()

def _backend_metadata(config):
    import asd_ndd.gnn_benchmark.scgae_torch as source
    import asd_ndd.gnn_benchmark.scgae_scaling as scaling_source
    return {'backend':BACKEND,'encoder_backend':BACKEND,'preprocessing_backend':PREPROCESSING_BACKEND,'scaling_source_sha256':sha256_file(Path(scaling_source.__file__)),'scaling_fit_scope':'all real full-cohort cells, label-free; transductive expression protocol','scaling_ddof':1,'zero_std_replacement':1,'scaling_clipping':None,'scaling_frozen_for_inference_and_perturbations':True,'backend_source_sha256':sha256_file(Path(__file__)),'port_source_sha256':sha256_file(Path(source.__file__)),'port_equations_sha256':equation_sha256(),'native_initialization':'actual TF GraphAttention variables copied without layout changes','initialization_seed_policy':'tf.keras.utils.set_random_seed: Python random + NumPy + TensorFlow; Torch seeded by common trainer','initial_encoder_weights_saved':True,'initialization_state_scope':'all learnable encoder weights; immutable context buffers reconstructed from execution_manifest','optimizer':'torch.optim.AdamW','optimizer_epsilon':1e-8,'legacy_tensorflow_optimizer_trajectory_equivalence_claimed':False,'training_dropout_rng':'PyTorch, not TensorFlow','input_dropout':.2,'attention_dropout':[.5,.5],'uses_PyG_GATConv':False,'dispatch_model':DISPATCH_MODEL,'common_core_sources_modified':False,'config':config}

def train(prepared,split_id,seed,updates,out,device='cpu',threads=4,config=None):
    from . import training
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    c=configuration(config);c.update(scgae_initialization_seed=int(seed),tf_threads=int(threads),loss_bag_size=int(c.get('loss_bag_size',8)),scgae_scale=True)
    # Keep the outer bounded-CUDA/AST execution provenance untouched.
    backend=_backend_metadata(c);sidecar=out/'encoder_backend.json'
    if sidecar.exists():
        previous=json.loads(sidecar.read_text())
        for key in ['backend','backend_source_sha256','port_equations_sha256']:
            if previous.get(key)!=backend[key]:raise ValueError(f'Refusing backend/source-mismatched resume: {key}')
    elif (out/'manifest.json').exists():raise ValueError('Run has no exact-port provenance; use a new output directory.')
    write_json(sidecar,backend)
    callable_train=training.train
    namespace=callable_train.__globals__;original=namespace['TorchEncoder']
    def dispatch(model,data,configuration_arg=None,device_arg='cpu'):
        if model!=DISPATCH_MODEL:return original(model,data,configuration_arg,device_arg)
        encoder=ScGAETorchRuntime(data,configuration_arg,device_arg,native_initialization=True)
        stats_file=out/'scaling_stats.npz';stats_meta=out/'scaling.json'
        mean=encoder.scale_mean.detach().cpu().numpy();std=encoder.scale_std.detach().cpu().numpy()
        if stats_file.exists():
            with np.load(stats_file) as previous:
                if not np.array_equal(mean,previous['mean']) or not np.array_equal(std,previous['std']):raise ValueError('Frozen scaling statistics changed on resume.')
        else:np.savez(stats_file,mean=mean,std=std)
        scaling={'preprocessing_backend':PREPROCESSING_BACKEND,'fit_scope':backend['scaling_fit_scope'],'diagnosis_labels_used':False,'ddof':1,'zero_std_replacement':1,'clipping':None,'n_cells':len(data['obs']),'n_genes':len(mean),'stats_sha256':sha256_file(stats_file),'execution_manifest_sha256':sha256_file(Path(data['root'])/'execution_manifest.json'),'x512_sha256':sha256_file(Path(data['root'])/'x512.npy'),'checkpoint_buffers':['scale_mean','scale_std'],'frozen_for_forward_encode_context_and_perturbations':True,'estimator':'NumPy float64 mean/std(axis=0,ddof=1); frozen fit over all real cohort cells','application':'float32 subtraction then float32 division, float64 fitted statistics','scaling_source_sha256':backend['scaling_source_sha256']}
        if stats_meta.exists() and json.loads(stats_meta.read_text())!=scaling:raise ValueError('Scaling provenance changed on resume.')
        write_json(stats_meta,scaling)
        write_json(out/'initialization_mapping.json',encoder.initialization_mapping)
        initial_state=out/'initial_encoder_state.pt'
        if not initial_state.exists():
            torch.save({'encoder':{name:parameter.detach().cpu().clone() for name,parameter in encoder.named_parameters()},'seed_policy':backend['initialization_seed_policy'],'seed':int(seed),'config':configuration_arg,'execution_manifest_sha256':sha256_file(Path(data['root'])/'execution_manifest.json'),'scope':backend['initialization_state_scope']},initial_state)
        return encoder
    namespace['TorchEncoder']=dispatch
    try:result=callable_train(prepared,DISPATCH_MODEL,split_id,seed,updates,out,device,threads,c)
    finally:namespace['TorchEncoder']=original
    result.update(model='scgae',backend=BACKEND,encoder_backend=BACKEND,preprocessing_backend=PREPROCESSING_BACKEND,training_dispatch_model=DISPATCH_MODEL,backend_provenance=backend,optimizer_epsilon=1e-8,optimizer_trajectory_equals_legacy_tf=False,initial_encoder_state_sha256=sha256_file(out/'initial_encoder_state.pt'),scaling_stats_sha256=sha256_file(out/'scaling_stats.npz'),scaling_provenance_sha256=sha256_file(out/'scaling.json'))
    write_json(out/'manifest.json',result);write_json(out/'status.json',result)
    return result

def load_predictor(run_dir,prepared_dir=None,device='cpu'):
    out=Path(run_dir);metadata=json.loads((out/'manifest.json').read_text())
    declared=metadata.get('encoder_backend',metadata.get('backend'))
    if declared not in {BACKEND,LEGACY_BACKEND}:raise ValueError('Not a supported exact Spektral-equations Torch run.')
    scaled=declared==BACKEND
    if bool(metadata['config'].get('scgae_scale',False))!=scaled:raise ValueError('Scaling flag and declared encoder backend disagree.')
    data=load_execution_data(prepared_dir or metadata['prepared'])
    if metadata.get('execution_manifest_sha256')!=sha256_file(Path(data['root'])/'execution_manifest.json'):raise ValueError('Execution genes/context changed.')
    if metadata['backend_provenance']['port_equations_sha256']!=equation_sha256():raise ValueError('Encoder equations changed since training.')
    encoder=ScGAETorchRuntime(data,metadata['config'],device,native_initialization=False)
    checkpoint=torch.load(out/'checkpoint.pt',map_location=device);encoder.load_state_dict(checkpoint['encoder']);encoder.eval()
    if scaled:
        scaling=json.loads((out/'scaling.json').read_text())
        if metadata.get('preprocessing_backend')!=PREPROCESSING_BACKEND or scaling.get('preprocessing_backend')!=PREPROCESSING_BACKEND:raise ValueError('Scaled preprocessing provenance is missing.')
        if scaling['stats_sha256']!=sha256_file(out/'scaling_stats.npz') or scaling['stats_sha256']!=metadata['scaling_stats_sha256'] or metadata['scaling_provenance_sha256']!=sha256_file(out/'scaling.json'):raise ValueError('Frozen scaling statistics/provenance changed.')
        if scaling['x512_sha256']!=sha256_file(Path(data['root'])/'x512.npy'):raise ValueError('Scaling-fit expression cohort changed.')
        with np.load(out/'scaling_stats.npz') as stats:
            if not np.array_equal(stats['mean'],encoder.scale_mean.detach().cpu().numpy()) or not np.array_equal(stats['std'],encoder.scale_std.detach().cpu().numpy()):raise ValueError('Checkpoint scaling buffers disagree with frozen sidecar statistics.')
    predictor=PortPredictor(encoder,data,np.load(out/'embedding.npy'),DISPATCH_MODEL,device)
    predictor.backend=declared
    return predictor
