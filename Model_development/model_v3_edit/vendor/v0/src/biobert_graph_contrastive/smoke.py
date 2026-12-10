"""A labelled SYNTHETIC wiring/gradient check, never a biological performance run."""
import json
import numpy as np
import pandas as pd
import torch
from .model import GenePriorPretrainer,TextGraphDiseaseModel,expression_weighted_readout
from .objectives import joint_disease_loss,donor_supcon_loss,balanced_classification_loss
from .data import DonorBagSampler,validate_donor_split
from .pipeline import seed_everything,prepare_output,write_json,tensor_sha


def _gradient_flags(model):
    return {name:any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in module.parameters())
            for name,module in {"first_encoder":model.prior.encoder,"second_encoder":model.disease_encoder,
                                "projection_head":model.projection_head,"diagnosis_decoder":model.diagnosis_decoder}.items()}


def run_smoke(output,seed=20261126,num_classes=3):
    if num_classes<2:raise ValueError("at least two synthetic classes are required")
    seed_everything(seed)
    output=prepare_output(output)
    rng=np.random.default_rng(seed);genes=16
    # These are random TEST features, not BioBERT embeddings of real genes.
    text=torch.randn(genes,24)
    edges=torch.tensor([[i for i in range(genes)],[((i+1)%genes) for i in range(genes)]])
    first=GenePriorPretrainer(text,edges,hidden_dim=16,layers=2,dropout=.1)
    optimizer=torch.optim.AdamW(first.parameters(),lr=1e-3)
    generator=torch.Generator().manual_seed(seed)
    history=[]
    for step in range(12):
        optimizer.zero_grad(set_to_none=True)
        loss=first.pretraining_loss(generator=generator)
        loss["loss"].backward();optimizer.step()
        history.append({"stage":"synthetic_prior","update":step+1,"loss":float(loss["loss"].detach())})
    model=TextGraphDiseaseModel(first.export_frozen_prior(),disease_dim=12,projection_dim=8,dropout=.1,num_classes=num_classes)
    model.train()
    original_prior={name:tensor_sha(value) for name,value in model.prior.state_dict().items()}
    rows=[];counts=[]
    donors=[f"synthetic_{i}" for i in range(4*num_classes)]
    for i,donor in enumerate(donors):
        for typ in ["type_A","type_B"]:
            for context in ["context_1","context_2"]:
                for cell in range(6):
                    rate=np.full(genes,3.)
                    rate[:4]+=2*(i%num_classes);rate[4:8]+=2*(typ=="type_B")
                    counts.append(rng.poisson(rate)+1)
                    rows.append({"cell_id":f"{donor}/{typ}/{context}/{cell}","donor_id":donor,
                        "diagnosis":i%num_classes,"cell_type":typ,"context":context})
    metadata=pd.DataFrame(rows)
    with torch.no_grad():readouts=expression_weighted_readout(torch.tensor(np.asarray(counts),dtype=torch.float32),model.prior()).numpy()
    split=validate_donor_split(metadata,donors[:3*num_classes],[],donors[3*num_classes:],num_classes=num_classes)
    sampler=DonorBagSampler(readouts,metadata,donors[:3*num_classes],cells_per_bag=4,min_cells=4,donors_per_class=2,seed=seed,num_classes=num_classes)
    batch=sampler.sample();trace={}
    for name in ["contrastive","classification"]:
        model.zero_grad(set_to_none=True)
        predictions=model.forward_readout_bags(batch["readouts"],batch["cell_mask"])
        if name=="contrastive":
            value=donor_supcon_loss(predictions["contrastive_embedding"],batch["labels"],batch["donor_ids"],batch["cell_types"],batch["contexts"],num_classes=num_classes)["loss"]
        else:value=balanced_classification_loss(predictions["logits"],batch["labels"])
        value.backward();trace[name]=_gradient_flags(model)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3)
    used=set()
    for step in range(24):
        model.train();optimizer.zero_grad(set_to_none=True);batch=sampler.sample()
        used.update(batch["donor_ids"])
        out=model.forward_readout_bags(batch["readouts"],batch["cell_mask"])
        loss=joint_disease_loss(out,batch["labels"],batch["donor_ids"],batch["cell_types"],batch["contexts"])
        loss["loss"].backward();optimizer.step()
        history.append({"stage":"synthetic_disease","update":step+1,"loss":float(loss["loss"].detach())})
    expected={"contrastive":{"first_encoder":False,"second_encoder":True,"projection_head":True,"diagnosis_decoder":False},
              "classification":{"first_encoder":False,"second_encoder":True,"projection_head":False,"diagnosis_decoder":True}}
    checks={"gradient_routing_matches_design":trace==expected,
        "first_encoder_and_text_unchanged":original_prior=={n:tensor_sha(v) for n,v in model.prior.state_dict().items()},
        "first_encoder_stays_eval":all(not m.training for m in model.prior.modules()),
        "no_heldout_donor_sampled":not (used & set(donors[3*num_classes:])),
        "finite_training_losses":all(np.isfinite(row["loss"]) for row in history)}
    pd.DataFrame(history).to_csv(output/"synthetic_training.tsv",sep="\t",index=False)
    torch.save({"scope":"synthetic_smoke_only_not_a_biologically_trained_model","state_dict":model.state_dict()},output/"synthetic_smoke_checkpoint.pt")
    report={"scope":"synthetic_wiring_gradient_and_split_check_only","passed":all(checks.values()),
        "actual_BioBERT_weights_used":False,"real_gene_graph_used":False,"real_cohort_used":False,
        "biological_performance_claim":False,"num_classes":num_classes,"synthetic_first_encoder_updates":12,"synthetic_second_encoder_updates":24,
        "gradient_flow":trace,"checks":checks,"donor_split":split,"sampler":sampler.manifest,
        "device":"cpu","torch_version":str(torch.__version__)}
    write_json(output/"validation.json",report)
    if not report["passed"]:raise RuntimeError("synthetic pipeline verification failed")
    return report
