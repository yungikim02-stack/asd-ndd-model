"""Diagnosis-supervised contrastive loss with explicit independent-group masks."""
import math
import torch
from torch.nn import functional as F


def _codes(values, count, device, name):
    if isinstance(values, torch.Tensor):
        if values.ndim != 1 or len(values) != count:
            raise ValueError(f"{name} must have one value per donor bag")
        if values.dtype.is_floating_point and not torch.isfinite(values).all():
            raise ValueError(f"{name} contains missing values")
        return values.to(device)
    values = list(values)
    if len(values) != count or any(v is None or not str(v).strip() or (isinstance(v,float) and not math.isfinite(v)) for v in values):
        raise ValueError(f"{name} must have one nonmissing value per donor bag")
    lookup = {v:i for i,v in enumerate(dict.fromkeys(values))}
    return torch.tensor([lookup[v] for v in values],device=device)


def _validate_class_labels(labels, num_classes):
    if not isinstance(num_classes,int) or isinstance(num_classes,bool) or num_classes<2:
        raise ValueError("num_classes must be an integer >= 2")
    labels=torch.as_tensor(labels)
    if labels.ndim!=1 or not torch.isfinite(labels).all() or not ((labels>=0)&(labels<num_classes)&(labels==labels.long())).all():
        raise ValueError("diagnosis labels must be integer class indices in [0, num_classes)")
    return labels


def donor_contrastive_masks(labels, donor_ids, cell_types, contexts, num_classes=2):
    labels = _validate_class_labels(labels,num_classes)
    n = len(labels);device = labels.device
    donors = _codes(donor_ids,n,device,"donor_ids")
    types = _codes(cell_types,n,device,"cell_types")
    context = _codes(contexts,n,device,"contexts")
    same_donor = donors[:,None]==donors[None,:]
    same_label = labels[:,None]==labels[None,:]
    if (same_donor & ~same_label).any():
        raise ValueError("a donor/line cannot have conflicting diagnosis labels")
    candidates = ~same_donor & (types[:,None]==types[None,:]) & (context[:,None]==context[None,:])
    positives = candidates & same_label
    negatives = candidates & ~same_label
    return {"candidates":candidates,"positives":positives,"negatives":negatives,
            "valid_anchors":positives.any(dim=1)&negatives.any(dim=1)}


def donor_supcon_loss(embeddings, labels, donor_ids, cell_types, contexts, temperature=.1, empty="raise", num_classes=2):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("contrastive temperature must be positive")
    if empty not in ("raise","skip"):
        raise ValueError("empty policy must be raise or skip")
    if embeddings.ndim != 2 or not torch.isfinite(embeddings).all() or (embeddings.norm(dim=1)==0).any():
        raise ValueError("contrastive embeddings must be finite nonzero vectors")
    labels = torch.as_tensor(labels,device=embeddings.device)
    if len(labels) != len(embeddings):
        raise ValueError("one diagnosis is required per embedding")
    masks = donor_contrastive_masks(labels,donor_ids,cell_types,contexts,num_classes=num_classes)
    valid = masks["valid_anchors"]
    diagnostics = {"valid_anchors":int(valid.sum().item()),"excluded_anchors":int((~valid).sum().item())}
    if not valid.any():
        if empty=="raise":
            raise ValueError("no valid contrastive anchors: need another same-diagnosis donor AND an opposite-diagnosis donor in the same type/context")
        return {"loss":embeddings.sum()*0.,**diagnostics}
    z = F.normalize(embeddings,dim=1)
    logits = (z[valid] @ z.T)/temperature
    candidates = masks["candidates"][valid]
    positive = masks["positives"][valid]
    log_denominator = torch.logsumexp(logits.masked_fill(~candidates,float("-inf")),dim=1,keepdim=True)
    log_probability = logits-log_denominator
    # SupCon averages each positive log-probability OUTSIDE the logarithm.
    losses = -log_probability.masked_fill(~positive,0.).sum(dim=1)/positive.sum(dim=1)
    return {"loss":losses.mean(),**diagnostics}


def balanced_diagnosis_loss(logits, labels):
    labels = torch.as_tensor(labels,device=logits.device,dtype=logits.dtype)
    if logits.ndim != 1 or labels.shape != logits.shape or not torch.isfinite(logits).all() or not ((labels==0)|(labels==1)).all():
        raise ValueError("binary labels and finite logits must have the same one-dimensional shape")
    if not (labels==0).any() or not (labels==1).any():
        raise ValueError("training batches require both diagnosis classes")
    values = F.binary_cross_entropy_with_logits(logits,labels,reduction="none")
    return .5*(values[labels==0].mean()+values[labels==1].mean())


def balanced_classification_loss(logits, labels):
    """Binary BCE or multiclass CE; each PRESENT class receives equal weight."""
    if logits.ndim==1:
        return balanced_diagnosis_loss(logits,labels)
    if logits.ndim!=2 or logits.shape[1]<2 or not torch.isfinite(logits).all():
        raise ValueError("classification logits must be finite [bags] or [bags, classes]")
    labels=_validate_class_labels(torch.as_tensor(labels,device=logits.device),logits.shape[1]).long()
    if len(labels)!=len(logits) or len(labels)==0:
        raise ValueError("one diagnosis is required per nonempty classifier output")
    values=F.cross_entropy(logits,labels,reduction="none")
    return torch.stack([values[labels==value].mean() for value in labels.unique()]).mean()


def joint_disease_loss(outputs, labels, donor_ids, cell_types, contexts, contrastive_weight=.1, classification_weight=1., temperature=.1):
    if not all(math.isfinite(v) and v>0 for v in [contrastive_weight,classification_weight]):
        raise ValueError("both selected disease losses require finite positive weights")
    num_classes=outputs["logits"].shape[1] if outputs["logits"].ndim==2 else 2
    contrastive = donor_supcon_loss(outputs["contrastive_embedding"],labels,donor_ids,cell_types,contexts,temperature,num_classes=num_classes)
    classification = balanced_classification_loss(outputs["logits"],labels)
    return {"loss":classification_weight*classification+contrastive_weight*contrastive["loss"],
            "classification_loss":classification,"contrastive_loss":contrastive["loss"],
            "valid_anchors":contrastive["valid_anchors"],"excluded_anchors":contrastive["excluded_anchors"]}


def separate_batch_disease_loss(contrastive_outputs, contrastive_batch,
        classification_outputs, classification_batch, contrastive_weight=.1,
        classification_weight=1., temperature=.1):
    """Use all train donors for CE, but only supported matched groups for SupCon."""
    if not all(math.isfinite(v) and v>0 for v in [contrastive_weight,classification_weight]):
        raise ValueError("both selected disease losses require finite positive weights")
    logits=classification_outputs["logits"]
    classes=logits.shape[1] if logits.ndim==2 else 2
    contrastive=donor_supcon_loss(contrastive_outputs["contrastive_embedding"],
        contrastive_batch["labels"],contrastive_batch["donor_ids"],
        contrastive_batch["cell_types"],contrastive_batch["contexts"],
        temperature=temperature,num_classes=classes)
    classification=balanced_classification_loss(logits,classification_batch["labels"])
    return {"loss":classification_weight*classification+contrastive_weight*contrastive["loss"],
        "classification_loss":classification,"contrastive_loss":contrastive["loss"],
        "valid_anchors":contrastive["valid_anchors"],"excluded_anchors":contrastive["excluded_anchors"]}
