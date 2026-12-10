"""Scientific boundaries of the corrected-expression five-version adapters."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scvi3000_comparison.models import make_classifier, build_readout, disease_update
from all_brain_model import AllBrainDiseaseModel
from disease_prior.model import DiseasePriorClassifier
from disease_transformer.model import DiseaseTransformerClassifier


def inputs():
    rng = np.random.default_rng(42)
    genes = rng.normal(size=(11,128)).astype(np.float32)
    diseases = rng.normal(size=(2,128)).astype(np.float32)
    x = rng.uniform(.01,5,size=(4,11)).astype(np.float32)
    return x, genes, diseases


class ReadoutTests(unittest.TestCase):
    def test_corrected_values_are_used_directly_without_another_log(self):
        x, genes, diseases = inputs()
        expected = x @ genes / x.sum(1,keepdims=True)
        for version in ("v0","v1","v3","v4"):
            result = build_readout(version,x,genes,diseases)
            np.testing.assert_allclose(result,expected,rtol=2e-6,atol=2e-6)
            self.assertEqual(result.dtype,np.float32)
        logged = np.log1p(x) @ genes / np.log1p(x).sum(1,keepdims=True)
        self.assertGreater(float(np.max(np.abs(expected-logged))),.02)

    def test_every_version_is_invariant_to_cellwise_expression_rescaling(self):
        x, genes, diseases = inputs()
        scaled = x * np.array([.02,7,23,.4],dtype=np.float32)[:,None]
        for version in ("v0","v1","v2","v3","v4"):
            np.testing.assert_allclose(build_readout(version,x,genes,diseases),
                build_readout(version,scaled,genes,diseases),rtol=3e-6,atol=3e-6)

    def test_v2_has_exact_global_and_two_fixed_query_tokens(self):
        x, genes, diseases = inputs()
        result=build_readout("v2",x,genes,diseases).reshape(len(x),3,128)
        expected_global=build_readout("v3",x,genes,diseases)
        np.testing.assert_allclose(result[:,0],expected_global,atol=2e-6,rtol=2e-6)
        h=genes.astype(np.float64);h/=np.linalg.norm(h,axis=1,keepdims=True)
        p=diseases.astype(np.float64);p/=np.linalg.norm(p,axis=1,keepdims=True)
        scores=p@h.T/.1
        alpha=np.exp(scores-scores.max(1,keepdims=True))
        for d in range(2):
            weights=x*alpha[d]
            expected=weights@genes/weights.sum(1,keepdims=True)
            np.testing.assert_allclose(result[:,d+1],expected,atol=2e-6,rtol=2e-6)

    def test_invalid_expression_or_prior_order_shape_is_rejected(self):
        x, genes, diseases = inputs()
        for bad in (np.zeros_like(x), np.full_like(x,np.nan), -x):
            with self.assertRaises(ValueError):build_readout("v3",bad,genes,diseases)
        with self.assertRaises(ValueError):build_readout("v2",x,genes,diseases[:1])
        with self.assertRaises(ValueError):build_readout("v0",x,genes[:3],None)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def factory(self,version):
        _,genes,diseases=inputs()
        dim=384 if version=="v2" else 128
        return make_classifier(version,genes,None if version=="v0" else diseases,
            np.zeros(dim,dtype=np.float32),np.ones(dim,dtype=np.float32))

    def test_native_architectures_and_no_extra_SysVI_features(self):
        for version in ("v0","v1","v2","v3","v4"):
            torch.manual_seed(7)
            model=self.factory(version)
            expected=AllBrainDiseaseModel if version=="v0" else (
                DiseaseTransformerClassifier if version=="v2" else DiseasePriorClassifier)
            self.assertIs(type(model),expected)
            self.assertEqual(model.scvi_version,version)
            self.assertEqual(model.num_classes,3)
            self.assertEqual(model.train_mean.numel(),384 if version=="v2" else 128)
            self.assertFalse(any("sysvi" in name.lower() for name,_ in model.named_parameters()))
            self.assertFalse(model.prior.gene_embeddings.requires_grad)
            if version=="v2":
                self.assertEqual(model.token_count,7)
                self.assertEqual(model.variant,"transformer_real")

    def test_native_checkpoint_reconstruction_stays_compatible(self):
        for version in ("v0","v1","v2","v3","v4"):
            model=self.factory(version).eval()
            checkpoint=dict(state_dict=model.state_dict(),architecture=model.architecture)
            restored=type(model).from_checkpoint(checkpoint).eval()
            width=384 if version=="v2" else 128
            values=torch.randn(4,width)
            with torch.no_grad():
                a=model.forward_readout_cells(values)["cell_embedding"]
                b=restored.forward_readout_cells(values)["cell_embedding"]
            self.assertTrue(torch.equal(a,b))

    def batch(self,width):
        return dict(readouts=torch.randn(6,3,width),cell_mask=torch.ones(6,3,dtype=torch.bool),
            labels=torch.tensor([0,0,1,1,2,2]),donor_ids=[f"D{i}" for i in range(6)],
            cell_types=["L2/3 IT"]*6,contexts=["PFC"]*6)

    def test_each_native_loss_updates_its_projection_and_pairs_sampler_draws(self):
        for version in ("v0","v1","v2","v3","v4"):
            torch.manual_seed(9)
            model=self.factory(version)
            batch=self.batch(384 if version=="v2" else 128)
            calls=[]
            class Sampler:
                def classification_batch(self):calls.append("CE");return batch
                def contrastive_batch(self):calls.append("CL");return batch
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
            before=model.projection_head[0].weight.detach().clone()
            result=disease_update(model,Sampler(),optimizer,"cpu",
                SimpleNamespace(contrastive_weight=.1,temperature=.1))
            self.assertEqual(calls,["CE","CL"])
            self.assertEqual(result["valid_contrastive_anchors"],6)
            self.assertGreater(result["contrastive_loss"],0)
            self.assertAlmostEqual(result["loss"],result["classification_loss"]+
                .1*result["contrastive_loss"],places=5)
            self.assertTrue(torch.isfinite(torch.tensor(result["loss"])))
            self.assertFalse(torch.equal(before,model.projection_head[0].weight))
            self.assertIsNone(model.prior.gene_embeddings.grad)
            self.assertEqual(result["contrastive_kind"],
                "disease_prototype_NCE" if version=="v2" else "donor_SupCon")

    def test_v2_discards_invalid_donor_contrastive_payload_but_consumes_it(self):
        model=self.factory("v2")
        batch=self.batch(384)
        calls=[]
        class Sampler:
            def classification_batch(self):calls.append("CE");return batch
            def contrastive_batch(self):calls.append("CL");return {"unused":object()}
        result=disease_update(model,Sampler(),torch.optim.AdamW(model.parameters(),lr=1e-4),
            "cpu",dict(contrastive_weight=.1,temperature=.1))
        self.assertEqual(calls,["CE","CL"])
        self.assertEqual(result["contrastive_kind"],"disease_prototype_NCE")
        self.assertEqual(result["valid_contrastive_anchors"],6)


if __name__ == "__main__":unittest.main()
