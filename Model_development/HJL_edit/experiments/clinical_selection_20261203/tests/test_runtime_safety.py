"""The extra checkpoint observer cannot consume training RNG or test rows."""
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "v0/src"))
import runtime_helpers


@pytest.mark.parametrize("raise_during_evaluation", [False, True])
def test_clinical_observer_restores_training_rng_and_mode(monkeypatch, raise_during_evaluation):
    model = torch.nn.Linear(2, 2)
    model.train()
    fold = np.array([2, 1, 0, 2, 1, 0])
    seen = []

    def fake_embed(torch_arg, numpy_arg, observed_model, data, rows, *args):
        seen.extend(rows.tolist())
        observed_model.eval()
        random.random()
        np.random.random(8)
        torch.rand(8)
        if raise_during_evaluation:
            raise RuntimeError("injected evaluation failure")
        return np.zeros((len(fold), 2), dtype=np.float32)

    monkeypatch.setattr(runtime_helpers, "embed_rows", fake_embed)
    monkeypatch.setattr(runtime_helpers, "compute_clinical_selection_metrics",
                        lambda *args: {"clinical_macro": 0.75})
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    before_python = random.getstate()
    before_numpy = np.random.get_state()
    before_torch = torch.get_rng_state().clone()
    if raise_during_evaluation:
        with pytest.raises(RuntimeError, match="injected"):
            runtime_helpers.clinical_selection(torch, np, model, SimpleNamespace(), fold, {},
                                               "cpu", torch.float32, None)
    else:
        result = runtime_helpers.clinical_selection(torch, np, model, SimpleNamespace(), fold, {},
                                                    "cpu", torch.float32, None)
        assert result["clinical_macro"] == 0.75
    assert seen == [0, 1, 3, 4]
    assert model.training is True
    assert random.getstate() == before_python
    after_numpy = np.random.get_state()
    assert after_numpy[0] == before_numpy[0]
    np.testing.assert_array_equal(after_numpy[1], before_numpy[1])
    assert after_numpy[2:] == before_numpy[2:]
    assert torch.equal(torch.get_rng_state(), before_torch)
