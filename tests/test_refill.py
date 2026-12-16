"""Numerical checks for the three consensus-residual scoring criteria.

Reference values are built from the *definition* of each counterfactual --
delete an expert, rebuild the mixture, measure the output shift -- rather than
from the closed forms the collector evaluates, so this independently checks
both the propositions and their implementation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from razor import metrics                                    # noqa: E402
from razor.adapters import get_adapter                       # noqa: E402
from razor.adapters.base import MoEAdapter, MoEContext, RouterSpec  # noqa: E402
from razor.collect import SaliencyCollector, _stable_deletions      # noqa: E402

H, I, E, K, T = 16, 32, 8, 3, 20


class Config:
    def __init__(self, **kw):
        self.model_type = "test_moe"
        self.num_experts = E
        self.num_experts_per_tok = K
        self.norm_topk_prob = True
        self.scoring_func = "softmax"
        for key, value in kw.items():
            setattr(self, key, value)


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, H) * 0.3)
        self.down_proj = nn.Parameter(torch.randn(E, H, I) * 0.3)
        self.num_experts = E
        self.act_fn = F.silu


class MoE(nn.Module):
    """Renormalized top-k routing with an optional routed-output scale."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(H, E, bias=False)
        self.experts = Experts()

    def expert_out(self, flat, index):
        projected = flat @ self.experts.gate_up_proj[index].t()
        gate, up = projected.chunk(2, dim=-1)
        return (F.silu(gate) * up) @ self.experts.down_proj[index].t()

    def forward(self, x):
        flat = x.reshape(-1, H)
        probs = F.softmax(self.gate(flat), dim=-1)
        selected = probs.topk(K, dim=-1).indices
        weights = probs.gather(1, selected)
        weights = weights / weights.sum(-1, keepdim=True)
        weights = weights * getattr(self.config, "routed_scaling_factor", 1.0)
        out = torch.zeros_like(flat)
        for index in range(E):
            hit = (weights * (selected == index)).sum(-1, keepdim=True)
            out += hit * self.expert_out(flat, index)
        return out.reshape(x.shape)


def _setup(seed, **kw):
    torch.manual_seed(seed)
    config = Config(**kw)
    block = MoE(config).eval().double()
    adapter = get_adapter(config, "generic")
    hidden = (torch.randn(1, T, H) * 0.8).double()
    return block, adapter, hidden


def _collect(block, adapter, hidden):
    layer = nn.Module()
    layer.mlp = block
    collector = SaliencyCollector(adapter, expert_chunk=3)
    with collector.layer_context("main_0", layer):
        block(hidden)
    return collector.finalize()["main_0"]


def _reference(block, adapter, hidden):
    """Rebuild every deletion counterfactual directly from its definition."""
    flat = hidden.reshape(-1, H)
    context = adapter.context(block, (hidden,))
    lam = float(context.spec.scaling)
    gates = (context.weights / lam).double()
    outputs = torch.stack([block.expert_out(flat, i) for i in range(E)]).double()
    promoted_gate = context.promoted_weight.double() / lam
    consensus = (gates.unsqueeze(-1) * outputs).sum(0)

    shape = (E, T)
    rcs = torch.zeros(shape, dtype=torch.float64)
    loo = torch.zeros(shape, dtype=torch.float64)
    refill = torch.zeros(shape, dtype=torch.float64)
    routed = torch.zeros(shape, dtype=torch.bool)
    for t in range(T):
        support = context.selected[t].tolist()
        promoted = int(context.promoted[t])
        assert promoted not in support, "the promoted expert must be unrouted"
        for i in support:
            routed[i, t] = True
            survivors = [j for j in support if j != i]
            survived = sum(gates[j, t] * outputs[j, t] for j in survivors)
            # Assumption 2: renormalize over the surviving routed set only.
            without = survived / (1 - gates[i, t])
            loo[i, t] = lam * torch.linalg.vector_norm(consensus[t] - without)
            # Assumption 1: promote rank-(k+1) at its pseudo-weight.
            denominator = 1 - gates[i, t] + promoted_gate[t]
            refilled = (survived + promoted_gate[t] * outputs[promoted, t]) / denominator
            refill[i, t] = lam * torch.linalg.vector_norm(consensus[t] - refilled)
            rcs[i, t] = lam * gates[i, t] * torch.linalg.vector_norm(
                outputs[i, t] - consensus[t])
    return rcs, loo, refill, routed


@pytest.mark.parametrize("scaling", [1.0, 2.5])
@torch.no_grad()
def test_criteria_match_their_definitions(scaling):
    block, adapter, hidden = _setup(7, routed_scaling_factor=scaling)
    rcs, loo, refill, routed = _reference(block, adapter, hidden)
    record = _collect(block, adapter, hidden)
    count = routed.sum(1).double().clamp_min(1)

    for values, mean_field, rms_field in (
        (rcs, "rcs_mean", "rcs_rms"),
        (loo, "counterfactual_delta_mean", "counterfactual_delta_rms"),
        (refill, "rcs_refill_mean", "rcs_refill_rms"),
    ):
        torch.testing.assert_close(record[mean_field].double(), values.sum(1) / count,
                                   rtol=1e-6, atol=1e-9)
        torch.testing.assert_close(record[rms_field].double(),
                                   (values.square().sum(1) / count).sqrt(),
                                   rtol=1e-6, atol=1e-9)


@torch.no_grad()
def test_promoted_expert_is_rank_k_plus_one():
    block, adapter, hidden = _setup(11)
    flat = hidden.reshape(-1, H)
    context = adapter.context(block, (hidden,))
    probs = F.softmax(block.gate(flat), dim=-1).double()
    ranked = probs.argsort(dim=-1, descending=True)

    torch.testing.assert_close(context.promoted, ranked[:, K])
    # The pseudo-weight is the promoted mixture score over the selected sum.
    expected = (probs.gather(1, ranked[:, K].unsqueeze(1)).squeeze(1)
                / probs.gather(1, context.selected).sum(-1))
    torch.testing.assert_close(context.promoted_weight.double(), expected)


@torch.no_grad()
def test_refill_is_unavailable_without_promoted_routing():
    """Adapters that cannot expose rank-(k+1) still serve the other criteria."""
    record = {"routed_count": torch.ones(E), "expert_frequency": torch.ones(E),
              "counterfactual_delta_rms": torch.ones(E), "rcs_rms": torch.ones(E),
              "ean_rms": torch.ones(E), "reap_rms": torch.ones(E),
              "razor_supported": True, "refill_supported": False}
    for name in ("rcs-refill", "razor"):
        with pytest.raises(KeyError, match="rank-"):
            metrics.score(record, name)
    assert metrics.score(record, "rcs-loo").numel() == E
    assert "rcs-refill" not in metrics.available(record)
    assert "rcs-loo" in metrics.available(record)


@torch.no_grad()
def test_razor_names_refill_under_rms():
    """``razor`` must name the paper's criterion, not one of its ablations."""
    block, adapter, hidden = _setup(17)
    record = _collect(block, adapter, hidden)

    assert metrics.canonical("razor") == "rcs-refill"
    assert metrics.DEFAULT_AGGREGATION == "rms"
    torch.testing.assert_close(metrics.score(record, "razor"),
                               metrics.score(record, "rcs-refill", aggregation="rms"))
    # The variants have to be genuinely different scoring rules.
    assert not torch.allclose(metrics.score(record, "rcs-refill"),
                              metrics.score(record, "rcs-loo"))
    assert not torch.allclose(metrics.score(record, "rcs-loo"),
                              metrics.score(record, "rcs"))


@torch.no_grad()
def test_frozen_weight_refill_matches_its_definition():
    """Without renormalization, D = 1: deletion drops w_i f_i, refill adds w_r f_r."""
    block, adapter, hidden = _setup(29, norm_topk_prob=False, routed_scaling_factor=1.5)
    block.forward = _unnormalized_forward.__get__(block)
    flat = hidden.reshape(-1, H)
    context = adapter.context(block, (hidden,))
    assert context.spec.normalize is False
    outputs = torch.stack([block.expert_out(flat, i) for i in range(E)]).double()
    weights = context.weights.double()
    promoted_weight = context.promoted_weight.double()

    expected = torch.zeros(E, T, dtype=torch.float64)
    routed = torch.zeros(E, T, dtype=torch.bool)
    for t in range(T):
        original = sum(weights[j, t] * outputs[j, t] for j in context.selected[t].tolist())
        for i in context.selected[t].tolist():
            routed[i, t] = True
            refilled = (original - weights[i, t] * outputs[i, t]
                        + promoted_weight[t] * outputs[int(context.promoted[t]), t])
            expected[i, t] = torch.linalg.vector_norm(original - refilled)

    record = _collect(block, adapter, hidden)
    assert record["counterfactual_semantics"] == "frozen_weights"
    count = routed.sum(1).double().clamp_min(1)
    torch.testing.assert_close(record["rcs_refill_rms"].double(),
                               (expected.square().sum(1) / count).sqrt(), rtol=1e-6, atol=1e-9)


def _unnormalized_forward(self, x):
    flat = x.reshape(-1, H)
    probs = F.softmax(self.gate(flat), dim=-1)
    selected = probs.topk(K, dim=-1).indices
    weights = probs.gather(1, selected) * self.config.routed_scaling_factor
    out = torch.zeros_like(flat)
    for index in range(E):
        out += (weights * (selected == index)).sum(-1, keepdim=True) * self.expert_out(flat, index)
    return out.reshape(x.shape)


@torch.no_grad()
def test_all_criteria_come_from_one_collection():
    block, adapter, hidden = _setup(23)
    record = _collect(block, adapter, hidden)
    for name in metrics.CHOICES:
        assert metrics.score(record, name).numel() == E


@pytest.mark.parametrize("grouped", [False, True])
@torch.no_grad()
def test_tied_promotion_excludes_actual_native_winners(grouped):
    logits = torch.full((512, 1), -10.0)
    logits[:9] = 1.0
    spec = RouterSpec(num_experts=512, top_k=8, n_group=2 if grouped else 1,
                      topk_group=1)
    selected, weights, promoted, promoted_weight = MoEAdapter._route(
        torch.ones(1, 1), logits, spec)
    probs = logits.t().softmax(-1)
    native = probs.topk(8, dim=-1).indices
    torch.testing.assert_close(selected, native)
    outsiders = [i for i in range(9) if i not in native[0].tolist()]
    assert promoted.item() == min(outsiders)
    assert promoted.item() not in selected[0].tolist()
    torch.testing.assert_close(promoted_weight, torch.tensor([1 / 8]))
    torch.testing.assert_close(weights.sum(0), torch.ones(1))


@torch.no_grad()
def test_group_mask_with_no_admissible_promotion():
    spec = RouterSpec(num_experts=8, top_k=4, n_group=2, topk_group=1)
    logits = torch.tensor([8., 7., 6., 5., 0., -1., -2., -3.])[:, None]
    selected, _, promoted, promoted_weight = MoEAdapter._route(torch.ones(1, 1), logits, spec)
    assert promoted.item() not in selected[0].tolist()
    assert promoted_weight.item() == 0


@torch.no_grad()
def test_bfloat16_native_selection_is_preserved():
    hidden = torch.ones(1, 2, dtype=torch.bfloat16)
    weight = torch.tensor([[1., 0.], [1., 2**-9], [1., -(2**-9)], [0., 0.]],
                          dtype=torch.bfloat16)
    spec = RouterSpec(num_experts=4, top_k=2, router_dtype=torch.bfloat16,
                      weights_dtype=torch.bfloat16)
    selected, _, promoted, _ = MoEAdapter._route(hidden, weight, spec)
    native = F.linear(hidden, weight).float().softmax(-1).topk(2, dim=-1).indices
    replay_fp32 = F.linear(hidden.float(), weight.float()).softmax(-1).topk(2, dim=-1).indices
    assert not torch.equal(native.sort(-1).values, replay_fp32.sort(-1).values)
    torch.testing.assert_close(selected, native)
    assert promoted.item() not in selected[0].tolist()


@pytest.mark.parametrize("kind", ["softmax", "sigmoid", "sqrt_softplus"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_saturated_low_precision_weights_retain_log_scores(kind, dtype):
    logits = torch.tensor([0., -1000., -1001., -1002.])[:, None]
    spec = RouterSpec(num_experts=4, top_k=2, kind=kind, weights_dtype=dtype)
    selected, weights, promoted, _, logs = MoEAdapter._route(
        torch.ones(1, 1), logits, spec, with_log_scores=True)
    assert weights.max() == 1
    assert logs is not None and torch.isfinite(logs).all()
    assert promoted.item() not in selected[0].tolist()
    # Native scores have underflowed, but log ratios still resolve survivors.
    expected_difference = 0.5 if kind == "sqrt_softplus" else 1.0
    torch.testing.assert_close(logs[0, 1] - logs[0, 2],
                               torch.tensor(expected_difference, dtype=torch.float64))


@pytest.mark.parametrize("top_k", [2, 4])
@torch.no_grad()
def test_stable_sigmoid_uses_unbiased_mixtures_with_original_group_mask(top_k):
    block, adapter, hidden = _setup(53)
    block.gate.weight.zero_()
    block.gate.weight[:, 0] = torch.tensor([-1000., 0., -1001., -1002., 0., 0., 0., 0.])
    flat = hidden.reshape(-1, H)
    flat.zero_()
    flat[:, 0] = 1
    # Bias selects group 0 and ranks expert 0 above the dominant expert 1.
    spec = RouterSpec(num_experts=E, top_k=top_k, kind="sigmoid",
                      correction_bias=torch.tensor([2., 0., 0., 0., 0., 0., 0., 0.]),
                      n_group=2, topk_group=1, scaling=2.5)
    selected, weights, promoted, promoted_weight, logs = MoEAdapter._route(
        flat, block.gate.weight, spec, with_log_scores=True)
    assert ((selected == 1).sum(1) == 1).all()
    assert (selected < 4).all()
    assert torch.isneginf(logs[:, 4:]).all()
    if top_k == 4:
        assert (promoted_weight == 0).all()
    else:
        assert (promoted == 2).all()
    context = MoEContext(flat, flat, selected, weights, spec,
                         promoted, promoted_weight, logs)
    mask = torch.arange(T) % 2 == 0
    tokens, removed, values = _stable_deletions(adapter, block, context, mask, True)
    assert (removed == 1).all()
    torch.testing.assert_close(tokens, mask.nonzero().flatten())
    # Independent mixtures from the unbiased logits, not correction scores.
    raw = F.linear(flat.float(), block.gate.weight.float()).double()
    expected_logs = F.logsigmoid(raw)
    vectors = torch.stack([block.expert_out(flat, i).float().double() for i in range(E)])
    for n, t in enumerate(tokens.tolist()):
        survivors = [i for i in selected[t].tolist() if i != 1]
        refilled = survivors + ([int(promoted[t])] if top_k < 4 else [])
        before = vectors[1, t]  # all other original weights are below float64 range
        loo = sum(w * vectors[i, t] for w, i in
                  zip(expected_logs[t, survivors].softmax(0), survivors))
        after = sum(w * vectors[i, t] for w, i in
                    zip(expected_logs[t, refilled].softmax(0), refilled))
        expected = spec.scaling * torch.stack(((before - loo).norm(), (before - after).norm()))
        torch.testing.assert_close(values[n, 1:], expected, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("peak", [12., 30., 100., 1000.])
@pytest.mark.parametrize("scaling", [1., 2.5])
@pytest.mark.parametrize("chunk", [1, 3])
@torch.no_grad()
def test_extreme_gates_match_direct_mixtures_across_batches(peak, scaling, chunk):
    block, adapter, hidden = _setup(41, routed_scaling_factor=scaling)
    block.gate.weight.zero_()
    # Expert 5 dominates; it is not the first expert processed by the collector.
    block.gate.weight[:, 0] = torch.tensor([0., 2., 1., -1., -2., peak, -3., -4.])
    hidden.zero_()
    hidden[:, :, 0] = 1
    layer = nn.Module()
    layer.mlp = block
    collector = SaliencyCollector(adapter, expert_chunk=chunk)
    expected = torch.zeros(3, E, dtype=torch.float64)
    squares = torch.zeros_like(expected)
    count = torch.zeros(E, dtype=torch.float64)
    with collector.layer_context("main_0", layer):
        for batch_index in range(2):
            x = hidden.clone()
            x[:, :, 1] = batch_index * 0.5
            mask = torch.arange(T) % (batch_index + 2) != 0
            collector.set_attention_mask(mask)
            block(x)
            context = adapter.context(block, (x,))
            logits = F.linear(x.reshape(-1, H).float(), block.gate.weight.float()).double()
            vectors = torch.stack([block.expert_out(x.reshape(-1, H), i).float().double()
                                   for i in range(E)])
            for t in mask.nonzero().flatten().tolist():
                support = context.selected[t].tolist()
                before = sum(w * vectors[i, t] for w, i in
                             zip(logits[t, support].softmax(0), support))
                for i in support:
                    survivors = [j for j in support if j != i]
                    refilled = survivors + [int(context.promoted[t])]
                    without = sum(w * vectors[j, t] for w, j in
                                  zip(logits[t, survivors].softmax(0), survivors))
                    after = sum(w * vectors[j, t] for w, j in
                                zip(logits[t, refilled].softmax(0), refilled))
                    wi = logits[t, support].softmax(0)[support.index(i)]
                    values = scaling * torch.stack((wi * (vectors[i, t] - before).norm(),
                                                     (before - without).norm(),
                                                     (before - after).norm()))
                    expected[:, i] += values
                    squares[:, i] += values.square()
                    count[i] += 1
    record = collector.finalize()["main_0"]
    assert record["razor_supported"] and record["refill_supported"]
    assert record["rcs_refill_rms"][5] > 0
    torch.testing.assert_close(record["routed_count"], count)
    for index, name in enumerate(("rcs", "counterfactual_delta", "rcs_refill")):
        torch.testing.assert_close(record[name + "_mean"].double(),
                                   expected[index] / count.clamp_min(1), rtol=3e-5, atol=1e-9)
        torch.testing.assert_close(record[name + "_rms"].double(),
                                   (squares[index] / count.clamp_min(1)).sqrt(), rtol=3e-5, atol=1e-9)
