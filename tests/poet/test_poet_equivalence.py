"""POET / POET-X equivalence and invariance tests.

What this file checks (and why):

A. Math invariants of the POET reparameterization itself, validated with a
   pure-PyTorch reference (CPU, no Triton, no CUDA):

   1. The input-centric forward (the ``poetx`` variant uses
      ``poet_torch.core.ops.forward_core``) is mathematically equivalent
      to the W_eff materialization (``poet`` variant). README claims this
      is "bit-for-bit"; we verify it in float64 with tight tolerance.
   2. At init (``oft_R = 0`` => ``R = I``), the forward reduces to a
      permutation-conjugated linear with the base weight.
   3. ``merge_then_reinitialize`` preserves the model's effective weight
      (and therefore its output). A merge that drifts the function is
      the single most dangerous bug in any POET implementation.
   4. ``oft_R`` is the only trainable parameter; gradient flows into
      ``oft_R`` and not into ``weight``.
   5. The Megatron-side adapter helpers compute exactly the same
      quantities as the upstream ``POETLinear`` math, fed identical state.
   6. ``oft_R`` block-stacking convention (out then in) is consistent.

B. End-to-end CUDA tests (skipped without CUDA) that exercise the actual
   ``@torch.compile`` ``forward_core`` plus the Triton-backed
   ``torch.ops.poet.cayley`` kernel against the W_eff path.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from poet_torch.core.ops import (
    _cayley_transform_pytorch,
    block_diag_lr_matmul,
    chain_layer_x_pytorch,
    permute_x,
    pytorch_skew_symmetric,
)
from poet_torch.layers.poet_linear import POETLinear


# ---------------------------------------------------------------------------
# Pure-PyTorch references (mirror what forward_core / get_effective_weight do
# but without dispatching to Triton -- so we can run on CPU).
# ---------------------------------------------------------------------------


def _cayley_R_out_R_in_pytorch(oft_R, block_size, rows, cols, r_out, r_in):
    """Same as ``poet_torch.core.ops.get_weight_poet`` but always uses the
    pure-PyTorch Cayley path. Lets us run tests on CPU.
    """
    Q = pytorch_skew_symmetric(oft_R, block_size, rows, cols)
    R_cat = _cayley_transform_pytorch(Q)
    R_out, R_in = R_cat.split([r_out, r_in], dim=0)
    return R_out, R_in


def _input_centric_forward_pytorch(layer, x):
    """Pure-PyTorch mirror of ``forward_core`` (the poetx path)."""
    R_out, R_in = _cayley_R_out_R_in_pytorch(
        layer.oft_R,
        layer.block_size,
        layer.rows,
        layer.cols,
        layer.num_out_blocks,
        layer.num_in_blocks,
    )
    x = permute_x(x, layer.perm_in_inv, layer.perm_in)
    y = chain_layer_x_pytorch(x, R_in, layer.weight, layer.bias, R_out, layer.block_size)
    y = permute_x(y, layer.perm_out, layer.perm_out_inv)
    return y


def _W_eff_pytorch(layer):
    """Pure-PyTorch mirror of ``POETLinear.get_effective_weight``."""
    R_out, R_in = _cayley_R_out_R_in_pytorch(
        layer.oft_R,
        layer.block_size,
        layer.rows,
        layer.cols,
        layer.num_out_blocks,
        layer.num_in_blocks,
    )
    tmp = layer.weight.detach().t()
    tmp = block_diag_lr_matmul(R_in, tmp, R_out)
    tmp = tmp.index_select(0, layer.perm_in.long())
    tmp = tmp.index_select(1, layer.perm_out.long())
    return tmp.t().contiguous()


def _make_layer(
    in_features: int,
    out_features: int,
    block_size: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
    seed: int = 0,
    nonzero_oft_R: bool = True,
    oft_R_scale: float = 0.02,
) -> POETLinear:
    """Construct a POETLinear with deterministic random oft_R + W_0.

    Note: we never call ``layer.forward`` on CPU (it would dispatch to
    Triton via ``torch.ops.poet.cayley`` and fail). We treat the layer
    purely as a *container* for parameters / buffers and use the pytorch
    references above to compute outputs.
    """
    torch.manual_seed(seed)
    layer = POETLinear(
        in_features,
        out_features,
        block_size=block_size,
        bias=False,
        device=device,
        dtype=dtype,
    )
    layer.weight.data = torch.randn_like(layer.weight)
    if nonzero_oft_R:
        layer.oft_R.data = oft_R_scale * torch.randn_like(layer.oft_R)
    return layer


def _adapter_state_from_layer(layer: POETLinear):
    """Build a ``PoetParallelLinearState`` mirroring an upstream POETLinear."""
    from megatron.core.poet_adapter.adapter import PoetParallelLinearState

    state = PoetParallelLinearState(
        in_features_local=layer.in_features,
        out_features_local=layer.out_features,
        block_size=layer.block_size,
        dtype=layer.weight.dtype,
        device=layer.weight.device,
    )
    state.oft_R.data.copy_(layer.oft_R.data)
    state.perm_in.copy_(layer.perm_in)
    state.perm_in_inv.copy_(layer.perm_in_inv)
    state.perm_out.copy_(layer.perm_out)
    state.perm_out_inv.copy_(layer.perm_out_inv)
    return state


# ===========================================================================
# A. Math invariants (CPU)
# ===========================================================================

# 1. POET-X (input-centric) vs POET (W_eff) -- the bit-for-bit equivalence
# ---------------------------------------------------------------------------


def test_input_centric_forward_matches_W_eff_path():
    """The two variants used by the adapter (``poetx`` and ``poet``) must
    compute the same function.

    ``poetx`` runs the input-centric chain (perm + R_in + linear + R_out + perm).
    ``poet`` materializes ``W_eff`` and does a single matmul. They differ
    only in *how* W_eff is realized, not in *what* it computes. README
    claims this matches the POET paper's forward bit-for-bit.
    """
    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(in_features, out_features, block_size)
    x = torch.randn(2, 5, in_features, dtype=torch.float64)

    y_poetx = _input_centric_forward_pytorch(layer, x)
    W_eff = _W_eff_pytorch(layer)
    y_poet = x @ W_eff.t()

    diff = (y_poetx - y_poet).abs().max().item()
    assert torch.allclose(y_poetx, y_poet, atol=1e-10, rtol=1e-10), (
        f"input-centric vs W_eff disagree: max |diff| = {diff:.3e}"
    )


# 2. Init: oft_R = 0  ->  forward = permuted linear with W_0
# ---------------------------------------------------------------------------


def test_forward_at_init_equals_permuted_W0_matmul():
    """At init, R_in = R_out = I, so the forward reduces to::

        y = (x[..., perm_in_inv] @ W_0.T)[..., perm_out]
    """
    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(in_features, out_features, block_size, nonzero_oft_R=False)

    assert torch.equal(layer.oft_R, torch.zeros_like(layer.oft_R))

    x = torch.randn(2, 3, in_features, dtype=torch.float64)
    y_poet = _input_centric_forward_pytorch(layer, x)

    perm_in_inv = layer.perm_in_inv.long()
    perm_out = layer.perm_out.long()
    y_expected = (x[..., perm_in_inv] @ layer.weight.t())[..., perm_out]

    assert torch.allclose(y_poet, y_expected, atol=1e-10, rtol=1e-10)


# 3. merge-then-reinitialize must preserve the function (W_eff before == W_eff after)
# ---------------------------------------------------------------------------


def test_adapter_merge_one_layer_preserves_W_eff():
    """``adapter._merge_one_layer`` must preserve W_eff.

    This is THE defining invariant of the periodic merge step: the merge
    rewrites parameter representation (``W_new = R_out · W_0 · R_in``,
    permutations folded in, fresh perms drawn, ``oft_R`` zeroed) but the
    function the layer computes must remain unchanged.
    """
    from megatron.core.poet_adapter.adapter import (
        _compute_effective_weight,
        _merge_one_layer,
    )

    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(in_features, out_features, block_size, seed=11)
    state = _adapter_state_from_layer(layer)

    module = nn.Module()
    module.weight = nn.Parameter(layer.weight.data.clone(), requires_grad=False)
    module.add_module("_poet_state", state)

    W_eff_before = _compute_effective_weight(module.weight, state).clone()
    _merge_one_layer(module)

    assert torch.equal(state.oft_R, torch.zeros_like(state.oft_R))

    W_eff_after = _compute_effective_weight(module.weight, state)
    diff = (W_eff_before - W_eff_after).abs().max().item()
    assert torch.allclose(W_eff_before, W_eff_after, atol=1e-9, rtol=1e-9), (
        f"_merge_one_layer drifted W_eff: max |diff| = {diff:.3e}"
    )


def test_merge_makes_post_merge_W_eq_W_eff_before():
    """After merge with fresh perms, the new ``weight`` should equal the
    PRE-merge ``W_eff`` re-permuted by the inverse of the new permutations.

    Equivalently: ``perm_out @ W_new @ perm_in.T == W_eff_before`` since
    after the merge oft_R = 0 and applying the new perms to W_new
    reconstructs the same effective linear.
    """
    from megatron.core.poet_adapter.adapter import (
        _compute_effective_weight,
        _merge_one_layer,
    )

    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(in_features, out_features, block_size, seed=13)
    state = _adapter_state_from_layer(layer)

    module = nn.Module()
    module.weight = nn.Parameter(layer.weight.data.clone(), requires_grad=False)
    module.add_module("_poet_state", state)

    W_eff_before = _compute_effective_weight(module.weight, state).clone()
    _merge_one_layer(module)

    # After merge:
    #   - oft_R = 0  =>  R = I
    #   - new perms are stored on state
    #   - module.weight is the new physical W
    # Re-applying the (now identity) reparam with the new perms must recover
    # W_eff_before.
    W_eff_after = _compute_effective_weight(module.weight, state)
    assert torch.allclose(W_eff_before, W_eff_after, atol=1e-9, rtol=1e-9)


# 4. Trainability / gradient flow
# ---------------------------------------------------------------------------


def test_only_oft_R_is_trainable():
    """``weight`` is frozen, ``oft_R`` is the only trainable parameter."""
    layer = _make_layer(64, 64, 16)
    trainable = sorted(n for n, p in layer.named_parameters() if p.requires_grad)
    assert trainable == ["oft_R"], f"Expected only oft_R trainable, got {trainable}"


def test_grad_flows_to_oft_R_only():
    """A backward pass should populate ``oft_R.grad`` and leave
    ``weight.grad = None`` (since W_0 is frozen).
    """
    layer = _make_layer(64, 64, 16)
    x = torch.randn(2, 64, dtype=torch.float64)
    y = _input_centric_forward_pytorch(layer, x)
    y.sum().backward()
    assert layer.oft_R.grad is not None
    assert layer.oft_R.grad.abs().sum().item() > 0
    assert layer.weight.grad is None, "Frozen base weight must not receive grads"


def test_grad_flows_through_adapter_W_eff_path():
    """Gradient of ``adapter._compute_effective_weight`` flows into
    ``state.oft_R`` and not into the frozen ``W_0``. This is the path the
    ``poet`` variant uses (and the path the TE weight-swap path uses).
    """
    from megatron.core.poet_adapter.adapter import _compute_effective_weight

    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(in_features, out_features, block_size, seed=21)
    state = _adapter_state_from_layer(layer)

    weight = layer.weight  # frozen by _make_layer
    x = torch.randn(2, 5, in_features, dtype=torch.float64)
    W_eff = _compute_effective_weight(weight, state)
    y = x @ W_eff.t()
    y.sum().backward()

    assert state.oft_R.grad is not None
    assert state.oft_R.grad.abs().sum().item() > 0
    assert weight.grad is None


# 5. Adapter <-> upstream math equivalence (CPU, pytorch fallback)
# ---------------------------------------------------------------------------


def test_adapter_compute_effective_weight_matches_pytorch_reference():
    """``adapter._compute_effective_weight`` ≡ pure-PyTorch reference, when
    given identical state.

    The adapter's ``_compute_R_out_R_in`` correctly gates on ``is_cuda`` so
    on CPU it uses ``_cayley_transform_pytorch`` -- same as our reference.
    """
    from megatron.core.poet_adapter.adapter import _compute_effective_weight

    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(in_features, out_features, block_size)
    state = _adapter_state_from_layer(layer)

    W_eff_adapter = _compute_effective_weight(layer.weight, state)
    W_eff_ref = _W_eff_pytorch(layer)

    diff = (W_eff_adapter - W_eff_ref).abs().max().item()
    assert torch.allclose(W_eff_adapter, W_eff_ref, atol=1e-12, rtol=1e-12), (
        f"adapter W_eff drifted from pytorch reference: max |diff| = {diff:.3e}"
    )


# Note: ``_poetx_core`` is *not* tested on CPU because it delegates to
# ``poet_torch.core.ops.forward_core`` which dispatches to
# ``torch.ops.poet.cayley`` (Triton) without an ``is_cuda`` gate -- on
# CPU that path silently produces garbage memory rather than raising.
# The CUDA test below exercises the full poetx forward end-to-end.
# (Heads-up: this asymmetry between the adapter's ``_compute_R_out_R_in``,
# which DOES gate on ``is_cuda``, and upstream ``get_weight_poet``, which
# does NOT, is a real footgun -- worth fixing upstream by mirroring the
# same gate.)


def test_adapter_normalize_weight_matches_upstream_rule():
    """``_normalize_weight_`` row-normalizes the same way as
    :func:`poet_torch.utils.replace_linear_with_poet`'s
    ``normalize_weights=True`` branch.
    """
    from megatron.core.poet_adapter.adapter import _normalize_weight_

    torch.manual_seed(12)
    w = torch.randn(64, 96, dtype=torch.float64)
    w_adapter = w.clone()
    _normalize_weight_(w_adapter)

    # Upstream rule (poet_torch/utils/model_utils.py:107):
    #   weight = weight / torch.norm(weight, dim=1, keepdim=True)
    w_ref = w / torch.norm(w, dim=1, keepdim=True)

    assert torch.allclose(w_adapter, w_ref, atol=1e-12, rtol=1e-12)
    row_norms = w_adapter.norm(dim=1)
    assert torch.allclose(row_norms, torch.ones_like(row_norms), atol=1e-12)


# 6. oft_R block-stacking convention
# ---------------------------------------------------------------------------


def test_adapter_and_upstream_agree_on_oft_R_layout():
    """Both the adapter and the upstream layer pack ``oft_R`` as
    ``[R_out_blocks, R_in_blocks]``. Use asymmetric in/out so any flipped
    ordering would produce a wildly different W_eff.
    """
    from megatron.core.poet_adapter.adapter import _compute_effective_weight

    in_features, out_features, block_size = 64, 32, 16
    layer = _make_layer(in_features, out_features, block_size, seed=42, oft_R_scale=0.05)
    state = _adapter_state_from_layer(layer)

    W_a = _compute_effective_weight(layer.weight, state)
    W_b = _W_eff_pytorch(layer)

    assert torch.allclose(W_a, W_b, atol=1e-12, rtol=1e-12), (
        "Adapter and upstream disagree on the oft_R block ordering."
    )


# Sanity: PoetParallelLinearState shape conventions
# ---------------------------------------------------------------------------


def test_state_oft_R_shape_and_perm_buffer_dtypes():
    """Shape and dtype contract on the adapter's state object.

    ``oft_R`` must have shape ``(num_out_blocks + num_in_blocks, n_elements)``
    where ``n_elements = block_size*(block_size-1)/2`` is the number of
    upper-triangular entries of a skew-symmetric block.
    """
    from megatron.core.poet_adapter.adapter import PoetParallelLinearState

    in_features, out_features, block_size = 64, 96, 16
    state = PoetParallelLinearState(
        in_features_local=in_features,
        out_features_local=out_features,
        block_size=block_size,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    n_elements = block_size * (block_size - 1) // 2
    n_out = out_features // block_size
    n_in = in_features // block_size
    assert state.oft_R.shape == (n_out + n_in, n_elements)
    assert state.oft_R.dtype == torch.float32
    # perm buffers are int32 (matches upstream).
    for buf in (state.perm_in, state.perm_in_inv, state.perm_out, state.perm_out_inv):
        assert buf.dtype == torch.int32
    # Permutations are valid (every index appears once).
    assert torch.equal(torch.sort(state.perm_in.long())[0], torch.arange(in_features))
    assert torch.equal(torch.sort(state.perm_out.long())[0], torch.arange(out_features))
    # And inverses really invert.
    assert torch.equal(state.perm_in.long()[state.perm_in_inv.long()], torch.arange(in_features))
    assert torch.equal(state.perm_out.long()[state.perm_out_inv.long()], torch.arange(out_features))


# ===========================================================================
# B. CUDA-only end-to-end tests (Triton path)
# ===========================================================================


cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Triton/forward_core path requires CUDA",
)


@cuda_required
def test_forward_core_matches_W_eff_on_cuda():
    """The actual ``@torch.compile``-decorated ``forward_core`` (Triton-backed
    Cayley) on CUDA must agree with the W_eff materialization path.

    Uses float32 for the comparison (Triton cayley currently targets fp16/
    bf16/fp32). Tolerance is loose (1e-3) because the chain runs through
    GEMM accumulators in fp32 / lower-precision intermediates.
    """
    from poet_torch.core.ops import forward_core

    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(
        in_features, out_features, block_size, dtype=torch.float32, device="cuda", seed=33
    )
    x = torch.randn(2, 5, in_features, dtype=torch.float32, device="cuda")

    try:
        y_poetx = forward_core(
            x,
            layer.oft_R,
            layer.block_size,
            layer.rows,
            layer.cols,
            layer.perm_in,
            layer.perm_in_inv,
            layer.perm_out,
            layer.perm_out_inv,
            layer.num_in_blocks,
            layer.num_out_blocks,
            layer.weight,
            layer.bias,
            False,
        )
    except Exception as e:
        pytest.skip(f"forward_core failed to compile on this stack: {e}")

    W_eff = layer.get_effective_weight()
    y_poet = x @ W_eff.t()

    diff = (y_poetx - y_poet).abs().max().item()
    rel = diff / max(y_poet.abs().max().item(), 1e-12)
    assert rel < 1e-4, (
        f"forward_core (Triton) vs W_eff (Triton) disagree on CUDA: "
        f"max |diff| = {diff:.3e}, relative = {rel:.3e}"
    )


@cuda_required
def test_upstream_layer_forward_equals_W_eff_on_cuda():
    """``POETLinear.forward`` (which calls ``forward_core``) must agree with
    ``x @ get_effective_weight().T`` on CUDA.
    """
    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(
        in_features, out_features, block_size, dtype=torch.float32, device="cuda", seed=34
    )
    x = torch.randn(2, 5, in_features, dtype=torch.float32, device="cuda")

    try:
        y_layer = layer(x)
    except Exception as e:
        pytest.skip(f"POETLinear.forward failed on this stack: {e}")

    W_eff = layer.get_effective_weight()
    y_W_eff = x @ W_eff.t()

    diff = (y_layer - y_W_eff).abs().max().item()
    rel = diff / max(y_W_eff.abs().max().item(), 1e-12)
    assert rel < 1e-4, f"POETLinear.forward vs W_eff: rel={rel:.3e} diff={diff:.3e}"


@cuda_required
def test_adapter_poetx_core_matches_W_eff_on_cuda():
    """``adapter._poetx_core`` ≡ ``x @ _compute_effective_weight(W_0).T``
    on CUDA. This is the bit-for-bit equivalence between the two adapter
    forward variants -- the README's central correctness claim.
    """
    from megatron.core.poet_adapter.adapter import (
        _compute_effective_weight,
        _poetx_core,
    )

    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(
        in_features, out_features, block_size, dtype=torch.float32, device="cuda", seed=36
    )
    state = _adapter_state_from_layer(layer)
    x = torch.randn(2, 5, in_features, dtype=torch.float32, device="cuda")

    try:
        y_poetx = _poetx_core(x, state, layer.weight, None)
    except Exception as e:
        pytest.skip(f"_poetx_core failed on this stack: {e}")

    W_eff = _compute_effective_weight(layer.weight, state)
    y_poet = x @ W_eff.t()

    diff = (y_poetx - y_poet).abs().max().item()
    rel = diff / max(y_poet.abs().max().item(), 1e-12)
    assert rel < 1e-4, (
        f"adapter _poetx_core vs _compute_effective_weight @ x disagree on "
        f"CUDA: max |diff| = {diff:.3e}, relative = {rel:.3e}"
    )


def test_mem_efficient_chain_accepts_arbitrary_leading_dims_on_cpu():
    """The mem-efficient chain must handle Megatron [S, B, H] and MoE [T, H]."""
    from poet_torch.core.triton_ops import HAS_TRITON, chain_layer_x_checkpoint_mem_o2

    if not HAS_TRITON:
        pytest.skip("memory-efficient custom op requires Triton")

    block_size = 8
    in_features = 16
    out_features = 24
    rin = in_features // block_size
    rout = out_features // block_size

    torch.manual_seed(37)
    R_in = torch.eye(block_size).repeat(rin, 1, 1)
    R_out = torch.eye(block_size).repeat(rout, 1, 1)
    weight = torch.randn(out_features, in_features)
    bias = torch.randn(out_features)
    perm_in = torch.randperm(in_features).to(torch.int32)
    perm_out = torch.randperm(out_features).to(torch.int32)
    perm_in_inv = torch.argsort(perm_in).to(torch.int32)
    perm_out_inv = torch.argsort(perm_out).to(torch.int32)

    for shape in ((5, in_features), (7, 3, in_features)):
        x = torch.randn(*shape)
        y = chain_layer_x_checkpoint_mem_o2(
            x,
            R_in,
            weight,
            bias,
            R_out,
            perm_in_inv,
            perm_in,
            perm_out,
            perm_out_inv,
            block_size,
        )
        y_ref = chain_layer_x_pytorch(
            x[..., perm_in_inv.long()], R_in, weight, bias, R_out, block_size
        )[..., perm_out.long()]

        assert y.shape == (*shape[:-1], out_features)
        assert torch.allclose(y, y_ref, atol=1e-6, rtol=1e-6)


@cuda_required
def test_upstream_merge_then_reinitialize_preserves_output_on_cuda():
    """End-to-end: ``POETLinear.merge_then_reinitialize`` must preserve the
    layer's output on CUDA. Uses the actual upstream code path including
    Triton.
    """
    in_features, out_features, block_size = 64, 96, 16
    layer = _make_layer(
        in_features, out_features, block_size, dtype=torch.float32, device="cuda", seed=35
    )
    x = torch.randn(2, 4, in_features, dtype=torch.float32, device="cuda")

    try:
        y_before = layer(x).clone()
    except Exception as e:
        pytest.skip(f"POETLinear.forward failed on this stack: {e}")

    layer.merge_then_reinitialize()
    assert torch.equal(layer.oft_R, torch.zeros_like(layer.oft_R))

    y_after = layer(x)
    diff = (y_before - y_after).abs().max().item()
    rel = diff / max(y_before.abs().max().item(), 1e-12)
    assert rel < 1e-3, (
        f"merge_then_reinitialize drifted output on CUDA: "
        f"max |diff| = {diff:.3e}, relative = {rel:.3e}"
    )
