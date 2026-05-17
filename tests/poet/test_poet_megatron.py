"""End-to-end POET adapter tests against Megatron's ``ColumnParallelLinear``
and ``RowParallelLinear`` (TP=1).

These tests stand up a single-rank ``torch.distributed`` group with the
``gloo`` backend, initialize ``parallel_state`` with ``TP=1, PP=1``, build
the parallel linears with ``use_cpu_initialization=True``, run
``install_poet_in_model`` to wrap them, and compare the wrapped output
against an upstream :class:`poet_torch.layers.POETLinear` configured with
identical state (oft_R, perms, W_0).

What this validates:

* The adapter's forward (``_column_parallel_poet_forward`` /
  ``_row_parallel_poet_forward``) running through a real Megatron
  parallel linear matches the upstream POET math at TP=1.
* ``merge_all_poet_layers`` keeps the wrapped layer's output invariant.
* The frozen ``W_0`` truly has ``requires_grad = False`` after wrapping,
  and ``oft_R`` actually receives gradients.
* Default exclusions (``embedding``, ``output_layer``, ...) skip the right
  layers.

Why CPU + ``poet`` (W_eff) variant: the ``poetx`` variant goes through
``poet_torch.core.ops.forward_core`` which dispatches to the Triton
``torch.ops.poet.cayley`` kernel without an ``is_cuda`` gate -- so on CPU
it produces garbage memory rather than working or failing loudly. The
adapter's W_eff path (``poet`` variant) uses
``adapter._compute_R_out_R_in`` which DOES gate on ``is_cuda`` and so
runs cleanly with the pure-PyTorch Cayley fallback. We exercise the
poetx path on CUDA in :mod:`tests.poet.test_poet_equivalence`.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

# Use float32 throughout these tests because Megatron's ColumnParallelLinear
# and RowParallelLinear run their grad-accumulation linear through CUDA-
# specific fp16/bf16/fp32 paths even with use_cpu_initialization=True. fp32
# is the lowest-friction common dtype on CPU.
DTYPE = torch.float32

# ``single_rank_dist`` fixture is provided by tests/poet/conftest.py.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mp_config():
    """Build a minimal ModelParallelConfig that allocates weights on CPU."""
    from megatron.core.model_parallel_config import ModelParallelConfig

    return ModelParallelConfig(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        use_cpu_initialization=True,
        params_dtype=DTYPE,
        perform_initialization=True,
        gradient_accumulation_fusion=False,
        sequence_parallel=False,
    )


def _init_method(weight: torch.Tensor) -> torch.Tensor:
    """Deterministic init for parallel-linear weights."""
    return nn.init.normal_(weight, mean=0.0, std=0.02)


def _make_column_parallel(input_size: int, output_size: int):
    """Build a TP=1 ColumnParallelLinear on CPU."""
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    return ColumnParallelLinear(
        input_size=input_size,
        output_size=output_size,
        config=_make_mp_config(),
        init_method=_init_method,
        bias=False,
        gather_output=True,  # TP=1 -> identity
        skip_bias_add=False,
    )


def _make_row_parallel(input_size: int, output_size: int):
    """Build a TP=1 RowParallelLinear on CPU."""
    from megatron.core.tensor_parallel.layers import RowParallelLinear

    return RowParallelLinear(
        input_size=input_size,
        output_size=output_size,
        config=_make_mp_config(),
        init_method=_init_method,
        bias=False,
        input_is_parallel=True,  # TP=1 -> identity
        skip_bias_add=False,
    )


def _build_upstream_layer_from_wrapped(wrapped: nn.Module):
    """Mirror the (already-wrapped) parallel linear into an upstream
    :class:`POETLinear` with the same W_0, oft_R, perms. Used as the
    reference forward for comparison.
    """
    from poet_torch.layers.poet_linear import POETLinear

    state = wrapped._poet_state
    layer = POETLinear(
        in_features=state.in_features_local,
        out_features=state.out_features_local,
        block_size=state.block_size,
        bias=False,
        device=wrapped.weight.device,
        dtype=wrapped.weight.dtype,
    )
    layer.weight.data.copy_(wrapped.weight.data)
    layer.oft_R.data.copy_(state.oft_R.data)
    layer.perm_in.copy_(state.perm_in)
    layer.perm_in_inv.copy_(state.perm_in_inv)
    layer.perm_out.copy_(state.perm_out)
    layer.perm_out_inv.copy_(state.perm_out_inv)
    return layer


def _W_eff_pytorch(layer):
    """Pure-PyTorch reference for ``POETLinear.get_effective_weight``.

    Duplicated locally to keep this file self-contained and to avoid going
    through the upstream code path which dispatches Cayley to Triton
    even on CPU.
    """
    from poet_torch.core.ops import (
        _cayley_transform_pytorch,
        block_diag_lr_matmul,
        pytorch_skew_symmetric,
    )

    Q = pytorch_skew_symmetric(layer.oft_R, layer.block_size, layer.rows, layer.cols)
    R_cat = _cayley_transform_pytorch(Q)
    R_out, R_in = R_cat.split([layer.num_out_blocks, layer.num_in_blocks], dim=0)

    tmp = layer.weight.detach().t()
    tmp = block_diag_lr_matmul(R_in, tmp, R_out)
    tmp = tmp.index_select(0, layer.perm_in.long())
    tmp = tmp.index_select(1, layer.perm_out.long())
    return tmp.t().contiguous()


def _seed_oft_R(wrapped: nn.Module, scale: float = 0.02, seed: int = 0):
    """After wrapping, oft_R is initialized to zeros. Seed it with small
    random values so the test exercises a non-trivial reparameterization
    rather than the trivial R=I case.
    """
    state = wrapped._poet_state
    g = torch.Generator(device=state.oft_R.device).manual_seed(seed)
    state.oft_R.data = scale * torch.randn(
        state.oft_R.shape,
        generator=g,
        dtype=state.oft_R.dtype,
        device=state.oft_R.device,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_install_poet_in_model_wraps_parallel_linears(single_rank_dist):
    """``install_poet_in_model`` wraps eligible Column/Row parallel linears
    and freezes their base weight."""
    from megatron.core import poet_adapter

    in_features, out_features, block_size = 64, 96, 16

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.col = _make_column_parallel(in_features, out_features)
            self.row = _make_row_parallel(out_features, in_features)

    model = _MiniModel()
    n_wrapped = poet_adapter.install_poet_in_model(
        model, block_size=block_size, normalize_weights=False, variant="poet"
    )
    assert n_wrapped == 2, f"expected 2 wrapped layers, got {n_wrapped}"

    # Both linears must now have a _poet_state and a frozen base weight.
    for name, mod in (("col", model.col), ("row", model.row)):
        assert hasattr(mod, "_poet_state"), name
        assert mod.weight.requires_grad is False, f"{name}: base weight not frozen"
        assert mod._poet_state.oft_R.requires_grad is True


def test_oft_R_inherits_expert_parallel_allreduce_flag(single_rank_dist):
    """Expert-wrapped POET params must stay in Megatron's expert-DP bucket."""
    from megatron.core import poet_adapter

    col = _make_column_parallel(64, 96)
    # Simulate an EP-sharded expert linear: Megatron uses allreduce=False to
    # route such params through expert-data-parallel grad/broadcast groups.
    setattr(col.weight, "allreduce", False)

    poet_adapter.install_poet_in_model(
        col, block_size=16, normalize_weights=False, variant="poet"
    )

    assert getattr(col._poet_state.oft_R, "allreduce", True) is False


def test_column_parallel_poet_forward_matches_upstream(single_rank_dist):
    """Wrapped ``ColumnParallelLinear.forward`` (poet variant) ≡ upstream
    POETLinear's W_eff path on the same state, at TP=1.
    """
    from megatron.core import poet_adapter

    in_features, out_features, block_size = 64, 96, 16
    col = _make_column_parallel(in_features, out_features)

    poet_adapter.install_poet_in_model(
        col, block_size=block_size, normalize_weights=False, variant="poet"
    )
    _seed_oft_R(col, seed=1)

    # Build the upstream-equivalent POETLinear with the same W_0 + oft_R + perms.
    upstream = _build_upstream_layer_from_wrapped(col)

    torch.manual_seed(101)
    x = torch.randn(2, 5, in_features, dtype=DTYPE)

    # Wrapped forward -- returns (output, output_bias)
    y_wrapped, _ = col(x)
    # Upstream reference: x @ W_eff.T (using pytorch reference for W_eff to
    # avoid going through the Triton dispatch in get_weight_poet on CPU).
    W_eff = _W_eff_pytorch(upstream)
    y_ref = x @ W_eff.t()

    diff = (y_wrapped - y_ref).abs().max().item()
    rel = diff / max(y_ref.abs().max().item(), 1e-12)
    assert rel < 1e-5, (
        f"wrapped ColumnParallelLinear vs upstream W_eff path: "
        f"max |diff| = {diff:.3e}, relative = {rel:.3e}"
    )


def test_row_parallel_poet_forward_matches_upstream(single_rank_dist):
    """Wrapped ``RowParallelLinear.forward`` (poet variant) ≡ upstream
    POETLinear's W_eff path on the same state, at TP=1.
    """
    from megatron.core import poet_adapter

    in_features, out_features, block_size = 64, 96, 16
    row = _make_row_parallel(in_features, out_features)

    poet_adapter.install_poet_in_model(
        row, block_size=block_size, normalize_weights=False, variant="poet"
    )
    _seed_oft_R(row, seed=2)

    upstream = _build_upstream_layer_from_wrapped(row)

    torch.manual_seed(102)
    x = torch.randn(2, 5, in_features, dtype=DTYPE)

    y_wrapped, _ = row(x)
    W_eff = _W_eff_pytorch(upstream)
    y_ref = x @ W_eff.t()

    diff = (y_wrapped - y_ref).abs().max().item()
    rel = diff / max(y_ref.abs().max().item(), 1e-12)
    assert rel < 1e-5, (
        f"wrapped RowParallelLinear vs upstream W_eff path: "
        f"max |diff| = {diff:.3e}, relative = {rel:.3e}"
    )


def test_merge_all_poet_layers_preserves_output(single_rank_dist):
    """``merge_all_poet_layers`` rewrites the parameter representation but
    keeps the wrapped layer's output unchanged."""
    from megatron.core import poet_adapter

    in_features, out_features, block_size = 64, 96, 16
    col = _make_column_parallel(in_features, out_features)
    poet_adapter.install_poet_in_model(
        col, block_size=block_size, normalize_weights=False, variant="poet"
    )
    _seed_oft_R(col, seed=3)

    torch.manual_seed(103)
    x = torch.randn(2, 4, in_features, dtype=DTYPE)

    y_before, _ = col(x)
    y_before = y_before.clone()

    # Force a merge unconditionally (step % interval == 0 -> True).
    merged = poet_adapter.merge_all_poet_layers(col, step=1, merge_interval=1)
    assert merged is True

    # Post-merge: oft_R must be exactly zero.
    assert torch.equal(
        col._poet_state.oft_R,
        torch.zeros_like(col._poet_state.oft_R),
    )

    y_after, _ = col(x)
    diff = (y_before - y_after).abs().max().item()
    rel = diff / max(y_before.abs().max().item(), 1e-12)
    assert rel < 1e-4, (
        f"merge_all_poet_layers drifted output: max |diff| = {diff:.3e}, "
        f"relative = {rel:.3e}"
    )


def test_grad_flows_into_oft_R_and_not_into_W0(single_rank_dist):
    """Backward through the wrapped linear must populate ``oft_R.grad`` and
    leave ``weight.grad`` untouched.
    """
    from megatron.core import poet_adapter

    in_features, out_features, block_size = 64, 96, 16
    col = _make_column_parallel(in_features, out_features)
    poet_adapter.install_poet_in_model(
        col, block_size=block_size, normalize_weights=False, variant="poet"
    )
    _seed_oft_R(col, seed=4)

    torch.manual_seed(104)
    x = torch.randn(2, 4, in_features, dtype=DTYPE, requires_grad=False)
    y, _ = col(x)
    y.sum().backward()

    state = col._poet_state
    assert state.oft_R.grad is not None
    assert state.oft_R.grad.abs().sum().item() > 0
    assert col.weight.grad is None, "Frozen base weight must not receive grads"


def test_install_skips_default_excluded_modules(single_rank_dist):
    """Default ``exclude_modules`` (lm_head, output_layer, embedding, ...)
    must skip those layers even if their dims are otherwise eligible.
    """
    from megatron.core import poet_adapter

    in_features, out_features, block_size = 64, 96, 16

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            # Should be wrapped.
            self.qkv = _make_column_parallel(in_features, out_features)
            # Should be skipped (name contains "embedding").
            self.embedding = _make_column_parallel(in_features, out_features)
            # Should be skipped (name contains "output_layer").
            self.output_layer = _make_column_parallel(in_features, out_features)
            # Should be skipped (name contains "router").
            self.router = _make_column_parallel(in_features, out_features)

    model = _MiniModel()
    poet_adapter.install_poet_in_model(
        model, block_size=block_size, normalize_weights=False, variant="poet"
    )

    assert hasattr(model.qkv, "_poet_state")
    assert not hasattr(model.embedding, "_poet_state")
    assert not hasattr(model.output_layer, "_poet_state")
    assert not hasattr(model.router, "_poet_state")


def test_install_skips_non_divisible_dimensions(single_rank_dist):
    """A linear whose local dims are not divisible by ``block_size`` must
    be silently skipped (logged at INFO level) rather than crashing.
    """
    from megatron.core import poet_adapter

    block_size = 16

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            # 64 / 16 OK, 80 / 16 OK -> should be wrapped.
            self.good = _make_column_parallel(64, 80)
            # 64 / 16 OK, 70 / 16 NOT OK -> should be skipped.
            self.bad = _make_column_parallel(64, 70)

    model = _MiniModel()
    poet_adapter.install_poet_in_model(
        model, block_size=block_size, normalize_weights=False, variant="poet"
    )

    assert hasattr(model.good, "_poet_state")
    assert not hasattr(model.bad, "_poet_state")


def test_install_normalizes_W0_when_requested(single_rank_dist):
    """``normalize_weights=True`` row-normalizes ``W_0`` to unit L2 norm."""
    from megatron.core import poet_adapter

    block_size = 16
    col = _make_column_parallel(64, 96)
    poet_adapter.install_poet_in_model(
        col, block_size=block_size, normalize_weights=True, variant="poet"
    )

    row_norms = col.weight.data.norm(dim=1)
    assert torch.allclose(row_norms, torch.ones_like(row_norms), atol=1e-5)


def test_install_raises_on_zero_wrapped(single_rank_dist):
    """If no eligible parallel linear is found, the installer raises with a
    helpful inventory rather than silently doing nothing.
    """
    from megatron.core import poet_adapter

    class _Empty(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(64, 64)  # plain nn.Linear, not Column/Row parallel

    with pytest.raises(RuntimeError, match="no parallel linear layers were wrapped"):
        poet_adapter.install_poet_in_model(_Empty(), block_size=16)
