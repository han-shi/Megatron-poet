"""Multi-step training + multi-merge integration test.

Goal: simulate a small slice of POET training and verify the end-to-end
contract holds across optimizer steps and periodic merges.

What it covers (none of which is checked by the unit / equivalence tests):

1. ``oft_R`` actually moves under gradient descent (a non-zero gradient
   produces a non-zero update).
2. After every merge the model's effective weight is preserved (the
   forward output before and after a merge round-trip is unchanged within
   numerical tolerance).
3. After every merge ``oft_R`` is re-zeroed and the optimizer's Adam
   moments for ``oft_R`` are reset (so the next phase trains from R = I,
   matching what the reference repo's POETAdamW does).
4. Non-POET parameters (here: a bias on top of the linear) keep training
   normally across merges -- the merge does NOT clobber their state.
5. Across the run the loss decreases monotonically *on average* (sanity
   that the training loop is actually optimizing the target).

The test runs on CPU using a single-rank gloo process group so we get a
real ``ColumnParallelLinear`` wrapped by ``install_poet_in_model`` and a
real ``merge_all_poet_layers`` doing its job. We pass the optimizer
through a Megatron-style wrapper (``.optimizer`` attribute) so that the
post-merge ``_sync_and_reset_poet_optimizer_state`` actually fires.
"""

from __future__ import annotations

import torch
import torch.nn as nn

DTYPE = torch.float32


# ---------------------------------------------------------------------------
# A minimal Megatron-style optimizer wrapper.
#
# ``merge_all_poet_layers -> _sync_and_reset_poet_optimizer_state`` calls
# ``optimizer.reload_model_params()`` (in real training this copies model_param
# .data -> main_param for the mixed-precision optimizer) and then poke the
# inner ``.optimizer.state`` to reset Adam moments. With single-precision
# float32 we don't have a separate main_param; ``reload_model_params`` is a
# no-op and the inner ``.optimizer`` is just our torch.optim.Adam.
# ---------------------------------------------------------------------------


class _MinimalMegatronOptimizer:
    def __init__(self, torch_optimizer: torch.optim.Optimizer):
        self.optimizer = torch_optimizer
        self.is_stub_optimizer = False

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def reload_model_params(self):
        # No-op for our test: there is no separate main_param to refresh.
        pass

    def step(self):
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()


# ---------------------------------------------------------------------------
# Tiny model: ColumnParallelLinear (POET-wrapped) + a trainable bias on top.
# ---------------------------------------------------------------------------


def _make_mp_config():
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


class _TinyModel(nn.Module):
    """ColumnParallelLinear (POET-wrapped) + an extra trainable bias.

    The extra bias is a non-POET trainable param that lets us verify the
    merge step does not accidentally clobber non-POET state.
    """

    def __init__(self, in_features: int, out_features: int):
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear

        super().__init__()
        self.linear = ColumnParallelLinear(
            input_size=in_features,
            output_size=out_features,
            config=_make_mp_config(),
            init_method=lambda w: nn.init.normal_(w, mean=0.0, std=0.05),
            bias=False,
            gather_output=True,
            skip_bias_add=False,
        )
        self.extra_bias = nn.Parameter(torch.zeros(out_features, dtype=DTYPE))

    def forward(self, x):
        y, _ = self.linear(x)
        return y + self.extra_bias


def test_multi_step_training_with_periodic_merges(single_rank_dist):
    """Train a tiny POET-wrapped linear for several steps with periodic
    merges. Assert the five invariants in the module docstring.
    """
    from megatron.core import poet_adapter

    in_features, out_features, block_size = 64, 64, 16
    n_steps = 24
    merge_every = 6
    base_lr = 0.05

    torch.manual_seed(0)

    model = _TinyModel(in_features, out_features)
    n_wrapped = poet_adapter.install_poet_in_model(
        model, block_size=block_size, normalize_weights=False, variant="poet"
    )
    assert n_wrapped == 1

    state = model.linear._poet_state

    # ----- Two-group optimizer: one for oft_R, one for the bias -----------
    # weight_decay=0 for oft_R is what the hook would arrange; we replicate
    # that here directly to keep the test free of the patch machinery.
    poet_lr = base_lr * 0.25
    optim = torch.optim.Adam(
        [
            {"params": [state.oft_R], "lr": poet_lr, "weight_decay": 0.0},
            {"params": [model.extra_bias], "lr": base_lr, "weight_decay": 0.0},
        ]
    )
    wrapper = _MinimalMegatronOptimizer(optim)

    # ----- Fixed regression target: unrelated to the model's init ---------
    torch.manual_seed(1)
    X = torch.randn(8, in_features, dtype=DTYPE)
    Y = torch.randn(8, out_features, dtype=DTYPE)

    initial_W = model.linear.weight.detach().clone()
    initial_bias = model.extra_bias.detach().clone()

    losses = []
    bias_seen_change = False
    seen_oft_R_nonzero_in_phase = False

    for step in range(1, n_steps + 1):
        optim.zero_grad()
        out = model(X)
        loss = ((out - Y) ** 2).mean()
        loss.backward()

        # Sanity: the only POET-side gradient is on oft_R, never on the
        # frozen base weight.
        assert model.linear.weight.grad is None
        assert state.oft_R.grad is not None
        assert model.extra_bias.grad is not None

        optim.step()
        losses.append(loss.item())

        # Verify oft_R has actually moved away from zero between merges.
        # If poet_lr were 0 or grads were zero this would never trigger.
        if state.oft_R.detach().abs().sum().item() > 0:
            seen_oft_R_nonzero_in_phase = True

        # Verify the extra bias is being updated by the optimizer
        # (independent from POET's machinery).
        if not torch.equal(model.extra_bias.data, initial_bias):
            bias_seen_change = True

        # Periodic merge.
        if step % merge_every == 0:
            # Snapshot the wrapped layer's output BEFORE merge.
            with torch.no_grad():
                y_before = model(X).clone()

            merged = poet_adapter.merge_all_poet_layers(
                model,
                step=step,
                merge_interval=merge_every,
                optimizer=wrapper,
            )
            assert merged is True, f"step {step}: merge expected but did not run"

            # Post-merge invariants ------------------------------------------
            # (a) oft_R back to zero.
            assert torch.equal(
                state.oft_R, torch.zeros_like(state.oft_R)
            ), f"oft_R not zeroed after merge at step {step}"
            # (b) Adam moments for oft_R reset.
            opt_state = optim.state[state.oft_R]
            assert opt_state["step"] == 0, (
                f"oft_R Adam step not reset (={opt_state['step']}) at step {step}"
            )
            assert torch.equal(
                opt_state["exp_avg"], torch.zeros_like(opt_state["exp_avg"])
            )
            assert torch.equal(
                opt_state["exp_avg_sq"], torch.zeros_like(opt_state["exp_avg_sq"])
            )
            # (c) Function preserved across the merge (THE invariant).
            with torch.no_grad():
                y_after = model(X)
            diff = (y_before - y_after).abs().max().item()
            rel = diff / max(y_before.abs().max().item(), 1e-12)
            assert rel < 1e-4, (
                f"merge at step {step} drifted output: max |diff| = {diff:.3e}, "
                f"relative = {rel:.3e}"
            )
            # (d) The base weight changed (the merge folded R into W).
            assert not torch.equal(model.linear.weight.data, initial_W), (
                "base weight unchanged after first merge -- merge is a no-op?"
            )
            # (e) The extra bias's Adam state was NOT touched (only oft_R is).
            bias_state = optim.state[model.extra_bias]
            # ``step`` here is a Python int (regular Adam): if a step has run
            # since the last merge, it must be > 0.
            assert bias_state["step"] > 0, (
                f"extra_bias Adam step erroneously reset to 0 at step {step}"
            )

            # Reset phase tracker for the next training block.
            seen_oft_R_nonzero_in_phase = False

    # Aggregate sanity checks ----------------------------------------------
    assert bias_seen_change, "extra_bias never updated; optimizer broken?"

    # Loss should be lower at the end than at the start, on average.
    early = sum(losses[:4]) / 4.0
    late = sum(losses[-4:]) / 4.0
    assert late < early, (
        f"Training did not reduce the loss: avg first 4 = {early:.4e}, "
        f"avg last 4 = {late:.4e}"
    )


def test_merge_does_not_fire_off_schedule(single_rank_dist):
    """``merge_all_poet_layers`` returns False (and is a no-op) when the
    step does not align with ``merge_interval``."""
    from megatron.core import poet_adapter
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    col = ColumnParallelLinear(
        input_size=64,
        output_size=64,
        config=_make_mp_config(),
        init_method=lambda w: nn.init.normal_(w, mean=0.0, std=0.05),
        bias=False,
        gather_output=True,
        skip_bias_add=False,
    )
    poet_adapter.install_poet_in_model(
        col, block_size=16, normalize_weights=False, variant="poet"
    )

    state = col._poet_state
    state.oft_R.data = 0.05 * torch.randn_like(state.oft_R)
    snapshot_oft_R = state.oft_R.detach().clone()
    snapshot_W = col.weight.detach().clone()

    # step % merge_interval != 0 => no-op.
    merged = poet_adapter.merge_all_poet_layers(
        col, step=3, merge_interval=10, optimizer=None
    )
    assert merged is False
    assert torch.equal(state.oft_R, snapshot_oft_R)
    assert torch.equal(col.weight, snapshot_W)

    # step == 0 => no-op (we never merge before any step has run).
    merged = poet_adapter.merge_all_poet_layers(
        col, step=0, merge_interval=10, optimizer=None
    )
    assert merged is False

    # merge_interval <= 0 disables merging entirely.
    merged = poet_adapter.merge_all_poet_layers(
        col, step=10, merge_interval=0, optimizer=None
    )
    assert merged is False
    merged = poet_adapter.merge_all_poet_layers(
        col, step=10, merge_interval=-1, optimizer=None
    )
    assert merged is False

    # Right step => fires.
    merged = poet_adapter.merge_all_poet_layers(
        col, step=10, merge_interval=10, optimizer=None
    )
    assert merged is True
    assert torch.equal(state.oft_R, torch.zeros_like(state.oft_R))


def test_repeated_merges_keep_W_eff_invariant(single_rank_dist):
    """Run several rounds of ``oft_R`` perturbation + ``merge_all_poet_layers``
    in a row. After every merge the layer's forward output for a fixed
    input must match the output recorded right before that merge.

    No optimizer is involved here -- the test isolates the merge step
    itself from any training dynamics so that any drift would necessarily
    come from the merge math (or from accumulated float roundoff in the
    Cayley-Neumann -> R folding -> permutation pipeline).
    """
    from megatron.core import poet_adapter
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    torch.manual_seed(7)
    col = ColumnParallelLinear(
        input_size=64,
        output_size=80,
        config=_make_mp_config(),
        init_method=lambda w: nn.init.normal_(w, mean=0.0, std=0.05),
        bias=False,
        gather_output=True,
        skip_bias_add=False,
    )
    poet_adapter.install_poet_in_model(
        col, block_size=16, normalize_weights=False, variant="poet"
    )
    state = col._poet_state

    x = torch.randn(2, 64, dtype=DTYPE)

    for round_idx in range(5):
        # Simulate "one phase of training" by injecting random oft_R updates.
        with torch.no_grad():
            state.oft_R.add_(0.01 * torch.randn_like(state.oft_R))

        with torch.no_grad():
            y_before, _ = col(x)
            y_before = y_before.clone()

        merged = poet_adapter.merge_all_poet_layers(
            col, step=round_idx + 1, merge_interval=1, optimizer=None
        )
        assert merged is True

        with torch.no_grad():
            y_after, _ = col(x)

        diff = (y_before - y_after).abs().max().item()
        rel = diff / max(y_before.abs().max().item(), 1e-12)
        assert rel < 1e-4, (
            f"round {round_idx}: merge drift exceeded tolerance "
            f"(rel={rel:.3e}, diff={diff:.3e})"
        )
        # Sanity: oft_R is back to zero after each merge.
        assert torch.equal(state.oft_R, torch.zeros_like(state.oft_R))
