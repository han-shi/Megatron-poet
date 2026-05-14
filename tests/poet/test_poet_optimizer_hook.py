"""Tests for the POET optimizer-side hook.

The hook (``megatron.core.poet_adapter.adapter.install_poet_optimizer_hook``)
monkey-patches Megatron's ``setup_model_and_optimizer`` so that when
``--use-poet`` is on, the trainable ``oft_R`` parameters end up in their
own param group with:

* ``weight_decay = 0``  (so weight-decay doesn't pull oft_R toward zero =
  R toward identity, fighting POET throughout training).
* ``lr = poet_oft_lr_scale * base_lr`` (default 0.25, matching the
  reference POETAdamW: ``poet_lr * poet_scale / base_lr = 5e-4 * 0.5 / 1e-3``).

What we test here:

1. Without ``--use-poet``: the hook is a strict passthrough.
2. With ``--use-poet`` and default args: the hook injects predicates that
   single out ``oft_R`` for ``no_wd=True`` and ``scale_lr=True``, and
   passes ``effective_lr_mult = poet_oft_lr_scale``.
3. With ``--use-poet`` and ``--poet-oft-weight-decay``: ``oft_R`` is NOT
   marked no-wd (user opt-in to apply weight decay).
4. The hook composes with a user-provided ``no_wd_decay_cond`` rather
   than overwriting it.
5. Idempotency: calling ``install_poet_optimizer_hook`` twice doesn't
   double-wrap.
6. ``_reset_optimizer_state_for_model_params`` zeroes Adam moments for
   the merged ``oft_R`` params (no effect on other params).
7. End-to-end with the *real* Megatron ``_get_param_groups``: ``oft_R``
   ends up in a group with ``wd_mult=0, lr_mult=poet_oft_lr_scale``.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helpers: install / uninstall the hook with a controlled stand-in for the
# original ``setup_model_and_optimizer``.
# ---------------------------------------------------------------------------


class _Recorder:
    """Replacement for ``training.setup_model_and_optimizer`` that records the
    arguments it was called with (after the POET hook munged them).

    The hook ultimately calls ``original_setup_model_and_optimizer`` with the
    POET-modified ``no_wd_decay_cond`` / ``scale_lr_cond`` / ``lr_mult``;
    capturing those is exactly what we want to inspect.
    """

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        model_provider_func,
        model_type,
        no_wd_decay_cond=None,
        scale_lr_cond=None,
        lr_mult=1.0,
        checkpointing_context=None,
    ):
        self.calls.append(
            dict(
                model_provider_func=model_provider_func,
                model_type=model_type,
                no_wd_decay_cond=no_wd_decay_cond,
                scale_lr_cond=scale_lr_cond,
                lr_mult=lr_mult,
                checkpointing_context=checkpointing_context,
            )
        )
        return ("MODEL", "OPTIMIZER", "SCHEDULER")


@pytest.fixture
def fresh_hook(monkeypatch):
    """Install ``install_poet_optimizer_hook`` over a recorder, then yield
    (recorder, set_args).

    ``set_args(use_poet=..., poet_oft_lr_scale=..., poet_oft_weight_decay=...)``
    swaps in a new fake ``args`` namespace so each test can pick the regime
    it wants without re-installing.
    """
    from megatron.core import poet_adapter
    from megatron.training import training as _training_module

    recorder = _Recorder()
    monkeypatch.setattr(_training_module, "setup_model_and_optimizer", recorder)
    monkeypatch.setattr(
        _training_module, "_poet_optimizer_hook_installed", False, raising=False
    )

    poet_adapter.install_poet_optimizer_hook()

    fake_args = SimpleNamespace(
        use_poet=True,
        poet_oft_lr_scale=0.25,
        poet_oft_weight_decay=False,
        embedding_init_method_std=None,
    )

    def set_args(**overrides):
        for k, v in overrides.items():
            setattr(fake_args, k, v)

    # The hook closure imports ``get_args`` lazily as
    # ``from megatron.training import get_args`` -- which resolves to
    # ``megatron.training.global_vars.get_args`` re-exported by
    # ``megatron.training.__init__``. Patch both bindings so the lookup
    # finds our fake regardless of which module Python resolves to first.
    import megatron.training as megatron_training
    from megatron.training import global_vars as megatron_global_vars

    monkeypatch.setattr(megatron_training, "get_args", lambda: fake_args)
    monkeypatch.setattr(megatron_global_vars, "get_args", lambda: fake_args)

    yield recorder, set_args


# A param ``oft_R`` looks like.  The hook only inspects the *name*, but Megatron's
# ``_get_param_groups`` reads ``param.shape`` / ``param.ndim`` so we keep them 2D.
def _make_param(shape=(4, 4)):
    return nn.Parameter(torch.zeros(shape))


# ---------------------------------------------------------------------------
# 1. Passthrough when --use-poet is off
# ---------------------------------------------------------------------------


def test_hook_is_passthrough_when_use_poet_false(fresh_hook):
    """``--use-poet`` off => hook does NOT install POET conds; the original
    ``no_wd_decay_cond`` and ``scale_lr_cond`` and ``lr_mult`` flow straight
    through."""
    from megatron.training import training as _training_module

    recorder, set_args = fresh_hook
    set_args(use_poet=False)

    user_no_wd = lambda name, p: name == "user_no_wd_marker"  # noqa: E731
    user_scale = lambda name, p: name == "user_scale_marker"  # noqa: E731

    _training_module.setup_model_and_optimizer(
        "MP",
        "MT",
        no_wd_decay_cond=user_no_wd,
        scale_lr_cond=user_scale,
        lr_mult=0.5,
        checkpointing_context=None,
    )

    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call["no_wd_decay_cond"] is user_no_wd
    assert call["scale_lr_cond"] is user_scale
    assert call["lr_mult"] == 0.5


# ---------------------------------------------------------------------------
# 2. With --use-poet on (defaults): oft_R is no-wd and lr-scaled
# ---------------------------------------------------------------------------


def test_hook_marks_oft_R_no_wd_and_scaled_lr(fresh_hook):
    """With defaults (poet_oft_weight_decay=False, poet_oft_lr_scale=0.25),
    the predicates returned by the hook must:

    * say YES on every ``oft_R`` name (no weight decay + scale LR),
    * say NO on every non-oft_R 2D weight (regular weight: WD on, LR not
      scaled),
    * the ``lr_mult`` value passed downstream must equal poet_oft_lr_scale.
    """
    from megatron.training import training as _training_module

    recorder, _ = fresh_hook

    _training_module.setup_model_and_optimizer("MP", "MT")

    call = recorder.calls[0]
    no_wd = call["no_wd_decay_cond"]
    scale_lr = call["scale_lr_cond"]
    lr_mult = call["lr_mult"]

    p = _make_param()

    # Names ending in ``oft_R`` should hit both predicates.
    for name in (
        "oft_R",
        "module._poet_state.oft_R",
        "decoder.layers.5.mlp.linear_fc1._poet_state.oft_R",
    ):
        assert no_wd(name, p) is True, f"oft_R name not flagged no-wd: {name!r}"
        assert scale_lr(name, p) is True, f"oft_R name not flagged scale-lr: {name!r}"

    # Non-oft_R 2D weights should *not* be flagged.
    for name in (
        "decoder.layers.0.mlp.linear_fc1.weight",
        "decoder.layers.5.self_attention.linear_qkv.weight",
    ):
        assert no_wd(name, p) is False, f"non-oft_R 2D wrongly flagged no-wd: {name!r}"
        assert scale_lr(name, p) is False, (
            f"non-oft_R 2D wrongly flagged scale-lr: {name!r}"
        )

    # 1D params (biases / norms) still get default no-wd treatment.
    p_1d = nn.Parameter(torch.zeros(8))
    assert no_wd("decoder.layers.0.mlp.linear_fc1.bias", p_1d) is True
    assert scale_lr("decoder.layers.0.mlp.linear_fc1.bias", p_1d) is False

    # Embedding default (no init_method_std) => no special embedding treatment.
    p_emb = _make_param((100, 16))
    assert no_wd("embedding.word_embeddings.weight", p_emb) is False

    # And the hook's lr_mult is forwarded as poet_oft_lr_scale.
    assert lr_mult == 0.25


# ---------------------------------------------------------------------------
# 3. --poet-oft-weight-decay: oft_R no longer no-wd
# ---------------------------------------------------------------------------


def test_hook_respects_poet_oft_weight_decay_flag(fresh_hook):
    """With ``--poet-oft-weight-decay`` on, ``oft_R`` should NOT be flagged
    no-wd (so it gets the global weight_decay)."""
    from megatron.training import training as _training_module

    recorder, set_args = fresh_hook
    set_args(poet_oft_weight_decay=True)

    _training_module.setup_model_and_optimizer("MP", "MT")
    no_wd = recorder.calls[0]["no_wd_decay_cond"]

    p = _make_param()
    assert no_wd("decoder.layers.0.mlp.linear_fc1._poet_state.oft_R", p) is False


def test_hook_lr_scale_is_off_when_set_to_one(fresh_hook):
    """``--poet-oft-lr-scale 1.0`` disables LR scaling for oft_R."""
    from megatron.training import training as _training_module

    recorder, set_args = fresh_hook
    set_args(poet_oft_lr_scale=1.0)

    _training_module.setup_model_and_optimizer("MP", "MT")
    scale_lr = recorder.calls[0]["scale_lr_cond"]

    p = _make_param()
    assert scale_lr("module._poet_state.oft_R", p) is False
    assert recorder.calls[0]["lr_mult"] == 1.0


# ---------------------------------------------------------------------------
# 4. Composition with a user-provided no_wd_decay_cond
# ---------------------------------------------------------------------------


def test_hook_composes_with_user_no_wd_decay_cond(fresh_hook):
    """If the caller supplies a custom ``no_wd_decay_cond``, the hook must
    *add* its oft_R rule, not replace the user's rule."""
    from megatron.training import training as _training_module

    recorder, _ = fresh_hook

    user_no_wd_calls = []

    def user_no_wd(name, p):
        user_no_wd_calls.append(name)
        return name == "user_specific_marker"

    _training_module.setup_model_and_optimizer(
        "MP", "MT", no_wd_decay_cond=user_no_wd
    )

    no_wd = recorder.calls[0]["no_wd_decay_cond"]
    p = _make_param()

    # oft_R is still no-wd via the POET rule (without consulting user's cond).
    assert no_wd("decoder.layers.0._poet_state.oft_R", p) is True
    # User-marked names still flagged via the user's cond.
    assert no_wd("user_specific_marker", p) is True
    # Other names go through the user's cond.
    assert no_wd("decoder.layers.0.mlp.linear_fc1.weight", p) is False
    assert "decoder.layers.0.mlp.linear_fc1.weight" in user_no_wd_calls


# ---------------------------------------------------------------------------
# 5. Idempotency
# ---------------------------------------------------------------------------


def test_install_poet_optimizer_hook_is_idempotent(monkeypatch):
    """Calling ``install_poet_optimizer_hook`` twice must not double-wrap.

    The hook guards itself with ``_poet_optimizer_hook_installed``. A second
    call should be a no-op even though the underlying
    ``setup_model_and_optimizer`` has been replaced once already.
    """
    from megatron.core import poet_adapter
    from megatron.training import training as _training_module

    monkeypatch.setattr(
        _training_module, "_poet_optimizer_hook_installed", False, raising=False
    )

    recorder = _Recorder()
    monkeypatch.setattr(_training_module, "setup_model_and_optimizer", recorder)

    poet_adapter.install_poet_optimizer_hook()
    after_first = _training_module.setup_model_and_optimizer

    poet_adapter.install_poet_optimizer_hook()
    after_second = _training_module.setup_model_and_optimizer

    assert after_first is after_second, "hook installed twice"


# ---------------------------------------------------------------------------
# 6. Optimizer-state reset helper
# ---------------------------------------------------------------------------


class _MegatronStyleOptimizerWrapper:
    """Mimics the minimal Megatron optimizer interface used by
    ``_reset_optimizer_state_for_model_params`` (a ``.optimizer`` attribute
    that is the inner ``torch.optim.Optimizer``)."""

    def __init__(self, torch_optimizer):
        self.optimizer = torch_optimizer


def test_reset_optimizer_state_zeroes_adam_moments_for_oft_R():
    """``_reset_optimizer_state_for_model_params`` must zero ``step``,
    ``exp_avg`` and ``exp_avg_sq`` for the merged ``oft_R`` params -- and
    leave any other parameter's state untouched."""
    from megatron.core.poet_adapter.adapter import (
        _reset_optimizer_state_for_model_params,
    )

    oft_R = nn.Parameter(torch.randn(4, 4))
    other = nn.Parameter(torch.randn(8, 8))
    opt = torch.optim.Adam([oft_R, other], lr=1e-3)

    # Run one step so Adam state is populated.
    oft_R.grad = torch.randn_like(oft_R)
    other.grad = torch.randn_like(other)
    opt.step()

    state_oft = opt.state[oft_R]
    state_other = opt.state[other]

    # Sanity: Adam state populated and non-zero.
    assert state_oft["step"] == 1
    assert state_oft["exp_avg"].abs().sum().item() > 0
    assert state_oft["exp_avg_sq"].abs().sum().item() > 0
    assert state_other["exp_avg"].abs().sum().item() > 0

    # Snapshot the "other" state to verify it stays untouched.
    other_exp_avg_before = state_other["exp_avg"].clone()
    other_exp_avg_sq_before = state_other["exp_avg_sq"].clone()

    wrapper = _MegatronStyleOptimizerWrapper(opt)
    _reset_optimizer_state_for_model_params(wrapper, [oft_R])

    # oft_R state zeroed.
    state_oft = opt.state[oft_R]
    assert state_oft["step"] == 0
    assert torch.equal(state_oft["exp_avg"], torch.zeros_like(state_oft["exp_avg"]))
    assert torch.equal(
        state_oft["exp_avg_sq"], torch.zeros_like(state_oft["exp_avg_sq"])
    )

    # "other" param's Adam moments untouched.
    state_other = opt.state[other]
    assert torch.equal(state_other["exp_avg"], other_exp_avg_before)
    assert torch.equal(state_other["exp_avg_sq"], other_exp_avg_sq_before)


# ---------------------------------------------------------------------------
# 7. End-to-end with the real Megatron _get_param_groups
# ---------------------------------------------------------------------------


def test_hook_predicates_route_oft_R_into_correct_param_group(
    single_rank_dist, fresh_hook
):
    """End-to-end: feed the hook's ``no_wd_decay_cond`` / ``scale_lr_cond``
    into Megatron's actual ``_get_param_groups`` and verify that ``oft_R``
    parameters end up in a group with ``wd_mult=0, lr_mult=0.25``, while a
    regular 2D weight goes into ``wd_mult=1, lr_mult=1``.

    Note: requires the single-rank distributed fixture because
    ``_get_param_groups`` calls ``all_gather_object`` to align param-group
    keys across DP ranks.
    """
    from megatron.core.optimizer import _get_param_groups
    from megatron.training import training as _training_module

    recorder, _ = fresh_hook
    _training_module.setup_model_and_optimizer("MP", "MT")
    no_wd = recorder.calls[0]["no_wd_decay_cond"]
    scale_lr = recorder.calls[0]["scale_lr_cond"]
    lr_mult = recorder.calls[0]["lr_mult"]

    # Mock model with a regular weight, an oft_R, and a bias. We need
    # ``named_parameters`` -- nn.Module gives us that by default.
    model_chunk = nn.Module()
    model_chunk.add_module("trunk", nn.Linear(8, 8, bias=True))
    # Stash ``oft_R`` in a sub-module so its qualified name ends in ``oft_R``.
    state = nn.Module()
    state.oft_R = nn.Parameter(torch.zeros(2, 28))
    model_chunk.add_module("trunk_poet_state", state)

    groups = _get_param_groups(
        [model_chunk],
        no_weight_decay_cond=no_wd,
        scale_lr_cond=scale_lr,
        lr_mult=lr_mult,
        lr=1e-3,
        min_lr=1e-5,
        decoupled_lr=None,
        decoupled_min_lr=None,
    )

    # Helper: index by (wd_mult, lr_mult) -> set of param ids.
    by_key = {}
    for g in groups:
        by_key.setdefault((g["wd_mult"], g["lr_mult"]), []).extend(
            id(p) for p in g["params"]
        )

    oft_R_id = id(model_chunk.trunk_poet_state.oft_R)
    weight_id = id(model_chunk.trunk.weight)
    bias_id = id(model_chunk.trunk.bias)

    # oft_R: no weight decay + lr scaled.
    assert oft_R_id in by_key.get((0.0, 0.25), []), (
        f"oft_R not in (wd=0, lr_mult=0.25) group; groups={by_key}"
    )
    # Trunk weight: full weight decay + base LR.
    assert weight_id in by_key.get((1.0, 1.0), []), (
        f"trunk.weight not in (wd=1, lr_mult=1) group; groups={by_key}"
    )
    # Bias: no weight decay (1D), base LR.
    assert bias_id in by_key.get((0.0, 1.0), []), (
        f"trunk.bias not in (wd=0, lr_mult=1) group; groups={by_key}"
    )


def test_hook_warns_when_caller_lr_mult_conflicts(fresh_hook, caplog):
    """The hook can only honor one ``lr_mult``. If the caller already passed
    a non-default ``lr_mult`` that disagrees with ``poet_oft_lr_scale``, the
    hook overrides with POET's scale and emits a warning."""
    from megatron.training import training as _training_module

    recorder, _ = fresh_hook

    with caplog.at_level("WARNING", logger="megatron.core.poet_adapter.adapter"):
        _training_module.setup_model_and_optimizer("MP", "MT", lr_mult=0.7)

    assert recorder.calls[0]["lr_mult"] == 0.25
    assert any("lr_mult" in rec.message for rec in caplog.records), (
        f"Expected lr_mult conflict warning; got: {[r.message for r in caplog.records]}"
    )
