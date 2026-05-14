"""Math primitive tests for POET / POET-X.

These compare each primitive in ``poet_torch.core.ops`` directly against
either:

* a dense reference implementation (block-diag matmul, torch_bmm,
  permute_x), or
* the formula in the POET-X paper (Cayley-Neumann, Eq. 8/9 of
  https://arxiv.org/abs/2603.05500), or
* the *exact* Cayley transform R = (I+Q)(I-Q)^{-1} (for small ``Q`` where
  the Neumann truncation should be tight to machine precision).

Run with::

    cd Megatron-LM
    pytest tests/poet/test_poet_math.py -v

All tests are CPU + float64 -- no Triton, no CUDA, no torch.distributed.
"""

from __future__ import annotations

import torch

from poet_torch.core.ops import (
    _cayley_transform_pytorch,
    block_diag_lr_matmul,
    permute_x,
    pytorch_skew_symmetric,
    torch_bmm,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _block_diag(blocks: torch.Tensor) -> torch.Tensor:
    """Build a dense block-diagonal matrix from ``(r, b, b)`` blocks."""
    r, b, _ = blocks.shape
    out = blocks.new_zeros(r * b, r * b)
    for i in range(r):
        out[i * b : (i + 1) * b, i * b : (i + 1) * b] = blocks[i]
    return out


# ---------------------------------------------------------------------------
# Skew-symmetric construction
# ---------------------------------------------------------------------------


def test_skew_symmetric_is_skew_and_zero_diagonal():
    """``pytorch_skew_symmetric`` must produce ``Q`` with ``Q^T = -Q``."""
    block_size = 8
    rows, cols = torch.triu_indices(block_size, block_size, 1)
    n = block_size * (block_size - 1) // 2

    torch.manual_seed(0)
    vec = torch.randn(3, n, dtype=torch.float64)
    Q = pytorch_skew_symmetric(vec, block_size, rows, cols)

    assert Q.shape == (3, block_size, block_size)
    assert torch.allclose(Q, -Q.transpose(-2, -1)), "Q must be skew-symmetric"

    diag = Q.diagonal(dim1=-2, dim2=-1)
    assert torch.allclose(diag, torch.zeros_like(diag)), "diagonal must be zero"

    # Upper triangle must be exactly the input vector.
    for i in range(3):
        assert torch.allclose(Q[i, rows, cols], vec[i])


# ---------------------------------------------------------------------------
# Cayley-Neumann transform (POET-X paper Eq. 9, k=3 truncation)
# ---------------------------------------------------------------------------


def test_cayley_neumann_matches_paper_formula_exactly():
    """``_cayley_transform_pytorch`` implements R = I + 2Q + 2Q^2 + 2Q^3 + Q^4.

    This is the algebraic form of the POET-X k=3 Neumann truncation
    (Eq. 9 of arxiv:2603.05500). Q^4 has coefficient *1*, not 2.
    """
    block_size = 8
    rows, cols = torch.triu_indices(block_size, block_size, 1)
    n = block_size * (block_size - 1) // 2

    torch.manual_seed(0)
    vec = 0.05 * torch.randn(2, n, dtype=torch.float64)
    Q = pytorch_skew_symmetric(vec, block_size, rows, cols)

    R = _cayley_transform_pytorch(Q)

    I = torch.eye(block_size, dtype=torch.float64).expand_as(Q)
    Q2 = Q @ Q
    expected = I + 2.0 * Q + 2.0 * Q2 + 2.0 * (Q2 @ Q) + Q2 @ Q2

    assert torch.allclose(R, expected, atol=1e-12, rtol=1e-12)


def test_cayley_orthogonality_error_is_4th_order():
    """For skew-symmetric Q with small ||Q||, R = I + 2Q + 2Q^2 + 2Q^3 + Q^4
    deviates from orthogonal by O(||Q||^4). Halving ||Q|| should drop the
    error by ~16x once we are inside the asymptotic regime.
    """
    block_size = 8
    rows, cols = torch.triu_indices(block_size, block_size, 1)
    n = block_size * (block_size - 1) // 2

    torch.manual_seed(1)
    # Pick vec0 with O(1) entries; multiply by very small s so ||Q|| << 1
    # and the higher-order Neumann terms are negligible.
    vec0 = torch.randn(1, n, dtype=torch.float64)

    errs = []
    scales = (0.04, 0.02, 0.01, 0.005)
    for s in scales:
        Q = pytorch_skew_symmetric(s * vec0, block_size, rows, cols)
        R = _cayley_transform_pytorch(Q)
        I = torch.eye(block_size, dtype=torch.float64)
        err = (R @ R.transpose(-2, -1) - I).abs().max().item()
        errs.append(err)

    # Each halving should yield > 12x error reduction (loose bound on 16x;
    # leaves headroom for finite-Q corrections).
    for prev, curr in zip(errs[:-1], errs[1:]):
        ratio = prev / max(curr, 1e-300)
        assert ratio > 12.0, (
            f"Cayley orthogonality error did not drop ~16x per halving "
            f"(ratio={ratio:.2f}); errs={errs}"
        )


def test_cayley_neumann_matches_exact_for_small_Q():
    """For small ||Q||, R_neumann ≈ R_exact = (I+Q)(I-Q)^{-1}."""
    block_size = 8
    rows, cols = torch.triu_indices(block_size, block_size, 1)
    n = block_size * (block_size - 1) // 2

    torch.manual_seed(2)
    # Tiny ||Q|| -- with this scale ||Q||_F ~ 7.5e-3 and the leading omitted
    # term Q^5 (the next Neumann term after the k=3 truncation) is ~2e-11.
    vec = 0.001 * torch.randn(1, n, dtype=torch.float64)
    Q = pytorch_skew_symmetric(vec, block_size, rows, cols)

    R_neumann = _cayley_transform_pytorch(Q)
    I = torch.eye(block_size, dtype=torch.float64).expand_as(Q)
    R_exact = (I + Q) @ torch.linalg.solve(I - Q, I)

    assert torch.allclose(R_neumann, R_exact, atol=1e-9, rtol=1e-9), (
        f"max |R_neumann - R_exact| = {(R_neumann - R_exact).abs().max().item():.3e}"
    )


def test_cayley_at_zero_returns_identity():
    """Q = 0 (i.e. oft_R = 0) -> R = I exactly."""
    block_size = 8
    Q = torch.zeros(3, block_size, block_size, dtype=torch.float64)
    R = _cayley_transform_pytorch(Q)
    I = torch.eye(block_size, dtype=torch.float64).expand_as(Q)
    assert torch.allclose(R, I)


# ---------------------------------------------------------------------------
# Block-diagonal left-right matmul
# ---------------------------------------------------------------------------


def test_block_diag_lr_matmul_matches_dense():
    """``block_diag_lr_matmul(A, W, B) == block_diag(A) @ W @ block_diag(B)``."""
    b = 4
    r_m, r_n = 3, 5
    M, N = r_m * b, r_n * b

    torch.manual_seed(3)
    A = torch.randn(r_m, b, b, dtype=torch.float64)
    B = torch.randn(r_n, b, b, dtype=torch.float64)
    W = torch.randn(M, N, dtype=torch.float64)

    out = block_diag_lr_matmul(A, W, B)
    expected = _block_diag(A) @ W @ _block_diag(B)

    assert out.shape == (M, N)
    assert torch.allclose(out, expected, atol=1e-12, rtol=1e-12)


def test_block_diag_lr_matmul_identity_blocks():
    """Identity blocks left and right => result == W."""
    b, r_m, r_n = 4, 3, 5
    A = torch.eye(b, dtype=torch.float64).unsqueeze(0).expand(r_m, b, b).contiguous()
    B = torch.eye(b, dtype=torch.float64).unsqueeze(0).expand(r_n, b, b).contiguous()

    torch.manual_seed(31)
    W = torch.randn(r_m * b, r_n * b, dtype=torch.float64)
    out = block_diag_lr_matmul(A, W, B)
    assert torch.allclose(out, W)


# ---------------------------------------------------------------------------
# torch_bmm (block-diagonal right-multiply on activations)
# ---------------------------------------------------------------------------


def test_torch_bmm_matches_dense_block_diag_matmul():
    """``torch_bmm(x, R, b) == x @ block_diag(R)``."""
    b = 4
    n_blocks = 5
    feat = b * n_blocks

    torch.manual_seed(4)
    R = torch.randn(n_blocks, b, b, dtype=torch.float64)
    x = torch.randn(2, 7, feat, dtype=torch.float64)

    out = torch_bmm(x, R, b)
    expected = x @ _block_diag(R)
    assert torch.allclose(out, expected, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# Permutation autograd
# ---------------------------------------------------------------------------


def test_permute_x_round_trip_is_identity():
    """Applying ``perm`` then its inverse must recover ``x``."""
    feat = 32
    torch.manual_seed(5)
    perm = torch.randperm(feat).to(torch.int32)
    inv = torch.argsort(perm).to(torch.int32)

    x = torch.randn(2, 3, feat, dtype=torch.float64)
    y = permute_x(x, perm, inv)
    z = permute_x(y, inv, perm)
    assert torch.allclose(x, z)


def test_permute_x_backward_routes_through_inverse():
    """grad of x[..., perm] is grad_out[..., argsort(perm)]."""
    feat = 16
    torch.manual_seed(6)
    perm = torch.randperm(feat).to(torch.int32)
    inv = torch.argsort(perm).to(torch.int32)

    x = torch.randn(4, feat, dtype=torch.float64, requires_grad=True)
    y = permute_x(x, perm, inv)
    g = torch.randn_like(y)
    y.backward(g)

    expected = g[..., inv.long()]
    assert torch.allclose(x.grad, expected)
