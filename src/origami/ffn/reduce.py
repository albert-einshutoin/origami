"""FFN width reduction for one SwiGLU block: choose k of the n intermediate neurons, refit down_proj.

Notation (one decoder layer of Qwen3, no biases):
    h = silu(W_gate x) * (W_up x)      intermediate activation, n = 3072
    y = W_down h                       FFN output, d = 1024

Every method here keeps k neurons S (rows of W_gate and W_up, sliced) and replaces W_down
by a d x k matrix M, so the reduced block computes M h[S] with small dense matrices only:
nothing is expanded back to n at inference. All methods at the same k have identical shapes,
so they are compared at an identical parameter budget (3 * d * k per layer).

Calibration enters only through the uncentered Gram matrix G = H^T H (n x n) of the
intermediate activations H (tokens x n) collected on the calibration set.

Selections (which neurons S):
    magnitude  -- weight norms only: ||W_gate[i]|| * ||W_up[i]|| * ||W_down[:, i]||.
    activation -- calibration RMS of h_i times its output column norm:
                  sqrt(G_ii) * ||W_down[:, i]||, the RMS size of neuron i's contribution to y
                  (same idea as Wanda's |W| * ||X||, applied per neuron).
    deim       -- POD basis U_k = top-k eigenvectors of G (= right singular vectors of H),
                  then DEIM interpolation indices of U_k chosen by pivoted QR (Q-DEIM).

Output maps (what replaces W_down):
    slice      -- M = W_down[:, S] (plain structured pruning; used with magnitude/activation).
    deim       -- M = W_down U_k (U_k[S])^{-1}: h ~ U_k (U_k[S])^{-1} h[S] (DEIM interpolation).
    ls         -- least-squares output recovery: M = argmin ||H_S M^T - H W_down^T||^2 + ridge,
                  i.e. M = W_down G[:, S] (G[S, S] + lam I)^{-1}. Depends on S only, so for a
                  given S it is the same whatever selection produced S.

Q-DEIM: Drmac & Gugercin, "A new selection operator for the discrete empirical interpolation
method", SIAM J. Sci. Comput. 38(2), 2016. DEIM: Chaturantabut & Sorensen, SIAM J. Sci.
Comput. 32(5), 2010. Q-DEIM is used instead of the original greedy DEIM because it is
O(n k^2) and its error bound is at least as good; greedy DEIM costs O(k^4) here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import torch

SELECTIONS = ("magnitude", "activation", "deim")
RECOVERIES = ("none", "ls")


@dataclass(frozen=True)
class Reduced:
    """Reduced weights for one layer (float64 on CPU)."""

    index: torch.Tensor  # kept neurons S, sorted, shape [k]
    gate: torch.Tensor  # [k, d]
    up: torch.Tensor  # [k, d]
    down: torch.Tensor  # [d, k]


def magnitude_scores(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    return gate.norm(dim=1) * up.norm(dim=1) * down.norm(dim=0)


def activation_scores(gram: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    return gram.diagonal().clamp_min(0).sqrt() * down.norm(dim=0)


def top_k(scores: torch.Tensor, k: int) -> torch.Tensor:
    # stable: ties broken by lower index, so selections are deterministic
    order = np.argsort(-scores.double().numpy(), kind="stable")
    return torch.from_numpy(np.sort(order[:k]))


def pod_basis(gram: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k eigenvectors of the (symmetric PSD) Gram matrix, columns ordered by eigenvalue."""
    evals, evecs = torch.linalg.eigh(gram.double())
    return evecs[:, torch.argsort(evals, descending=True)[:k]]


def qdeim(basis: torch.Tensor) -> torch.Tensor:
    """k interpolation indices for an n x k basis: the first k pivots of QR(basis^T, pivoting)."""
    k = basis.shape[1]
    _, _, piv = scipy.linalg.qr(basis.double().numpy().T, mode="economic", pivoting=True)
    return torch.from_numpy(np.sort(piv[:k]))


def deim_map(down: torch.Tensor, basis: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """W_down U (U[S])^{-1}, computed by a solve rather than an explicit inverse."""
    # M = W U P^-1 with P = U[S]  <=>  M P = W U  <=>  P^T M^T = (W U)^T
    rhs = (down.double() @ basis).T
    return torch.linalg.solve(basis[index].T, rhs).T


def ls_map(down: torch.Tensor, gram: torch.Tensor, index: torch.Tensor, ridge: float) -> torch.Tensor:
    """Least-squares output recovery; ridge is relative to the mean diagonal of G[S, S]."""
    g = gram.double()
    g_ss = g[index][:, index]
    lam = ridge * float(g_ss.diagonal().mean())
    eye = torch.eye(len(index), dtype=torch.float64)
    # M (G_SS + lam I) = W G[:, S]  ->  (G_SS + lam I) M^T = G[S, :] W^T  (G symmetric)
    return torch.linalg.solve(g_ss + lam * eye, g[index] @ down.double().T).T


def select(selection: str, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, gram: torch.Tensor,
           k: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(kept indices, POD basis or None)."""
    if selection == "magnitude":
        return top_k(magnitude_scores(gate, up, down), k), None
    if selection == "activation":
        return top_k(activation_scores(gram, down), k), None
    if selection == "deim":
        basis = pod_basis(gram, k)
        return qdeim(basis), basis
    raise ValueError(f"unknown selection {selection!r}; expected one of {SELECTIONS}")


def reduce_layer(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, gram: torch.Tensor, k: int,
                 selection: str, recovery: str, ridge: float) -> Reduced:
    n = gate.shape[0]
    if not 0 < k <= n:
        raise ValueError(f"k must be in 1..{n}, got {k}")
    if recovery not in RECOVERIES:
        raise ValueError(f"unknown recovery {recovery!r}; expected one of {RECOVERIES}")
    index, basis = select(selection, gate, up, down, gram, k)
    if recovery == "ls":
        m = ls_map(down, gram, index, ridge)
    elif basis is not None:
        m = deim_map(down, basis, index)
    else:
        m = down.double()[:, index]
    return Reduced(index, gate.double()[index], up.double()[index], m)


def output_error(down: torch.Tensor, gram: torch.Tensor, index: torch.Tensor, m: torch.Tensor) -> float:
    """Relative output error sqrt(sum ||M h[S] - W h||^2 / sum ||W h||^2) over the tokens behind G.

    Exact for the tokens whose Gram is G (it holds the second moments the error needs)."""
    g, w, m = gram.double(), down.double(), m.double()
    ref = torch.trace(w @ g @ w.T)
    cross = torch.trace(m @ g[index] @ w.T)
    own = torch.trace(m @ g[index][:, index] @ m.T)
    return float(((ref - 2 * cross + own).clamp_min(0) / ref).sqrt())
