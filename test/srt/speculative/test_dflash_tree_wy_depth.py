"""CPU reproduction of the block-16 DFlash tree-verify bug (fixed in the same commit).

The WY tree-verify kernel (`kernels/ops/attention/fla/gdn_tree_wy.py::_tree_wy_kernel`) computes
u = (I + Gm)^-1 r with the Neumann series sum_{j<=DEPTH} (-Gm)^j, which is exact only when DEPTH is at
least the deepest node (root = 0).  The call site passed a fixed 8: exact for block-8 drafts (7 lattice
positions) and silently wrong for block-16 drafts (15 positions), which showed up as greedy tree-16 outputs
diverging from chain-8 on deep-accept sets (gsm8k c=1 median prefix agreement 0.40 vs AR floor 1.00).

This test re-implements the kernel's closed form in torch (same math as the Triton kernel, fp64) and checks
it against a per-path recurrent gated-delta-rule reference (the "recurrent verify"):
  S_t = exp(g_t) * S_parent(t) * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T ;  o_t = S_t q_t.
"""
import math
import unittest

import torch


def chain_parents(n):
    return [-1] + list(range(n - 1))


def random_tree_parents(n, max_depth, seed):
    """Random tree with n nodes whose depth never exceeds max_depth."""
    g = torch.Generator().manual_seed(seed)
    parents, depth = [-1], [0]
    for i in range(1, n):
        cands = [j for j in range(i) if depth[j] < max_depth]
        p = cands[int(torch.randint(len(cands), (1,), generator=g))]
        parents.append(p)
        depth.append(depth[p] + 1)
    return parents


def ancestor_masks(parents):
    n = len(parents)
    aim = torch.zeros(n, n, dtype=torch.bool)
    for t in range(n):
        a = t
        while a >= 0:
            aim[t, a] = True
            a = parents[a]
    am = aim & ~torch.eye(n, dtype=torch.bool)
    return am, aim


def recurrent_reference(q, k, v, g, beta, S0, parents):
    """Per-node state along the root-to-node path (pool layout S[v, k])."""
    n = q.shape[0]
    states = [None] * n
    out = torch.empty(n, v.shape[1], dtype=torch.float64)
    for t in range(n):
        Sp = S0 if parents[t] < 0 else states[parents[t]]
        a = math.exp(g[t].item())
        S = a * Sp
        S = S - beta[t] * torch.outer(S @ k[t], k[t])  # delta rule: remove old value for k_t
        S = S + beta[t] * torch.outer(v[t], k[t])
        states[t] = S
        out[t] = S @ q[t]
    return out


def wy_closed_form(q, k, v, g, beta, S0, parents, depth_terms):
    """Torch transcription of _tree_wy_kernel (fp64): returns o [n, dv]."""
    am, aim = ancestor_masks(parents)
    am, aim = am.double(), aim.double()
    cg = aim @ g  # cumulative log-decay incl. self
    gt = torch.exp(cg)
    s0t = S0.T  # [k, v]
    s0q = q @ s0t
    s0k = k @ s0t
    ratio = torch.exp(torch.where(aim > 0, cg[:, None] - cg[None, :], torch.zeros_like(aim)))
    kk = k @ k.T
    kq = q @ k.T
    gm = beta[:, None] * ratio * kk * am  # strictly lower-triangular over ancestors
    r = beta[:, None] * (v - gt[:, None] * s0k)
    u = r.clone()
    acc = r.clone()
    for _ in range(depth_terms):  # kernel: for _ in tl.static_range(DEPTH)
        acc = -(gm @ acc)
        u = u + acc
    c = ratio * kq * aim
    return gt[:, None] * s0q + c @ u


def make_inputs(n, dk, dv, seed):
    g = torch.Generator().manual_seed(seed)
    # keys of consecutive tokens are strongly correlated in the served model (that is what makes the
    # delta rule's (I + Gm)^-1 non-trivial); random unit keys would hide the truncation
    base = torch.randn(1, dk, generator=g, dtype=torch.float64)
    k = base + 0.35 * torch.randn(n, dk, generator=g, dtype=torch.float64)
    q = base + 0.35 * torch.randn(n, dk, generator=g, dtype=torch.float64)
    q = q / q.norm(dim=1, keepdim=True)
    k = k / k.norm(dim=1, keepdim=True)
    v = torch.randn(n, dv, generator=g, dtype=torch.float64)
    glog = -torch.rand(n, generator=g, dtype=torch.float64) * 0.3  # log-decay in (-0.3, 0]
    beta = torch.rand(n, generator=g, dtype=torch.float64) * 0.3 + 0.7  # served betas sit near 1
    S0 = torch.randn(dv, dk, generator=g, dtype=torch.float64) * 0.5
    return q, k, v, glog, beta, S0


class TestDFlashTreeWYDepth(unittest.TestCase):
    def _max_err(self, parents, depth_terms, seed=0):
        q, k, v, g, beta, S0 = make_inputs(len(parents), 8, 6, seed)
        ref = recurrent_reference(q, k, v, g, beta, S0, parents)
        got = wy_closed_form(q, k, v, g, beta, S0, parents, depth_terms)
        return (ref - got).abs().max().item()

    def test_block8_tree16_depth7_exact_with_8_terms(self):
        # block-8 draft: 7 lattice positions -> depth <= 7; the old fixed DEPTH=8 is exact
        for seed in range(3):
            self.assertLess(self._max_err(random_tree_parents(16, 7, seed), 8, seed), 1e-9)

    def test_block16_chain16_depth15_wrong_with_8_terms(self):
        # block-16 draft, 16-node spine (FORCE_SPINE / deepest path): the fixed DEPTH=8 truncates the series
        err = self._max_err(chain_parents(16), 8)
        self.assertGreater(err, 1e-3, f"expected truncation error, got {err}")

    def test_block16_tree_depth15_exact_with_block_size_terms(self):
        # fix: DEPTH = draft block size (= deepest node + 1) restores exactness for chain and random trees
        self.assertLess(self._max_err(chain_parents(16), 16), 1e-9)
        for seed in range(3):
            self.assertLess(self._max_err(random_tree_parents(16, 15, seed), 16, seed), 1e-9)
        for seed in range(3):  # tree-32 on a block-16 draft: 32 nodes, depth <= 15
            self.assertLess(self._max_err(random_tree_parents(32, 15, seed), 16, seed), 1e-9)

    def test_error_grows_with_depth_beyond_terms(self):
        errs = [self._max_err(chain_parents(n), 8) for n in (9, 12, 16)]
        self.assertLess(self._max_err(chain_parents(9), 8), 1e-9)  # depth 8 still exact with 8 terms (j = 0..8)
        self.assertTrue(errs[1] > 1e-6 and errs[2] > errs[1], errs)


if __name__ == "__main__":
    unittest.main()
