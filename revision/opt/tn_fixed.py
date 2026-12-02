"""Exact log-probability of a fixed-sector (PQV3) configuration, in JAX, for use on model samples during training.

Same tensor network as dataGeneration/obcLoopContractibleV3.py (Z2 vertex tensors on an Lx x Ly grid, bit-flip
weights p / 1-p on every edge, open boundaries, projection onto even top-boundary parity), contracted exactly
column by column instead of with ncon: the boundary state is a vector over the Ly horizontal legs and the
running top-parity bit, 2^Ly * 2 numbers. (Lx, Ly) = (L, L-1), as used for every dataset.

Input is the network's own representation: L*L sites in row-major (vi, vj) order, values in {-3, -1, 1, 3},
value index k = (v + 3) / 2 encoding the two bonds of the site as (k // 2, k % 2) = (i=0 bond, i=1 bond).
Configurations the data can never contain (an i=0 bond set at vj = 0 or at vi = L-1) get -inf.
"""
import numpy as np
import jax
import jax.numpy as jnp


def make_log_p_fixed(L, both=False):
    """Returns log_p(v, p) -> log p_fixed(v). With both=True it returns (log p_even, log p_odd): the same sum
    restricted to even / odd top-boundary parity, i.e. the fixed sector and the other logical sector. The
    mixed-sector probability is their average, and a configuration is 'wrong-sector' when log p_odd > log p_even."""
    Lx, Ly = L, L - 1
    D = 2 ** Ly
    d = np.arange(D)
    bits = (d[:, None] >> np.arange(Ly)[None]) & 1                                  # [D, Ly]  bit y of d
    cb = np.concatenate([np.zeros((D, 1), int), np.cumsum(bits, 1) % 2], 1)         # [D, Ly+1] XOR of bits below y_edge
    par = cb[:, -1]                                                                 # [D] parity of d
    xor = d[:, None] ^ d[None, :]                                                   # [D, D] h_out ^ d
    bits_j, cb_j, par_j, xor_j = map(jnp.asarray, (bits, cb, par, xor))
    logZ = (Lx * Ly + Lx - Ly - 1) * np.log(2.0)

    def log_p(v, p):
        """v [L*L] site values, p error rate -> log p_fixed(v)"""
        k = ((v + 3) // 2).astype(jnp.int32).reshape(L, L)
        b0, b1 = k // 2, k % 2                                    # [vi, vj]: i=0 bond, i=1 bond
        ok = (b0[:, 0].sum() == 0) & (b0[L - 1].sum() == 0)       # bonds fixed to 0 in every sample
        s_h = b0[:, 1:]                                           # [x_edge - 1, y], x_edge = 1..Lx
        s_v = b1                                                  # [x, y_edge],     y_edge = 0..Ly
        w = lambda s, i: jnp.where(s == i, 1.0 - p, p)            # weight of observing s on an edge in state i

        def column(psi, x):
            # horizontal edges x_edge = x entering the column (x_edge = 0 is forced to 0: nothing to apply)
            wh = jnp.prod(w(s_h[x - 1][None, :], bits_j), axis=1)                    # [D]
            psi = jnp.where(x > 0, psi * wh[:, None], psi)
            out = jnp.zeros_like(psi)
            for v0 in (0, 1):                                     # state of the y_edge = 0 vertical
                c = jnp.prod(w(s_v[x][None, :], v0 ^ cb_j), axis=1)                  # [D] weight of this column's verticals
                t = v0 ^ par_j                                    # [D] state of the top vertical
                for a in (0, 1):                                  # outgoing parity bit; incoming is a ^ t
                    src = psi[xor_j, (a ^ t)[None, :]]            # [h_out, d] = psi[h_out ^ d, a ^ t(d)]
                    out = out.at[:, a].add(src @ c)
            return out, None

        psi0 = jnp.zeros((D, 2)).at[0, 0].set(1.0)
        psi, _ = jax.lax.scan(column, psi0, jnp.arange(Lx))
        lp = jnp.where(ok, jnp.log(psi[0]) - logZ, -jnp.inf)        # last horizontals forced to 0; [even, odd] parity
        return (lp[0], lp[1]) if both else lp[0]

    return log_p


def logical_flip(v, L):
    """The generator's logical operator (gen.cpp applyLogical(bonds, 1, L, 2)): flip the i=1 bond of every site in
    row vi = L/2. On site values ([-3,-1,1,3] = value index b0*2 + b1) that toggles b1: -3 <-> -1, 1 <-> 3.
    Maps the fixed sector onto the other one exactly: log p_even(flip(x)) = log p_odd(x)."""
    v = v.reshape(v.shape[:-1] + (L, L))
    row = v[..., L // 2, :]
    flipped = jnp.where((row == -3) | (row == 1), row + 2, row - 2)
    return v.at[..., L // 2, :].set(flipped).reshape(v.shape[:-2] + (L * L,))


if __name__ == "__main__":
    # Check against the stored probabilities: test samples -> same reorder/group path as train.py -> log_p.
    import os, sys, pandas as pd
    jax.config.update("jax_enable_x64", True)
    L, n = int(sys.argv[1]) if len(sys.argv) > 1 else 6, 2000
    R = os.path.join(os.environ.get("NQS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")), "testdata/toricopenpqv3/d=2")
    f = jax.jit(jax.vmap(make_log_p_fixed(L), in_axes=(0, None)))
    def group(c):
        pairs = c.reshape(c.shape[0], L * L, 2)
        return np.array([-3, -1, 1, 3])[(pairs[..., 0] == -1).astype(int) * 2 + (pairs[..., 1] == -1).astype(int)]
    reorder = lambda x: x.reshape(x.shape[0], 2, L, L).transpose(0, 2, 3, 1).reshape(x.shape[0], L * L * 2)
    for p in ("0.010", "0.050", "0.100", "0.190"):
        raw = pd.read_csv(f"{R}/measurements_L={L}_p={p}.csv", delimiter=" ", header=None).dropna(axis=1, how="all").to_numpy()[:n]
        ref = np.log(pd.read_csv(f"{R}/ps_L={L}_p={p}.csv", header=None).to_numpy().ravel()[:n])
        got = np.asarray(f(jnp.asarray(group(reorder(raw))), float(p)))
        print(f"L={L} p={p}: n={n}  max |log p - stored| = {np.abs(got - ref).max():.2e}   mean log p = {got.mean():.4f}")
