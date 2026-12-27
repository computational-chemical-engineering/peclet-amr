#!/usr/bin/env python3
"""Dense check of the pressure gradient at 2:1 faces: momentum, truncation, stability, order.

Independent re-implementation (numpy, no `peclet` import) of the all-fluid operators of
`include/peclet/amr/cf_scheme.hpp` and `flow.hpp` on a small periodic graded box, for three
pressure gradients:

  std   grad3, the cf=0 gradient (run with the cf=0 divergence and Laplacian)
  ship  grad3 + buildCfGradDelta, the shipped cf=1 gradient
  r1    the proposed repair R1: grad3 + (1/V_i) A dir (1/3) (p_C* - p_C) in both cells of a 2:1 face

Units: fine width h = 1, density 1, pressure carried as dt p / rho, so the Stokes step depends only
on beta = nu dt / h^2. All tests are 2D or 3D; a 2D mesh is the z-invariant case of the 3D code.

Usage: python tests/study/amr_seam_gradient_dense.py {momentum,leak,moments,spectrum,search,steady,unsteady,code}
Brief and verdict: docs/briefs/seam_momentum_derivation.md, docs/briefs/seam_momentum_verdict.md.
"""
import argparse
import itertools

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spl

BETAS = (0.1, 1.0, 10.0, 100.0)


# ---------------------------------------------------------------- mesh
class Mesh:
    """Periodic octree/quadtree with 2:1 face balance. `split(lo, size, level)` asks for a split."""

    def __init__(self, cells, lmax, split, spacing=1.0):
        self.dim, self.lmax, self.h0 = len(cells), lmax, spacing
        self.N = np.array(cells)
        root = 2**lmax
        assert all(c % root == 0 for c in cells)
        leaves = {tuple(np.array(k) * root): lmax for k in itertools.product(*[range(c // root) for c in cells])}
        todo = list(leaves)
        while todo:
            lo = todo.pop()
            if leaves[lo] > 0 and split(np.array(lo), 2 ** leaves[lo], leaves[lo]):
                todo += self._split(leaves, lo)
        self._index(leaves)
        while True:  # face balance, as BlockOctree::balance
            bad = {j for i in range(self.n) for a in range(self.dim) for d in (-1, 1)
                   for j in self.side(i, a, d) if self.lev[j] > self.lev[i] + 1}
            if not bad:
                break
            for j in bad:
                self._split(leaves, tuple(self.lo[j]))
            self._index(leaves)

    def _split(self, leaves, lo):
        L = leaves.pop(lo) - 1
        kids = [tuple(np.array(lo) + 2**L * np.array(o)) for o in itertools.product((0, 1), repeat=self.dim)]
        for k in kids:
            leaves[k] = L
        return kids

    def _index(self, leaves):
        self.lo = np.array(sorted(leaves))
        self.lev = np.array([leaves[tuple(k)] for k in self.lo])
        self.size = 2**self.lev
        self.n = len(self.lo)
        self.own = np.empty(self.N, dtype=int)
        for i, (lo, s) in enumerate(zip(self.lo, self.size)):
            self.own[tuple(slice(a, a + s) for a in lo)] = i
        self.x = self.lo + 0.5 * self.size[:, None]
        self.V = (self.size.astype(float)) ** self.dim

    def find(self, p):
        return self.own[tuple(np.mod(p, self.N))]

    def side(self, i, a, d):
        """Neighbours across face (a, d): one leaf, or the 2^(dim-1) finer ones (forEachFaceFull)."""
        p = self.lo[i].copy()
        p[a] = p[a] + self.size[i] if d > 0 else p[a] - 1
        j = self.find(p)
        if self.lev[j] >= self.lev[i]:
            return [j]
        out, half = [], self.size[i] // 2
        for o in itertools.product((0, 1), repeat=self.dim - 1):
            q = p.copy()
            q[[t for t in range(self.dim) if t != a]] += half * np.array(o, dtype=int)
            out.append(self.find(q))
        return out

    def faces(self, i, a, d):
        for j in self.side(i, a, d):
            s, sj = self.size[i], self.size[j]
            yield j, float(min(s, sj)) ** (self.dim - 1), 0.5 * (s + sj)

    def star(self, c, f, a):
        """cfAppendStencil: entries of p_C* - p_C. Also counts the fallback branches it takes."""
        out = []
        for t in range(self.dim):
            if t == a:
                continue
            H, dt = float(self.size[c]), self.x[f][t] - self.x[c][t]
            smp = {d: self._sample(c, t, d) for d in (1, -1)}
            if smp[1] and smp[-1]:
                self.count["two-sided"] += 1
                cu = {1: dt / (2 * H) + dt**2 / (2 * H**2), -1: -dt / (2 * H) + dt**2 / (2 * H**2)}
                out.append((c, -(dt**2) / H**2))
                for d in (1, -1):
                    out += [(j, cu[d] * w) for j, w in smp[d]]
            elif smp[1] or smp[-1]:
                self.count["one-sided"] += 1
                d = 1 if smp[1] else -1
                out.append((c, -d * dt / H))
                out += [(j, d * dt / H * w) for j, w in smp[d]]
            else:
                self.count["raw"] += 1
        return out

    def _sample(self, c, t, d):
        p = self.lo[c].copy()
        p[t] = p[t] + self.size[c] if d > 0 else p[t] - 1
        j = self.find(p)
        if self.lev[j] == self.lev[c]:
            return [(j, 1.0)]
        if self.lev[j] + 1 != self.lev[c]:
            return None
        lo, half, w = self.lo[c].copy(), self.size[c] // 2, 0.5**self.dim
        lo[t] += d * self.size[c]
        kids = [self.find(lo + half * np.array(o)) for o in itertools.product((0, 1), repeat=self.dim)]
        return [(k, w) for k in kids] if all(self.lev[k] + 1 == self.lev[c] for k in kids) else None


class Ops:
    """Sparse operators, rows = leaves. G* and D* are lists over the axes."""

    def __init__(self, m):
        self.m, n, dim = m, m.n, m.dim
        m.count = {"two-sided": 0, "one-sided": 0, "raw": 0}
        name = ("Gstd", "Gship", "Gr1", "Dstd", "Dquad")
        E = {k: [([], [], []) for _ in range(dim)] for k in name}
        E.update(Lstd=[([], [], [])], dL=[([], [], [])])

        def add(k, a, i, j, w):
            r, c, v = E[k][a]
            r.append(i), c.append(j), v.append(w)

        for i in range(n):
            for a in range(dim):
                S = {d: list(m.faces(i, a, d)) for d in (1, -1)}
                cf = any(m.lev[j] != m.lev[i] for d in S for j, _, _ in S[d])
                dist = {d: S[d][0][2] for d in S}
                w_side = {d: dist[-d] / (dist[1] + dist[-1]) if cf else 0.5 for d in S}
                for d in (1, -1):
                    for j, A, r in S[d]:
                        for k, w in (("Gstd", 0.5), ("Gship", w_side[d]), ("Gr1", 0.5)):
                            g = w * d / (len(S[d]) * r)
                            add(k, a, i, j, g), add(k, a, i, i, -g)
                        q = d * A / m.V[i]
                        add("Lstd", 0, i, j, A / r / m.V[i]), add("Lstd", 0, i, i, -A / r / m.V[i])
                        for c in (i, j):
                            add("Dstd", a, i, c, 0.5 * q)
                        if m.lev[j] == m.lev[i]:
                            for c in (i, j):
                                add("Dquad", a, i, c, 0.5 * q)
                            continue
                        co, fi = (j, i) if m.lev[j] > m.lev[i] else (i, j)
                        star = m.star(co, fi, a)
                        wF, wC = 0.5 * m.size[co] / r, 0.5 * m.size[fi] / r
                        add("Dquad", a, i, fi, wF * q), add("Dquad", a, i, co, wC * q)
                        sg = 1.0 if co == j else -1.0
                        for c, w in star:
                            add("Dquad", a, i, c, wC * q * w)
                            add("Gr1", a, i, c, q * w / 3.0)
                            add("Gship", a, i, c, w_side[d] / len(S[d]) * d * sg / r * w)
                            add("dL", 0, i, c, sg * A / r / m.V[i] * w)
        mk = lambda e: sp.csr_matrix((e[2], (e[0], e[1])), shape=(n, n))
        for k, v in E.items():
            setattr(self, k, [mk(e) for e in v] if len(v) == dim and k[0] in "GD" else mk(v[0]))

    def scheme(self, name):
        """(D, G, lagged Laplacian correction) as the solver pairs them."""
        zero = 0.0 * self.dL
        return {"std": (self.Dstd, self.Gstd, zero), "ship": (self.Dquad, self.Gship, self.dL),
                "r1": (self.Dquad, self.Gr1, self.dL)}[name]


# ---------------------------------------------------------------- meshes used by the tests
def in_boxes(boxes):
    """Split a leaf of level L iff it lies in one of the (lo, hi, level) boxes with L > level."""
    return lambda lo, s, L: any(L > lv and np.all(lo >= a) and np.all(lo + s <= b) for a, b, lv in boxes)


def random_mesh(cells, lmax, frac, seed):
    rng = np.random.default_rng(seed)
    return Mesh(cells, lmax, lambda lo, s, L: rng.random() < frac)


def named_meshes():
    yield "3D 8^3 centred block", Mesh((8,) * 3, 1, in_boxes([((2,) * 3, (6,) * 3, 0)]))
    yield "3D 8^3 one root cell", Mesh((8,) * 3, 1, in_boxes([((0,) * 3, (2,) * 3, 0)]))
    L = [((0, 0, 0), (4, 2, 4), 0), ((0, 0, 0), (2, 6, 2), 0), ((4, 4, 6), (6, 6, 8), 0)]
    yield "3D 8^3 asymmetric", Mesh((8,) * 3, 1, in_boxes(L))
    yield "3D 8^3 random 50 %", random_mesh((8,) * 3, 1, 0.5, 1)
    yield "3D 12x8x10 asymmetric", Mesh((12, 8, 10), 1, in_boxes([((2, 0, 2), (8, 4, 6), 0), ((2, 4, 2), (4, 6, 8), 0)]))
    yield "2D 32^2 off-centre box", off_centre_box(32, 2)
    yield "3D 16^3 off-centre box", off_centre_box(16, 3)
    yield "3D 16^3 3 levels", Mesh((16,) * 3, 2, in_boxes([((4,) * 3, (12, 8, 12), 1), ((4, 4, 4), (8, 8, 6), 0)]))


# ---------------------------------------------------------------- C1-C3
def cmd_momentum(_):
    print(f"{'mesh':>24} {'n':>5} {'branches 2/1/0':>16} | largest entry of sum_i V_i G (row vector): "
          f"std, ship, r1 | |G_r1 - D_quad|, |G_std - shared 2/3 1/3 form|")
    meshes = list(named_meshes())
    meshes += [("3D 32^3 5 levels random", random_mesh((32,) * 3, 4, 0.5, 5))]
    meshes += [("2D 64^2 6 levels random", random_mesh((64,) * 2, 5, 0.6, 7))]
    for name, m in meshes:
        o = Ops(m)
        mom = [max(abs(m.V @ g).max() for g in G) for G in (o.Gstd, o.Gship, o.Gr1)]
        pair = max(abs(g - d).max() for g, d in zip(o.Gr1, o.Dquad))
        err = 0.0
        for a in range(m.dim):
            r, c, v = [], [], []
            for i in range(m.n):
                for d in (1, -1):
                    for j, A, dist in m.faces(i, a, d):
                        r += [i, i]
                        c += [i, j]
                        v += [d * A / m.V[i] * 0.5 * m.size[j] / dist, d * A / m.V[i] * 0.5 * m.size[i] / dist]
            err = max(err, abs(sp.csr_matrix((v, (r, c)), shape=(m.n,) * 2) - o.Gstd[a]).max())
        br = "/".join(str(m.count[k]) for k in ("two-sided", "one-sided", "raw"))
        print(f"{name:>24} {m.n:5d} {br:>16} | {mom[0]:.2e} {mom[1]:.2e} {mom[2]:.2e} | {pair:.1e} {err:.1e}", flush=True)


def cmd_leak(_):
    """C2: total leak of the shipped gradient against the per-sub-face leading order."""
    print("total leak sum_i V_i (G_ship p)_i / V per axis; predicted = sum over 2:1 sub-faces of "
          "s h^4 [lap_t p / 8 - 3 p_nn / 8]")
    for dim, Ns in ((2, (16, 32, 64, 128)), (3, (16, 32))):
        for N in Ns:
            q = N // 8
            m = Mesh((N,) * dim, 1, in_boxes([((2 * q,) * dim, (6 * q,) + (4 * q,) * (dim - 1), 0)]))
            o, k = Ops(m), 2 * np.pi / N
            sh = np.array([0.37, 0.21, 0.13])[:dim] * 2 * np.pi
            f = lambda x: np.prod(np.sin(k * x + sh), axis=-1)
            got = np.array([m.V @ (g @ f(m.x)) for g in o.Gship])
            pred, r1 = np.zeros(dim), np.array([m.V @ (g @ f(m.x)) for g in o.Gr1])
            for i in range(m.n):
                for a in range(dim):
                    for d in (1, -1):
                        for j, A, _ in m.faces(i, a, d):
                            if m.lev[j] > m.lev[i]:
                                x = m.x[i].copy()
                                x[a] += 0.5 * d
                                # f'' along each axis is -k^2 f for this product of sines
                                pred[a] += d * A * (-(k**2) * f(x)) * ((dim - 1) / 8 - 3 / 8)
            V = m.V.sum()
            print(f"  {dim}D N={N:4d} leak*N/V {got * N / V}  pred*N/V {pred * N / V}  "
                  f"ratio {got / np.where(abs(pred) > 0, pred, 1)}  r1 {abs(r1).max() / V:.1e}", flush=True)


# ---------------------------------------------------------------- C4
def cmd_moments(_):
    """Row moments of G against polynomials centred at the cell: exactness and O(h) coefficients."""
    cases = [("2 levels", Mesh((16,) * 3, 1, in_boxes([((4,) * 3, (10, 12, 8), 0)]))),
             ("3 levels", Mesh((32,) * 3, 2, in_boxes([((8,) * 3, (24,) * 3, 1), ((12,) * 3, (20,) * 3, 0)]))),
             ("5 levels random (2D)", random_mesh((128,) * 2, 4, 0.5, 5))]
    for name, m in cases:
        o = Ops(m)
        print(f"{name}: n={m.n} branches {m.count}")
        for sch in ("Gstd", "Gship", "Gr1"):
            lin, cf_t = 0.0, {}
            for a in range(m.dim):
                G = getattr(o, sch)[a].tocoo()
                X = m.x[G.col] - m.x[G.row]
                X -= m.N * np.round(X / m.N)
                h = m.size.astype(float)
                mom = lambda v: np.bincount(G.row, G.data * v, m.n)
                lin = max([lin] + [abs(mom(X[:, b]) - (a == b)).max() for b in range(m.dim)])
                # clean cells: one 2:1 side on this axis, all closures two-sided on same-level samples
                ts = [t for t in range(m.dim) if t != a]
                for key, v, sc in [("nn", 0.5 * X[:, a] ** 2, 1), ("tt", 0.5 * X[:, ts[0]] ** 2, 1),
                                   ("nt", X[:, a] * X[:, ts[0]], 1)] + \
                                  ([("t1t2", X[:, ts[0]] * X[:, ts[1]], 1)] if m.dim == 3 else []):
                    e = mom(v) / h
                    for i in range(m.n):
                        lv = {d: {int(m.lev[j]) for j in m.side(i, a, d)} for d in (1, -1)}
                        kind = "/".join("C" if max(lv[d]) > m.lev[i] else "F" if min(lv[d]) < m.lev[i] else "S"
                                        for d in (-1, 1))
                        cf_t.setdefault((key, kind), []).append(e[i])
            print(f"  {sch:>5}: max error on linear p {lin:.2e}; O(h) coefficients (own width = 1), kind = -side/+side")
            for key in ("nn", "tt", "nt", "t1t2"):
                s = []
                for kind in ("S/S", "S/C", "C/S", "S/F", "F/S", "F/F", "F/C", "C/F"):
                    v = np.round(cf_t.get((key, kind), []), 4)
                    if len(v):
                        u, c = np.unique(v, return_counts=True)
                        mode = u[np.argmax(c)]
                        s.append(f"{kind}: {mode:+.4f} [{u[0]:+.4f},{u[-1]:+.4f}]")
                if s:
                    print(f"      p_{key:<5}" + "  ".join(s))


# ---------------------------------------------------------------- C6
def step_matrix(o, name, beta, lag=True):
    """(u, dt p) -> (u, dt p) of one Stokes step: predictor, projection, rotational update."""
    m = o.m
    n, dim = m.n, m.dim
    D, G, dL = o.scheme(name)
    I = np.eye(n)
    L = o.Lstd.toarray()
    A = I - beta * L
    B = I + beta * dL.toarray() if lag else I
    if not lag:
        A = A - beta * dL.toarray()
    luA = sla.lu_factor(A)
    Linv = sla.solve(L - np.outer(np.ones(n), m.V) / m.V.sum() * abs(L).max(), I)
    uu = sla.lu_solve(luA, B)
    T = np.zeros(((dim + 1) * n,) * 2)
    Us = np.zeros((dim * n, (dim + 1) * n))  # u* = Us (u, p)
    for a in range(dim):
        Us[a * n:(a + 1) * n, a * n:(a + 1) * n] = uu
        Us[a * n:(a + 1) * n, dim * n:] = -sla.lu_solve(luA, G[a].toarray())
    div = sum(D[a] @ Us[a * n:(a + 1) * n] for a in range(dim))
    div = np.asarray(div)
    phi = Linv @ div
    phi -= np.outer(np.ones(n), m.V @ phi) / m.V.sum()
    for a in range(dim):
        T[a * n:(a + 1) * n] = Us[a * n:(a + 1) * n] - G[a] @ phi
    T[dim * n:] = phi - beta * div
    T[dim * n:, dim * n:] += I
    return T


def deflate(T, n, dim):
    """The step on the quotient by the invariant constants (dim velocities, one pressure)."""
    C = np.kron(np.eye(dim + 1), np.ones((n, 1)) / np.sqrt(n))
    Q = sla.qr(C)[0][:, dim + 1:]
    return Q.T @ T @ Q


def projection_range(o, name):
    """Eigenvalues q of L^-1 D G: P = I - G L^-1 D has eigenvalues 1 and 1 - q. Returns max |1 - q|, Re, Im."""
    D, G, _ = o.scheme(name)
    n, w = o.m.n, o.m.V / o.m.V.sum()
    L = o.Lstd.toarray()
    DG = np.asarray(sum((d @ g for d, g in zip(D, G)), sp.csr_matrix((n, n))).todense())
    q = sla.eigvals(sla.solve(L - np.outer(np.ones(n), w) * abs(L).max(), DG))
    return abs(1 - q).max(), q.real.min(), q.real.max(), abs(q.imag).max()


def analyse(T, tol=1e-8):
    ev = sla.eigvals(T, check_finite=False)
    one = abs(ev - 1) < tol
    rest = ev[~one]
    k = np.argmax(abs(rest))
    P, big = T, []
    for _ in range(20):  # T^(2^20): a Jordan block at 1 or a growing mode shows here
        P = P @ P
        big.append(np.linalg.norm(P, 1))
        if not np.isfinite(big[-1]) or big[-1] > 1e30:
            break
    return int(one.sum()), rest[k], big[4], big[-1]


def cmd_spectrum(args):
    print("spectral radius of the full Stokes step without the constant modes; #1 = eigenvalues equal to 1 "
          "(null modes of G), then the largest other |lambda|, |T^32|_1, |T^(2^20)|_1")
    betas = tuple(args.beta or BETAS)
    for name, m in named_meshes():
        if not args.min_state <= m.n * (m.dim + 1) <= args.max_state:
            continue
        o, W = Ops(m), sp.diags(m.V)
        for s in ("std", "ship", "r1"):
            D, G, _ = o.scheme(s)
            r = projection_range(o, s)
            adj = max(abs(W @ g + (W @ d).T).max() for d, g in zip(D, G))
            print(f"{name:>24} n={m.n:4d} {s:>4} projection: max|1-q|={r[0]:.10f} Re q in [{r[1]:+.2e}, {r[2]:.4f}] "
                  f"|Im q|<={r[3]:.1e}; max |V G + (V D)^T| = {adj:.3f}")
            for b in betas:
                k, l, p5, p20 = analyse(deflate(step_matrix(o, s, b), m.n, m.dim))
                print(f"{name:>24} n={m.n:4d} {s:>4} beta={b:<7g} #1={k:2d} max|l|={abs(l):.10f} "
                      f"l={l.real:+.6f}{l.imag:+.6f}i |T^32|={p5:.2e} |T^2^20|={p20:.2e}", flush=True)


def cmd_search(args):
    """Many random meshes: look for a mode that grows for one gradient and not for the others."""
    worst, proj = {}, {}
    for seed in range(args.seeds):
        rng = np.random.default_rng(1000 + seed)
        dim = args.dim
        lmax = args.lmax
        cells = tuple(int(2**lmax * rng.integers(2, 7 if dim == 2 else 4)) for _ in range(dim))
        m = random_mesh(cells, lmax, rng.uniform(0.1, 0.8), seed)
        if m.n * (dim + 1) > args.max_state or m.n < 3 or m.lev.min() == m.lev.max():
            continue
        o = Ops(m)
        for s in ("std", "ship", "r1"):
            r = projection_range(o, s)
            w = proj.setdefault(s, [0.0, 9.0, 0.0, 0.0])
            proj[s] = [max(w[0], r[0]), min(w[1], r[1]), max(w[2], r[2]), max(w[3], r[3])]
            for b in BETAS + (1e4,):
                for lag in (True, False) if s != "std" else (True,):
                    k, l, p5, p20 = analyse(deflate(step_matrix(o, s, b, lag), m.n, dim))
                    w = worst.setdefault((s, b, lag), [0, 0, 0.0, None, 0.0])
                    w[0] += 1
                    w[1] += abs(l) > 1 + 1e-9 or p20 > 1e8
                    if abs(l) > w[2]:
                        w[2], w[3] = abs(l), (seed, cells, m.n)
                    w[4] = max(w[4], p20)
    print(f"dim {args.dim} lmax {args.lmax}: scheme, beta, lagged lap correction: meshes, growing, "
          "largest |lambda| != 1, where, largest |T^(2^20)|_1")
    for s, r in proj.items():
        print(f"  {s:>4} projection over all meshes: max|1-q|={r[0]:.10f} Re q in [{r[1]:+.2e}, {r[2]:.4f}] |Im q|<={r[3]:.1e}")
    for (s, b, lag), w in worst.items():
        print(f"  {s:>4} beta={b:<7g} lag={int(lag)} meshes={w[0]:4d} growing={w[1]:4d} "
              f"max|l|={w[2]:.8f} at {w[3]} |T^2^20|={w[4]:.2e}", flush=True)


# ---------------------------------------------------------------- C5
def off_centre_box(N, dim):
    return Mesh((N,) * dim, 1, in_boxes([((N // 4,) * dim, (3 * N // 4,) + (N // 2,) * (dim - 1), 0)]))


def fields(m, Au=1.0, Ap=10.0):
    """Exact u, p, grad p, lap u at the cell centres of the unit box (div u = 0)."""
    dim, k = m.dim, 2 * np.pi
    x = (k * m.x / m.N[0] + k * np.array([0.37, 0.21, 0.13])[:dim]).T
    pz = np.cos(x[2]) if dim == 3 else 1.0
    U = Au * np.array([np.sin(x[0]) * np.cos(x[1]) * pz, -np.cos(x[0]) * np.sin(x[1]) * pz] +
                      ([0 * x[0]] if dim == 3 else []))
    sn, cs = np.sin(x + 0.4), np.cos(x + 0.4)
    dP = np.array([Ap * k * cs[a] * np.prod(np.delete(sn, a, 0), axis=0) for a in range(dim)])
    return U, Ap * np.prod(sn, axis=0), dP, -dim * k**2 * U


def norms(V, eu, ep):
    return np.array([abs(eu).max(), np.sqrt((V * eu**2).sum()), abs(ep).max(), np.sqrt((V * ep**2).sum())])


def report(tag, N, e, prev, key, extra=""):
    od = np.log(prev[key][1] / e) / np.log(N / prev[key][0]) if key in prev else np.full(4, np.nan)
    prev[key] = N, e
    print(f"  {tag} | u max {e[0]:.2e} ({od[0]:.2f}) L2 {e[1]:.2e} ({od[1]:.2f}) | "
          f"p max {e[2]:.2e} ({od[2]:.2f}) L2 {e[3]:.2e} ({od[3]:.2f}){extra}", flush=True)


def cmd_steady(args):
    """Fixed point of the step (-nu L_quad u + G p = f, D u = 0), direct solve of the error equations.

    The error is linear in the truncation, so it is split by source: visc (Laplacian), grad (the pressure
    gradient under test), div (the constraint). `accel` is the constant body force the solve needs besides f:
    a momentum imbalance. `rough`: rms pressure error over the fine cells away from the 2:1 faces, then the
    same after a [1 2 1]/4 average along every axis, which removes any odd-even mode."""
    dim, prev = args.dim, {}
    print(f"{dim}D steady Stokes, box 1, nu = 1, |u| = 1, |p| = 10, error by truncation source, (order)")
    for N in args.n:
        m = off_centre_box(N, dim)
        o, h, n, V, (U, P, dP, LU) = Ops(m), 1.0 / N, m.n, m.V / m.V.sum(), fields(m)
        nb = [np.array([[m.find(m.lo[i] + d * e) for d in (-1, 1)] for i in range(n)]) for e in np.eye(dim, dtype=int)]
        inner = np.array([m.lev[i] == 0 and all(m.lev[m.find(m.lo[i] + np.array(d))] == 0
                          for d in itertools.product((-1, 0, 1), repeat=dim)) for i in range(n)])
        for s in ("std", "ship", "r1"):
            D, G, dL = o.scheme(s)
            L, one = (o.Lstd + dL) / h**2, sp.csr_matrix(np.ones((n, 1)))
            v = sp.csr_matrix(V[None, :])
            row = lambda a, q: [q if b == a else None for b in range(dim)]
            K = [row(a, -L) + [G[a] / h] + row(a, one) + [None] for a in range(dim)]
            K += [[d / h for d in D] + [None] * (dim + 1) + [one]]
            K += [row(a, v) + [None] * (dim + 2) for a in range(dim)] + [[None] * dim + [v] + [None] * (dim + 1)]
            lu = spl.splu(sp.bmat(K, format="csc"))
            tL = np.array([L @ U[a] - LU[a] for a in range(dim)])
            tG = np.array([dP[a] - G[a] @ P / h for a in range(dim)])
            tG -= (tG @ V)[:, None] if s != "ship" else 0.0  # f sampled at centres has a mean of O(h^2)
            tD = -sum(D[a] @ U[a] for a in range(dim)) / h
            for nm, (rm, rd) in dict(visc=(tL, 0 * tD), grad=(tG, 0 * tD), div=(0 * tL, tD), all=(tL + tG, tD)).items():
                z = lu.solve(np.concatenate([rm.ravel(), rd, np.zeros(dim + 1)]))
                ep = z[dim * n:(dim + 1) * n]
                sm = ep
                for k in nb:
                    sm = 0.5 * sm + 0.25 * sm[k].sum(1)
                q = [np.sqrt((w[inner] ** 2).mean()) for w in (ep, sm)]
                report(f"N={N:4d} {s:>4} {nm:>4}", N, norms(V, z[:dim * n].reshape(dim, n), ep), prev, (s, nm),
                       f" | accel {abs(z[-dim - 1:-1]).max():.1e} rough {q[0]:.1e} -> {q[1]:.1e}")


def cmd_unsteady(args):
    """Time-accurate runs of the step itself, dt = 0.8 h^2, u and p ~ cos(40 t), t = 0.02."""
    dim, prev = args.dim, {}
    print(f"{dim}D time-accurate Stokes, dt = 0.8 h^2, exact start; drive 'p' has u = 0 and drive 'u' has p = 0")
    for drive, amp in (("p", (0.0, 10.0)), ("u", (1.0, 0.0))):
        for N in args.n:
            m = off_centre_box(N, dim)
            o, h, n, V, (U, P, dP, LU) = Ops(m), 1.0 / N, m.n, m.V / m.V.sum(), fields(m, *amp)
            steps = int(round(0.02 / (0.8 * h**2)))
            dt = 0.02 / steps
            L = o.Lstd / h**2
            A = spl.splu(sp.csc_matrix(sp.identity(n) - dt * L))
            luL = spl.splu(sp.csc_matrix(sp.csr_matrix(L.multiply(V[:, None])))[1:, 1:])
            for s in ("std", "ship", "r1"):
                D, G, dL = o.scheme(s)
                u, p = U.copy(), P.copy()
                for st in range(1, steps + 1):
                    c, dc = np.cos(40 * st * dt), -40 * np.sin(40 * st * dt)
                    f = dc * U - c * (LU - dP)
                    us = np.array([A.solve(u[a] + dt * (dL @ u[a] / h**2 + f[a] - G[a] @ p / h)) for a in range(dim)])
                    div = sum(D[a] @ us[a] for a in range(dim)) / h
                    phi = np.concatenate([[0.0], luL.solve((V * div)[1:])])
                    u = np.array([us[a] - G[a] @ phi / h for a in range(dim)])
                    p = p + phi / dt - div
                eu, ep = u - c * U, p - c * P
                report(f"drive {drive} N={N:4d} {s:>4} steps={steps:4d}", N, norms(V, eu, ep - V @ ep), prev, (drive, s))


# ---------------------------------------------------------------- against the code
def cmd_code(_):
    """One step of peclet.amr.Flow (needs PYTHONPATH=<build>) against the dense std / ship step."""
    from peclet import amr

    lo, hi = np.array([2, 2, 2]), np.array([10, 6, 8])
    m = Mesh((16, 16, 16), 1, in_boxes([(lo, hi, 0)]))
    t = amr.Octree(cells=[16] * 3, lmax=1, origin=[0.0] * 3, spacing=1.0)
    while True:
        c, L = t.centers(), t.levels()
        k = [i for i in range(len(L)) if L[i] > 0 and np.all(c[i] > lo) and np.all(c[i] < hi)]
        if not k:
            break
        t.refine_leaf(int(k[0]))
    t.balance()
    order = np.array([m.find(np.floor(x).astype(int)) for x in t.centers()])
    assert len(order) == m.n and len(set(order)) == m.n
    o, rng = Ops(m), np.random.default_rng(3)
    for s, cf in (("std", 0), ("ship", 1)):
        for beta in (1e-9, 1.0, 100.0):
            f = amr.Flow(t, density=1.0, viscosity=beta, dt=1.0)
            f.set_advection(False)
            f.set_cf_scheme(cf)
            f.set_solid(lambda x, y, z: 1e3)
            f.set_pressure_tolerance(1e-13)
            f.set_momentum_tolerance(1e-13)
            w = rng.standard_normal((4, m.n))
            for a in range(3):
                f.set_velocity(a, w[a][order].copy())
            f.set_pressure(w[3][order].copy())
            f.step(500, 500)
            got = np.array([np.asarray(f.velocity(a)) for a in range(3)] + [np.asarray(f.pressure())])
            exp = (step_matrix(o, s, beta) @ w.ravel()).reshape(4, -1)[:, order]
            got[3] -= got[3].mean()
            exp[3] -= exp[3].mean()
            print(f"  cf={cf} beta={beta:<7g} max |code - dense| u {abs(got[:3] - exp[:3]).max():.2e} "
                  f"p {abs(got[3] - exp[3]).max():.2e}  (|u| {abs(exp[:3]).max():.2f}, |p| {abs(exp[3]).max():.2f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["momentum", "leak", "moments", "spectrum", "search", "steady", "unsteady", "code"])
    ap.add_argument("--dim", type=int, default=2)
    ap.add_argument("--lmax", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--min-state", type=int, default=0)
    ap.add_argument("--max-state", type=int, default=1100)
    ap.add_argument("--beta", type=float, nargs="*")
    ap.add_argument("--n", type=int, nargs="+", default=[16, 32, 64])
    a = ap.parse_args()
    np.set_printoptions(precision=4, suppress=False, linewidth=200)
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
