"""Pressure error against steps: manufactured steady Stokes, patch one level finer. args: BC(wall|per) PATCH(wall|mid|none) N maxsteps"""
import sys, time, numpy as np
from peclet import amr
bc, patch, N, smax = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
dt = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
m = 1 if patch == "none" else 2
o = amr.Octree([m*N, m*N, m*4], lmax=m-1, extent=[1.0, 1.0, 4.0/N])
x0 = {"wall": 0.0, "mid": 0.375, "none": 9.0}[patch]
def todo():
    c = o.centers(); l = o.levels()
    return np.where((l == 1) & (c[:,0] > x0) & (c[:,0] < x0+.25) & (c[:,1] > .25) & (c[:,1] < .75))[0]
if patch != "none":
    while len(t := todo()): 
        for i in t[::-1]: o.refine_leaf(int(i))
    o.balance()
c = o.centers(); l = o.levels(); X, Y = c[:,0], c[:,1]; pi = np.pi
f = amr.Flow(o, density=1.0, viscosity=1.0, dt=dt); f.set_advection(False)
f.set_momentum_tolerance(1e-12); f.set_pressure_tolerance(1e-12)
if patch != "none": f.set_outer_iterations(30, 1e-9)
if bc == "wall":
    for s in ("-x","+x","-y","+y"): f.set_domain_bc(s, "wall")
f.set_solid(lambda x, y, z: 1e3)
sx, sy, s2x, s2y, c2x, c2y = np.sin(pi*X), np.sin(pi*Y), np.sin(2*pi*X), np.sin(2*pi*Y), np.cos(2*pi*X), np.cos(2*pi*Y)
ue = [sx**2*s2y, -s2x*sy**2, 0*X]; pe = np.cos(2*pi*X+.4)*np.cos(2*pi*Y+.7); k = 2*pi*pi
F = [-k*s2y*(2*c2x-1) - 2*pi*np.sin(2*pi*X+.4)*np.cos(2*pi*Y+.7), k*s2x*(2*c2y-1) - 2*pi*np.cos(2*pi*X+.4)*np.sin(2*pi*Y+.7)]
V = 8.0**l; V /= V.sum(); hf = 1/(2*N); fine = (l == 0) if patch != "none" else np.zeros(len(l), bool)
key = np.floor(c/(2*hf)).astype(int); key = key[:,0] + 100000*key[:,1] + 10**10*key[:,2]
_, inv = np.unique(key, return_inverse=True); cnt = np.bincount(inv)
def l2(e): return np.sqrt((V*e*e).sum())
t0 = time.time(); M = 30; dG = []; dR = []; gl = rl = None
q = np.zeros(3*len(X))                      # state u, v, p
ws = np.sqrt(V)                             # volume weights for the least squares
def G(q):
    n = len(X)
    for d in range(2): f.set_velocity(d, q[d*n:(d+1)*n] + dt*F[d])
    f.set_pressure(q[2*n:]); f.step(500, 500)
    p = np.asarray(f.pressure()); r = [np.asarray(f.velocity(d)) for d in range(2)]
    if bc == "per": r = [a-(V*a).sum() for a in r]
    return np.concatenate(r+[p-(V*p).sum()])
for s in range(1, smax+1):
    g = G(q); r = g-q
    if gl is not None:
        dG.append(g-gl); dR.append(r-rl)
        if len(dG) > M: dG.pop(0); dR.pop(0)
    gl, rl = g, r; W = np.tile(ws, 3)
    if dG:
        A = np.array(dR).T*W[:,None]; a = np.linalg.lstsq(A, r*W, rcond=1e-10)[0]; q = g-np.array(dG).T@a
    else: q = g
    n = len(X); e = g[2*n:]-pe; e = e-(V*e).sum(); sm = np.bincount(inv, e)[inv]/cnt[inv]
    eu = np.sqrt(sum(l2(g[d*n:(d+1)*n]-ue[d])**2 for d in range(2))); rp = l2(r[2*n:])
    if s % 10 == 0 or s == smax or rp < 1e-8:
        print(f"{bc} {patch} N={N} s={s} dp/step {rp:.1e} u {eu:.4e} p {l2(e):.4e} group-mean {l2(sm):.3e} alternating {l2(e-sm):.3e} max p {abs(e).max():.3e} at {np.round(c[abs(e).argmax()],3)} {time.time()-t0:.0f}s", flush=True)
    if rp < 1e-8: break
if len(sys.argv) > 6: np.savez(sys.argv[6], c=c, l=l, e=e, V=V)
