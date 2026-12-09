"""Forced (harmonic) response of a thin free-edge plate driven through a central hub.
Kirchhoff-Love plate, Morley FEM (scikit-fem), D4-symmetric mesh, structural damping."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.spatial import Delaunay
from skfem import MeshTri, Basis, BilinearForm, asm
from skfem.element import ElementTriMorley
from skfem.helpers import dd, ddot, trace

AL = dict(E=69e9, rho=2700.0, nu=0.33)          # generic aluminium (6061-like); alloy not final
AREA = 32400e-6                                  # m^2, both plates

def _rings(rc, R, h):
    pts, r = [], rc
    while True:
        s = min(h, 0.35 * r); n = 8 * max(1, int(np.ceil(2 * np.pi * r / (8 * s))))
        th = 2 * np.pi * np.arange(n) / n
        pts.append(np.c_[r * np.cos(th), r * np.sin(th)])
        if r >= R - 1e-12: break
        r = r + s
        if R - r < 0.5 * s: r = R
    return np.vstack(pts)

def make_mesh(shape, area, rc, h):
    if shape == 'circle':
        P = _rings(rc, np.sqrt(area / np.pi), h)
    else:
        a = np.sqrt(area); N = int(round(a / 2 / h)); hh = a / 2 / N; rmax = a / 2 - 1.5 * hh
        g = np.arange(-N, N + 1) * hh; X, Y = np.meshgrid(g, g); G = np.c_[X.ravel(), Y.ravel()]
        P = np.vstack([_rings(rc, rmax, h), G[np.hypot(G[:, 0], G[:, 1]) > rmax + 0.6 * hh]])
    W = P[(P[:, 1] > -1e-12) & (P[:, 0] - P[:, 1] > -1e-12)]          # 1/8 wedge
    tri = Delaunay(W).simplices
    tri = tri[np.hypot(*W[tri].mean(1).T) > rc]                        # drop hub
    Ts = [lambda x, y: (x, y), lambda x, y: (-y, x), lambda x, y: (-x, -y), lambda x, y: (y, -x),
          lambda x, y: (y, x), lambda x, y: (-x, y), lambda x, y: (-y, -x), lambda x, y: (x, -y)]
    key, pts, T = {}, [], []
    def idx(x, y):
        k = (int(round(x * 1e9)), int(round(y * 1e9)))
        if k not in key: key[k] = len(pts); pts.append((x, y))
        return key[k]
    for f in Ts:
        m = [idx(*f(*w)) for w in W]; T += [[m[i] for i in t] for t in tri]
    p = np.array(pts).T; t = np.array(T).T
    a2 = (p[0, t[1]] - p[0, t[0]]) * (p[1, t[2]] - p[1, t[0]]) - (p[0, t[2]] - p[0, t[0]]) * (p[1, t[1]] - p[1, t[0]])
    t[1:, a2 < 0] = t[2:0:-1, a2 < 0]                                  # CCW orientation
    return MeshTri(p, t)

class Plate:
    def __init__(s, shape, area=AREA, thick=1e-3, rc=5e-3, hub='clamped', h=5e-3, mat=AL, nmodes=30):
        s.shape, s.rc, s.hub, s.thick = shape, rc, hub, thick
        E, rho, nu = mat['E'], mat['rho'], mat['nu']; D = E * thick**3 / (12 * (1 - nu**2)); s.D, s.rho = D, rho
        s.mesh = m = make_mesh(shape, area, rc, h); s.basis = b = Basis(m, ElementTriMorley())
        @BilinearForm
        def kf(u, v, w): return D * (nu * trace(dd(u)) * trace(dd(v)) + (1 - nu) * ddot(dd(u), dd(v)))
        @BilinearForm
        def mf(u, v, w): return rho * thick * u * v
        s.K, s.M = asm(kf, b), asm(mf, b); s.N = s.K.shape[0]
        s.vd, s.fd = b.nodal_dofs[0], b.facet_dofs[0]
        x, y = m.p; hv = np.hypot(x, y) < rc + 1e-9; hf = hv[m.facets[0]] & hv[m.facets[1]]
        s.R1, s.Rx, s.Ry = b.project(lambda x: 0 * x[0] + 1.0), b.project(lambda x: x[0]), b.project(lambda x: x[1])  # exact rigid-body dof vectors
        s.nhubfacets = int(hf.sum()); s.nring = int(hv.sum()); s.hubvd = s.vd[hv]
        H = list(s.vd[hv]) + (list(s.fd[hf]) if hub == 'clamped' else [])
        H = H if hub != 'free' else []; s.F = np.setdiff1d(np.arange(s.N), H)
        tri = m.t; ar = 0.5 * np.abs((x[tri[1]] - x[tri[0]]) * (y[tri[2]] - y[tri[0]]) - (x[tri[2]] - x[tri[0]]) * (y[tri[1]] - y[tri[0]]))
        s.area = ar.sum(); s.vw = np.bincount(tri.ravel(), np.repeat(ar / 3, 3), m.p.shape[1])
        if nmodes: s.modes(nmodes)
    def rigid(s, q=1.0, sx=0.0, sy=0.0):
        return q * s.R1 + sx * s.Rx + sy * s.Ry
    def modes(s, k=30):
        F = s.F; sg = -1e4 if s.hub == 'free' else 0
        lam, V = sla.eigsh(s.K[F][:, F].tocsc(), k=k, M=s.M[F][:, F].tocsc(), sigma=sg, which='LM')
        o = np.argsort(lam); lam, V = lam[o], V[:, o]
        if s.hub == 'free': lam, V = lam[3:], V[:, 3:]; k -= 3   # drop 3 rigid-body modes
        Vf = np.zeros((s.N, k)); Vf[F] = V; Vf /= np.sqrt(np.einsum('ij,ij->j', Vf, s.M @ Vf))
        s.lam, s.V, s.f = lam, Vf, np.sqrt(lam) / (2 * np.pi)
        s.Vv = Vf[s.vd]
    def response(s, f, q=1.0, tilt=0.0, eta=0.01):
        """Vertex displacement (complex) for sinusoidal hub motion of amplitude q (m).
        tilt = hub-rim displacement as a fraction of q (rocking of the hub about the x axis)."""
        w = 2 * np.pi * f; rig = s.rigid(q, 0.0, tilt * q / s.rc if tilt else 0.0)
        gam = s.V.T @ (s.M @ rig); c = w**2 * gam / (s.lam * (1 + 1j * eta) - w**2)
        return rig[s.vd] + s.Vv @ c, c
    def response_direct(s, f, q=1.0, tilt=0.0, eta=0.01):
        w = 2 * np.pi * f; rig = s.rigid(q, 0.0, tilt * q / s.rc if tilt else 0.0); F = s.F
        A = ((1 + 1j * eta) * s.K - w**2 * s.M)[F][:, F].tocsc()
        u = np.zeros(s.N, complex); u[F] = sla.spsolve(A, w**2 * (s.M @ rig)[F]); return (rig + u)[s.vd]
    def rms(s, wv): return np.sqrt(np.sum(s.vw * np.abs(wv)**2) / s.area)

def _modes_force(s, k=40, m_hub=0.0, ks=0.0):
    """Force-driven hub: hub ring tied to ONE rigid vertical DOF q (mass m_hub, optional suspension ks); plate free elsewhere."""
    F = s.F; nF = len(F); rows = np.r_[F, s.hubvd]; cols = np.r_[np.arange(nF), np.full(len(s.hubvd), nF)]
    T = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(s.N, nF + 1))
    Kr = (T.T @ s.K @ T).tolil(); Mr = (T.T @ s.M @ T).tolil(); Kr[nF, nF] += ks; Mr[nF, nF] += m_hub
    Kr, Mr = Kr.tocsc(), Mr.tocsc(); lam, V = sla.eigsh(Kr, k=k, M=Mr, sigma=-1.0, which='LM')
    o = np.argsort(lam); lam, V = lam[o], V[:, o]; V = V / np.sqrt(np.einsum('ij,ij->j', V, Mr @ V))
    s.fl, s.fq, s.fVv = lam, V[-1], (T @ V)[s.vd]; s.ff = np.sqrt(np.maximum(lam, 0)) / (2 * np.pi)
def _response_force(s, f, eta=0.01):
    """Displacement per unit hub force (vertex values) and hub receptance."""
    w = 2 * np.pi * f; c = s.fq / (s.fl * (1 + 1j * eta) - w**2); return s.fVv @ c, (s.fq * c).sum()
def _driven(s, rel=1e-4):
    """(freq, weight) of modes the central force can excite (symmetric A1 modes), rigid-body mode excluded."""
    w = s.fq**2; ok = (s.ff > 5) & (w > rel * w[s.ff > 5].max()); return s.ff[ok], w[ok] / w[ok].max()
Plate.modes_force, Plate.response_force, Plate.driven = _modes_force, _response_force, _driven
