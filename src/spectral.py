import numpy as np
import pyvista as pv
from numpy.linalg import svd
from scipy.sparse import coo_matrix, diags
import scipy.sparse.linalg as sla
from scipy.sparse.linalg import LinearOperator

def angle(u, v):
    cu = (u * v).sum() / (np.linalg.norm(u) * np.linalg.norm(v))
    return np.arccos(np.clip(cu, -1, 1))


def cot(theta):
    return np.cos(theta) / np.sin(theta)

def voronoi_area(i, j, k, V):
    """Mixed/Voronoi area for corner at i of triangle (i,j,k)."""
    vi, vj, vk = V[i], V[j], V[k]
    e_ij = np.linalg.norm(vj - vi)
    e_ik = np.linalg.norm(vk - vi)
    e_jk = np.linalg.norm(vk - vj)

    # acute
    ci = ((vj-vi)*(vk-vi)).sum() / (e_ij * e_ik)
    cj = ((vk-vj)*(vi-vj)).sum() / (e_jk * e_ij)
    ck = ((vi-vk)*(vj-vk)).sum() / (e_ik * e_jk)
    si = np.sqrt(1-ci**2)
    sj = np.sqrt(1-cj**2)
    sk = np.sqrt(1-ck**2)
    if ci > 0 and cj > 0 and ck > 0:
        # if θ_i < np.pi / 2 and θ_j < np.pi / 2 and θ_k < np.pi / 2:
        ctj = cj / sj
        ctk = ck / sk
        res = (e_ij ** 2 * ctk + e_ik ** 2 * ctj) / 8
    # obtuse at i
    elif ci < 0: #θ_i > np.pi / 2:
        res = 0.5 * e_ij * e_ik * si \
            - (e_ij ** 2 * sj/cj + e_ik ** 2 * sk/ck) / 8
    # obtuse at j or k
    else:
        e_tilde = e_ik if cj < 0 / 2 else e_ij
        res = (e_tilde ** 2 * si/ci) / 8

    if res < -1e-8:
        print(f'negative area: {res}')

    return res

def voronoi_area_matrix(V, F):
    """Compute per-vertex mixed/Voronoi areas."""
    n = V.shape[0]
    A = np.zeros(n)
    for (i, j, k) in F:
        A[i] += voronoi_area(i, j, k, V)
        A[j] += voronoi_area(j, k, i, V)
        A[k] += voronoi_area(k, i, j, V)
    return A

# 2) Fast cot‐weight assembly (COO→CSR)

def assemble_cot_weights(V, F):
    """Assemble cot‐Laplacian stiffness W and area vector A."""
    n = V.shape[0]
    I, J, Vv = [], [], []
    for (i, j, k) in F:
        θ_i = angle(V[j] - V[i], V[k] - V[i])
        θ_j = angle(V[k] - V[j], V[i] - V[j])
        θ_k = angle(V[i] - V[k], V[j] - V[k])
        cot_i, cot_j, cot_k = cot(θ_i), cot(θ_j), cot(θ_k)
        for (p, q, w) in [(j, k, cot_i), (k, i, cot_j), (i, j, cot_k)]:
            # build S with negative off‐diagonals
            I += [p, q]
            J += [q, p]
            Vv += [-w / 2, -w / 2]

    # diagonal entries = -sum(off-diagonals)
    diag = -np.bincount(I, weights=Vv, minlength=n)
    I += list(range(n))
    J += list(range(n))
    Vv += diag.tolist()
    W = coo_matrix((Vv, (I, J)), shape=(n, n)).tocsr()
    A = voronoi_area_matrix(V, F)
    return W, A


def compute_eigenbasis_arpack(V, F, k, tol=1e-2, maxiter=500, ncv=None):
    """
    Compute first k nontrivial LB eigenpairs via ARPACK.
    Returns:
      X  : (n, k_eff)  L2-orthonormal eigenfunctions
      ev : (k_eff,)    eigenvalues (ascending, zero-mode dropped)
      A  : (n,)        per-vertex (lumped/Voronoi) areas
    """
    # assemble stiffness W and area vector A  (your routine)
    W, A = assemble_cot_weights(V, F)

    # guard against zero/negative areas
    bad = (A <= 0)
    if np.any(bad):
        A = A.copy()
        A[bad] = A[~bad].mean()

    # normalized symmetric Laplacian L_sym = A^{-1/2} W A^{-1/2}
    Dinv2 = diags(A**-0.5)
    L_sym = Dinv2 @ W @ Dinv2

    n = V.shape[0]

    # ----- ARPACK-safe sizes -----
    k_req  = int(k)
    k_eff  = min(k_req, n - 2)          # ensure k_eff+1 < n
    if k_eff != k_req:
        print(f"[warn] requested k={k_req} but n={n}; using k={k_eff} instead.")

    k_arpack = min(k_eff + 1, n - 1)    # compute one extra to drop zero mode

    if ncv is None:
        ncv = min(n, max(4 * k_arpack, 40))
    # enforce k_arpack < ncv <= n
    ncv = int(np.clip(ncv, k_arpack + 2, n))

    # ----- eigensolve (smallest magnitude) -----
    ev_all, Y_all = sla.eigsh(
        L_sym,
        k=k_arpack,          # USE CLAMPED k_arpack, not k+1
        which='SM',
        tol=tol,
        maxiter=maxiter,
        ncv=ncv
    )

    # sort ascending
    idx = np.argsort(ev_all)
    ev_all = ev_all[idx]
    Y_all  = Y_all[:, idx]

    # drop the (near) zero mode ⇒ take next k_eff
    ev = ev_all[:1 + k_eff]
    Y  = Y_all[:, :1 + k_eff]

    # convert to L2-orthonormal eigenfunctions: X = A^{-1/2} Y
    X = (A**-0.5)[:, None] * Y
    return X, ev, A


