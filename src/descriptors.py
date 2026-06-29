import numpy as np
import pyvista as pv
from spectral import (angle, voronoi_area_matrix)

# 4) Discrete Gaussian curvature

def compute_gauss_curvature(V, F):
    """Discrete Gauss curvature K_i = (2π - sum corner angles) / A_i."""
    n = V.shape[0]
    K_acc = np.zeros(n)
    for (i, j, k) in F:
        θ_i = angle(V[j] - V[i], V[k] - V[i])
        θ_j = angle(V[k] - V[j], V[i] - V[j])
        θ_k = angle(V[i] - V[k], V[j] - V[k])
        K_acc[i] += θ_i
        K_acc[j] += θ_j
        K_acc[k] += θ_k
    A = voronoi_area_matrix(V, F)
    K = (2 * np.pi - K_acc) / A
    return K, A

# Descripters

def compute_HKS(phi, ev, times):
    H = []
    for t in times:
        w = np.exp(-ev*t)
        H.append(np.sum((phi**2)*w[None,:], axis=1))
    return H

import numpy as np

def compute_WKS(phi, ev, n_scales=12, E0=None, E1=None, sigma=None, eps=1e-12):
    """
    
    Parameters
    ----------
    phi : (n, k) array
        Eigenfunctions (columns), A-orthonormal. Each column is φ_i evaluated at all vertices.
    ev : (k,) array
        Nonnegative eigenvalues λ_i (Laplace–Beltrami). May contain λ_1 = 0.
    n_scales : int
        Number of WKS samples (energy bands).
    E0, E1 : float, optional
        Min/max energies for sampling. If None, chosen from positive eigenvalues.
        Energies are in the same units as λ (so typically E ≈ λ).
    sigma : float, optional
        Bandwidth in log-energy. If None, use paper’s heuristic σ = 7*δ, where
        δ is the uniform step on the log-energy axis.
    eps : float
        Tiny positive number to avoid log(0).

    Returns
    -------
    W : (n, n_scales) array
        WKS at each vertex (rows) and energy sample (columns).
    E_samples : (n_scales,) array
        The energy centers E = exp(e) used for each column of W.
    """
    phi = np.asarray(phi)
    ev = np.asarray(ev)

    # 1) Keep strictly positive eigenvalues/modes (avoid log(0) on the constant mode)
    mask = ev > 0
    if not np.any(mask):
        raise ValueError("All eigenvalues are nonpositive; need at least one λ_i > 0 for WKS.")
    lam = ev[mask]
    Phi = phi[:, mask]
    log_lam = np.log(lam)

    # 2) Choose energy bounds if not provided (paper: use the available spectrum)
    if E0 is None:
        E0 = lam.min()
    if E1 is None:
        E1 = lam.max()
    if E0 <= 0:
        E0 = max(E0, eps)

    # 3) Determine log-energy sampling and sigma.
    # Paper suggests uniform sampling in log-space with σ = 7*δ,
    # and to avoid edge effects: e ∈ [log(λ_min)+2σ, log(λ_max)-2σ].
    lmin, lmax = np.log(E0), np.log(E1)


    ## LY: CHANGED 7.0 TO 1.0 FOR SIGMA
    if sigma is None:
        # provisional δ to define σ, then shrink the interval by 2σ on each side
        delta0 = (lmax - lmin) / (n_scales + 1)
        sigma = 1.0 * max(delta0, eps)

    e_min = lmin + 2.0 * sigma
    e_max = lmax - 2.0 * sigma
    if e_max <= e_min:
        # Fall back: if the spectrum is too narrow, don’t shrink the ends
        e_min, e_max = lmin, lmax

    # final uniform grid in log-energy
    e = np.linspace(e_min, e_max, n_scales)  # shape (m,)
    E_samples = np.exp(e)

    # 4) Build normalized weights w_i(e) for each energy sample e
    #    w_i(e) = exp(-(log λ_i - e)^2 / (2σ^2)) / sum_j exp(...)
    # Vectorized over all i,m: produce a (k_pos, n_scales) weight matrix
    diff = log_lam[:, None] - e[None, :]
    w = np.exp(-0.5 * (diff / sigma) ** 2)     # (k_pos, n_scales)
    w /= np.sum(w, axis=0, keepdims=True) + eps  # normalize per column (Ce)

    # 5) WKS(x, e) = sum_i w_i(e) * φ_i(x)^2
    W = (Phi**2) @ w  # (n, n_scales)

    return W, E_samples

#Smoothing

# orthogonal projection of a function f defined on the mesh vertices onto the subspace spanned by the first k Laplace–Beltrami eigenfunctions
def coeffs(phi, A, f):
    return phi.T @ (A * f)

def heat_smooth(phi, ev, A, f, t):
    a = coeffs(phi, A, f)
    return phi @ (np.exp(-ev * t) * a)


#field-transfer error
def rel_L2(f, g, A):
    return np.sqrt(((f-g)**2 * A).sum()) / (np.sqrt((g**2 * A).sum()) + 1e-16)

def truncation_error(beta, M2, f2, k):
    """e_trunc = ||(beta b)_k - f_2||_{M_2} / ||f_2||_{M_2 with first k modes."""
    beta_k = beta[:, :k]
    b_k   = beta_k.T @ (M2 * f2)
    f2_k   = beta_k @ b_k
    num = np.sqrt(((f2_k - f2)**2 * M2).sum())
    den = np.sqrt((f2**2 * M2).sum()) + 1e-16
    return num / den


def choose_t_grid(ev1, ev2, n=60, c_hi=3.0):
    """Shared log-spaced grid from ~1/λ_max to ~c_hi/λ_1 over both shapes."""
    lam1 = max(min(ev1[0], ev2[0]), 1e-6)
    lamM = max(ev1.max(), ev2.max(), 1e-6)
    tmin = 1.0 / lamM
    tmax = c_hi / lam1
    return np.logspace(np.log10(tmin), np.log10(tmax), n)

def pick_times_greedy(phi, ev, A, f_raw, k_target,
                      tau_trunc=0.08,     # max allowed truncation error
                      delta_min=0.07,     # min required change between consecutive times
                      max_times=3,
                      t_grid=None):
    """
    Greedy selection of up to 3 diffusion times:
      - t1: first t with truncation_error(f_t) <= tau_trunc
      - t2: next t>t1 with rel_L2(f_t, f_t1) >= delta_min and truncation ok
      - t3: next t>t2 with rel_L2(f_t, f_t2) >= delta_min and truncation ok
    If a step fails, stop early.
    Returns: times, 
            diagnostics (list of dicts) (diagnostics, a record of what happened during selection) .
    """
    
    if t_grid is None:
        # caller can pass a shared grid; this one uses only 'ev'
        t_grid = choose_t_grid(ev, ev, n=60)

    # zero-mean the input descriptor; we select times on a centered signal
    # f0 = zero_mean_centered(f_raw, A)

    times = []
    diags = []

    def f_of_t(t):
        return heat_smooth(phi, ev, A, f_raw, t)  # <-- no ", A"

    # 1) pick t1 by truncation
    t1 = None; f1 = None #initializing
    for t in t_grid:
        ft = f_of_t(t)
        et = truncation_error(phi, A, ft, k_target)
        if et <= tau_trunc:
            t1, f1 = t, ft
            times.append(t1)
            diags.append({"t": t1, "e_trunc": et, "delta_prev": None}) #adding a dictionary in the list
            break

    # If no diffusion time gives us a small enough truncation error, 
    # then just take the largest available time (the smoothest possible descriptor) and use that as our first and only time. 
    # Report its truncation error and stop.”
    if t1 is None:
        # fallback: take the largest t (most smoothed) and report its truncation
        t1 = t_grid[-1]; f1 = f_of_t(t1)
        et = truncation_error(phi, A, f1, k_target)
        times.append(t1); diags.append({"t": t1, "e_trunc": et, 
                                        "delta_prev": None}) ## difference from previous time
        return times, diags

    # 2) pick t2 by difference from f1 and truncation
    if len(times) < max_times:
        t2 = None; f2 = None
        for t in t_grid[t_grid > t1]:
            ft = f_of_t(t)
            d12 = rel_L2(ft, f1, A)
            et  = truncation_error(phi, A, ft, k_target)
            if d12 >= delta_min and et <= tau_trunc:
                t2, f2 = t, ft
                times.append(t2)
                diags.append({"t": t2, "e_trunc": et, "delta_prev": d12})
                break

    # 3) pick t3 by difference from f2 and truncation
    if len(times) < max_times and len(times) >= 2:
        t_last = times[-1]; f_last = f2 # last accepted so that we don't take None
        t3 = None; f3 = None
        for t in t_grid[t_grid > t_last]:
            ft = f_of_t(t)
            d = rel_L2(ft, f_last, A)
            et = truncation_error(phi, A, ft, k_target)
            if d >= delta_min and et <= tau_trunc:
                t3, f3 = t, ft
                times.append(t3)
                diags.append({"t": t3, "e_trunc": et, "delta_prev": d})
                break

    return times, diags


# for HKS base times (pick a DIFFERENT list; coarser works well)
def choose_hks_times(ev1, ev2, n_times=5, factor=3.0):
    ev_all = np.sort(np.hstack([ev1, ev2]))
    lam_min = max(ev_all[0], 1e-6)
    lam_max = max(ev_all.max(), 1e-6)
    t_min = 2.0 / lam_max            # a bit larger than for K to avoid very spiky HKS
    t_max = factor / lam_min
    return np.logspace(np.log10(t_min), np.log10(t_max), n_times)

def K_list(phi, ev, A, K, times):
    """
    Build a list of curvature descriptors:
      [ K_raw, K_smoothed(t1), K_smoothed(t2), ... ]

    Inputs
    -------
    phi   : eigenfunctions (n × k)
    ev    : eigenvalues     (k,)
    A     : mass/area vector (n,)
    K     : curvature vector (n,)
    times : list of smoothing times, e.g. [0.01, 0.1, 0.3]

    Returns
    -------
    K_desc : list of (n,) arrays
             [K, e^{-t1 Δ}K, e^{-t2 Δ}K, ...]
    names  : list of strings labeling each descriptor
    """
    K_desc = []
    names  = []

    # raw curvature
    K_desc.append(K)
    names.append("K (raw)")

    # smoothed curvature for each time t
    for j,t in enumerate(times):
        K_sm = heat_smooth(phi, ev, A, K, t)
        K_desc.append(K_sm)
        names.append(f"K smoothed t={t:.3g}")

    return K_desc, names

def hks_list(phi, ev, A, V, t_smoothing,        # extra smoothing times applied to finished descriptors
                                 t_HKS):
    HKS_base = []
    
    HKS = compute_HKS(phi, ev, t_HKS)
    for hks in HKS:
        HKS_base.append(hks)
    for ts in t_smoothing:
        for hks in HKS: 
            hks_sm = heat_smooth(phi, ev, A, hks, ts)
            HKS_base.append(hks_sm) 

    return HKS_base

def wks_list(phi, ev, A, V,
             n_scales=12,
             t_smoothing=(),
             E0=None, E1=None, sigma=None):
    """
    Build a list of WKS descriptors, optionally with extra diffusion smoothing.

    Returns
    -------
    WKS_base : list of (n,) arrays
        [WKS_raw(e_1), ..., WKS_raw(e_m),
         WKS_raw(e_1) smoothed by each ts, ...]
    E_samples : (n_scales,) array
        Energy centers corresponding to the raw WKS columns.
    """
    # 1) raw WKS matrix: shape (n, n_scales)
    W, E_samples = compute_WKS(phi, ev,
                               n_scales=n_scales,
                               E0=E0, E1=E1, sigma=sigma)

    # 2) split into per-scale vectors
    WKS_base = []
    raw_list = [W[:, j] for j in range(W.shape[1])]  # each (n,)

    # add raw WKS
    for w in raw_list:
        WKS_base.append(w)

    # 3) add smoothed WKS (optional)
    for ts in t_smoothing:
        for w in raw_list:
            w_sm = heat_smooth(phi, ev, A, w, ts)
            WKS_base.append(w_sm)

    return WKS_base, E_samples
