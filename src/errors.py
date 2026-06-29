import numpy as np
from descriptors import heat_smooth

eps = 1e-16

def mass_norm(v, A):
    v = np.asarray(v)
    return np.sqrt((A * (v**2)).sum())


def truncation_error(beta, A2, f2, k_eff, s=0):
    """
    e_trunc = ||(beta b)_k - f2||_{M2} / ||f2||_{M2},  beta_k = beta[:, s:s+k_eff]
    """

    # β : (n₂ × k₂) eigenbasis of S₂ (columns = Laplace–Beltrami eigenfunctions)
    # A₂ : (n₂,) vector of per-vertex area weights (mass matrix diagonal)
    # f₂ : (n₂,) descriptor function on S₂ (e.g., curvature)
    # k_eff : number of eigenmodes to keep (effective truncation rank)
    # s : starting index (0 → include constant mode, 1 → skip it)
    
    beta_k = beta[:, :k_eff]   # take the first k_eff columns   #  select first k_eff eigenmodes  # (n₂ × k_eff), truncated basis
    b_k    = beta_k.T @ (A2 * f2)      # (k_eff,), spectral coefficients b_k = β_kᵀ M₂ f₂
    f2_k   = beta_k @ b_k     # (n₂,), reconstruction in spatial domain
    num = mass_norm(f2_k - f2, A2)     # || f₂ₖ - f₂ ||_{M₂}
    den = mass_norm(f2, A2) + eps     # || f₂ ||_{M₂}  (add ε to avoid /0)
    return num / den


## LY: ADDED remove_constant KEYWORD

#Do not include the constant eigenfunction in the basis when computing coefficients or solver error

def solver_error(alpha, beta, A1, A2, C, f1, g2, remove_constant=False):
    """
    e_solve = ||C a - b||_2 / ||b||_2  with a = alpha_k^T M1 f1, b = beta_k^T M2 g2
           = || beta (C a - b) ||_{M2} / || beta b ||_{M2}
    returns (coef_space, spatial_space) for diagnostics
    """
    rmc = int(remove_constant)
    k_eff  = C.shape[0]
    alpha_k = alpha[:, rmc:k_eff+rmc]
    beta_k  = beta[:, rmc:k_eff+rmc]

    a = alpha_k.T @ (A1 * f1)   # (k_eff,)
    b = beta_k.T  @ (A2 * g2)   # (k_eff,)

    # coefficient-space formula (assumes beta^T M2 beta ≈ I)
    num_c = np.linalg.norm(C @ a - b)
    den_c = np.linalg.norm(b) + eps
    e_sol = num_c / den_c
    # e_sol = num_c

    return e_sol


def evaluate_descriptor_errors(alpha, beta, A1, A2, C,
                               f_list, g_list, names=None,
                               remove_constant=False):
    k_eff = C.shape[0]
    out = []
    for i, (f, g) in enumerate(zip(f_list, g_list)):
        e_trunc  = truncation_error(beta, A2, g, k_eff)
        e_solver = solver_error(alpha, beta, A1, A2, C, f, g,
                                remove_constant=remove_constant)
        name = names[i] if names is not None and i < len(names) else f"desc_{i}"
        out.append({
            "name": name,
            "e_trunc": float(e_trunc),
            "e_solve": float(e_solver)
        })
    return out



def print_errors(rows):
    print(f"{'Descriptor':28s}  {'e_trunc':>10s}   {'e_solve':>13s}")
    print("-"*74)
    for r in rows:
        print(f"{r['name']:<28s}  {r['e_trunc']:10.3e}   {r['e_solve']:13.3e}")

def eval_K_errors_multiscale(alpha, beta, A1, A2, eval1, eval2, C, K1, K2, times,
                             remove_constant=False):
    f1_list, f2_list, names = [], [], []
    # raw
    f1_list.append(K1); f2_list.append(K2); names.append("K (raw)")
    # smoothed
    for t in times:
        f1_list.append(heat_smooth(alpha, eval1, A1, K1, t))
        f2_list.append(heat_smooth(beta,  eval2, A2, K2, t))
        names.append(f"K smoothed t={t:.3g}")
    return evaluate_descriptor_errors(alpha, beta, A1, A2, C,
                                      f1_list, f2_list, names,
                                      remove_constant=remove_constant)

def plot_solver_errors(rows, figsize=(18, 6), rotation=45, bar_width=0.6):
    """
    Plot solver errors (e_solve) from the 'rows' output of
    evaluate_descriptor_errors, which returns a list of dicts:
       {"name": ..., "e_trunc": ..., "e_solve": ...}
    """

    # --- extract data ---
    labels  = [r["name"]     for r in rows]
    e_solve = [r["e_solve"]  for r in rows]

    x = np.arange(len(labels))

    # --- plot ---
    plt.rcParams['font.size'] = 12
    plt.figure(figsize=figsize)
    plt.bar(x, e_solve, width=bar_width, label=r'$e_{\mathrm{solve}}$')

    plt.xticks(x, labels, rotation=rotation, ha='right')
    plt.ylabel('relative error')
    plt.title('Solver errors per descriptor')
    plt.legend()
    plt.grid(True, axis='y', linewidth=0.3)
    plt.tight_layout()
    plt.show()


import numpy as np
import matplotlib.pyplot as plt

def _dyn_floor(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v) & (v>0)]
    if v.size == 0: return 1e-12
    return 10**(np.floor(np.log10(v.min())) - 1)

def plot_truncation_errors(rows, title="Truncation error (e_trunc)"):
    labels  = [r["name"]     for r in rows]
    e_trunc = [r["e_trunc"]  for r in rows]

    x = np.arange(len(labels))
    plt.rcParams['font.size'] = 8
    fig, ax = plt.subplots(figsize=(11,3.6))
    ax.bar(x, e_trunc, width=0.6, label="e_trunc")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha='right')

    ax.set_yscale("log")
    ax.set_ylim(_dyn_floor(e_trunc), max(2.0, np.nanmax(e_trunc)*1.5))
    ax.set_ylabel("relative error"); ax.set_title(title); ax.legend()
    for xi, val in zip(x, e_trunc):
        if np.isfinite(val) and val>0:
            ax.text(xi, max(val, _dyn_floor(e_trunc)*1.05), f"{val:.1e}",
                    ha='center', va='bottom', fontsize=8, rotation=90)
    fig.tight_layout(); plt.show()

# --- robust plotting when only one solver error exists (key may be 'e_solve' or 'e_sol') ---

import numpy as np
import matplotlib.pyplot as plt

def _dyn_floor(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v) & (v > 0)]
    return 10**(np.floor(np.log10(v.min())) - 1) if v.size else 1e-12

def _pick_solver_key(rows, prefer=None):
    # choose first existing key from priority list
    keys = [prefer] if prefer else []
    keys += ["e_solve_coef", "e_solve", "e_sol"]
    for k in keys:
        if k and any(k in r for r in rows):
            return k
    raise KeyError("No solver-error key found in rows.")




