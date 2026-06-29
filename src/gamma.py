import numpy as np
import matplotlib.pyplot as plt
from solving import estimate_functional_map_CG
from errors import solver_error


# sweep γ, compute e_solve for each (f,g), aggregate, and plot
def gamma_curve(alpha, beta, A1, A2, f_list, g_list,
                gammas=np.logspace(-8, 2, 21),
                remove_constant=True, tol=1e-6, maxiter=None,
                aggregate="mean"):
    E_all = []      # shape: (num of gamma = 21, len(f_list) = 35)  (per-descriptor errors)
    E_agg = []      # shape: (21,)    (aggregated)
    Cs    = {}      # stores C with different gamma's


    ## LY: ADDED remove_constant KEYWORD TO solver_error FOR CONSISTENCY
    for γ in gammas:
        C = estimate_functional_map_CG(alpha, beta, A1, A2,
                                       f_list, g_list,
                                       gamma=float(γ),
                                       tol=tol, maxiter=maxiter,
                                       remove_constant=remove_constant)
        Cs[float(γ)] = C      # float(γ) converts γ into a Python float
        errs = [solver_error(alpha, beta, A1, A2, C, f, g,
                             remove_constant=remove_constant)
                for f, g in zip(f_list, g_list)]
        E_all.append(errs)    #	E_all is a Python list of lists
        E_agg.append(np.mean(errs))

    E_all = np.asarray(E_all)   # (21, 35)
    E_agg = np.asarray(E_agg)   # (21,)     # becomes numpy array 
                                            # np.asarray(x) = “turn x into a NumPy array if it isn’t already one.”

    # argmin γ*
    i_star = int(np.argmin(E_agg))         # the index of gamma that attains the smallest error
    γ_star = float(gammas[i_star])         # the gamma that attains the smallest error
    print(f"γ* = {γ_star:.3e},   e_solve({aggregate}) = {E_agg[i_star]:.3e}")

    # ---- plots ----
    # aggregated curve
    plt.figure()
    plt.semilogx(gammas, E_agg, marker='o')
    plt.xlabel(r'$\gamma$')
    plt.ylabel(r'$e_{\mathrm{solve}}$ (' + aggregate + r')')
    plt.title(r'$e_{\mathrm{solve}}$ vs. $\gamma$')
    plt.grid(True, which='both', ls=':')

    # per-descriptor curves (optional)
    plt.figure()
    for j in range(E_all.shape[1]):
        plt.semilogx(gammas, E_all[:, j], alpha=0.6)
    plt.xlabel(r'$\gamma$')
    plt.ylabel(r'$e_{\mathrm{solve}}$ per descriptor')
    plt.title(r'Per-descriptor $e_{\mathrm{solve}}$ vs. $\gamma$')
    plt.grid(True, which='both', ls=':')
    return gammas, E_agg, E_all, Cs

