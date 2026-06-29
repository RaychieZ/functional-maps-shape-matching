def estimate_functional_map_CG(alpha, beta, A1, A2,
                               f_list, g_list,
                               gamma=1e-2, tol=1e-4, maxiter=None,
                               remove_constant=False):
    import numpy as np
    from scipy.sparse.linalg import LinearOperator, cg

    n1, k1 = alpha.shape
    n2, k2 = beta.shape
    assert len(f_list) == len(g_list), "descriptor count mismatch"
    for f in f_list: assert f.shape[0] == n1
    for g in g_list: assert g.shape[0] == n2
    assert A1.shape == (n1,) and A2.shape == (n2,)

    # 1) choose common k and optionally skip the first (near-constant) mode on both
    k_common = min(k1, k2)
    s = 1 if remove_constant else 0
    k_eff = k_common - s
    assert k_eff > 0, "no basis left after truncation"

    alpha_k = alpha[:, s:s+k_eff]
    beta_k  = beta[:,  s:s+k_eff]

    # 2) project descriptors with mass weights using the truncated bases
    A_mat = np.column_stack([alpha_k.T @ (A1 * f) for f in f_list])  # (k_eff × m)
    B_mat = np.column_stack([beta_k.T  @ (A2 * g) for g in g_list])  # (k_eff × m)

    if np.linalg.matrix_rank(A_mat) != A_mat.shape[1]:
        print('warning: input data is not full rank')
    # 3) normal equations with Tikhonov in spectral mass
    Gram  = A_mat @ A_mat.T                             # (k_eff × k_eff)
    M_reg = alpha_k.T @ (A1[:, None] * alpha_k)         # (k_eff × k_eff)
    M = Gram + gamma * M_reg
    RHS0 = B_mat @ A_mat.T                            # (k_eff × k_eff)
    RHS = RHS0 + gamma * M_reg

    # 4) Jacobi preconditioner + CG row-by-row
    d = np.diag(M).copy()
    d[d == 0] = 1.0
    inv_d = 1.0 / d
    # M_prec = LinearOperator((k_eff, k_eff), matvec=lambda v: inv_d * v, dtype=M.dtype)

    # LY: REPLACE CONJUGATE GRADIENT BY A CALL TO pinv (PSEUDO-INVERSE)
    # C = np.zeros((k_eff, k_eff))
    # iters = maxiter or (10 * k_eff)
    Minv = np.linalg.pinv(M)
    C = RHS @ Minv
    # for j in range(k_eff):
    #     print(f'j={j}')
    #     b = RHS[j, :]
    #     # x, info = cg(M, b, M=M_prec, atol=tol, maxiter=iters)
    #     #x, info = cg(M, b, atol=tol, maxiter=iters)
    #
    #     #if info != 0:
    #     x = np.linalg.solve(M, b)
    #         #print(f"[warn] CG didn’t converge (row {j}); used direct solve.")
    #     C[j, :] = x
    return C
