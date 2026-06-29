import os
import sys
from collections import deque

import numpy as np
import pyvista as pv

sys.path.insert(0, "./src")

from load_mesh import load_faust_ply, decimate_to, close_open_feet_with_plane, to_mesh
from spectral import compute_eigenbasis_arpack
from descriptors import (
    compute_gauss_curvature,
    K_list,
    choose_hks_times,
    hks_list,
    wks_list,
)
from plotting import save_scalar
from solving import estimate_functional_map_CG
from characteristic import pick_head_region_option_a


def keep_component_containing_seed(F, mask, seed):
    F = np.asarray(F, dtype=int)
    mask = np.asarray(mask, dtype=bool)
    seed = int(seed)

    n = mask.shape[0]
    neighbors = [[] for _ in range(n)]

    for tri in F:
        i, j, k = tri
        neighbors[i].extend([j, k])
        neighbors[j].extend([i, k])
        neighbors[k].extend([i, j])

    visited = np.zeros(n, dtype=bool)
    out = np.zeros(n, dtype=bool)

    if not mask[seed]:
        return out

    q = deque([seed])
    visited[seed] = True
    out[seed] = True

    while q:
        v = q.popleft()
        for nb in neighbors[v]:
            if not visited[nb] and mask[nb]:
                visited[nb] = True
                out[nb] = True
                q.append(nb)

    return out


def dilate_mask_on_mesh(F, mask, n_steps=1):
    F = np.asarray(F, dtype=int)
    mask = np.asarray(mask, dtype=bool)

    n = mask.shape[0]
    neighbors = [[] for _ in range(n)]

    for tri in F:
        i, j, k = tri
        neighbors[i].extend([j, k])
        neighbors[j].extend([i, k])
        neighbors[k].extend([i, j])

    out = mask.copy()

    for _ in range(n_steps):
        new_out = out.copy()
        for v in np.where(out)[0]:
            for nb in neighbors[v]:
                new_out[nb] = True
        out = new_out

    return out


def main():
    # ------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------
    data_dir = os.environ.get(
        "FAUST_DATA_DIR",
        "data/MPI-FAUST/training/scans"
    )

    source_scan = "tr_scan_000.ply"
    target_scan = "tr_scan_018.ply"

    target_verts = 2000
    k_basis = 80

    source_frac = 0.09
    target_frac = 0.15
    dilation_steps = 1

    os.makedirs("results", exist_ok=True)

    f1 = os.path.join(data_dir, source_scan)
    f2 = os.path.join(data_dir, target_scan)

    if not os.path.exists(f1):
        raise FileNotFoundError(
            f"Source scan not found: {f1}\n"
            "Set FAUST_DATA_DIR or place FAUST scans in data/MPI-FAUST/training/scans."
        )

    if not os.path.exists(f2):
        raise FileNotFoundError(
            f"Target scan not found: {f2}\n"
            "Set FAUST_DATA_DIR or place FAUST scans in data/MPI-FAUST/training/scans."
        )

    print("Source scan:", f1)
    print("Target scan:", f2)

    # ------------------------------------------------------------
    # Load and preprocess meshes
    # ------------------------------------------------------------
    V1, F1 = load_faust_ply(f1)
    V2, F2 = load_faust_ply(f2)

    print("Original source:", V1.shape, F1.shape)
    print("Original target:", V2.shape, F2.shape)

    V1s, F1s = decimate_to(V1, F1, target_verts=target_verts)
    V2s, F2s = decimate_to(V2, F2, target_verts=target_verts)

    print("Decimated source:", V1s.shape, F1s.shape)
    print("Decimated target:", V2s.shape, F2s.shape)

    mesh1s = to_mesh(V1s, F1s)
    mesh2s = to_mesh(V2s, F2s)

    mesh2s = mesh2s.extract_largest()

    closed1, info1 = close_open_feet_with_plane(
        mesh1s,
        z_quantile=0.20,
        perim_thresh=0.3,
        margin=0.01,
        manual_shift=1.33,
        hole_size=0.5,
    )

    closed2, info2 = close_open_feet_with_plane(
        mesh2s,
        z_quantile=0.20,
        perim_thresh=0.3,
        margin=0.01,
        manual_shift=1.33,
        hole_size=0.5,
    )

    V1s = closed1.points
    F1s = closed1.faces.reshape(-1, 4)[:, 1:]

    V2s = closed2.points
    F2s = closed2.faces.reshape(-1, 4)[:, 1:]

    print("Closed source:", V1s.shape, F1s.shape)
    print("Closed target:", V2s.shape, F2s.shape)

    p = pv.Plotter(off_screen=True)
    p.add_mesh(closed1, color="lightgray", show_edges=False)
    p.view_isometric()
    p.screenshot("results/closed_source_mesh.png")
    p.close()

    print("Saved: results/closed_source_mesh.png")

    # ------------------------------------------------------------
    # Spectral decomposition
    # ------------------------------------------------------------
    phi1, eval1, A1 = compute_eigenbasis_arpack(V1s, F1s, k=k_basis)
    phi2, eval2, A2 = compute_eigenbasis_arpack(V2s, F2s, k=k_basis)

    print("phi1:", phi1.shape)
    print("phi2:", phi2.shape)
    print("eval1:", eval1.shape)
    print("eval2:", eval2.shape)
    print("A1:", A1.shape)
    print("A2:", A2.shape)

    alpha = phi1
    beta = phi2

    mesh1 = to_mesh(V1s, F1s)

    save_scalar(
        mesh1,
        phi1[:, 1],
        "results/eigenfunction.png",
        title="Laplace-Beltrami eigenfunction",
    )

    print("Saved: results/eigenfunction.png")

    # ------------------------------------------------------------
    # Curvature descriptors
    # ------------------------------------------------------------
    K1, _ = compute_gauss_curvature(V1s, F1s)
    K2, _ = compute_gauss_curvature(V2s, F2s)

    K1 = np.nan_to_num(np.asarray(K1).ravel())
    K2 = np.nan_to_num(np.asarray(K2).ravel())

    times = [0.01, 3.08e-01, 4.33e-01]

    K1_list, K1_names = K_list(alpha, eval1, A1, K1, times)
    K2_list, K2_names = K_list(beta, eval2, A2, K2, times)

    print("Curvature descriptors:", len(K1_list))

    save_scalar(
        mesh1,
        K1_list[1],
        "results/smoothed_curvature.png",
        title="Heat-smoothed Gaussian curvature",
    )

    print("Saved: results/smoothed_curvature.png")

    # ------------------------------------------------------------
    # HKS and WKS descriptors
    # ------------------------------------------------------------
    tH_list = choose_hks_times(eval1[1:], eval2[1:], n_times=5)
    t_smoothing = ()

    HKS_list1 = hks_list(alpha, eval1, A1, V1s, t_smoothing, tH_list)
    HKS_list2 = hks_list(beta, eval2, A2, V2s, t_smoothing, tH_list)

    WKS_list1, E_samples1 = wks_list(
        alpha[:, 1:],
        eval1[1:],
        A1,
        V1s,
        n_scales=10,
        t_smoothing=(),
    )

    WKS_list2, E_samples2 = wks_list(
        beta[:, 1:],
        eval2[1:],
        A2,
        V2s,
        n_scales=10,
        t_smoothing=(),
    )

    F_list = K1_list + HKS_list1 + WKS_list1
    G_list = K2_list + HKS_list2 + WKS_list2

    print("Total source descriptors:", len(F_list))
    print("Total target descriptors:", len(G_list))

    # ------------------------------------------------------------
    # Normalize descriptors
    # ------------------------------------------------------------
    F_norm = []
    G_norm = []

    for f, g in zip(F_list, G_list):
        f = np.asarray(f).ravel().astype(float)
        g = np.asarray(g).ravel().astype(float)

        f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
        g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)

        scale = np.sqrt(np.sum((g ** 2) * A2))
        if scale < 1e-12:
            scale = 1.0

        F_norm.append(f / scale)
        G_norm.append(g / scale)

    print("Normalized descriptors:", len(F_norm), len(G_norm))

    assert len(F_norm) == len(G_norm)
    assert all(np.asarray(f).shape[0] == V1s.shape[0] for f in F_norm)
    assert all(np.asarray(g).shape[0] == V2s.shape[0] for g in G_norm)

    # ------------------------------------------------------------
    # Estimate functional map
    # ------------------------------------------------------------
    C = estimate_functional_map_CG(
        alpha,
        beta,
        A1,
        A2,
        F_norm,
        G_norm,
        gamma=0.01,
        tol=1e-4,
        maxiter=500,
        remove_constant=True,
    )

    print("C:", C.shape)

    remove_constant_used = (
        C.shape[1] == alpha.shape[1] - 1
        and C.shape[0] == beta.shape[1] - 1
    )

    print("remove_constant_used:", remove_constant_used)

    if remove_constant_used:
        Phi1 = alpha[:, 1:C.shape[1] + 1]
        Phi2 = beta[:, 1:C.shape[0] + 1]
    else:
        Phi1 = alpha[:, :C.shape[1]]
        Phi2 = beta[:, :C.shape[0]]

    print("Phi1:", Phi1.shape)
    print("Phi2:", Phi2.shape)

    # ------------------------------------------------------------
    # Transfer source head region
    # ------------------------------------------------------------
    head_idx = pick_head_region_option_a(
        V1s,
        F1s,
        frac=source_frac,
        axis="pca",
    )

    print("Number of source head vertices:", len(head_idx))
    print("Total source vertices:", V1s.shape[0])

    chi_head = np.zeros(V1s.shape[0])
    chi_head[head_idx] = 1.0

    save_scalar(
        to_mesh(V1s, F1s),
        chi_head,
        "results/source_head_region.png",
        title="Source head region",
        cmap="coolwarm",
        clim=(0, 1),
    )

    print("Saved: results/source_head_region.png")

    a = Phi1.T @ (A1 * chi_head)
    b = C @ a
    g_head = Phi2 @ b

    print("a:", a.shape)
    print("b:", b.shape)
    print("g_head:", g_head.shape)
    print("g range:", np.min(g_head), np.max(g_head))

    g_plot = np.asarray(g_head).ravel()
    g_plot = np.nan_to_num(g_plot)

    threshold = np.quantile(g_plot, 1 - target_frac)
    mask = g_plot >= threshold

    seed = np.argmax(g_plot)

    clean_mask = keep_component_containing_seed(F2s, mask, seed)
    clean_mask_dilated = dilate_mask_on_mesh(
        F2s,
        clean_mask,
        n_steps=dilation_steps,
    )

    save_scalar(
        to_mesh(V2s, F2s),
        clean_mask_dilated.astype(float),
        "results/transferred_head_region_clean.png",
        title="Transferred head region",
        cmap="coolwarm",
        clim=(0, 1),
    )

    print("target_frac:", target_frac)
    print("threshold:", threshold)
    print("raw selected:", mask.sum())
    print("clean selected:", clean_mask.sum())
    print("dilated selected:", clean_mask_dilated.sum())
    print("seed:", seed)
    print("Saved: results/transferred_head_region_clean.png")

    print("\nDemo completed successfully.")
    print("Results saved in ./results/")


if __name__ == "__main__":
    main()
