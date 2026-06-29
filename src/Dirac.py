import numpy as np
from descriptors import heat_smooth
from plotting import plot_scalar

# ------------------------------------------------------------
# 0. Helper: make C, α, β compatible (same k)
# ------------------------------------------------------------
def restrict_basis_to_C(alpha, beta, C):
    """
    alpha : (V1, k1)    V1: # of vertices in S1. k1: number of eigenfunctions you computed on S1     (2021, 2001)
    beta  : (V2, k2)    (2014, 2001)
    C     : (kC, kC)    kC: the number of eigenfunctions actually used in the functional map
    returns alphaC, betaC so that
        alphaC.shape[1] = betaC.shape[1] = kC           
    """
    kC = C.shape[0]
    assert C.shape[0] == C.shape[1], "C must be square"
    assert alpha.shape[1] >= kC and beta.shape[1] >= kC, "not enough modes"
    return alpha[:, :kC], beta[:, :kC], kC      # alpha[:, :kC] takes the first kC eigenfunctions of S1



# ------------------------------------------------------------
# 1. Dirac coefficients in eigenbasis of S1
#    a_i = α_i(x), but truncated consistently with C
# ------------------------------------------------------------
def dirac_coeff(alpha, A1, x, k_eff=None, remove_constant=True):
    """
    alpha : (n1, k_full)  eigenfunctions on S1
    A1    : (n1,)         Voronoi areas on S1
    x     : vertex index on S1
    k_eff : effective number of modes (C.shape[0])
    remove_constant : drop first eigenfunction if True

    Returns:
        a ∈ R^{k_eff}, where
        a_i = A1[x] * alpha_i(x)   (after truncation)
    """
    rmc = int(remove_constant)
    if k_eff is None:
        k_eff = alpha.shape[1] - rmc

    # Multiply α_i(x) by the Voronoi area A_x
    return (A1[x] * alpha[x, rmc : rmc + k_eff]).copy()


# ------------------------------------------------------------
# 2. Push Dirac through functional map
#    b = C a
# ------------------------------------------------------------
def push_dirac(C, a):
    """
    C : (k, k)
    a : (k,)
    b : (k,)
    """
    return C @ a

# ------------------------------------------------------------
# 3. Reconstruct function on S2 from coeffs v
#    g = Σ_j v_j β_j
# ------------------------------------------------------------
# def reconstruct(betaC, v):
#     """
#     beta : (V2, k)
#     b     : (k,)
#     g     : (V2,)
#     """
#     return betaC @ v

def reconstruct(beta, b, remove_constant=True):
    """
    beta : (n2, k_full)
    v    : (k_eff,)
    """
    rmc = 1 if remove_constant else 0
    k_eff = b.shape[0]
    beta_k = beta[:, rmc:rmc + k_eff]   # (n2, k_eff)
    return beta_k @ b                   # (n2,)



import pyvista as pv
import numpy as np

def plot_scalar_with_marker(mesh, values, idx, title=None,
                            cmap="coolwarm", clim=None,
                            marker_radius_factor=0.002):
    """
    mesh   : pyvista.PolyData
    values : (n_points,) scalar field
    idx    : vertex index where to place the marker (e.g. argmax g)
    """
    mesh_copy = mesh.copy()
    mesh_copy.point_data.clear()

    values = np.asarray(values).ravel()
    if values.shape[0] != mesh.n_points:
        raise ValueError(f"Length mismatch: values={values.shape[0]} vs mesh points={mesh.n_points}")
    mesh_copy.point_data["values"] = values

    # marker center at vertex idx
    center = mesh.points[int(idx)]

    # marker radius: a small fraction of bounding box
    bbox = mesh.bounds     # (xmin, xmax, ymin, ymax, zmin, zmax)
    diag = np.sqrt((bbox[1]-bbox[0])**2 +
                   (bbox[3]-bbox[2])**2 +
                   (bbox[5]-bbox[4])**2)
    r = marker_radius_factor * diag

    sphere = pv.Sphere(radius=r, center=center)

    p = pv.Plotter()
    p.add_mesh(mesh_copy, scalars="values", cmap=cmap, clim=clim, show_scalar_bar=True)
    p.add_mesh(sphere, color="red")   # highlight predicted point

    if title:
        p.add_text(title, font_size=10)

    p.show()


def get_dirac(alpha, beta, A1, C,
               mesh1, mesh2, x,
               plot_scalar=None,
               normalize=True,
               smooth_t=0.0005,
               title_prefix="Dirac",
               remove_constant=True,
               add_mean=True):
    """
    alpha, beta : eigenfunctions (n1×k_full, n2×k_full)
    C           : functional map (k_eff×k_eff) built with the same remove_constant
    x           : vertex index on S1
    """
    k_eff = C.shape[0]

    # 1) Dirac coefficients on S1 in the truncated basis
    a = dirac_coeff(alpha, A1, x, k_eff=k_eff, remove_constant=remove_constant)  # (k_eff,)

    # 2) Push through functional map
    b = push_dirac(C, a)  # (k_eff,)

    # 3) Reconstruct on S2 with same truncation
    g = reconstruct(beta, b, remove_constant=remove_constant)    # (n2,)

    # 4). add the mean back 
    if add_mean:
        mu = A1[x] / A1.sum()        # the mean of the Dirac
        g = g + mu     

    print("min(g)  =", g.min())
    print("max(g)  =", g.max())

    # optional normalization for plotting
    if normalize:
        g = (g - g.min()) / (g.max() - g.min() + 1e-12)

    # vertex of maximum value (candidate correspondence)
    y_max = int(np.argmax(g)) 

    return g, y_max



import numpy as np

def find_head_vertex(mesh):
    """
    mesh : pyvista.PolyData (human body)
    returns index x of vertex that is 'top of head'
    """
    V = mesh.points              # (n,3)
    Vc = V - V.mean(axis=0)      # center

    # covariance
    C = Vc.T @ Vc / Vc.shape[0]

    # principal components
    eigvals, eigvecs = np.linalg.eigh(C)
    i_max = np.argmax(eigvals)
    axis = eigvecs[:, i_max]     # main body axis (head–feet direction)
    axis = axis / np.linalg.norm(axis)

    # projection of points on this axis
    t = Vc @ axis                # (n,)

    # 'head' = maximal coordinate along axis
    x_head = int(np.argmax(t))
    return x_head, axis



def plot_dirac_S1(alpha, mesh1, x, title_prefix="Dirac on S1"):

    # --- Dirac on S1 (for visualization only) ---
    dirac_on_S1 = np.zeros(alpha.shape[0])
    dirac_on_S1[x] = 1.0

    # plot on S1
    plot_scalar(mesh1, dirac_on_S1,
                f"{title_prefix} – source x={x}")



def plot_dirac(beta, mesh2, g, y_max,
               title_prefix="Dirac"):
    """
    alpha, beta : eigenfunctions
    A2, eval2   : Voronoi areas and eigenvalues on S2
    mesh1, mesh2: PyVista meshes
    x           : vertex index on S1
    g           : raw pushed Dirac on S2 (from test_dirac)
    y_max       : argmax index for g
    """

    # plot smoothed pushed Dirac on S2
    plot_scalar(mesh2, g,
                f"{title_prefix} – pushed g , y*={y_max}")
    

def plot_sm_dirac(beta, eval2, A2, mesh2, x, g, y_max,
               title_prefix="Dirac Smoothened",
               smooth_t=0.0005):
    """
    alpha, beta : eigenfunctions
    A2, eval2   : Voronoi areas and eigenvalues on S2
    mesh1, mesh2: PyVista meshes
    x           : vertex index on S1
    g           : raw pushed Dirac on S2 (from test_dirac)
    y_max       : argmax index for g
    """

    # --- heat smoothing on S2 ---
    if smooth_t is not None:
        g_sm = heat_smooth(beta, eval2, A2, g, smooth_t)
    else:
        g_sm = g


    # plot smoothed pushed Dirac on S2
    plot_scalar(mesh2, g_sm,
                f"{title_prefix} – pushed g (smoothed, t={smooth_t}), y*={y_max}")
