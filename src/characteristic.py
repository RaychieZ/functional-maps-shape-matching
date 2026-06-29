import numpy as np

def characteristic_vector(V1, idx):
    ''' 
    V1 = total number of vertices on the mesh
    idx = list of vertex indices that belong to the head

    returns the characteristic function
    '''
    chi = np.zeros(V1, dtype=float)
    chi[np.asarray(idx, dtype=int)] = 1.0               # np.asarray(idx): Take idx and make sure it is a NumPy array
                                                        # At the positions listed in idx, set the value of chi to 1.
    return chi

def coeff_characteristic(alpha, A1, H1_idx, k_eff=None, remove_constant=True):
    """
    a = alpha_k^T (A1 * chi)
    alpha : (n1, k_full)
    A1    : (n1,)
    """
    rmc = int(remove_constant)
    if k_eff is None:
        k_eff = alpha.shape[1] - rmc
    alpha_k = alpha[:, rmc:rmc + k_eff]          # (V1, k_eff)

    chi = characteristic_vector(alpha.shape[0], H1_idx)  # (V1,)
    a = alpha_k.T @ (A1 * chi)                   # (k_eff,)
    return a, chi

def push_and_reconstruct(beta, C, a, remove_constant=True):
    rmc = int(remove_constant)
    k_eff = C.shape[0]
    beta_k = beta[:, rmc:rmc + k_eff]            # (V2, k_eff)

    a = np.asarray(a).reshape(-1)[:k_eff]       # Makes sure a is a NumPy array
                                                # Forces a to be a flat 1-dimensional vector
                                                # Keeps only the first k_eff entries and throws away the rest.
    
    b = C @ a                                   # (k_eff,)
    g = beta_k @ b                               # (V2,)
    return b, g

#def get_output(V1, idx, 
    
def head_region_by_pca_height(V1, top_frac=0.08):
    """
    returns indices of the top 'top_frac' vertices along the principal axis
    """
    X = V1 - V1.mean(axis=0, keepdims=True)
    C = (X.T @ X) / X.shape[0]
    w, U = np.linalg.eigh(C)          # columns of U are eigenvectors
    axis = U[:, np.argmax(w)]         # principal axis
    h = X @ axis                      # heights
    thr = np.quantile(h, 1.0 - top_frac)
    H1_idx = np.where(h >= thr)[0]
    return H1_idx, axis, h


import numpy as np
import pyvista as pv

def pick_head_region_option_a(V, F, frac=0.08, axis="pca", return_scores=False):
    """
    Option (a): pick head as "top cap" along principal body axis.
    V: (n,3) vertices
    F: (m,3) triangle indices
    frac: top fraction of vertices to label as head (e.g. 0.05~0.12)
    axis: "pca" or a 3-vector (custom direction)
    """
    V = np.asarray(V, float)
    n = V.shape[0]

    c = V.mean(axis=0)
    X = V - c

    if isinstance(axis, str) and axis.lower() == "pca":
        C = (X.T @ X) / n
        w, U = np.linalg.eigh(C)              # eigenvalues ascending
        d = U[:, np.argmax(w)]                # principal axis
    else:
        d = np.asarray(axis, float)
        d = d / (np.linalg.norm(d) + 1e-15)

    s = X @ d                                 # projection scores

    # ensure head is at positive extreme
    if np.mean(s) < 0:
        s = -s
    
    thr = np.quantile(s, 1.0 - float(frac))   # keep top frac
    head_idx = np.where(s >= thr)[0]

    if return_scores:
        return head_idx, s, d, thr
    return head_idx


def visualize_picked_region(V, F, head_idx, show_edges=True, point_size=8):
    """
    Visualize picked head region on the surface:
      - surface in light gray
      - head vertices as red points
      - also shows a 0/1 mask on vertices (useful to sanity-check continuity)
    """
    V = np.asarray(V, float)
    F = np.asarray(F, int)

    faces = np.hstack([np.full((F.shape[0], 1), 3, dtype=np.int64), F]).ravel()
    mesh = pv.PolyData(V, faces)

    mask = np.zeros(V.shape[0], dtype=float)
    mask[head_idx] = 1.0
    mesh.point_data["head_mask"] = mask

    # points
    pts = pv.PolyData(V[head_idx])

    p = pv.Plotter()
    p.add_mesh(mesh, scalars="head_mask", show_edges=show_edges, opacity=0.85)
    p.add_mesh(pts, render_points_as_spheres=True, point_size=point_size)
    p.add_text(f"Picked region: {len(head_idx)} / {V.shape[0]} vertices", font_size=12)
    p.show()


def plot_scalar_on_mesh(V, F, s, name="scalar", show_edges=False):
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    s = np.asarray(s, float).reshape(-1)

    faces = np.hstack([np.full((F.shape[0], 1), 3, dtype=np.int64), F]).ravel()
    mesh = pv.PolyData(V, faces)
    mesh.point_data[name] = s

    p = pv.Plotter()
    p.add_mesh(mesh, scalars=name, show_edges=show_edges, scalar_bar_args=dict(title=None))
    #p.add_scalar_bar(title="", title_font_size=0)   # custom bar, no title
    p.add_text(name, font_size=12)
    p.show()
    return mesh
