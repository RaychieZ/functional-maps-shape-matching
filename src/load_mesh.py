def load_faust_ply(fname, return_mesh=False):
    mesh = pv.read(fname)
    V = mesh.points
    F = mesh.faces.reshape(-1, 4)[:, 1:4]
    if return_mesh:
        return mesh, V, F
    return V, F


# shrinks a dense triangle mesh down to roughly target_verts vertices
def decimate_to(V, F, target_verts=2000):
    """
    Aggressively decimate mesh (V,F) down to ~target_verts vertices.
    """
    mesh = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F])) 
    #np.full((len(F), 1), 3) creates a len(F)-row, 1-column array filled with 3’s.
    # VTK/PyVista store faces in the form [n, i, j, k] where n is the number of vertices in that face. Triangles have n = 3. So we prepend a column of 3’s to each triangle’s indices.
    # np.hstack([np.full((len(F),1),3), F]) turns your (len(F),3) triangle list into an (len(F),4) array. Basically we add a column 3 in front. 
    n0 = mesh.n_points # returns the number of vertices (points) in "mesh".
    if n0 > target_verts:
        reduction = 1.0 - float(target_verts) / n0 # excess
        mesh = mesh.decimate(reduction) # "decimate" attempts to reduce triangles while approximately preserving shape
    return mesh.points, mesh.faces.reshape(-1, 4)[:, 1:4]
    # mesh.points → new V (n'×3).
    # mesh.faces is a flat array like [3,i,j,k, 3,i,j,k, ...].
    # reshape(-1,4) makes a (#faces' × 4) array [[3,i,j,k], ...].
    # [:, 1:4] drops the leading 3’s to give a clean F (#faces' × 3) of triangle vertex indices.



import numpy as np
import pyvista as pv
from numpy.linalg import svd

# ---------- helpers ----------

def boundary_loops(poly: pv.PolyData):
    """Return a list of boundary vertex index cycles (each as np.array)."""
    edges = poly.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                       non_manifold_edges=False, manifold_edges=False)
    if edges.n_lines == 0:
        return []
    lines = edges.lines.reshape(-1, 3)[:, 1:]
    adj = {}
    for u, v in lines:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    visited, loops = set(), []
    for start in list(adj.keys()):
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        prev, cur = None, start
        while True:
            nbrs = [w for w in adj[cur] if w != prev]
            if not nbrs:
                break
            nxt = nbrs[0]
            if nxt == start:
                loops.append(np.array(loop, dtype=int))
                break
            loop.append(nxt)
            visited.add(nxt)
            prev, cur = cur, nxt
    return loops


def loop_perimeter(points: np.ndarray):
    """Perimeter of a cyclic polyline given its 3D points."""
    idx = np.r_[np.arange(points.shape[0]), 0]
    dif = np.diff(points[idx], axis=0)
    return np.linalg.norm(dif, axis=1).sum()


def fit_plane(P: np.ndarray, direction="up"):
    """
    Fit a best-fit plane and enforce normal orientation.

    direction:
        'up'   → make normal's z-component positive
        'down' → make normal's z-component negative
        'auto' → leave it as-is
    """
    c = P.mean(axis=0)
    _, _, Vt = svd(P - c, full_matrices=False)
    n = Vt.T[:, 2]
    n /= np.linalg.norm(n)
    if direction == "up" and n[2] < 0:
        n = -n
    elif direction == "down" and n[2] > 0:
        n = -n
    return c, n


def place_plane_below_rim(c, n, P_all, margin=0.01):
    """Place plane just below the lowest rim point by margin."""
    s_vals = (P_all - c) @ n
    s = s_vals.min() - margin
    origin = c + s * n
    return origin, s


def clip_keep_upper(mesh, origin, n):
    """Clip and keep the side that reaches higher in z (upper body)."""
    a = mesh.clip(normal=tuple(n), origin=tuple(origin), invert=False)
    b = mesh.clip(normal=tuple(n), origin=tuple(origin), invert=True)
    max_za = a.points[:, 2].max() if a.n_points else -np.inf
    max_zb = b.points[:, 2].max() if b.n_points else -np.inf
    return a if max_za >= max_zb else b


# ---------- main function ----------

def close_open_feet_with_plane(
    mesh: pv.PolyData,
    *,
    z_quantile=0.20,
    perim_thresh=0.3,
    margin=0.01,
    manual_shift=None,
    hole_size=0.5,
    smooth_iters=20,
    smooth_relax=0.02,
    direction="up"
):
    """
    Close large open soles by clipping + capping with a plane.

    Parameters
    ----------
    mesh : pv.PolyData
        Input triangulated mesh.
    direction : {'up', 'down', 'auto'}
        Force plane normal orientation relative to +z.
    manual_shift : float
        Additional translation along the normal (+n moves plane that way).
    """
    m = mesh.triangulate().clean()

    # (1) boundary loops
    loops = boundary_loops(m)
    if not loops:
        out = m.copy()
        out.compute_normals(inplace=True)
        return out, {'loops': [], 'origin': None, 'normal': None}

    # (2) choose bottom loops
    z = m.points[:, 2]
    zq = np.quantile(z, z_quantile)
    chosen = [L for L in loops
              if m.points[L][:, 2].mean() < zq
              and loop_perimeter(m.points[L]) > perim_thresh]
    if not chosen:
        chosen = [min(loops, key=lambda L: m.points[L][:, 2].mean())]

    # (3) fit plane and set orientation
    P_all = np.vstack([m.points[L] for L in chosen])
    c, n = fit_plane(P_all, direction=direction)

    # (4) place plane just below rim and shift manually if needed
    origin, base_s = place_plane_below_rim(c, n, P_all, margin=margin)
    if manual_shift is not None:
        origin = origin + manual_shift * n

    # (5) clip + cap + smooth
    cut = clip_keep_upper(m, origin, n)
    closed = cut.fill_holes(hole_size=hole_size).clean().triangulate()
    closed = closed.smooth(n_iter=smooth_iters, relaxation_factor=smooth_relax,
                           feature_smoothing=False, boundary_smoothing=True)
    closed.compute_normals(inplace=True)

    info = {
        'loops': loops,
        'chosen_loops': chosen,
        'origin': origin,
        'normal': n,
        'direction': direction,
        'manual_shift': manual_shift or 0.0
    }
    return closed, info


def to_mesh(V, F):
    return pv.PolyData(V, np.hstack([np.full((F.shape[0],1),3), F]))




def close_mesh_and_extract_arrays(
    V, F,
    *,
    z_quantile=0.20,
    perim_thresh=0.3,
    margin=0.01,
    manual_shift=None,
    hole_size=0.5,
    smooth_iters=20,
    smooth_relax=0.02,
    direction="up"
):
    """
    Close an open FAUST-style mesh and return numpy arrays (V_closed, F_closed).

    Parameters
    ----------
    V, F : np.ndarray
        Vertex (n×3) and face (m×3) arrays of the original mesh.
    direction : {'up','down','auto'}
        Force plane normal orientation relative to +z axis.
    manual_shift : float or None
        Additional plane shift along +n (positive moves upward).

    Returns
    -------
    V_closed : np.ndarray  (n'×3)
        Vertices of the watertight mesh.
    F_closed : np.ndarray  (m'×3, int)
        Triangular faces.
    closed_mesh : pv.PolyData
        The PyVista object (for optional visualization).
    info : dict
        Diagnostic info from close_open_feet_with_plane().
    """

    # convert raw arrays -> PolyData
    mesh = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).astype(np.int64))
    mesh = mesh.triangulate().clean()

    # call your closing routine
    closed, info = close_open_feet_with_plane(
        mesh,
        z_quantile=z_quantile,
        perim_thresh=perim_thresh,
        margin=margin,
        manual_shift=manual_shift,
        hole_size=hole_size,
        smooth_iters=smooth_iters,
        smooth_relax=smooth_relax,
        direction=direction
    )

    # ensure triangles, clean again
    closed = closed.triangulate().clean()

    # extract arrays
    V_closed = closed.points
    F_all = closed.faces.reshape(-1, 4)
    assert np.all(F_all[:, 0] == 3), "Non-triangle cell found — triangulation failed?"
    F_closed = F_all[:, 1:].astype(np.int64)

    print(f"{closed.n_points} vertices, {closed.n_cells} faces")

    return V_closed, F_closed, closed, info
