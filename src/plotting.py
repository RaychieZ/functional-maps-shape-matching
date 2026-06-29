import numpy as np
import pyvista as pv

def plot_scalar(mesh, values, title=None, cmap="coolwarm", clim=None):
    mesh_copy = mesh.copy() # Creates a deep copy of the mesh
    mesh_copy.point_data.clear()   # remove old scalars

    values = np.asarray(values).ravel()
    if values.shape[0] != mesh.n_points:
        raise ValueError(f"Length mismatch: values={values.shape[0]} vs mesh points={mesh.n_points}")
    mesh_copy.point_data["values"] = values
    
    #mesh_copy.point_data["values"] = values.ravel() # Adds descriptor as a per-vertex scalar array named "values". 
    # .ravel() flattens it into a 1D vector (shape (n,)), since PyVista expects one scalar per vertex.
    p = pv.Plotter() # Creates a new PyVista plotter window — a 3D interactive visualization context.
    p.add_mesh(mesh_copy, scalars="values", cmap=cmap, clim=clim, show_scalar_bar=True) # Adds the mesh m to the 3D plot, coloring it by the "values" scalar field attached.
    if title: # Checks whether a title string was provided by the user.
        p.add_text(title, font_size=10) # Adds a small text annotation (title) on the plot window, usually near the top-left corner.
    p.show() # Opens the PyVista interactive viewer window.


def save_scalar(mesh, values, filename, title=None, cmap="coolwarm", clim=None):
    import numpy as np
    import pyvista as pv

    mesh_copy = mesh.copy()
    mesh_copy.point_data.clear()

    values = np.asarray(values).ravel()
    if values.shape[0] != mesh.n_points:
        raise ValueError(
            f"Length mismatch: values={values.shape[0]} vs mesh points={mesh.n_points}"
        )

    mesh_copy.point_data["values"] = values

    p = pv.Plotter(off_screen=True)
    p.add_mesh(
        mesh_copy,
        scalars="values",
        cmap=cmap,
        clim=clim,
        show_scalar_bar=True
    )

    if title:
        p.add_text(title, font_size=10)

    p.view_isometric()
    p.screenshot(filename)
    p.close()

