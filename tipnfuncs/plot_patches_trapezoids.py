import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from openpnm.models.geometry.throat_endpoints import spheres_and_cylinders
from openpnm.models.geometry.throat_vector import pore_to_pore


def plot_square_trapezoid_patches(network, cmap=None, prop='diameter', show_ends=True, show_centers=True):
    # Ensure network is 2D
    assert np.all(network.coords[:, 2] == network.coords[0, 2]), "Network must be 2D for this function to work"

    if cmap is not None:
        if isinstance(cmap, str):
            cmap = getattr(plt.cm, cmap)
        cmin = min(network[f'pore.{prop}'].min(), network[f'throat.{prop}'].min())
        cmax = max(network[f'pore.{prop}'].max(), network[f'throat.{prop}'].max())
        pore_color = cmap((network[f'pore.{prop}'] - cmin) / (cmax - cmin))
        throat_color = cmap((network[f'throat.{prop}'] - cmin) / (cmax - cmin))
    else:
        pore_color = ['tab:red'] * network.Np
        throat_color = ['tab:blue'] * network.Nt

    # Pore squares
    pores = []
    for p in network.Ps:
        pores.append(Rectangle(
            xy=(network.coords[p, 0] - network['pore.diameter'][p] / 2,
                network.coords[p, 1] - network['pore.diameter'][p] / 2),
            width=network['pore.diameter'][p],
            height=network['pore.diameter'][p],
            alpha=0.8,
            facecolor=pore_color[p],
            edgecolor='k',
            linewidth=3,
        ))

    # Throat trapezoids
    end_points = spheres_and_cylinders(network=network)
    new_coords = np.hstack(list(end_points.values())).reshape(network.Nt, 2, 3)
    vecs = pore_to_pore(network)

    throats = []
    for t in network.Ts:
        pore1, pore2 = network['throat.conns'][t]
        d1, d2 = network['pore.diameter'][pore1], network['pore.diameter'][pore2]
        xy1, xy2 = new_coords[t, 0, :2], new_coords[t, 1, :2]

        direction = (xy2 - xy1) / np.linalg.norm(xy2 - xy1)
        perp_direction = np.array([-direction[1], direction[0]])

        # Calculate vertices for the trapezoid
        d = network['throat.diameter'][t]
        vertices = np.array([
            xy1 - (d / 2) * perp_direction,
            xy1 + (d / 2) * perp_direction,
            xy2 + (d / 2) * perp_direction,
            xy2 - (d / 2) * perp_direction,
        ])

        throats.append(
            Polygon(
                xy=vertices,
                closed=True,
                alpha=0.6,
                facecolor=throat_color[t],
                edgecolor='k',
                linewidth=3
            )
        )

    fig, ax = plt.subplots()
    for item in pores + throats:
        ax.add_patch(item)
    if show_ends:
        end_coords = np.vstack((new_coords[:, 0, :2], new_coords[:, 1, :2]))
        ax.plot(end_coords[:, 0], end_coords[:, 1], 'w.', zorder=3)
    if show_centers:
        ax.plot(network.coords[:, 0], network.coords[:, 1], 'k.', zorder=4)
    ax.set_aspect('equal', 'box')
    plt.show()
    return fig, ax


if __name__ == "__main__":
    import openpnm as op
    # np.random.seed(0)
    pn = op.network.Cubic([10, 10, 1])
    pn['pore.index'] = pn.Ps
    pn['throat.index'] = pn.Ts
    # Apply geometry models to the network and make some adjustments
    pn.add_model_collection(op.models.collections.geometry.spheres_and_cylinders)
    pn.models['pore.seed@all']['num_range'] = [0.15, 1.0]
    pn.regenerate_models()
    fig, ax = plot_square_trapezoid_patches(
        network=pn,
        cmap='turbo',
        prop='diameter',
        show_ends=False,
        show_centers=False,
    )
