import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe


__all__ = [
    'plot_heap',
    'plot_heap_list',
    'heap_to_network',
]


def _heap_to_conns(heap):
    r"""
    Convert a binary heap data structure into an adjacency list
    """
    a = np.copy(heap)
    conns = []
    for i in range(len(a)):
        try:
            _, _ = a[i], a[2*i+1]
            conns.append([i, 2*i+1])
            # Process second node, will give index error if only one child
            _, _ = a[i], a[2*i+2]
            conns.append([i, 2*i+2])
        except IndexError:
            break
    return conns


def plot_heap_list(
    heap, 
    label_kwargs={
        'labels': ['Index', 'Weight'], 
        'x': -0.75,
        'y': 0.5,
        'hoffset': 0.5,
        'voffset': 0.5,
    },
    font_kwargs=dict(
        color='k', 
        va='center', 
        ha='left', 
        size=16,
    ),
    stroke_kwargs=dict(
        linewidth=1, 
        foreground='k', 
        alpha=0.5,
    ),
    patch_kwargs=dict(
        edgecolor='w',
        cmap=plt.cm.turbo, 
        alpha=0.9,
    )
):
    indx = np.arange(len(heap))
    weights = np.array([item[0] for item in heap])
    fig, ax = plt.subplots()
    ax.pcolormesh(
        np.atleast_2d(weights), 
        **patch_kwargs,
    )

    ax.text(
        x=label_kwargs['x'], 
        y=label_kwargs['y']+label_kwargs['voffset']+label_kwargs['offset'], 
        s=label_kwargs['labels'][0], 
        **font_kwargs,
    )
    if not np.any(np.isnan(weights)):
        ax.text(
            x=label_kwargs['x'], 
            y=label_kwargs['voffset'], 
            s=label_kwargs['labels'][1],  
            path_effects=[pe.withStroke(**stroke_kwargs)],
            **font_kwargs, 
        )

    for i in range(indx.size):
        ax.text(
            x=i+label_kwargs['hoffset'], 
            y=label_kwargs['y']+label_kwargs['voffset']+label_kwargs['offset'], 
            s=i, 
            **font_kwargs,
        )
        if not np.any(np.isnan(weights)):
            # if weights[i] < max(weights)/2:
            #     font_kwargs['color'] = 'w'
            # else:
            #     font_kwargs['color'] = 'k'
            ax.text(
                x=i+label_kwargs['hoffset'], 
                y=label_kwargs['voffset'], 
                s=weights[i], 
                path_effects=[pe.withStroke(**stroke_kwargs)],
                **font_kwargs, 
            )

    ax.axis('scaled')
    ax.set_axis_off()

    return ax


def _plot_heap(heap):
    r"""
    Plot heap using networkx with a graphviz layout
    """
    conns = _heap_to_conns(heap)
    g = nx.DiGraph()
    g.add_nodes_from(np.arange(len(heap)))
    g.add_edges_from(conns)
    try:
        pos = nx.nx_agraph.graphviz_layout(g, prog="dot")
    except ImportError:
        pos = nx.planar_layout(g)
    options = {
        "font_size": 16,
        "font_color": "k",
        "node_size": 1000,
        "node_color": heap,
        "edgecolors": "black",
        "linewidths": 2,
        "width": 2,
        "arrows": False,
        "cmap": plt.cm.turbo,
        "vmin": -len(heap)/10,
    }
    nx.draw(g, pos, with_labels=True, **options)


def heap_to_network(
    heap,
    f=1,
    s=1,
):
    r"""
    Converts a binary heap into a network and plots

    Parameters
    ----------
    heap : array_like
        The heap
    f : scalar
        The proportional width of the plot.  If `f=1` the nodes on the last row
        will be spaced 1 unit apart.

    Returns
    -------
    h : Matplotlib figure handle
        The handle to the figure.
    """
    import openpnm as op

    a = np.vstack(heap)
    Nrows = np.floor(np.log2(len(a))+1).astype(int)
    w = 2**(Nrows-1)
    offset = ((w - 2**np.arange(Nrows))/2**np.arange(1, Nrows+1))*f
    spacing = np.logspace(Nrows-1, 0, num=Nrows, base=2)*f
    coords = [[offset[0], Nrows, 0]]
    conns = []
    old_row = 0
    for i in range(len(a)):
        try:
            row = int(np.floor(np.log2(i+1))) + 1
            if row != old_row:  # If new row, reset column positions
                col1 = offset[row]
                col2 = col1 + spacing[row]
                old_row = row
            # Process first node
            _, _ = a[i], a[2*i+1]
            conns.append([i, 2*i+1])
            coords.append([col1, Nrows - row, 0])
            # Process second node, will give index error if only one child
            _, _ = a[i], a[2*i+2]
            conns.append([i, 2*i+2])
            coords.append([col2, Nrows - row, 0])
            col1 += 2*spacing[row]
            col2 = col1 + spacing[row]
        except IndexError:
            break

    pn = op.network.Network(coords=coords, conns=conns)
    pn.regenerate_models()
    pn['pore.value'] = a[:, 0]
    if a.shape[1] > 1:
        pn['pore.index'] = a[:, 1].astype(int)
    else:
        pn['pore.index'] = pn.Ps
    pn['pore.diameter'] = s*f
    pn['throat.diameter'] = 0.0
    return pn


def plot_heap(
    network,
    color_by=None,
    label_by=None,
    line_kwargs=dict(
        ec='grey',
        linewidth=1.5,
        zorder=0,
    ),
    marker_kwargs=dict(
        edgecolor='k',
    ),
    font_kwargs={},
    stroke_kwargs={},
    ax=None,
):
    from tipnfuncs import draw_pores, label_pores, draw_throats
    pn = network

    if color_by is None:
        color_by = np.ones(network.Np)
    if label_by is None:
        label_by = network.Ps

    if ax is None:
        fig, ax = plt.subplots()
    ax = draw_pores(
        network=pn,
        color_by=color_by,
        patch_kwargs=marker_kwargs,
        ax=ax,
    )
    ax = label_pores(
        network=pn,
        label_by=label_by,
        font_kwargs=font_kwargs,
        stroke_kwargs=stroke_kwargs,
        ax=ax,
    )
    ax = draw_throats(
        network=pn,
        patch_kwargs=line_kwargs,
        ax=ax,
    )
    return ax


if __name__ == "__main__":
    import heapq as hq
    import numpy as np
    import matplotlib.pyplot as plt

    a = np.random.permutation(60).tolist()
    # a = np.arange(10).tolist()
    hq.heapify(a)
    hq.heappush(a, 2)
    hq.heappush(a, 2)
    hq.heappush(a, 2)
    hq.heappush(a, 2)

    pn = heap_to_network(
        heap=a,
        f=0.125,
        s=1.5,
    )

    h = plot_heap(
        network=pn,
        color_by=pn['pore.value'],
        label_by=pn['pore.index'],
        line_kwargs=dict(linewidth=3),
        font_kwargs=dict(c='w', size=16, weight='bold', bbox=None),
        stroke_kwargs=dict(linewidth=2, alpha=1, foreground='k'),
    )
