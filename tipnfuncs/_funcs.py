import pandas as pd
import scipy.sparse.csgraph as spgr
import numpy as np
import matplotlib.pyplot as plt


__all__ = [
    'A_to_df',
    'am_or_im_to_df',
    'am_to_df',
    'im_to_df',
    'df_to_md',
    'arr_to_df',
    'soln_to_df',
    'props_to_df',
    'generate_symbolic_A',
    'generate_numeric_A',
    'A_to_md',
    'biblify',
    'df_to_image_matplotlib',
    'molar_flow',
]

def molar_flow(
    im_conc, 
    im, 
    axis, 
    voxel_size=1.0, 
    diffusivity=1.0,
    plane=None, 
    return_profile=False,
):
    """
    Compute diffusive molar flow through a voxel domain.

    Parameters
    ----------
    im_conc : ndarray
        Concentration field [mol / length**3].
    void : ndarray of bool
        True for void voxels; must have the same shape as `im_conc`.
    axis : int
        NumPy axis normal to the transport direction.  For a 2D image,
        axis=1 is left-to-right and axis=0 is bottom-to-top / top-to-bottom
        depending on how the image is displayed.
    voxel_size : float or sequence of float
        Voxel spacing along each array axis.
    diffusivity : float or ndarray
        Diffusivity in the void phase [length**2 / time].  A scalar is
        uniform; an image must have the same shape as `im_conc`.
    plane : int, optional
        Use the cross-section between `plane` and `plane + 1`. By default,
        average the flow over every internal cross-section.
    return_profile : bool
        If True, also return the flow across each internal cross-section.

    Returns
    -------
    flow : float
        Molar flow rate [mol / time].
    profile : ndarray, optional
        Signed flow rate at each internal cross-section.
    """
    c = np.asarray(im_conc, dtype=float)

    if c.shape != im.shape:
        raise ValueError("im_conc and void must have identical shapes")
    if not -c.ndim <= axis < c.ndim:
        raise ValueError(f"axis must be between {-c.ndim} and {c.ndim - 1}")
    axis %= c.ndim

    spacing = np.asarray(voxel_size, dtype=float)
    if spacing.ndim == 0:
        spacing = np.full(c.ndim, spacing)
    if spacing.shape != (c.ndim,) or np.any(spacing <= 0):
        raise ValueError("voxel_size must be positive and have one value per axis")

    D = np.asarray(diffusivity, dtype=float)
    if D.ndim == 0:
        D = np.full(c.shape, D)
    if D.shape != c.shape:
        raise ValueError("diffusivity must be a scalar or match im_conc.shape")
    if np.any(D[im] < 0):
        raise ValueError("diffusivity must be non-negative in the void phase")

    # Two arrays of adjacent voxels along the transport direction
    left = [slice(None)] * c.ndim
    right = [slice(None)] * c.ndim
    left[axis] = slice(None, -1)
    right[axis] = slice(1, None)
    left, right = tuple(left), tuple(right)

    # Only faces connecting two void voxels carry flux
    connected = im[left] & im[right]

    # Harmonic mean is the appropriate diffusivity on a voxel face
    D1, D2 = D[left], D[right]
    Dface = np.divide(
        2 * D1 * D2, D1 + D2,
        out=np.zeros_like(D1),
        where=(D1 + D2) > 0,
    )

    face_area = np.prod(np.delete(spacing, axis))
    face_rate = -Dface * (c[right] - c[left]) / spacing[axis] * face_area

    # One total molar rate per internal plane
    transverse_axes = tuple(i for i in range(c.ndim) if i != axis)
    profile = np.where(connected, face_rate, 0.0).sum(axis=transverse_axes)

    flow = profile.mean() if plane is None else profile[plane]
    return (flow, profile) if return_profile else flow


def conduit_builder(Rp1, Rp2, Rt, Lp1=None, Lp2=None, P1_shape='sphere', P2_shape='sphere', T_shape='cylinder'):
    from porespy.tools import insert_sphere
    if P1_shape == 'sphere':
        x = 2*r_p + 1
        y = x
        z = r_p
        im1 = np.zeros([x, y, z], dtype=bool)
        im1 = insert_sphere(im=im1, r=r_p, c=[im1.shape[0]/2, im1.shape[1]/2, 0])


def df_to_image_matplotlib(df, filename, precision=2):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis('tight')
    ax.axis('off')
    
    # Format the data
    data = df.round(precision).values
    
    # Create alternating colors for all cells
    cell_colors = []
    for i in range(len(df)):
        row_color = 'white' if i % 2 == 0 else 'lightgray'
        cell_colors.append([row_color] * len(df.columns))  # Same color for all columns in the row
    
    table = ax.table(
        cellText=data,
        colLabels=df.columns,
        rowLabels=df.index,
        cellLoc='center',  # This centers the content!
        loc='center',
        cellColours=cell_colors,  # Alternating row colors for all cells
        edges='BT',
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.5)
      
    fig.savefig(filename, dpi=600, bbox_inches='tight')


def generate_symbolic_A(am, sup=''):
    if am.format != 'coo':
        am = am.tocoo()
    conns = np.vstack((am.col, am.row)).T
    order = np.argsort(conns, axis=0)[:, 0]
    conns = conns[order, :]
    table = np.zeros(am.shape, dtype=object)
    table.fill('')
    G = r"$G_{#i \rightarrow #j}^{" + sup + r"}$"
    for i, j in conns:
        if i < j:
            g = G.replace('#i', str(i)).replace('#j', str(j))
            table[i, j] = g
            table[j, i] = g
            table[i, i] = table[i, i] + ' – ' + g
            table[j, j] = table[j, j] + ' – ' + g
    return table


def generate_numeric_A(am):
    A = -spgr.laplacian(am.todense())
    return A


def A_to_md(A, kwargs):
    from tabulate import tabulate
    defaults = {
        'headers': "keys",
        'tablefmt': "pipe",
        'showindex': False,
        'numalign': 'center',
        'stralign': 'center',
    }
    kwargs = defaults | kwargs
    table = tabulate(A, **kwargs)
    return table


def props_to_df(network, props):
    df = pd.DataFrame()
    for item in props:
        arr = network[item]
        if arr.ndim == 1:
            df[item] = arr
        else:
            for i in range(arr.shape[1]):
                df[item + f'[{str(i)}]'] = arr[:, i]
    return df


def soln_to_df(arr, label='x'):
    df = pd.DataFrame()
    df['pore index'] = np.arange(len(arr)).astype(int)
    df[label] = arr
    return df


def arr_to_df(arr, label='x'):
    df = pd.DataFrame()
    for i in range(len(arr)):
        s = f'{label}%u208{str(i)}'
        s = s.replace("%", "\\").encode().decode("unicode-escape")
        df[s] = np.array((arr[i]), ndmin=1)
    return df


def A_to_df(A, label='x'):
    r"""
    Converts a coefficient matrix into a pandas DataFrame with nicely formatted
    keys as column headers.
    """
    df = pd.DataFrame()
    for i in range(A.shape[1]):
        s = f'{label}%u208{str(i)}'
        s = s.replace("%", "\\").encode().decode("unicode-escape")
        df[s] = A[:, i]
    return df


def am_or_im_to_df(mat, fmt='coo', locs=['Pore i', 'Pore j'], vals='Throat'):
    r"""
    Converts an adjacency or incidence matrix into a pandas DataFrame

    Notes
    -----
    For `csr`, official values are `locs=['pointer', 'index']` and `vals='value'`,
    while pore network values would be `locs=['pointer', 'Pore']` and
    `vals='Throat'`
    """
    df = pd.DataFrame()
    if fmt == "lil":
        mat = mat.tolil()
        if locs[0] is not None:
            df[locs[0]] = np.arange(len(mat.rows))
        if locs[1] is not None:
            df[locs[1]] = mat.rows
        if vals is not None:
            df[vals] = mat.data
    elif fmt == "coo":
        mat = mat.tocoo()
        idx = np.argsort(mat.row)
        if locs[0] is not None:
            df[locs[0]] = mat.row[idx]
        if locs[1] is not None:
            df[locs[1]] = mat.col[idx]
        if vals is not None:
            df[vals] = mat.data[idx]
    elif fmt == "dok":
        mat = mat.todok()
        if locs is not None:
            if isinstance(locs, (list, tuple)):
                locs = ', '.join(locs)
            df[locs] = tuple([(int(k[0]), int(k[1])) for k in mat.keys()])
        if vals is not None:
            df[vals] = list(mat.values())
    elif fmt == "csr":
        mat = mat.tocsr()
        if locs is not None:
            if locs == ['Pore i', 'Pore j']:  # The default is not good for CSR
                locs[0] = 'Pointer'
                locs[1] = 'Pore'
            temp = mat.indptr.tolist()
            _ = [temp.append(' ') for _ in range(mat.indices.size - mat.indptr.size)]
            df[locs[0]] = temp
            df[locs[1]] = mat.indices
        if vals is not None:
            df[vals] = mat.data
    return df


def am_to_df(am, fmt='coo', locs=['Pore i', 'Pore j'], vals='Throat'):
    r"""
    Converts an adjacency matrix into a pandas DataFrame
    """
    df = am_or_im_to_df(mat=am, fmt=fmt, locs=locs, vals=vals)
    return df


def im_to_df(im, fmt='coo', locs=['Pore', 'Throat'], vals='Connected Pore'):
    r"""
    Converts an incidence matrix into a pandas DataFrame
    """
    df = df = am_or_im_to_df(mat=im, fmt=fmt, locs=locs, vals=vals)
    return df


def df_to_md(df, **kwargs):
    defaults = {
        'headers': "keys",
        'tablefmt': "pipe",
        'showindex': False,
        'numalign': 'center',
        'stralign': 'center',
    }
    kwargs = defaults | kwargs
    from tabulate import tabulate
    tbl = tabulate(df, **kwargs)
    return tbl


def am_to_text(am):
    # This function is not needed or used, but thought I'd capture the code here
    # for future reference
    fig, ax = plt.subplots(1, 2, figsize=[6, 2.5])

    lil = am.tolil()
    data = lil.rows
    ax[0].set_ylim(0, len(lil.rows))
    ax[0].axis(False)
    ax[0].text(0, len(data)+1, "Pore : Neighbor Pores",
               fontdict={'fontfamily': 'monospace'})
    for i, r in enumerate(data):
        ax[0].text(0, len(data)-i, f"{str(i).rjust(4)} : {r}",
                   fontdict={'fontfamily': 'monospace'})

    coo = am.tocoo()
    data = np.vstack((coo.row, coo.col)).T
    ax[1].set_ylim(0, len(coo.data))
    ax[1].axis(False)
    ax[1].text(0, len(data)+1, "Throat : Neighbor Pores",
               fontdict={'fontfamily': 'monospace'})
    for i, r in enumerate(data):
        ax[1].text(0, len(data)-i, f"{str(i).rjust(6)} : {r}",
                   fontdict={'fontfamily': 'monospace'})
    return fig, ax


def biblify(filepath):
    r"""
    Scan a file for DOIs in curly braces, fetch BibTeX, update references.bib,
    and replace the {DOI} placeholders with @citationKey.

    Parameters
    ----------
    filepath : str or Path
        Path to the file to process (e.g. 'content/chapter.qmd').

    Notes
    -----
    DOIs must appear in the form ``{https://doi.org/10.xxxx/yyyy}``.
    The function walks up the directory tree from the file's location to find
    ``references.bib``.  Each resolved DOI is replaced in-place with the
    BibTeX citation key, e.g. ``@smith2025``.
    """
    import re
    import requests
    from pathlib import Path

    filepath = Path(filepath)
    text = filepath.read_text()

    # Matches {doi: 10.xxx/yyy} or {doi: https://doi.org/10.xxx/yyy}
    doi_pattern = re.compile(r'\{doi:\s*([^}]+)\}')
    doi_tags = doi_pattern.findall(text)

    if not doi_tags:
        print("No DOIs found in file.")
        return

    # Normalise to bare DOI (strip URL prefix if present)
    def to_bare_doi(tag):
        return re.sub(r'^https?://doi\.org/', '', tag.strip())

    # Walk up the directory tree to find references.bib
    bib_path = None
    current = filepath.parent.resolve()
    while True:
        candidate = current / 'references.bib'
        if candidate.exists():
            bib_path = candidate
            break
        parent = current.parent
        if parent == current:
            break
        current = parent

    if bib_path is None:
        raise FileNotFoundError("Could not find references.bib in any parent directory")

    bib_text = bib_path.read_text()

    # Parse existing bib entries to build a doi -> citation_key map
    existing = {}  # bare DOI string -> citation key
    for entry in re.split(r'\n(?=@)', bib_text):
        key_match = re.match(r'@\w+\{([^,]+),', entry)
        doi_match = re.search(r'\bdoi\s*=\s*[{"](.*?)[}"]', entry, re.IGNORECASE)
        if key_match and doi_match:
            existing[doi_match.group(1).strip()] = key_match.group(1).strip()

    # Process each unique DOI tag in order of first appearance
    replacements = {}  # raw tag -> citation_key

    for tag in dict.fromkeys(doi_tags):
        doi = to_bare_doi(tag)

        if doi in existing:
            citation_key = existing[doi]
            print(f"Already in references.bib: @{citation_key}  ({doi})")
            replacements[tag] = citation_key
            continue

        resp = requests.get(
            f'https://doi.org/{doi}',
            headers={'Accept': 'application/x-bibtex'},
            allow_redirects=True,
        )
        if resp.status_code != 200:
            print(f"Warning: Could not fetch BibTeX for {doi} (HTTP {resp.status_code})")
            continue

        bibtex = resp.text.strip()
        key_match = re.match(r'@\w+\{([^,]+),', bibtex)
        if not key_match:
            print(f"Warning: Could not parse BibTeX key for {doi}")
            continue

        citation_key = key_match.group(1).strip()
        replacements[tag] = citation_key
        existing[doi] = citation_key

        bib_text = bib_text.rstrip() + '\n\n\n' + bibtex + '\n'
        print(f"Added @{citation_key}  ({doi})")

    bib_path.write_text(bib_text)

    # Replace {doi: ...} tags with @citationKey in the source file
    def replace_match(m):
        key = replacements.get(m.group(1))
        return f'@{key}' if key else m.group(0)

    filepath.write_text(doi_pattern.sub(replace_match, text))
    print(f"Updated {filepath.name}")


if __name__ == "__main__":
    import openpnm as op
    np.random.seed(1608)
    pn = op.network.Delaunay(shape=[1, 1, 0], points=6)
    op.topotools.trim(pn, throats=[7])
    fmt = 'lil'
    if 1:
        am = pn.create_adjacency_matrix(triu=True)
        df = am_or_im_to_df(am, fmt='coo', locs=('Row', 'Cols'), vals='Values')
        tbl = df_to_md(df)
        print(tbl)
        am = pn.create_adjacency_matrix(weights=pn.Ts, triu=True)
        df = am_or_im_to_df(am, fmt='lil', locs=('Pore i', 'Neighbor Pores'), vals='Throats')
        tbl = df_to_md(df)
        print(tbl)
    if 1:
        im = pn.create_incidence_matrix()
        df = am_or_im_to_df(im, fmt, locs=('Row', 'Cols'), vals='Values')
        tbl = df_to_md(df)
        print(tbl)
        im = pn.create_incidence_matrix(weights=pn.conns.T.flatten())
        df = am_or_im_to_df(im, fmt, locs=('Pore', 'Throats'), vals='Neighbor Pores')
        tbl = df_to_md(df)
        print(tbl)
        # im = pn.create_incidence_matrix(weights=pn.Ts)
