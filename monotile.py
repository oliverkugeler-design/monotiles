"""
Visualize the Smith–Myers–Kaplan–Goodman-Strauss 'hat' monotile.

Dependencies:
    pip install numpy matplotlib

This script:
  - Builds a triangular/hexagonal "kite" grid
  - Defines the hat as a union of 8 kites
  - Places many non-overlapping hats (and mirror hats) on the grid
  - Plots the resulting patch with matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Geometry: kites on the [3.4.6.4] Laves tiling
# ----------------------------------------------------------------------

def build_kite():
    """
    Return the vertices of a single kite as complex numbers, centered at 0.

    The vertices follow the construction used for the hat monotile: a kite
    inside a regular hexagon/triangle grid, with unit edge length.
    """
    # Vertices in the complex plane (x + i y)
    v0 = 0.0 + 0.0j
    v1 = 0.5 + 0.0j
    v2 = (1.0 / np.sqrt(3.0)) * np.exp(1j * np.pi / 6.0)
    v3 = 0.5 * np.exp(1j * np.pi / 3.0)
    verts = np.array([v0, v1, v2, v3, v0], dtype=complex)
    return verts


def hexagon_centers(nx, ny):
    """
    Centers of the underlying hexagon grid.

    nx, ny: number of hexagon centers in "x" and "y" directions.
    """
    x, y = np.mgrid[0:nx, 0:ny]
    # Standard axial -> Cartesian for hex grids:
    #   (q, r) -> (q + r/2, (sqrt(3)/2)*r)
    centers = x + 0.5 * y + 1j * (np.sqrt(3.0) / 2.0) * y
    return centers


def make_kite_grid(nx, ny):
    """
    Build a grid of kites:
        kites[i, j, r, :] is the polygon (5 complex vertices) for
        the kite at hex center (i, j) with rotation index r in {0..5}.
    """
    base = build_kite()
    six_rot = np.exp(1j * (np.pi / 3.0) * np.arange(6))
    centers = hexagon_centers(nx, ny)

    # Shape: (nx, ny, 6, 5)
    kites = base[None, None, None, :] * six_rot[None, None, :, None]
    kites = kites + centers[:, :, None, None]
    return kites


# ----------------------------------------------------------------------
# The hat monotile as 8 kites
# ----------------------------------------------------------------------

# Relative offsets (dr, dc, rot) of the 8 kites that make up one hat,
# expressed in the (row, col, rotation) indices of the kite grid.
#
# These correspond to the decomposition described in the original paper
# and in several expository notes. The particular pattern here is
# chosen so that (0, 0) is a convenient base position.
HAT_PATTERN = [
    (0, 0, 1),
    (0, 0, 2),
    (0, 0, 3),
    (0, 0, 4),
    (0, -1, 0),
    (0, -1, 1),
    (-1, 0, 5),
    (-1, 0, 4),
]


def hat_kites(i, j, flipped, kites):
    """
    Return the list of kite polygons (arrays of complex vertices)
    that form one hat, placed so that its 'base' is at (i, j).

    flipped = False  : original chirality
    flipped = True   : mirror (complex conjugate) of each vertex
    """
    polys = []
    nx, ny, _, _ = kites.shape
    for dr, dc, rot in HAT_PATTERN:
        rr = i + dr
        cc = j + dc
        if not (0 <= rr < nx and 0 <= cc < ny):
            return None  # out of bounds
        poly = kites[rr, cc, rot, :]
        if flipped:
            poly = np.conj(poly)  # mirror across horizontal axis
        polys.append(poly)
    return polys


# ----------------------------------------------------------------------
# Tiling: greedy placement of non-overlapping hats
# ----------------------------------------------------------------------

def place_hats(nx=25, ny=25, seed=0, density=0.8):
    """
    Build a kite grid of size (nx, ny) and greedily place hats
    so that no kite is used by more than one hat.

    density in (0,1]: fraction of eligible positions we *try* to use.

    Returns:
        kites: (nx, ny, 6, 5) complex array (the full kite grid)
        hats:  list of dicts with keys:
                'i', 'j', 'flipped', 'polys'
    """
    rng = np.random.default_rng(seed)
    kites = make_kite_grid(nx, ny)

    # Occupancy: True means "this kite is already part of some hat".
    occupied = np.zeros((nx, ny, 6), dtype=bool)

    hats = []
    # We avoid the outermost rows/cols to keep everything nicely inside
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            if rng.random() > density:
                continue

            flipped = bool(rng.integers(0, 2))

            # Check if all required kites are free
            can_place = True
            for dr, dc, rot in HAT_PATTERN:
                rr = i + dr
                cc = j + dc
                if not (0 <= rr < nx and 0 <= cc < ny):
                    can_place = False
                    break
                if occupied[rr, cc, rot]:
                    can_place = False
                    break

            if not can_place:
                continue

            # Mark them as occupied
            for dr, dc, rot in HAT_PATTERN:
                rr = i + dr
                cc = j + dc
                occupied[rr, cc, rot] = True

            polys = hat_kites(i, j, flipped, kites)
            if polys is None:
                continue

            hats.append(
                {
                    "i": i,
                    "j": j,
                    "flipped": flipped,
                    "polys": polys,
                }
            )

    return kites, hats


# ----------------------------------------------------------------------
# Visualization
# ----------------------------------------------------------------------

def plot_hat_patch(nx=25, ny=25, seed=0, density=0.8):
    """
    Generate and plot a random patch of hats and mirror-hats.
    """
    _, hats = place_hats(nx=nx, ny=ny, seed=seed, density=density)

    fig, ax = plt.subplots(figsize=(8, 8))

    # Choose a color per hat
    cmap = plt.cm.get_cmap("tab20")
    for idx, hat in enumerate(hats):
        color = cmap(idx % cmap.N)
        for poly in hat["polys"]:
            x = np.real(poly)
            y = np.imag(poly)
            ax.fill(x, y, alpha=0.85, edgecolor="black", linewidth=0.5, facecolor=color)

    ax.set_aspect("equal", "box")
    ax.axis("off")
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Small demo: draw a single hat and a tiling patch
# ----------------------------------------------------------------------

def plot_single_hat():
    """
    Show just one hat and its mirror for sanity checking.
    """
    kites = make_kite_grid(5, 5)

    hat1 = hat_kites(2, 2, False, kites)
    hat2 = hat_kites(2, 2, True, kites)

    fig, ax = plt.subplots(figsize=(5, 5))

    for poly in hat1:
        x = np.real(poly)
        y = np.imag(poly)
        ax.fill(x, y, alpha=0.9, edgecolor="black", linewidth=1.0)

    for poly in hat2:
        x = np.real(poly) + 3.0  # shift to the right so you see both
        y = np.imag(poly)
        ax.fill(x, y, alpha=0.9, edgecolor="black", linewidth=1.0)

    ax.set_aspect("equal", "box")
    ax.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # First: show a single hat and its mirror
    plot_single_hat()

    # Then: show a random patch of hats (and mirror hats)
    plot_hat_patch(nx=30, ny=30, seed=1, density=0.9)
