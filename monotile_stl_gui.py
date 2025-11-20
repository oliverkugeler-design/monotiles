import sys
import math
import numpy as np

from PyQt6 import QtWidgets, QtCore


# ============================================================
# Geometry: kites on a hexagonal grid and the "hat" monotile
# ============================================================

def build_kite(scale: float = 1.0) -> np.ndarray:
    """
    Return the 2D vertices (complex numbers) of a single kite.
    The kite is defined on the [3.4.6.4] Laves tiling as in the hat monotile.
    """
    v0 = 0.0 + 0.0j
    v1 = 0.5 + 0.0j
    v2 = (1.0 / math.sqrt(3.0)) * np.exp(1j * math.pi / 6.0)
    v3 = 0.5 * np.exp(1j * math.pi / 3.0)
    verts = np.array([v0, v1, v2, v3], dtype=complex)
    return scale * verts


def hexagon_centers(nx: int, ny: int, scale: float = 1.0) -> np.ndarray:
    """
    Centers of the underlying hexagonal grid, scaled.
    """
    x, y = np.mgrid[0:nx, 0:ny]
    # axial -> cartesian for hex grid:
    centers = x + 0.5 * y + 1j * (math.sqrt(3.0) / 2.0) * y
    return centers * scale


def make_kite_grid(nx: int, ny: int, scale: float = 1.0) -> np.ndarray:
    """
    Build a grid of kites:
        kites[i, j, r, k] is the vertex k of the kite at
        hex center (i, j) with rotation r in {0..5}.
    """
    base = build_kite(scale)
    rotations = np.exp(1j * (math.pi / 3.0) * np.arange(6))
    centers = hexagon_centers(nx, ny, scale)

    # Shape: (nx, ny, 6, 4)
    kites = base[None, None, None, :] * rotations[None, None, :, None]
    kites = kites + centers[:, :, None, None]
    return kites


# Relative offsets (dr, dc, rot) of the 8 kites that make up one hat.
# Same pattern as in the previous script.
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


def hat_kites(i: int, j: int, kites: np.ndarray) -> list:
    """
    Return the list of kite polygons (arrays of complex vertices)
    that form one hat, placed so that its 'base' is at (i, j).
    """
    polys = []
    nx, ny, _, _ = kites.shape
    for dr, dc, rot in HAT_PATTERN:
        rr = i + dr
        cc = j + dc
        if not (0 <= rr < nx and 0 <= cc < ny):
            return []
        polys.append(kites[rr, cc, rot, :])
    return polys


# ============================================================
# STL generation
# ============================================================

def compute_normal(v0, v1, v2):
    """
    Compute unit normal vector of triangle (v0, v1, v2).
    v* are 3D numpy arrays of shape (3,).
    """
    u = v1 - v0
    v = v2 - v0
    n = np.cross(u, v)
    norm = np.linalg.norm(n)
    if norm == 0:
        return np.array([0.0, 0.0, 0.0], dtype=float)
    return n / norm


def monotile_triangles(kite_scale: float, height: float) -> list:
    """
    Generate a list of 3D triangles (each a (3,3) array) that form
    one extruded hat monotile.

    - kite_scale controls lateral dimensions (size of kites)
    - height is the extrusion thickness in Z.
    """
    # Small kite grid; hat base at (1,1)
    kites = make_kite_grid(3, 3, scale=kite_scale)
    polys_2d = hat_kites(1, 1, kites)
    if not polys_2d:
        raise RuntimeError("Failed to build hat monotile from kites.")

    triangles = []

    for poly in polys_2d:
        # poly: array of 4 complex vertices
        xs = np.real(poly)
        ys = np.imag(poly)

        # bottom and top vertices in 3D
        bottom = np.column_stack((xs, ys, np.zeros_like(xs)))
        top = np.column_stack((xs, ys, np.full_like(xs, height)))

        # Indices for quad vertices
        i0, i1, i2, i3 = 0, 1, 2, 3

        # --- Top face (two triangles), CCW seen from +Z
        v0, v1, v2, v3 = top[i0], top[i1], top[i2], top[i3]
        triangles.append(np.array([v0, v1, v2], dtype=float))
        triangles.append(np.array([v0, v2, v3], dtype=float))

        # --- Bottom face (two triangles), reverse order
        b0, b1, b2, b3 = bottom[i0], bottom[i1], bottom[i2], bottom[i3]
        triangles.append(np.array([b0, b2, b1], dtype=float))
        triangles.append(np.array([b0, b3, b2], dtype=float))

        # --- Side faces (4 quads → 8 triangles)
        for (a, b) in [(i0, i1), (i1, i2), (i2, i3), (i3, i0)]:
            pb0 = bottom[a]
            pb1 = bottom[b]
            pt0 = top[a]
            pt1 = top[b]
            # Two triangles per side
            triangles.append(np.array([pb0, pb1, pt1], dtype=float))
            triangles.append(np.array([pb0, pt1, pt0], dtype=float))

    return triangles


def write_ascii_stl(filename: str, triangles: list, solid_name: str = "monotile"):
    """
    Write an ASCII STL file from a list of triangles.
    Each triangle is a (3,3) array of vertices (x,y,z).
    """
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"solid {solid_name}\n")
        for tri in triangles:
            v0, v1, v2 = tri
            normal = compute_normal(v0, v1, v2)
            f.write(
                f"  facet normal {normal[0]:.6e} {normal[1]:.6e} {normal[2]:.6e}\n"
            )
            f.write("    outer loop\n")
            f.write(
                f"      vertex {v0[0]:.6e} {v0[1]:.6e} {v0[2]:.6e}\n"
            )
            f.write(
                f"      vertex {v1[0]:.6e} {v1[1]:.6e} {v1[2]:.6e}\n"
            )
            f.write(
                f"      vertex {v2[0]:.6e} {v2[1]:.6e} {v2[2]:.6e}\n"
            )
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {solid_name}\n")


def generate_monotile_stl(filename: str, kite_scale: float, height: float):
    """
    High-level helper: produce an ASCII STL of one hat monotile.
    """
    tris = monotile_triangles(kite_scale=kite_scale, height=height)
    write_ascii_stl(filename, tris, solid_name="hat_monotile")


# ============================================================
# PyQt6 GUI
# ============================================================

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Monotile STL Generator")

        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout()
        central.setLayout(layout)
        self.setCentralWidget(central)

        # Kite size input
        kite_layout = QtWidgets.QHBoxLayout()
        kite_label = QtWidgets.QLabel("Kite size (lateral scale):")
        self.kite_spin = QtWidgets.QDoubleSpinBox()
        self.kite_spin.setRange(0.01, 1000.0)
        self.kite_spin.setDecimals(3)
        self.kite_spin.setSingleStep(0.5)
        self.kite_spin.setValue(10.0)  # default
        kite_layout.addWidget(kite_label)
        kite_layout.addWidget(self.kite_spin)
        layout.addLayout(kite_layout)

        # Height input
        height_layout = QtWidgets.QHBoxLayout()
        height_label = QtWidgets.QLabel("Height (thickness):")
        self.height_spin = QtWidgets.QDoubleSpinBox()
        self.height_spin.setRange(0.001, 100.0)
        self.height_spin.setDecimals(3)
        self.height_spin.setSingleStep(0.1)
        self.height_spin.setValue(1.0)  # default
        height_layout.addWidget(height_label)
        height_layout.addWidget(self.height_spin)
        layout.addLayout(height_layout)

        # Info label
        self.info_label = QtWidgets.QLabel(
            "Units are arbitrary (e.g. millimeters) — STL is unitless.\n"
            "The monotile will be saved as 'monotile.stl' in the current directory."
        )
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        # Generate button
        self.button = QtWidgets.QPushButton("Generate monotile.stl")
        self.button.clicked.connect(self.on_generate_clicked)
        layout.addWidget(self.button)

        # Status bar
        self.status = QtWidgets.QStatusBar()
        self.setStatusBar(self.status)

        self.resize(420, 200)

    def on_generate_clicked(self):
        kite_scale = self.kite_spin.value()
        height = self.height_spin.value()

        try:
            generate_monotile_stl("monotile.stl", kite_scale, height)
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Error",
                f"Failed to generate STL:\n{e}",
            )
            self.status.showMessage("Error while generating STL.", 5000)
            return

        QtWidgets.QMessageBox.information(
            self,
            "Success",
            "ASCII STL file 'monotile.stl' has been generated\n"
            "in the current working directory.",
        )
        self.status.showMessage("Generated monotile.stl", 5000)


# ============================================================
# Main entry point
# ============================================================

def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
