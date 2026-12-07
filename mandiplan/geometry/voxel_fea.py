"""Stress in a printed part, by finite elements on its voxels.

A printed key is squeezed between a titanium plate and the steel head of a
bender; whether it cracks is a matter of the largest tensile stress in it. A
beam formula says how a key carries its load only roughly: the load goes in
through two inclined faces, out through a curved top, round a channel and pins.
So the part is cut into cubes (voxels) the way it would be printed, each cube a
trilinear brick element of an isotropic elastic solid, and the stress is solved
for directly.

The solver is matrix-free: every element has the same stiffness matrix, so
``K u`` is a gather, one small matrix product and a scatter. It is solved by
conjugate gradients, preconditioned by a geometric multigrid cycle over coarser
and coarser grids of the same part (Galerkin coarse operators would need an
assembled matrix; the part re-voxelised at twice the size is near enough to
make a good preconditioner, and the answer is still the fine grid's own).

The stairs of a voxel surface make single voxels at a surface over-read their
stress, and a voxel's stress is its centre's, inside the surface. Two readings
are given. ``Result.peak_principal_mpa`` is the 3 x 3 x 3 neighbourhood mean,
steady but a voxel deep: on a beam 4 voxels thick it reads 75 per cent of the
surface stress. ``Result.surface_principal`` fits each surface voxel's
neighbourhood with a linear field and reads it at the surface (patch recovery):
a beam's surface stress within 4 per cent, and the peak at a hole in a pulled
strip within 2 per cent of Heywood's, nine voxels to the hole's radius (see the
tests). A sharp inside corner has no finite peak, however fine the voxels.

Numpy only: no Qt, no VTK, no scipy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Corners of a brick, in the order used everywhere here: x fastest.
_CORNERS = np.array([(a, b, c) for c in (0, 1) for b in (0, 1) for a in (0, 1)])


def _elasticity(modulus_mpa: float, poisson: float) -> np.ndarray:
    lam = modulus_mpa * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = 0.5 * modulus_mpa / (1.0 + poisson)
    d = np.zeros((6, 6))
    d[:3, :3] = lam
    d[[0, 1, 2], [0, 1, 2]] += 2.0 * mu
    d[[3, 4, 5], [3, 4, 5]] = mu
    return d


def _strain_matrix(xi: np.ndarray, step: float) -> np.ndarray:
    """``B``, 6 x 24, at natural coordinates ``xi`` of a cube of side ``step``.
    Strains are (xx, yy, zz, xy, yz, zx), the shears as engineering shears."""
    signs = 2.0 * _CORNERS - 1.0  # (8, 3)
    one = 1.0 + signs * xi[None, :]  # (8, 3)
    grad = np.empty((8, 3))
    grad[:, 0] = signs[:, 0] * one[:, 1] * one[:, 2]
    grad[:, 1] = signs[:, 1] * one[:, 0] * one[:, 2]
    grad[:, 2] = signs[:, 2] * one[:, 0] * one[:, 1]
    grad *= 0.125 * 2.0 / step  # d/dxi to d/dx
    b = np.zeros((6, 24))
    for n in range(8):
        dx, dy, dz = grad[n]
        c = 3 * n
        b[0, c] = dx
        b[1, c + 1] = dy
        b[2, c + 2] = dz
        b[3, c], b[3, c + 1] = dy, dx
        b[4, c + 1], b[4, c + 2] = dz, dy
        b[5, c], b[5, c + 2] = dz, dx
    return b


def element_stiffness(modulus_mpa: float, poisson: float, step: float) -> np.ndarray:
    """The 24 x 24 stiffness of a cube of side ``step`` mm, N/mm."""
    d = _elasticity(modulus_mpa, poisson)
    g = 1.0 / np.sqrt(3.0)
    k = np.zeros((24, 24))
    for xi in _CORNERS * 2.0 - 1.0:
        b = _strain_matrix(g * xi, step)
        k += b.T @ d @ b
    return k * (0.5 * step) ** 3


@dataclass(eq=False)
class Solid:
    """A part as voxels: ``occupied[k, j, i]`` is the cube whose lowest corner is
    ``origin + (i, j, k) * step``."""

    origin: np.ndarray
    step: float
    occupied: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.occupied.shape  # (nz, ny, nx)

    def centres(self) -> np.ndarray:
        k, j, i = np.nonzero(self.occupied)
        return self.origin + (np.column_stack([i, j, k]) + 0.5) * self.step

    def node_points(self) -> np.ndarray:
        nz, ny, nx = self.shape
        k, j, i = np.meshgrid(np.arange(nz + 1), np.arange(ny + 1), np.arange(nx + 1), indexing="ij")
        return self.origin + np.column_stack([i.ravel(), j.ravel(), k.ravel()]) * self.step

    def coarser(self) -> "Solid":
        """The part at twice the voxel size: a coarse voxel is solid where any of its eight is."""
        nz, ny, nx = self.shape
        pad = np.zeros((nz + nz % 2, ny + ny % 2, nx + nx % 2), dtype=bool)
        pad[:nz, :ny, :nx] = self.occupied
        coarse = pad.reshape(pad.shape[0] // 2, 2, pad.shape[1] // 2, 2, pad.shape[2] // 2, 2).any(axis=(1, 3, 5))
        return Solid(self.origin.copy(), 2.0 * self.step, coarse)


def voxelize(field, lo, hi, step: float) -> Solid:
    """The part whose ``field(points)`` is negative inside, over the box ``lo``..``hi``,
    as voxels of ``step`` mm: solid where the field at a voxel's centre is negative."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    size = np.maximum(np.ceil((hi - lo) / step).astype(int), 1)
    nx, ny, nz = (int(v) for v in size)
    x = lo[0] + (np.arange(nx) + 0.5) * step
    y = lo[1] + (np.arange(ny) + 0.5) * step
    occupied = np.zeros((nz, ny, nx), dtype=bool)
    slab = max(1, 400_000 // (nx * ny))
    for k in range(0, nz, slab):
        last = min(nz, k + slab)
        z = lo[2] + (np.arange(k, last) + 0.5) * step
        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
        points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        occupied[k:last] = (np.asarray(field(points)) < 0.0).reshape(last - k, ny, nx)
    return Solid(lo, float(step), occupied)


def _element_nodes(solid: Solid) -> np.ndarray:
    """``(E, 8)`` node indices of each solid voxel, nodes numbered over the full
    ``(nz + 1, ny + 1, nx + 1)`` lattice, x fastest."""
    nz, ny, nx = solid.shape
    k, j, i = np.nonzero(solid.occupied)
    out = np.empty((len(k), 8), dtype=np.int64)
    for n, (a, b, c) in enumerate(_CORNERS):
        out[:, n] = ((k + c) * (ny + 1) + (j + b)) * (nx + 1) + (i + a)
    return out


@dataclass(eq=False)
class _Level:
    solid: Solid
    nodes: np.ndarray  # (E, 8) lattice node indices
    used: np.ndarray  # lattice nodes that carry an element, sorted
    index: np.ndarray  # lattice node -> compact index, -1 if unused
    edof: np.ndarray  # (E, 24) compact dof indices
    ke: np.ndarray
    free: np.ndarray  # bool per compact dof
    diag_inv: np.ndarray
    omega: float = 0.6  # Jacobi weight: 4/3 over the largest eigenvalue of D^-1 K

    @property
    def ndof(self) -> int:
        return 3 * len(self.used)

    def apply(self, u: np.ndarray) -> np.ndarray:
        v = np.where(self.free, u, 0.0)
        out = np.bincount(self.edof.ravel(), weights=(v[self.edof] @ self.ke).ravel(), minlength=self.ndof)
        return np.where(self.free, out, u)


def _level(solid: Solid, ke: np.ndarray, fixed_lattice: np.ndarray) -> _Level:
    nodes = _element_nodes(solid)
    used = np.unique(nodes)
    nz, ny, nx = solid.shape
    index = np.full((nz + 1) * (ny + 1) * (nx + 1), -1, dtype=np.int64)
    index[used] = np.arange(len(used))
    compact = index[nodes]
    edof = (3 * compact[:, :, None] + np.arange(3)[None, None, :]).reshape(len(nodes), 24)
    free = np.ones(3 * len(used), dtype=bool)
    fixed = fixed_lattice[used]  # (U, 3) bool
    free[fixed.ravel()] = False
    diag = np.bincount(edof.ravel(), weights=np.tile(np.diag(ke), len(nodes)), minlength=3 * len(used))
    diag_inv = np.where(free & (diag > 0.0), 1.0 / np.where(diag > 0.0, diag, 1.0), 1.0)
    level = _Level(solid, nodes, used, index, edof, ke, free, diag_inv)
    # The largest eigenvalue of D^-1 K by a few power steps, for the smoother's weight.
    v = np.random.default_rng(0).standard_normal(level.ndof)
    v[~free] = 0.0
    top = 1.0
    for _ in range(12):
        w = diag_inv * np.where(free, level.apply(v), 0.0)
        top = float(np.linalg.norm(w)) / max(float(np.linalg.norm(v)), 1e-30)
        v = w / max(float(np.linalg.norm(w)), 1e-30)
    level.omega = (4.0 / 3.0) / (1.05 * max(top, 1e-9))
    return level


def _prolong_lattice(coarse_values: np.ndarray, coarse_shape) -> np.ndarray:
    """Trilinear interpolation of ``(Nc, 3)`` values on a coarse node lattice to the
    fine lattice of ``2 c - 1`` nodes a side (fine node ``2i`` on coarse node ``i``)."""
    out = coarse_values.reshape(*coarse_shape, 3)
    for axis, count in enumerate(coarse_shape):
        shape = list(out.shape)
        shape[axis] = 2 * count - 1
        spread = np.zeros(shape)
        even = [slice(None)] * 4
        even[axis] = slice(0, 2 * count - 1, 2)
        spread[tuple(even)] = out
        odd = [slice(None)] * 4
        odd[axis] = slice(1, 2 * count - 1, 2)
        lo = np.take(out, np.arange(0, count - 1), axis=axis)
        hi = np.take(out, np.arange(1, count), axis=axis)
        spread[tuple(odd)] = 0.5 * (lo + hi)
        out = spread
    return out


@dataclass(eq=False)
class _Hierarchy:
    levels: list

    def prolong(self, n: int, coarse: np.ndarray) -> np.ndarray:
        """From level ``n + 1``'s compact dofs to level ``n``'s."""
        fine, low = self.levels[n], self.levels[n + 1]
        cz, cy, cx = (s + 1 for s in low.solid.shape)
        lattice = np.zeros((cz * cy * cx, 3))
        lattice[low.used] = coarse.reshape(-1, 3)
        fz, fy, fx = (s + 1 for s in fine.solid.shape)
        fine_lattice = _prolong_lattice(lattice, (cz, cy, cx))[:fz, :fy, :fx]
        out = fine_lattice.reshape(-1, 3)[fine.used].ravel()
        return np.where(fine.free, out, 0.0)

    def restrict(self, n: int, fine: np.ndarray) -> np.ndarray:
        """The transpose of ``prolong``: level ``n``'s residual to level ``n + 1``."""
        level, low = self.levels[n], self.levels[n + 1]
        fz, fy, fx = (s + 1 for s in level.solid.shape)
        cz, cy, cx = (s + 1 for s in low.solid.shape)
        lattice = np.zeros((fz * fy * fx, 3))
        lattice[level.used] = np.where(level.free, fine, 0.0).reshape(-1, 3)
        full = np.zeros((2 * cz - 1, 2 * cy - 1, 2 * cx - 1, 3))
        full[:fz, :fy, :fx] = lattice.reshape(fz, fy, fx, 3)
        out = full
        for axis, count in ((0, cz), (1, cy), (2, cx)):
            even = np.take(out, np.arange(0, 2 * count - 1, 2), axis=axis)
            odd = 0.5 * np.take(out, np.arange(1, 2 * count - 1, 2), axis=axis)
            gathered = even.copy()
            lo = [slice(None)] * 4
            lo[axis] = slice(0, count - 1)
            hi = [slice(None)] * 4
            hi[axis] = slice(1, count)
            gathered[tuple(lo)] += odd
            gathered[tuple(hi)] += odd
            out = gathered
        coarse = out.reshape(-1, 3)[low.used].ravel()
        return np.where(low.free, coarse, 0.0)


def _smooth(level: _Level, x: np.ndarray, b: np.ndarray, sweeps: int) -> np.ndarray:
    for _ in range(sweeps):
        x = x + level.omega * level.diag_inv * (b - level.apply(x))
    return x


def _v_cycle(h: _Hierarchy, n: int, b: np.ndarray) -> np.ndarray:
    level = h.levels[n]
    if n == len(h.levels) - 1:
        # The coarsest grid: plenty of smoothing stands in for an exact solve.
        return _smooth(level, np.zeros_like(b), b, 40)
    x = _smooth(level, np.zeros_like(b), b, 2)
    residual = b - level.apply(x)
    x = x + h.prolong(n, _v_cycle(h, n + 1, h.restrict(n, residual)))
    return _smooth(level, x, b, 2)


@dataclass(eq=False)
class Result:
    """What the solve found. Stresses are MPa, at each solid voxel's centre."""

    solid: Solid
    centres: np.ndarray  # (E, 3)
    stress: np.ndarray  # (E, 6): xx, yy, zz, xy, yz, zx
    principal: np.ndarray  # (E, 3), ascending
    displacement: np.ndarray  # (U, 3) at the used nodes
    used_points: np.ndarray  # (U, 3)
    iterations: int
    converged: bool

    @property
    def von_mises(self) -> np.ndarray:
        s = self.stress
        return np.sqrt(
            0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2)
            + 3.0 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2)
        )

    def smoothed(self, values: np.ndarray) -> np.ndarray:
        """Each voxel's value averaged with its solid neighbours, 3 x 3 x 3."""
        occ = self.solid.occupied
        grid = np.zeros(occ.shape)
        grid[occ] = values
        total = np.zeros(occ.shape)
        count = np.zeros(occ.shape)
        pad_v = np.pad(grid, 1)
        pad_c = np.pad(occ.astype(float), 1)
        nz, ny, nx = occ.shape
        for dz in (0, 1, 2):
            for dy in (0, 1, 2):
                for dx in (0, 1, 2):
                    total += pad_v[dz : dz + nz, dy : dy + ny, dx : dx + nx]
                    count += pad_c[dz : dz + nz, dy : dy + ny, dx : dx + nx]
        return (total / np.maximum(count, 1.0))[occ]

    @property
    def peak_principal_mpa(self) -> float:
        """The largest tensile (first principal) stress, neighbourhood-averaged, MPa."""
        return float(self.smoothed(self.principal[:, 2]).max())

    @property
    def peak_compression_mpa(self) -> float:
        """The largest compressive (third principal) stress, as a positive number, MPa."""
        return float(-self.smoothed(self.principal[:, 0]).min())

    @property
    def raw_peak_principal_mpa(self) -> float:
        return float(self.principal[:, 2].max())

    def where_peak(self) -> np.ndarray:
        return self.centres[int(np.argmax(self.smoothed(self.principal[:, 2])))]

    @property
    def max_displacement_mm(self) -> float:
        return float(np.linalg.norm(self.displacement, axis=1).max())

    def surface_stress(self) -> tuple[np.ndarray, np.ndarray]:
        """The stress read at the part's surface, ``(points (S, 3), stress (S, 6))``.

        A voxel's own stress is its centre's, half a voxel inside the surface, and the
        neighbourhood mean (``smoothed``) reads deeper still: a beam's surface stress
        comes out a voxel's depth short. So each surface voxel's 3 x 3 x 3 neighbourhood
        is fitted with a linear stress field, by least squares over its solid voxels, and
        the fit is read where the voxel's open faces are: the patch recovery Zienkiewicz
        and Zhu gave for element stresses. Exact for a beam's linear field.
        """
        occ = self.solid.occupied
        step = self.solid.step
        index = np.full(occ.shape, -1, dtype=np.int64)
        index[occ] = np.arange(int(occ.sum()))
        pad = np.pad(index, 1, constant_values=-1)
        k, j, i = np.nonzero(occ)
        sides = np.array([(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)])  # dz, dy, dx
        beyond = pad[k[:, None] + 1 + sides[None, :, 0], j[:, None] + 1 + sides[None, :, 1], i[:, None] + 1 + sides[None, :, 2]]
        open_side = beyond < 0
        surface = open_side.any(axis=1)
        k, j, i, open_side = k[surface], j[surface], i[surface], open_side[surface]
        own = index[k, j, i]
        offsets = np.array([(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        near = pad[k[:, None] + 1 + offsets[None, :, 0], j[:, None] + 1 + offsets[None, :, 1], i[:, None] + 1 + offsets[None, :, 2]]
        solid = near >= 0
        d = offsets[:, ::-1].astype(float) * step  # x, y, z
        basis = np.concatenate([np.ones((27, 1)), d], axis=1)  # (27, 4)
        weight = solid.astype(float)
        a = np.einsum("sn,ni,nj->sij", weight, basis, basis)
        a[:, 1:, 1:] += np.eye(3) * (1e-6 * step * step)  # a wall one voxel thin: fall back on its mean
        values = self.stress[np.where(solid, near, 0)] * weight[:, :, None]  # (S, 27, 6)
        rhs = np.einsum("ni,snc->sic", basis, values)
        coef = np.linalg.solve(a, rhs)  # (S, 4, 6)
        normal = sides[:, ::-1].astype(float)  # x, y, z
        reach = 0.5 * step * (open_side.astype(float) @ normal) / open_side.sum(axis=1, keepdims=True)
        stress = coef[:, 0, :] + np.einsum("si,sic->sc", reach, coef[:, 1:, :])
        points = self.centres[own] + reach
        return points, stress

    def surface_principal(self) -> tuple[np.ndarray, np.ndarray]:
        """``(points (S, 3), principal (S, 3) ascending)`` at the surface."""
        points, s = self.surface_stress()
        tensor = np.empty((len(s), 3, 3))
        tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
        tensor[:, 0, 1] = tensor[:, 1, 0] = s[:, 3]
        tensor[:, 1, 2] = tensor[:, 2, 1] = s[:, 4]
        tensor[:, 0, 2] = tensor[:, 2, 0] = s[:, 5]
        return points, np.linalg.eigvalsh(tensor)


def exposed_faces(solid: Solid):
    """Every face of a solid voxel that has no solid voxel beyond it: the face
    centres ``(F, 3)``, outward unit normals ``(F, 3)`` and corner nodes ``(F, 4)``
    (lattice indices)."""
    occ = solid.occupied
    nz, ny, nx = occ.shape
    pad = np.pad(occ, 1)
    centres, normals, corners = [], [], []
    for axis in range(3):  # 0: x, 1: y, 2: z in the point's order
        for sign in (-1, 1):
            shift = [0, 0, 0]
            shift[2 - axis] = sign  # array axes are z, y, x
            neighbour = pad[1 + shift[0] : 1 + shift[0] + nz, 1 + shift[1] : 1 + shift[1] + ny, 1 + shift[2] : 1 + shift[2] + nx]
            k, j, i = np.nonzero(occ & ~neighbour)
            if not len(k):
                continue
            cell = np.column_stack([i, j, k]).astype(float)
            centre = solid.origin + (cell + 0.5) * solid.step
            centre[:, axis] += 0.5 * sign * solid.step
            normal = np.zeros((len(k), 3))
            normal[:, axis] = sign
            # The face's four corners.
            fixed = 1 if sign > 0 else 0
            quad = []
            for a in (0, 1):
                for b in (0, 1):
                    offset = [0, 0, 0]
                    offset[axis] = fixed
                    others = [x for x in range(3) if x != axis]
                    offset[others[0]] = a
                    offset[others[1]] = b
                    ii, jj, kk = i + offset[0], j + offset[1], k + offset[2]
                    quad.append((kk * (ny + 1) + jj) * (nx + 1) + ii)
            centres.append(centre)
            normals.append(normal)
            corners.append(np.column_stack(quad))
    if not centres:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int64)
    return np.vstack(centres), np.vstack(normals), np.vstack(corners)


def surface_load(solid: Solid, faces, select: np.ndarray, force) -> np.ndarray:
    """Nodal forces ``(N_lattice, 3)`` spreading ``force`` (N, a vector) evenly by area
    over the exposed faces ``select`` picks out of ``faces`` (from ``exposed_faces``)."""
    _, _, corners = faces
    nz, ny, nx = solid.shape
    out = np.zeros(((nz + 1) * (ny + 1) * (nx + 1), 3))
    chosen = corners[np.asarray(select, dtype=bool)]
    if not len(chosen):
        raise ValueError("no surface where the load goes in")
    share = np.asarray(force, dtype=float) / (4.0 * len(chosen))
    for c in range(4):
        np.add.at(out, chosen[:, c], share)
    return out


def surface_nodes(solid: Solid, faces, select: np.ndarray) -> np.ndarray:
    """The lattice nodes of the exposed faces ``select`` picks: bool ``(N_lattice,)``."""
    _, _, corners = faces
    nz, ny, nx = solid.shape
    out = np.zeros((nz + 1) * (ny + 1) * (nx + 1), dtype=bool)
    out[corners[np.asarray(select, dtype=bool)].ravel()] = True
    return out


def solve(
    solid: Solid,
    modulus_mpa: float,
    poisson: float,
    fixed: np.ndarray,
    loads: np.ndarray,
    tolerance: float = 1e-6,
    max_iterations: int = 400,
    levels: int | None = None,
) -> Result:
    """Displacements and stresses of ``solid`` held at the lattice nodes ``fixed``
    (bool, ``(N,)`` for all three directions or ``(N, 3)`` per direction) under the
    nodal ``loads`` ``(N, 3)``, N being the full node lattice of ``solid``."""
    nz, ny, nx = solid.shape
    lattice = (nz + 1) * (ny + 1) * (nx + 1)
    fixed = np.asarray(fixed, dtype=bool)
    if fixed.ndim == 1:
        fixed = np.repeat(fixed[:, None], 3, axis=1)
    if fixed.shape != (lattice, 3) or loads.shape != (lattice, 3):
        raise ValueError("fixed and loads must cover the solid's node lattice")
    if not solid.occupied.any():
        raise ValueError("an empty part")
    ke = element_stiffness(modulus_mpa, poisson, solid.step)
    top = _level(solid, ke, fixed)
    if not (~top.free).any():
        raise ValueError("the part is not held anywhere")
    # The multigrid hierarchy: each level the part at twice the voxel size, held
    # where any of its finer nodes is.
    hierarchy = [top]
    current, held = solid, fixed
    count = levels if levels is not None else 8
    while len(hierarchy) < count:
        cz, cy, cx = current.shape
        if min(cz, cy, cx) < 4 or current.occupied.sum() < 64:
            break
        coarse = current.coarser()
        fz, fy, fx = cz + 1, cy + 1, cx + 1
        grid = held.reshape(fz, fy, fx, 3)
        gz, gy, gx = (s + 1 for s in coarse.shape)
        # A coarse node is held where the fine node on it, or next to it, is.
        padded = np.zeros((2 * gz + 1, 2 * gy + 1, 2 * gx + 1, 3), dtype=bool)
        padded[:fz, :fy, :fx] = grid
        near = np.zeros((gz, gy, gx, 3), dtype=bool)
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    zs = np.clip(2 * np.arange(gz) + dz, 0, padded.shape[0] - 1)
                    ys = np.clip(2 * np.arange(gy) + dy, 0, padded.shape[1] - 1)
                    xs = np.clip(2 * np.arange(gx) + dx, 0, padded.shape[2] - 1)
                    near |= padded[np.ix_(zs, ys, xs)]
        held = near.reshape(-1, 3)
        level = _level(coarse, element_stiffness(modulus_mpa, poisson, coarse.step), held)
        if (~level.free).sum() == 0:
            break
        hierarchy.append(level)
        current = coarse
    h = _Hierarchy(hierarchy)

    b = loads[top.used].ravel().copy()
    b[~top.free] = 0.0
    x = np.zeros_like(b)
    r = b.copy()
    norm_b = float(np.linalg.norm(b)) or 1.0

    def precondition(v):
        return _v_cycle(h, 0, v) if len(hierarchy) > 1 else top.diag_inv * v

    z = precondition(r)
    p = z.copy()
    rz = float(r @ z)
    converged = False
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        ap = top.apply(p)
        curvature = float(p @ ap)
        if curvature <= 0.0 or rz <= 0.0:
            # A preconditioner that lost definiteness: carry on with plain Jacobi.
            hierarchy = hierarchy[:1]
            z = top.diag_inv * r
            p = z.copy()
            rz = float(r @ z)
            ap = top.apply(p)
            curvature = float(p @ ap)
        alpha = rz / curvature
        x += alpha * p
        r -= alpha * ap
        if float(np.linalg.norm(r)) <= tolerance * norm_b:
            converged = True
            break
        z = precondition(r)
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new

    b0 = _strain_matrix(np.zeros(3), solid.step)
    strain = x[top.edof] @ b0.T  # (E, 6)
    stress = strain @ _elasticity(modulus_mpa, poisson).T
    tensor = np.empty((len(stress), 3, 3))
    tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2] = stress[:, 0], stress[:, 1], stress[:, 2]
    tensor[:, 0, 1] = tensor[:, 1, 0] = stress[:, 3]
    tensor[:, 1, 2] = tensor[:, 2, 1] = stress[:, 4]
    tensor[:, 0, 2] = tensor[:, 2, 0] = stress[:, 5]
    principal = np.linalg.eigvalsh(tensor)
    points = solid.node_points()[top.used]
    return Result(solid, solid.centres(), stress, principal, x.reshape(-1, 3), points, iterations, converged)
