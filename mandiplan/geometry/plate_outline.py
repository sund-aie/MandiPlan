"""A plate's outline seen square to its face, for drawing it at full size.

A plate model is a closed surface with its outer face along +z. Its bone face is flat
apart from shallow grooves, and its holes are plain bores there, so the edges where
the bone face stops are the plate's outline and its holes, exactly: the loops of edges
that belong to only one triangle of that face.
"""

from __future__ import annotations

import numpy as np

#: How square to -z a triangle must face to count as the bone face: its normal's z
#: below minus this. 0.1 takes in the grooves and the rounding of the edge right out
#: to the side walls, so the loops reach the plate's full width and length.
FACING = 0.1


def _area(loop: np.ndarray) -> float:
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def outline_loops(points, triangles, facing: float = FACING) -> list[np.ndarray]:
    """The plate's outline and holes as closed loops of ``(x, y)``, mm, the outline
    first and then the rest largest first. Empty if the face cannot be found."""
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if not len(points) or not len(triangles):
        return []
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    keep = (lengths > 1e-12) & (normals[:, 2] < -facing * np.maximum(lengths, 1e-12))
    face = triangles[keep]
    if not len(face):
        return []
    edges = np.concatenate([face[:, [0, 1]], face[:, [1, 2]], face[:, [2, 0]]])
    ordered = np.sort(edges, axis=1)
    unique, counts = np.unique(ordered, axis=0, return_counts=True)
    single = {tuple(e) for e in unique[counts == 1]}
    # The boundary's edges, the way round the face's own triangles run them.
    following: dict[int, int] = {}
    for start, end in edges:
        if (min(start, end), max(start, end)) in single:
            following.setdefault(int(start), int(end))
    loops = []
    seen: set[int] = set()
    for begin in list(following):
        if begin in seen:
            continue
        loop = [begin]
        seen.add(begin)
        at = following.get(begin)
        while at is not None and at != begin and at not in seen:
            loop.append(at)
            seen.add(at)
            at = following.get(at)
        if at == begin and len(loop) >= 3:
            loops.append(points[loop][:, :2].copy())
    loops.sort(key=lambda loop: -abs(_area(loop)))
    return loops
