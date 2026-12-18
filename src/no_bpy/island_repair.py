from collections import defaultdict, namedtuple

import numpy

from .engine_run import (
    FLOAT,
    INTEGER,
    packed_reader,
    poll_run,
    start_packed,
)
from .mesh import MeshArrays, face_starts, faces_by_edge, fan_areas

FinishedUVs = namedtuple("FinishedUVs", "faces corners uvs")


def engine_output_arrays(mesh, corner_uvs, ranges):
    return [
        numpy.asarray(
            [len(mesh.positions), len(mesh.totals), len(ranges)], dtype=INTEGER
        ),
        numpy.asarray(mesh.positions, dtype=FLOAT),
        numpy.asarray(mesh.totals, dtype=INTEGER),
        numpy.asarray(mesh.corners, dtype=INTEGER),
        numpy.asarray(corner_uvs, dtype=FLOAT).reshape(-1),
        numpy.asarray(ranges, dtype=INTEGER).reshape(-1),
    ]


def finish_uvs(command, workdir, mesh, corner_uvs, ranges, *, operation="finish"):
    def read(data):
        take = packed_reader(data)
        (count,) = take(INTEGER, 1).tolist()
        changed_faces = take(INTEGER, count)
        changed_corners = take(INTEGER, count)
        return FinishedUVs(
            changed_faces, changed_corners, take(FLOAT, 2 * count).reshape(-1, 2)
        )

    arrays = engine_output_arrays(mesh, corner_uvs, ranges)
    return poll_run(start_packed(command, workdir, operation, arrays, read), None)


def grid_distances(neighbors, start):
    distances = numpy.full(len(neighbors), -1, dtype=numpy.int64)
    distances[start] = 0
    queue = [start]
    for vertex in queue:
        for other in neighbors[vertex]:
            if distances[other] == -1:
                distances[other] = distances[vertex] + 1
                queue.append(other)
    return distances


def uv_vertices(mesh, uvs):
    vertices = {}
    corners = []
    for vertex, (u, v) in zip(mesh.corners, uvs, strict=True):
        corners.append(vertices.setdefault((vertex, u, v), len(corners)))
    return numpy.asarray(corners, dtype=numpy.int64)


def quadrify_grid(mesh, uvs, vertices):
    _, representatives, corners = numpy.unique(
        vertices, return_index=True, return_inverse=True
    )
    quads = corners.reshape(-1, 4)
    neighbors = [set() for _ in representatives]
    for quad in quads.tolist():
        if len(set(quad)) != 4:
            return None
        for index, vertex in enumerate(quad):
            other = quad[index - 1]
            neighbors[vertex].add(other)
            neighbors[other].add(vertex)
    ends = [index for index, adjacent in enumerate(neighbors) if len(adjacent) == 2]
    if len(ends) != 4:
        return None
    origin = grid_distances(neighbors, ends[0])
    across, up, _ = sorted(ends[1:], key=origin.__getitem__)
    width, height = origin[across], origin[up]
    if (
        width <= 0
        or width * height != len(quads)
        or (width + 1) * (height + 1) != len(representatives)
    ):
        return None
    columns, remainder = numpy.divmod(
        origin - grid_distances(neighbors, across) + width, 2
    )
    rows = origin - columns
    if (
        remainder.any()
        or columns.min() < 0
        or columns.max() > width
        or rows.min() < 0
        or rows.max() > height
    ):
        return None
    if len(numpy.unique(rows * (width + 1) + columns)) != len(representatives):
        return None
    cells = rows[quads].min(axis=1) * width + columns[quads].min(axis=1)
    if len(numpy.unique(cells)) != len(quads):
        return None
    first, second = numpy.array(
        [(a, b) for a, adjacent in enumerate(neighbors) for b in adjacent if a < b]
    ).T
    if numpy.any(
        abs(columns[first] - columns[second]) + abs(rows[first] - rows[second]) != 1
    ):
        return None
    points = mesh.positions[mesh.corners[representatives]]
    lengths = numpy.linalg.norm(points[first] - points[second], axis=1)
    if not lengths.all():
        return None
    coordinates = []
    for axis, count in ((columns, height + 1), (rows, width + 1)):
        along = axis[first] != axis[second]
        steps = numpy.maximum(axis[first], axis[second])[along]
        offsets = numpy.bincount(steps, weights=lengths[along] / count).cumsum()
        coordinates.append(offsets[axis[corners]])
    result = numpy.column_stack(coordinates)
    orientation = set()
    for before, after in zip(
        uvs.reshape(-1, 4, 2), result.reshape(-1, 4, 2), strict=True
    ):
        orientation.update(
            numpy.sign(numpy.multiply(fan_areas(before), fan_areas(after)))
        )
    if len(orientation) != 1 or 0 in orientation:
        return None
    if -1 in orientation:
        result[:, 0] *= -1
    return result


def largest_rectangle(cells):
    rows = defaultdict(list)
    for x, y in cells:
        rows[y].append(x)
    columns = {}
    best = 0
    for top, row in sorted(rows.items()):
        stack = []
        row.sort()
        for index, x in enumerate(row):
            previous, height = columns.get(x, (top, 0))
            height = height + 1 if previous == top - 1 else 1
            columns[x] = top, height
            bars = [(x, height)]
            if index + 1 == len(row) or row[index + 1] != x + 1:
                bars.append((x + 1, 0))
            for right, current in bars:
                left = right
                while stack and stack[-1][1] >= current:
                    left, count = stack.pop()
                    area = (right - left) * count
                    if area > best:
                        best = area
                        bounds = left, right, top + 1 - count, top
                if current:
                    stack.append((left, current))
    left, right, bottom, top = bounds
    return {
        position: cell
        for position, cell in cells.items()
        if left <= position[0] < right and bottom <= position[1] <= top
    }


def largest_quad_section(mesh, vertices):
    quads = {}
    edges = {}
    for start in face_starts(mesh.totals)[mesh.totals == 4].tolist():
        quad = vertices[start : start + 4].tolist()
        if len(set(quad)) != 4:
            continue
        quads[start] = quad
        for side, vertex in enumerate(quad):
            edges[vertex, quad[(side + 1) % 4]] = start, side
    directions = ((0, -1), (1, 0), (0, 1), (-1, 0))
    visited = set()
    largest = {}
    for seed in quads:
        if seed in visited:
            continue
        cells = {(0, 0): (seed, 0)}
        queue = [(0, 0)]
        visited.add(seed)
        for x, y in queue:
            start, rotation = cells[x, y]
            quad = quads[start]
            for side, vertex in enumerate(quad):
                across = edges.get((quad[(side + 1) % 4], vertex))
                if across is None or across[0] in visited:
                    continue
                direction = (side + rotation) % 4
                horizontal, vertical = directions[direction]
                position = x + horizontal, y + vertical
                if position in cells:
                    continue
                visited.add(across[0])
                cells[position] = across[0], (direction + 2 - across[1]) % 4
                queue.append(position)
        if len(cells) > max(1, len(largest)):
            section = largest_rectangle(cells)
            if len(section) > len(largest):
                largest = section
    return largest


def triangle_areas(uvs, triangles):
    first, second, third = uvs[triangles.T]
    horizontal, vertical = (second - first).T
    return horizontal * (third - first)[:, 1] - vertical * (third - first)[:, 0]


def crosses_boundary(positions, triangles):
    def side(first, second, point):
        x, y = positions[first]
        return (positions[second, 0] - x) * (positions[point, 1] - y) - (
            positions[second, 1] - y
        ) * (positions[point, 0] - x)

    edges = []
    for (first, second), faces in faces_by_edge(triangles.tolist()).items():
        if len(faces) == 1:
            left, right = sorted((positions[first, 0], positions[second, 0]))
            low, high = sorted((positions[first, 1], positions[second, 1]))
            edges.append((left, right, low, high, first, second))
    active = []
    for left, right, low, high, first, second in sorted(edges):
        active = [edge for edge in active if edge[0] >= left]
        for _, bottom, top, start, end in active:
            if (
                bottom > high
                or top < low
                or first in (start, end)
                or second in (start, end)
            ):
                continue
            if (
                side(first, second, start) * side(first, second, end) <= 0
                and side(start, end, first) * side(start, end, second) <= 0
            ):
                return True
        active.append((right, low, high, first, second))
    return False


def quadrify_island(mesh, uvs, triangles):
    vertices = uv_vertices(mesh, uvs)
    if numpy.all(mesh.totals == 4):
        full = quadrify_grid(mesh, uvs, vertices)
        if full is not None:
            return full
    section = largest_quad_section(mesh, vertices)
    if not section:
        return None
    areas = triangle_areas(uvs, triangles)
    if numpy.any(areas * areas[0] <= 0):
        return None
    if len(section) == len(mesh.totals):
        slots = {}
        locations = {}
        repaired = vertices.copy()
        for (x, y), (start, rotation) in section.items():
            for side in range(4):
                corner = start + side
                offset = (side + rotation) % 4
                position = x + (offset in (1, 2)), y + (offset >= 2)
                previous = slots.setdefault(position, corner)
                if (
                    mesh.corners[previous] != mesh.corners[corner]
                    or locations.setdefault(vertices[corner], position) != position
                ):
                    return None
                repaired[corner] = previous
        return quadrify_grid(mesh, uvs, repaired)

    indices = numpy.array(
        [start + side for start, _ in section.values() for side in range(4)]
    )
    part = MeshArrays(
        mesh.positions, mesh.corners[indices], numpy.full(len(section), 4)
    )
    targets, local = numpy.unique(vertices[indices], return_inverse=True)
    grid = quadrify_grid(part, uvs[indices], vertices[indices])
    if grid is None:
        return None
    points = uvs[:, 0] + 1j * uvs[:, 1]
    desired = numpy.empty(len(targets), dtype=complex)
    desired[local] = grid[:, 0] + 1j * grid[:, 1]
    center = points[targets].mean()
    source = points[targets] - center
    norm = numpy.vdot(source, source)
    dot = numpy.vdot(source, desired - desired.mean())
    if not norm or not dot:
        return None
    aligned = (points - center) * (dot / norm) + desired.mean()
    shift = numpy.zeros_like(points)
    shift[targets] = desired - aligned[targets]
    adjacent = defaultdict(set)
    for triangle in vertices[triangles].tolist():
        for index, vertex in enumerate(triangle):
            adjacent[vertex].update((triangle[index - 1], triangle[index - 2]))
    for vertex in targets:
        del adjacent[vertex]
    free = numpy.array(list(adjacent), dtype=numpy.int64)
    neighbors = numpy.array(
        [other for group in adjacent.values() for other in group], dtype=numpy.int64
    )
    counts = numpy.array([len(group) for group in adjacent.values()], dtype=numpy.int64)
    starts = face_starts(counts)
    for _ in range(64):
        offsets = numpy.add.reduceat(shift[neighbors], starts) / counts
        change = numpy.max(abs(offsets - shift[free]), initial=0)
        shift[free] = offsets
        if change <= abs(desired.mean()) * 1e-6:
            break
    result = (aligned + shift)[vertices]
    positions = numpy.column_stack((result.real, result.imag))
    if numpy.any(triangle_areas(positions, triangles) * areas <= 0) or crosses_boundary(
        positions, vertices[triangles]
    ):
        return None
    return positions
