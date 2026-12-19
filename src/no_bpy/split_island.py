from collections import defaultdict
from itertools import pairwise

import numpy

from .island_repair import crosses_boundary, triangle_areas, uv_vertices
from .mesh import (
    SEAM_TOLERANCE,
    corners_of_faces,
    face_starts,
    faces_by_edge,
    faces_from_arrays,
    islands_from_uvs,
    sorted_pair,
)


def cut_paths(mesh, vertices, uvs):
    edges = faces_by_edge(faces_from_arrays(vertices, mesh.totals))
    adjacent = defaultdict(list)
    boundary = defaultdict(list)
    first_vertices, second_vertices = numpy.array(list(edges), dtype=numpy.int64).T
    delta = uvs[second_vertices] - uvs[first_vertices]
    model = (
        mesh.positions[mesh.corners[second_vertices]]
        - mesh.positions[mesh.corners[first_vertices]]
    )
    lengths = numpy.linalg.norm(delta, axis=1)
    distances = numpy.linalg.norm(model, axis=1)
    if not lengths.all() or not distances.all():
        return
    uv_directions = delta / lengths[:, None]
    directions = numpy.column_stack(
        (numpy.sqrt(2) * uv_directions, model / distances[:, None])
    )
    edge_indices = {}
    for index, ((first, second), faces) in enumerate(edges.items()):
        if len(faces) > 2 or first == second:
            return
        edge_indices[first, second] = edge_indices[second, first] = index
        neighbors = boundary if len(faces) == 1 else adjacent
        neighbors[first].append(second)
        neighbors[second].append(first)

    def direction(start, end):
        vector = directions[edge_indices[start, end]]
        return vector if start < end else -vector

    if any(len(neighbors) != 2 for neighbors in boundary.values()):
        return
    loops = {}
    offsets = {}
    turns = {}
    perimeters = {}
    for start in boundary:
        if start in loops:
            continue
        at = start
        previous = boundary[start][0]
        perimeter = 0
        while at not in loops:
            loops[at] = start
            offsets[at] = perimeter
            first, second = boundary[at]
            following = second if first == previous else first
            turns[at] = (
                1 - direction(previous, at)[:2] @ direction(at, following)[:2] / 2
            )
            perimeter += lengths[edge_indices[at, following]]
            previous, at = at, following
        perimeters[start] = perimeter
    seen = set()
    for start in boundary:
        for first in adjacent[start]:
            path = [start, first]
            visited = set(path)
            length = lengths[edge_indices[start, first]]
            bend = 0
            while path[-1] not in boundary:
                at = path[-1]
                incoming = direction(path[-2], at)
                alignment = 0
                for other in adjacent[at]:
                    if other in visited:
                        continue
                    score = incoming @ direction(at, other) / 3
                    if score > alignment:
                        alignment = score
                        following = other
                if not alignment:
                    break
                path.append(following)
                visited.add(following)
                length += lengths[edge_indices[at, following]]
                bend += 1 - alignment
            end = path[-1]
            if end not in boundary or tuple(reversed(path)) in seen:
                continue
            if loops[start] == loops[end]:
                arc = abs(offsets[start] - offsets[end])
                if min(arc, perimeters[loops[start]] - arc) <= length:
                    continue
            seen.add(tuple(path))
            yield path, length * (1 + bend) / (1 + 0.25 * max(turns[start], turns[end]))


SMALLER_PIECE_SCALE = 0.9


class IslandCuts:
    def __init__(self, mesh, uvs, triangles):
        self.mesh = mesh
        self.uvs = uvs
        self.triangles = triangles
        self.vertices = uv_vertices(mesh, uvs)
        self.paths = []
        costs = []
        self.current = None
        for path, cost in cut_paths(mesh, self.vertices, uvs):
            self.paths.append(path)
            costs.append(cost)
        if not self.paths:
            return
        self.costs = numpy.array(costs)
        self.starts = numpy.cumsum([0] + [len(path) - 1 for path in self.paths[:-1]])
        self.origins = uvs[[vertex for path in self.paths for vertex in path[:-1]]]
        self.deltas = (
            uvs[[vertex for path in self.paths for vertex in path[1:]]] - self.origins
        )
        self.squared = (self.deltas**2).sum(axis=1)

    def preview(self, cursor):
        if not self.paths:
            return None
        offset = cursor - self.origins
        fraction = numpy.clip((offset * self.deltas).sum(axis=1) / self.squared, 0, 1)
        distance = numpy.linalg.norm(offset - fraction[:, None] * self.deltas, axis=1)
        nearest = numpy.minimum.reduceat(distance, self.starts)
        if self.current is not None:
            nearest[self.current] *= 0.85
        self.current = numpy.argmin(nearest + 0.25 * self.costs)
        return self.uvs[self.paths[self.current]]

    def split(self):
        path = self.paths[self.current]
        triangles = self.vertices[self.triangles].tolist()
        edges = faces_by_edge(triangles)
        seam = {sorted_pair(first, second) for first, second in pairwise(path)}
        face = edges[sorted_pair(*path[:2])][0]
        result = self.uvs.copy()
        for index, vertex in enumerate(path):
            fan = [face]
            visited = {face}
            corners = set()
            origin = self.uvs[vertex]
            tangent = (
                self.uvs[path[min(index + 1, len(path) - 1)]]
                - self.uvs[path[max(index - 1, 0)]]
            )
            normal = numpy.array([-tangent[1], tangent[0]])
            if not normal.any():
                return None
            normal /= numpy.linalg.norm(normal)
            height = numpy.inf
            inward = 0
            for triangle in fan:
                face_vertices = triangles[triangle]
                position = face_vertices.index(vertex)
                corners.add(self.triangles[triangle, position])
                first, second = face_vertices[position - 1], face_vertices[position - 2]
                delta = self.uvs[first] - origin
                opposite = self.uvs[second] - self.uvs[first]
                length = numpy.linalg.norm(opposite)
                if not length:
                    return None
                height = min(
                    height,
                    abs(delta[0] * opposite[1] - delta[1] * opposite[0]) / length,
                )
                inward += (2 * delta + opposite) @ normal
                for other in (first, second):
                    edge = sorted_pair(vertex, other)
                    if edge in seam:
                        continue
                    for neighbor in edges[edge]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            fan.append(neighbor)
            moved = origin + normal * numpy.sign(inward) * height * 0.05
            if numpy.max(abs(moved - origin)) <= SEAM_TOLERANCE:
                return None
            result[list(corners)] = moved
            if index + 1 < len(path):
                following = visited.intersection(
                    edges[sorted_pair(vertex, path[index + 1])]
                )
                if len(following) != 1:
                    return None
                face = following.pop()
        pieces = islands_from_uvs(self.mesh.corners, self.mesh.totals, result)
        if len(pieces) == 2:
            in_first = numpy.zeros(len(result), dtype=bool)
            in_first[
                corners_of_faces(
                    face_starts(self.mesh.totals), self.mesh.totals, pieces[0]
                )
            ] = True
            areas = numpy.abs(triangle_areas(result, self.triangles))
            first_triangles = in_first[self.triangles[:, 0]]
            if areas[first_triangles].sum() > areas[~first_triangles].sum():
                in_first = ~in_first
                first_triangles = ~first_triangles
            weights = areas[first_triangles]
            centers = result[self.triangles[first_triangles]].mean(axis=1)
            center = weights @ centers / weights.sum()
            result[in_first] = center + SMALLER_PIECE_SCALE * (
                result[in_first] - center
            )
        if numpy.any(
            triangle_areas(result, self.triangles)
            * triangle_areas(self.uvs, self.triangles)
            <= 0
        ):
            return None
        if crosses_boundary(result, uv_vertices(self.mesh, result)[self.triangles]):
            return None
        return result
