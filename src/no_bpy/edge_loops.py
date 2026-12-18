import heapq
import itertools
import math
from array import array
from collections import namedtuple
from functools import cached_property

import numpy

from .mesh import (
    corners_of_faces,
    face_starts,
    find_root,
    next_corners_in_face,
    undirected_edge_keys,
)

SliceCorners = namedtuple("SliceCorners", "offsets vertices edges")
Strip = namedtuple("Strip", "faces crossed_edges")
Slice = namedtuple("Slice", "strip plane_distances length")
Connection = namedtuple("Connection", "path starts_on_border ends_on_border")


def _unit(vector):
    length = numpy.linalg.norm(vector)
    return vector / length if length > 0 else vector


def _unit_rows(vectors):
    lengths = numpy.linalg.norm(vectors, axis=1, keepdims=True)
    return numpy.divide(
        vectors, lengths, out=numpy.zeros_like(vectors), where=lengths > 0
    )


def _faces_of_edges(edge_of_corner, face_of_corner, face_counts):
    by_edge = numpy.argsort(edge_of_corner, kind="stable")
    group_starts = face_starts(face_counts)
    first_faces = face_of_corner[by_edge[group_starts]]
    second_faces = numpy.where(
        face_counts > 1,
        face_of_corner[by_edge[numpy.minimum(group_starts + 1, len(by_edge) - 1)]],
        -1,
    )
    return first_faces, second_faces


class PlaneDistances(dict):
    def __init__(self, positions, origin_vertex, direction):
        super().__init__({origin_vertex: 0.0})
        self.positions = positions
        self.origin = positions[3 * origin_vertex : 3 * origin_vertex + 3]
        self.direction = direction

    def __missing__(self, vertex):
        start = 3 * vertex
        point = self.positions
        origin, direction = self.origin, self.direction
        distance = self[vertex] = (
            (point[start] - origin[0]) * direction[0]
            + (point[start + 1] - origin[1]) * direction[1]
            + (point[start + 2] - origin[2]) * direction[2]
        )
        return distance


SLICE_START_CELLS_PER_REGION = 300


def _index_buffer(indices):
    return array("q", numpy.asarray(indices, dtype=numpy.int64).tobytes())


class EdgeLoops:
    def __init__(self, positions, corners, totals):
        self.native = None
        positions = numpy.asarray(positions, dtype=numpy.float64)
        corners = numpy.asarray(corners, dtype=numpy.int64)
        totals = numpy.asarray(totals, dtype=numpy.int64)
        vertex_count = len(positions)
        heads = corners[next_corners_in_face(totals)]
        face_of_corner = numpy.repeat(numpy.arange(len(totals)), totals)
        self.positions = positions
        self.corners = corners
        self.totals = totals
        self.face_of_corner = face_of_corner

        keys, edge_of_corner, face_counts = numpy.unique(
            undirected_edge_keys(corners, heads),
            return_inverse=True,
            return_counts=True,
        )
        edges = numpy.stack([keys >> 32, keys & 0xFFFFFFFF], axis=1)
        first_faces, second_faces = _faces_of_edges(
            edge_of_corner, face_of_corner, face_counts
        )

        edge_count = len(edges)
        sources = numpy.concatenate([edges[:, 0], edges[:, 1]])
        targets = numpy.concatenate([edges[:, 1], edges[:, 0]])
        order = numpy.argsort(sources, kind="stable")
        sources, targets = sources[order], targets[order]
        entry_edges = numpy.concatenate([numpy.arange(edge_count)] * 2)[order]
        self._entry_edges = _index_buffer(entry_edges)
        self._edge_keys = keys
        self._forward_entries = numpy.flatnonzero(order < edge_count)

        face_normals = numpy.zeros((len(totals), 3))
        numpy.add.at(
            face_normals,
            face_of_corner,
            numpy.cross(positions[corners], positions[heads]),
        )
        # the summed corner cross products of a planar polygon are twice its area
        self.face_areas = numpy.linalg.norm(face_normals, axis=1) / 2
        vertex_normals = numpy.zeros((vertex_count, 3))
        numpy.add.at(vertex_normals, corners, face_normals[face_of_corner])
        self.vertex_normals = _unit_rows(vertex_normals)

        boundary = numpy.zeros(vertex_count, dtype=bool)
        boundary[edges[face_counts != 2].ravel()] = True
        self.boundary = boundary
        not_quad = numpy.bincount(
            corners[totals[face_of_corner] != 4], minlength=vertex_count
        )
        valence = numpy.bincount(sources, minlength=vertex_count)

        starts = numpy.append(face_starts(valence), len(sources))
        self._start = _index_buffer(starts)
        self._target = _index_buffer(targets)
        regular = (valence == 4) & ~boundary & (not_quad == 0)
        incoming = numpy.flatnonzero(regular[targets])
        opposite = numpy.full(len(targets), -1, dtype=numpy.int64)
        for offset in range(4):
            if not len(incoming):
                break
            candidate = starts[targets[incoming]] + offset
            arriving = entry_edges[incoming]
            leaving = entry_edges[candidate]
            across = (
                (first_faces[leaving] != first_faces[arriving])
                & (first_faces[leaving] != second_faces[arriving])
                & (second_faces[leaving] != first_faces[arriving])
                & (second_faces[leaving] != second_faces[arriving])
            )
            opposite[incoming[across]] = candidate[across]
            incoming = incoming[~across]
        if len(incoming):
            raise ValueError(f"vertex {targets[incoming[0]]} has no opposite edge")
        self._opposite = _index_buffer(opposite)

    def _entry(self, tail, head):
        for entry in range(self._start[tail], self._start[tail + 1]):
            if self._target[entry] == head:
                return entry
        raise ValueError(f"no edge between vertices {tail} and {head}")

    @cached_property
    def path_positions(self):
        return self.positions.tolist()

    def connect_path(self, region, path, goal, seams, sides):
        start = path[-1]
        used = set(path)
        if start == goal or (goal in used and goal != path[0]):
            return None
        if tuple(sorted((start, goal))) in seams:
            return None
        side = next((sides[v] for v in path if sides[v]), sides[goal])
        if side * sides[goal] < 0:
            return None
        seam_vertices = {vertex for edge in seams for vertex in edge}

        def on_border(vertex):
            return not region.interior[vertex] or vertex in seam_vertices

        points = self.path_positions
        destination = points[goal]
        queue = [(0, 0, start, -1)]
        best = {}
        previous = {}
        while queue:
            _, cost, vertex, entry = heapq.heappop(queue)
            if entry >= 0 and cost > best[entry]:
                continue
            if vertex == goal:
                segment = []
                while entry >= 0:
                    segment.append(vertex)
                    vertex, entry = previous[entry]
                return Connection(
                    path + segment[::-1], on_border(path[0]), on_border(goal)
                )
            incoming = previous[entry][0] if entry >= 0 else None
            if incoming is None and len(path) > 1:
                incoming = path[-2]
            point = points[vertex]
            approach = math.dist(point, points[incoming]) if incoming is not None else 0
            for step in range(self._start[vertex], self._start[vertex + 1]):
                other = self._target[step]
                if other == incoming or (
                    other != goal
                    and (other in used or on_border(other) or sides[other] != side)
                ):
                    continue
                if not region.interior[vertex] and not region.interior[other]:
                    key = self._edge_keys[self._entry_edges[step]]
                    keys = region.sorted_pair_edge_keys
                    index = numpy.searchsorted(keys, key)
                    if index == len(keys) or keys[index] != key:
                        continue
                end = points[other]
                distance = math.dist(point, end)
                candidate = cost + distance
                lowest = best.get(step, math.inf)
                if candidate >= lowest:
                    continue
                if approach and distance:
                    # the cosine rule gives the turn penalty from the three lengths
                    chord = math.dist(points[incoming], end)
                    candidate += ((approach + distance) ** 2 - chord**2) / (
                        2 * max(approach, distance)
                    )
                if candidate >= lowest:
                    continue
                best[step] = candidate
                previous[step] = vertex, entry
                estimate = candidate + math.dist(end, destination)
                heapq.heappush(queue, (estimate, candidate, other, step))
        return None

    def _quad_walk(self, allowed, tail, entry, walked):
        head = self._target[entry]
        walked.add(self._entry_edges[entry])
        vertices = [tail, head]
        visited = {tail, head}
        while (entry := self._opposite[entry]) >= 0:
            vertex = self._target[entry]
            if vertex == tail:
                walked.add(self._entry_edges[entry])
                return vertices, True
            stop = (
                vertex in visited
                or not allowed[vertex]
                or self._entry_edges[entry] in walked
            )
            if stop:
                return vertices, False
            visited.add(vertex)
            walked.add(self._entry_edges[entry])
            vertices.append(vertex)
        return vertices, False

    def quad_loops(self, region, allowed):
        tails, heads = region.vertices[region.edges].T
        edges = numpy.searchsorted(self._edge_keys, undirected_edge_keys(tails, heads))
        entries = self._forward_entries[edges]
        if self.native is not None:
            return self.native.quad_loops(self, tails, entries, allowed)
        walked = set()
        loops = []
        for tail, edge, entry in zip(tails.tolist(), edges.tolist(), entries.tolist()):
            if edge in walked or not allowed[tail] or not allowed[self._target[entry]]:
                continue
            vertices, closed = self._quad_walk(allowed, tail, entry, walked)
            if closed:
                loops.append(vertices)
        return loops

    def sliced_loops(self, region):
        tails, heads = region.vertices[region.edges].T
        cell_size = math.sqrt(
            self.face_areas[region.faces].sum() / SLICE_START_CELLS_PER_REGION
        )
        cells = numpy.floor(
            (region.positions - region.positions.min(axis=0)) / cell_size
        ).astype(numpy.int64)
        cell_of_vertex = dict(zip(region.vertices.tolist(), map(tuple, cells.tolist())))
        covered_cells = set()
        covered = numpy.zeros(len(region.edges), dtype=bool)
        loops = []
        for index, (tail, head) in enumerate(zip(tails.tolist(), heads.tolist())):
            skipped = (
                covered[index]
                or cell_of_vertex[tail] in covered_cells
                or not (region.interior[tail] and region.interior[head])
            )
            if skipped:
                continue
            loop = self.find_loop(region, tail, head)
            covered[region.edges_near(loop or [tail, head])] = True
            if loop is not None:
                loops.append(loop)
                covered_cells.update(cell_of_vertex[vertex] for vertex in loop)
                continue
            x, y, z = cell_of_vertex[tail]
            covered_cells.update(
                itertools.product(
                    range(x - 1, x + 2), range(y - 1, y + 2), range(z - 1, z + 2)
                )
            )
        return loops

    def quad_loop(self, allowed, tail, head):
        if not (allowed[tail] and allowed[head]):
            return None
        vertices, closed = self._quad_walk(
            allowed, tail, self._entry(tail, head), set()
        )
        return vertices if closed else None

    def find_loop(self, region, tail, head):
        if not (region.interior[tail] and region.interior[head]):
            return None
        quad_loop = self.quad_loop(region.interior, tail, head)
        if quad_loop is not None or region.mostly_quads:
            return quad_loop
        surface_normal = _unit(self.vertex_normals[tail] + self.vertex_normals[head])
        across = _unit(
            numpy.cross(self.positions[head] - self.positions[tail], surface_normal)
        )
        return region.sliced_loop(
            tail, across, numpy.cross(surface_normal, across), native=self.native
        )


FaceTree = namedtuple("FaceTree", "order position end child_of_pair")


def _breadth_first_levels(root, neighbor_starts, neighbors, reached, parent_entry):
    frontier = numpy.array([root])
    reached[root] = True
    levels = [frontier]
    while True:
        counts = neighbor_starts[frontier + 1] - neighbor_starts[frontier]
        entries = numpy.repeat(
            neighbor_starts[frontier] - face_starts(counts), counts
        ) + numpy.arange(counts.sum())
        entries = entries[~reached[neighbors[entries]]]
        frontier, first = numpy.unique(neighbors[entries], return_index=True)
        if len(frontier) == 0:
            return levels
        reached[frontier] = True
        parent_entry[frontier] = entries[first]
        levels.append(frontier)


def _face_tree(face_count, face_pairs):
    sources = numpy.concatenate([face_pairs[:, 0], face_pairs[:, 1]])
    by_source = numpy.argsort(sources, kind="stable")
    entry_sources = sources[by_source]
    neighbor_starts = numpy.searchsorted(entry_sources, numpy.arange(face_count + 1))
    neighbors = numpy.concatenate([face_pairs[:, 1], face_pairs[:, 0]])[by_source]
    reached = numpy.zeros(face_count, dtype=bool)
    parent_entry = numpy.full(face_count, -1, dtype=numpy.int64)
    position = numpy.zeros(face_count, dtype=numpy.int64)
    size = numpy.ones(face_count, dtype=numpy.int64)
    placed = 0
    for root in range(face_count):
        if reached[root]:
            continue
        levels = _breadth_first_levels(
            root, neighbor_starts, neighbors, reached, parent_entry
        )
        for level in reversed(levels[1:]):
            numpy.add.at(size, entry_sources[parent_entry[level]], size[level])
        position[root] = placed
        placed += size[root]
        for level in levels[1:]:
            parents = entry_sources[parent_entry[level]]
            by_parent = numpy.argsort(parents, kind="stable")
            children, parents = level[by_parent], parents[by_parent]
            sizes_before = numpy.cumsum(size[children]) - size[children]
            first_sibling = numpy.maximum.accumulate(
                numpy.where(
                    numpy.diff(parents, prepend=-1) != 0,
                    numpy.arange(len(children)),
                    0,
                )
            )
            position[children] = (
                position[parents] + 1 + sizes_before - sizes_before[first_sibling]
            )
    order = numpy.empty(face_count, dtype=numpy.int64)
    order[position] = numpy.arange(face_count)
    child_of_pair = numpy.full(len(face_pairs), -1, dtype=numpy.int64)
    children = numpy.flatnonzero(parent_entry >= 0)
    child_of_pair[by_source[parent_entry[children]] % len(face_pairs)] = children
    return FaceTree(order, position, position + size, child_of_pair)


class FaceTreeRegion:
    def __init__(self, edge_loops, in_region, face_pairs):
        self.faces = numpy.flatnonzero(in_region)
        in_region_corners = in_region[edge_loops.face_of_corner]
        self.vertices, self.corners = numpy.unique(
            edge_loops.corners[in_region_corners], return_inverse=True
        )
        outside = numpy.bincount(
            edge_loops.corners[~in_region_corners],
            minlength=len(edge_loops.boundary),
        )
        interior = (outside == 0) & ~edge_loops.boundary
        self.interior = interior.tolist()
        self.local_interior = interior[self.vertices]
        self.face_sizes = edge_loops.totals[self.faces]
        self.corner_faces = numpy.repeat(numpy.arange(len(self.faces)), self.face_sizes)

        inside = in_region[face_pairs.first] & in_region[face_pairs.second]
        local_faces = numpy.empty(len(in_region), dtype=numpy.int64)
        local_faces[self.faces] = numpy.arange(len(self.faces))
        self.local_face_pairs = numpy.stack(
            [
                local_faces[face_pairs.first[inside]],
                local_faces[face_pairs.second[inside]],
            ],
            axis=1,
        )
        pair_edge_keys = undirected_edge_keys(
            face_pairs.edges[inside, 0], face_pairs.edges[inside, 1]
        )
        self.pairs_by_edge_key = numpy.argsort(pair_edge_keys)
        self.sorted_pair_edge_keys = pair_edge_keys[self.pairs_by_edge_key]
        build_tree = (
            _face_tree if edge_loops.native is None else edge_loops.native.face_tree
        )
        self.tree = build_tree(len(self.faces), self.local_face_pairs)

        off_tree_pairs = numpy.flatnonzero(self.tree.child_of_pair < 0)
        pair_vertices = numpy.searchsorted(
            self.vertices, face_pairs.edges[inside][off_tree_pairs]
        )
        border_node = len(self.vertices)
        pair_nodes = numpy.where(
            self.local_interior[pair_vertices], pair_vertices, border_node
        )
        parent = list(range(border_node + 1))
        closes_edge_cycle = []
        for tail, head in pair_nodes.tolist():
            tail_root, head_root = find_root(parent, tail), find_root(parent, head)
            closes_edge_cycle.append(tail_root == head_root)
            parent[tail_root] = head_root
        self.pairs_closing_edge_cycles = off_tree_pairs[
            numpy.array(closes_edge_cycle, dtype=bool)
        ]


COARSE_TILT_DEGREES = range(0, 180, 30)
FINE_TILT_DEGREES = 10


def slice_direction(across, along, tilt_degrees):
    tilt = math.radians(tilt_degrees)
    return across * math.cos(tilt) + along * math.sin(tilt)


def shortest_slice(trace):
    slices = {tilt: trace(tilt) for tilt in COARSE_TILT_DEGREES}
    coarse_best = min(slices, key=lambda tilt: slices[tilt].length)
    for tilt in (coarse_best - FINE_TILT_DEGREES, coarse_best + FINE_TILT_DEGREES):
        slices[tilt % 180] = trace(tilt % 180)
    return min(slices.values(), key=lambda result: result.length)


class LoopRegion(FaceTreeRegion):
    def __init__(self, edge_loops, in_region, face_pairs):
        super().__init__(edge_loops, in_region, face_pairs)
        self.positions = edge_loops.positions[self.vertices]

        totals = self.face_sizes
        corners = self.corners
        self.mostly_quads = bool((totals == 4).mean() > 0.5)
        self.face_corner_starts = face_starts(totals)
        next_corner_vertices = corners[next_corners_in_face(totals)]
        keys, corner_edges, face_counts = numpy.unique(
            undirected_edge_keys(corners, next_corner_vertices),
            return_inverse=True,
            return_counts=True,
        )
        self.edges = numpy.stack([keys >> 32, keys & 0xFFFFFFFF], axis=1)
        first_faces, second_faces = _faces_of_edges(
            corner_edges, self.corner_faces, face_counts
        )
        self.edge_first_faces = _index_buffer(first_faces)
        self.edge_second_faces = _index_buffer(
            numpy.where(face_counts == 2, second_faces, -1)
        )
        self.corner_edges = corner_edges
        self.next_corner_vertices = next_corner_vertices
        self.corners_by_vertex = numpy.argsort(corners, kind="stable")
        self.vertex_corner_counts = numpy.bincount(
            corners, minlength=len(self.vertices)
        )
        self.vertex_corner_starts = face_starts(self.vertex_corner_counts)

    def sliced_loop(self, tail, across, along, *, native):
        tail = int(numpy.searchsorted(self.vertices, tail))
        if native is not None:
            loop = native.sliced_loop(self, tail, across, along)
        else:
            best = shortest_slice(lambda tilt: self._slice(tail, across, along, tilt))
            if best.strip is None:
                return None
            loop = self._snapped_loop(tail, best.strip.faces, best.plane_distances)
        if loop is None:
            return None
        return self.vertices[loop].tolist()

    @cached_property
    def slice_positions(self):
        return array("d", self.positions.tobytes())

    def _slice(self, tail, across, along, tilt_degrees):
        direction = slice_direction(across, along, tilt_degrees).tolist()
        plane_distances = PlaneDistances(self.slice_positions, tail, direction)
        strip = self._strip(tail, plane_distances)
        if strip is None:
            return Slice(strip, plane_distances, math.inf)
        tails, heads = self.edges[strip.crossed_edges].T
        tail_distances = numpy.array(
            [plane_distances[vertex] for vertex in tails.tolist()]
        )
        head_distances = numpy.array(
            [plane_distances[vertex] for vertex in heads.tolist()]
        )
        share = tail_distances / (tail_distances - head_distances)
        crossings = self.positions[tails] + share[:, None] * (
            self.positions[heads] - self.positions[tails]
        )
        length = numpy.linalg.norm(
            crossings - numpy.roll(crossings, -1, axis=0), axis=1
        ).sum()
        return Slice(strip, plane_distances, float(length))

    @cached_property
    def slice_corners(self):
        offsets = numpy.append(self.face_corner_starts, len(self.corners))
        return SliceCorners(
            _index_buffer(offsets),
            _index_buffer(self.corners),
            _index_buffer(self.corner_edges),
        )

    def _crossed_edges(self, face, plane_distances):
        corners = self.slice_corners
        start, end = corners.offsets[face], corners.offsets[face + 1]
        above = [plane_distances[vertex] >= 0 for vertex in corners.vertices[start:end]]
        return [
            edge
            for tail_above, head_above, edge in zip(
                above, above[1:] + above[:1], corners.edges[start:end]
            )
            if tail_above != head_above
        ]

    def _strip(self, tail, plane_distances):
        start = self.vertex_corner_starts[tail]
        corners = self.corners_by_vertex[
            start : start + self.vertex_corner_counts[tail]
        ]
        for start_face in self.corner_faces[corners].tolist():
            crossed = self._crossed_edges(start_face, plane_distances)
            if len(crossed) == 2:
                break
        else:
            return None
        face, leaving = start_face, crossed[1]
        strip, strip_edges = [start_face], [leaving]
        offsets, vertices, edges = self.slice_corners
        while True:
            first, second = (
                self.edge_first_faces[leaving],
                self.edge_second_faces[leaving],
            )
            if second < 0:
                return None
            face = second if first == face else first
            if face == start_face:
                return Strip(strip, strip_edges)
            start = offsets[face]
            if offsets[face + 1] - start == 3:
                # the entering edge already has one vertex on each side of the plane
                if edges[start] == leaving:
                    corner = 1
                elif edges[start + 1] == leaving:
                    corner = 2
                else:
                    corner = 0
                following = (corner + 1) % 3
                above = plane_distances[vertices[start + corner]] >= 0
                if above == (plane_distances[vertices[start + following]] >= 0):
                    corner = following
                leaving = edges[start + corner]
            else:
                crossed = self._crossed_edges(face, plane_distances)
                if len(crossed) != 2:
                    return None
                leaving = crossed[1] if crossed[0] == leaving else crossed[0]
            strip.append(face)
            strip_edges.append(leaving)

    def _vertex_corners(self, vertices):
        return self.corners_by_vertex[
            corners_of_faces(
                self.vertex_corner_starts, self.vertex_corner_counts, vertices
            )
        ]

    def edges_near(self, loop):
        loop_corners = self._vertex_corners(numpy.searchsorted(self.vertices, loop))
        loop_faces = self.corner_faces[loop_corners]
        near_vertices = numpy.unique(
            self.corners[
                corners_of_faces(self.face_corner_starts, self.face_sizes, loop_faces)
            ]
        )
        near = numpy.zeros(len(self.vertices), dtype=bool)
        near[near_vertices] = True
        ring_corners = self._vertex_corners(near_vertices)
        return self.corner_edges[
            ring_corners[near[self.next_corner_vertices[ring_corners]]]
        ]

    def _snapped_loop(self, tail, strip, plane_distances):
        faces = numpy.array([*strip, strip[0]], dtype=numpy.int64)
        sizes = self.face_sizes[faces]
        node_starts = face_starts(sizes)
        node_positions = numpy.repeat(numpy.arange(len(faces)), sizes)
        node_vertices = self.corners[
            self.face_corner_starts[faces][node_positions]
            + numpy.arange(len(node_positions))
            - node_starts[node_positions]
        ]
        next_nodes = next_corners_in_face(sizes)
        next_vertices = node_vertices[next_nodes]
        offsets = self.positions[node_vertices] - self.positions[next_vertices]
        lengths = numpy.sqrt(
            offsets[:, 0] ** 2 + offsets[:, 1] ** 2 + offsets[:, 2] ** 2
        )
        distances = numpy.abs(
            [plane_distances[vertex] for vertex in node_vertices.tolist()]
        )
        allowed = self.local_interior
        forward_costs = numpy.where(
            allowed[next_vertices], lengths + distances[next_nodes], math.inf
        ).tolist()
        backward_costs = numpy.where(
            allowed[node_vertices], lengths + distances, math.inf
        ).tolist()

        node_keys = node_positions * len(self.vertices) + node_vertices
        by_key = numpy.argsort(node_keys)
        previous_keys = node_keys - len(self.vertices)
        found = numpy.minimum(
            numpy.searchsorted(node_keys[by_key], previous_keys), len(by_key) - 1
        )
        previous_nodes = numpy.where(
            node_keys[by_key][found] == previous_keys, by_key[found], -1
        ).tolist()

        node_count = len(node_vertices)
        best = [math.inf] * node_count
        came_from = [-1] * node_count
        start = int(numpy.flatnonzero(node_vertices[: sizes[0]] == tail)[0])
        best[start] = 0.0
        ring_starts = [*node_starts.tolist(), node_count]
        for position in range(len(faces)):
            ring = range(ring_starts[position], ring_starts[position + 1])
            for node in ring:
                source = previous_nodes[node]
                if source >= 0 and best[source] < math.inf:
                    best[node] = best[source]
                    came_from[node] = source
            steps = list(zip(ring, [*ring[1:], ring[0]]))
            # shortest paths with positive costs go one way round, so two laps each way cover them
            for node, ahead in steps + steps:
                cost = best[node] + forward_costs[node]
                if cost < best[ahead]:
                    best[ahead] = cost
                    came_from[ahead] = node
            for node, ahead in reversed(steps + steps):
                cost = best[ahead] + backward_costs[node]
                if cost < best[node]:
                    best[node] = cost
                    came_from[node] = ahead
        last_ring = node_vertices[ring_starts[-2] :]
        node = ring_starts[-2] + int(numpy.flatnonzero(last_ring == tail)[0])
        if best[node] == math.inf:
            return None
        vertices = node_vertices.tolist()
        loop = []
        while node >= 0:
            if not loop or loop[-1] != vertices[node]:
                loop.append(vertices[node])
            node = came_from[node]
        loop = loop[:0:-1]
        if len(loop) < 3 or len(set(loop)) != len(loop):
            return None
        return loop


def far_side_spans(region, loop):
    loop = numpy.asarray(loop, dtype=numpy.int64)
    tree = region.tree
    loop_pairs = region.pairs_by_edge_key[
        numpy.searchsorted(
            region.sorted_pair_edge_keys,
            undirected_edge_keys(loop, numpy.roll(loop, -1)),
        )
    ]
    children = tree.child_of_pair[loop_pairs]
    children = children[children >= 0]
    side_changes = numpy.sort(
        numpy.concatenate([tree.position[children], tree.end[children]])
    )
    # loops around a handle leave the region in one piece
    checked_pairs = numpy.concatenate([loop_pairs, region.pairs_closing_edge_cycles])
    on_far_side = (
        numpy.searchsorted(
            side_changes,
            tree.position[region.local_face_pairs[checked_pairs]],
            side="right",
        )
        % 2
    )
    sides_differ = on_far_side[:, 0] != on_far_side[:, 1]
    if (sides_differ != numpy.isin(checked_pairs, loop_pairs)).any():
        return None
    return side_changes.reshape(-1, 2)


def loop_side(region, loop):
    spans = far_side_spans(region, loop)
    if spans is None:
        return None
    far_side = numpy.concatenate(
        [region.tree.order[start:end] for start, end in spans.tolist()]
    )
    return region.faces[numpy.sort(far_side)]


def untouching_loops(loops, lengths):
    vertex_sets = [set(loop) for loop in loops]
    touching = [
        {
            other
            for other, other_vertices in enumerate(vertex_sets)
            if other != index and not vertices.isdisjoint(other_vertices)
        }
        for index, vertices in enumerate(vertex_sets)
    ]
    remaining = set(range(len(loops)))
    kept = []
    while remaining:
        chosen = min(
            remaining,
            key=lambda index: (len(touching[index] & remaining), lengths[index]),
        )
        kept.append(loops[chosen])
        remaining -= touching[chosen] | {chosen}
    return kept


# flat patches score 1 and hemisphere caps 2
MINIMUM_CAP_TO_SPANNED_AREA = 1.5


def drawn_loops(edge_loops, region):
    if region.mostly_quads:
        return [
            loop
            for loop in edge_loops.quad_loops(region, region.interior)
            if far_side_spans(region, loop) is not None
        ]
    candidates = edge_loops.sliced_loops(region)
    face_areas = edge_loops.face_areas[region.faces]
    off_interior = ~numpy.array(region.local_interior)
    touches_border = (
        numpy.bincount(
            region.corner_faces,
            weights=off_interior[region.corners],
            minlength=len(region.faces),
        )
        > 0
    )
    area_before = numpy.concatenate(
        [[0.0], numpy.cumsum(face_areas[region.tree.order])]
    )
    border_faces_before = numpy.concatenate(
        [[0], numpy.cumsum(touches_border[region.tree.order])]
    )
    loops, lengths = [], []
    for loop in candidates:
        spans = far_side_spans(region, loop)
        if spans is None:
            continue
        far_area = (area_before[spans[:, 1]] - area_before[spans[:, 0]]).sum()
        far_border_faces = (
            border_faces_before[spans[:, 1]] - border_faces_before[spans[:, 0]]
        ).sum()
        sides = (
            (far_area, far_border_faces),
            (area_before[-1] - far_area, border_faces_before[-1] - far_border_faces),
        )
        cap_areas = [area for area, border_faces in sides if border_faces == 0]
        points = edge_loops.positions[loop]
        following = numpy.roll(points, -1, axis=0)
        length = numpy.linalg.norm(points - following, axis=1).sum()
        # the summed cross products of a closed loop are twice the area it spans
        spanned_area = numpy.linalg.norm(numpy.cross(points, following).sum(axis=0)) / 2
        if (
            not cap_areas
            or min(cap_areas) / spanned_area >= MINIMUM_CAP_TO_SPANNED_AREA
        ):
            loops.append(loop)
            lengths.append(length)
    return untouching_loops(loops, lengths)


# loops from head to feet on the web Body sample have at most a third of their edges in the hovered part
MINIMUM_SHARE_INSIDE_PART = 0.5


def mostly_inside(region, loop):
    loop = numpy.asarray(loop, dtype=numpy.int64)
    keys = undirected_edge_keys(loop, numpy.roll(loop, -1))
    sorted_keys = region.sorted_pair_edge_keys
    if len(sorted_keys) == 0:
        return False
    found = numpy.searchsorted(sorted_keys, keys).clip(max=len(sorted_keys) - 1)
    inside = (sorted_keys[found] == keys).sum()
    return inside >= len(loop) * MINIMUM_SHARE_INSIDE_PART


LoopInputs = namedtuple("LoopInputs", "mesh face_pairs fine joined regions_of_part")


class PartLoops:
    def __init__(self, inputs, *, edge_loops=None):
        self.face_pairs = inputs.face_pairs
        self.fine = inputs.fine
        self.joined = inputs.joined
        self.regions_of_part = inputs.regions_of_part
        self.loop_regions = {}
        self.edge_loops = (
            edge_loops if edge_loops is not None else EdgeLoops(*inputs.mesh)
        )
        corners = inputs.mesh.corners
        vertex_count = len(inputs.mesh.positions)
        face_of_corner = self.edge_loops.face_of_corner
        unlabeled = self.fine[face_of_corner] == 0
        outside = numpy.bincount(corners[unlabeled], minlength=vertex_count)
        self.labeled_interior = ((outside == 0) & ~self.edge_loops.boundary).tolist()
        self.vertex_corner_counts = numpy.bincount(corners, minlength=vertex_count)
        self.vertex_corner_starts = face_starts(self.vertex_corner_counts)
        self.vertex_faces = face_of_corner[numpy.argsort(corners, kind="stable")]

    def update_parts(self, inputs):
        unchanged = set(self.regions_of_part[1:]).intersection(
            inputs.regions_of_part[1:]
        )
        unchanged_regions = set().union(*unchanged)
        if self.fine is not inputs.fine:
            changed = self.fine != inputs.fine
            unchanged_regions.difference_update(numpy.unique(self.fine[changed]))
            unchanged_regions.difference_update(numpy.unique(inputs.fine[changed]))
        affected = set()
        for regions in list(self.loop_regions):
            if not unchanged_regions.issuperset(regions):
                # quad loops can cross into another part, which changes the faces on either side
                affected.update(regions)
                del self.loop_regions[regions]
        self.fine = inputs.fine
        self.joined = inputs.joined
        self.regions_of_part = inputs.regions_of_part
        return {part for part in unchanged if affected.isdisjoint(part)}

    def around(self, loop):
        corners = corners_of_faces(
            self.vertex_corner_starts, self.vertex_corner_counts, loop
        )
        touching = self.vertex_faces[corners]
        parts = numpy.unique(self.joined[touching]).tolist()
        return self.region(
            tuple(sorted(sum((self.regions_of_part[part] for part in parts), ())))
        )

    def region(self, part_regions):
        if part_regions not in self.loop_regions:
            self.loop_regions[part_regions] = LoopRegion(
                self.edge_loops, numpy.isin(self.fine, part_regions), self.face_pairs
            )
        return self.loop_regions[part_regions]

    def through(self, part_regions):
        part_region = self.region(part_regions)
        if not part_region.mostly_quads:
            return drawn_loops(self.edge_loops, part_region)
        return [
            loop
            for loop in self.edge_loops.quad_loops(part_region, self.labeled_interior)
            if mostly_inside(part_region, loop)
            and far_side_spans(self.around(loop), loop) is not None
        ]


def prepare_part_loops(mesh, *, library_path, receive):
    edge_loops = EdgeLoops(*mesh)
    if library_path is not None:
        from .native_loops import LoopLibrary

        edge_loops.native = LoopLibrary(library_path)
    inputs, parts_to_build = receive()
    parts = PartLoops(inputs._replace(mesh=mesh), edge_loops=edge_loops)
    loops = {part: parts.through(part) for part in parts_to_build}
    edge_loops.native = None
    return parts, loops
