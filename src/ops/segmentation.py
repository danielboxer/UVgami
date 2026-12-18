import math
from collections import namedtuple

import numpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from ..no_bpy.edge_loops import (
    LoopInputs,
    PartLoops,
    loop_side,
    mostly_inside,
    prepare_part_loops,
)
from ..no_bpy.mesh import (
    faces_from_arrays,
    find_root,
    lowest_index_part_labels,
    undirected_edge_keys,
)
from ..no_bpy.segmentation import (
    edge_face_pairs,
    joined_labels,
    nested_fine_labels,
    on_pairs_with_edges,
    pair_borders,
    pair_edges,
    pairs_between_regions,
)
from ..no_bpy.symmetry import face_partners, region_partners
from ..no_bpy.worker import WorkerProcess
from ..segmentation import OPEN_SEAM_ATTRIBUTE, stored_loop_edges, write_regions
from ..utils.mesh import (
    edge_vertex_pairs,
    mesh_arrays,
)
from ..utils.uvgami_tools import loop_library_path
from .plan_drawing import (
    LINE_NUDGE,
    LINE_WIDTH,
    Shape,
    draw_rounded_box,
    shape_batch,
)

LoopCandidate = namedtuple("LoopCandidate", "relabeled_faces vertices edges shape")
NO_LOOPS = ()
DrawnLoops = namedtuple("DrawnLoops", "edges loop_of_edge loops shape")
NearestDrawnLoop = namedtuple("NearestDrawnLoop", "index closest distance")
RegionState = namedtuple("RegionState", "fine on loop_edges seams")
Stroke = namedtuple("Stroke", "path parts edges finished")


def closest_points_on_segments(starts, ends, point):
    directions = ends - starts
    along = ((point - starts) * directions).sum(axis=1)
    squared = (directions**2).sum(axis=1)
    along = numpy.clip(
        numpy.divide(
            along, squared, out=numpy.zeros_like(along, dtype=float), where=squared > 0
        ),
        0,
        1,
    )
    return starts + along[:, None] * directions


BORDER_COLOR = (0.05, 0.05, 0.05, 1.0)
HOVER_COLOR = (1.0, 0.9, 0.1, 1.0)
OFF_BORDER_COLOR = (0.35, 0.35, 0.35, 0.45)
LOOP_LINE_WIDTH = LINE_WIDTH * 0.75
BORDER_PICK_PIXELS = 30
# pocket borders inside closed lips are within two pixels of the lip loops in front of them
BORDER_FIRST_PIXELS = 8


class RegionGeometry:
    def __init__(self, mesh, arrays):
        self.arrays = arrays
        self.faces = faces_from_arrays(arrays.corners, arrays.totals)
        self.face_pairs = edge_face_pairs(arrays.corners, arrays.totals)
        edge_keys = undirected_edge_keys(*edge_vertex_pairs(mesh).T)
        self.edge_order = numpy.argsort(edge_keys)
        self.sorted_edge_keys = edge_keys[self.edge_order]


def start_loop_preparation(arrays):
    return WorkerProcess(prepare_part_loops, arrays, library_path=loop_library_path())


class RegionEditor:
    def __init__(self, obj, segments, partners, *, geometry=None):
        mesh = obj.data
        self.obj = obj
        if geometry is None:
            geometry = RegionGeometry(mesh, mesh_arrays(mesh))
        self.arrays = geometry.arrays
        self.positions, corners, totals = self.arrays
        self.face_corners = geometry.faces
        self.vertex_partners = numpy.full(len(self.positions), -1, dtype=numpy.int64)
        self.vertex_partners[list(partners)] = list(partners.values())
        self.sides = numpy.zeros(len(self.positions), dtype=numpy.int8)
        self.anchors = []
        self.cycled_at = None
        self.preview = None
        self.seams = set()
        self.face_partners = (
            face_partners(corners, totals, self.vertex_partners)
            if partners
            else numpy.full(len(totals), -1, dtype=numpy.int64)
        )
        self.face_pairs = geometry.face_pairs
        self.loop_edges = set()
        if segments.hand_edited:
            self.loop_edges = set(map(tuple, stored_loop_edges(mesh).tolist()))
            self.seams = set(
                map(tuple, stored_loop_edges(mesh, OPEN_SEAM_ATTRIBUTE).tolist())
            )
        self.edge_order = geometry.edge_order
        self.sorted_edge_keys = geometry.sorted_edge_keys

        matrix = numpy.array(obj.matrix_world)
        self.rotation_scale, self.offset = matrix[:3, :3], matrix[:3, 3]
        self.hidden_regions = set()
        self.loop_worker = None
        self.background_loops = False
        self._part_loops = None
        self.drawn_loops = {}
        self.drawn_loop_batches = {}
        self._set_fine(nested_fine_labels(segments.labels, segments.fine_labels))
        if segments.hand_edited:
            self.on = on_pairs_with_edges(self.borders, segments.border_edges)
        else:
            self.on = pairs_between_regions(self.borders, segments.labels, self.fine)
        self.hovered = None
        self.hovered_borders = frozenset()
        self.hovered_loop_key = None
        self.hovered_loops = NO_LOOPS
        self.hovered_part = None
        self._join_parts()

    def _world(self, points):
        return points @ self.rotation_scale.T + self.offset

    def _line_shape(self, edges, color, width):
        positions = self._world(self.positions[edges.ravel()])
        return Shape("LINES", positions, None, color, LINE_NUDGE, width)

    def _set_fine(self, fine):
        self.fine = fine
        self.region_partners = region_partners(fine, self.face_partners)
        self.borders = pair_borders(self.face_pairs, fine)
        self.pairs_of_region = {}
        for pair in self.borders:
            for region in pair:
                self.pairs_of_region.setdefault(region, []).append(pair)
        self.border_shapes = {
            pair: self._line_shape(edges, OFF_BORDER_COLOR, LINE_WIDTH)
            for pair, edges in self.borders.items()
        }
        # gpu batches are made inside the draw handler, where the gpu context is
        self.border_batches = {}

    def _join_parts(self):
        self.connection_edges = {}
        self.joined, self.part_count = joined_labels(self.fine, self.borders, self.on)
        part_of_region = numpy.zeros(int(self.fine.max()) + 1, dtype=numpy.int64)
        part_of_region[self.fine] = self.joined
        self.part_of_region = part_of_region
        self.regions_of_part = [()] + [
            tuple(numpy.flatnonzero(part_of_region == part).tolist())
            for part in range(1, self.part_count + 1)
        ]
        self.parts_of_part = {part: set() for part in range(1, self.part_count + 1)}
        for low, high in self.on:
            first, second = int(part_of_region[low]), int(part_of_region[high])
            if first != second:
                self.parts_of_part[first].add(second)
                self.parts_of_part[second].add(first)
        self.loop_inputs = LoopInputs(
            self.arrays, self.face_pairs, self.fine, self.joined, self.regions_of_part
        )
        if self._part_loops is not None:
            reusable = self._part_loops.update_parts(self.loop_inputs)
            for part in self.drawn_loops.keys() - reusable:
                del self.drawn_loops[part]
                self.drawn_loop_batches.pop(part, None)
        # mirrored candidates go stale when a toggle changes the mirror's part
        self.loop_candidates = {}
        self.loop_batches = {}

    def hide_regions(self, hidden_faces):
        self.hidden_regions = set(numpy.unique(self.fine[hidden_faces]).tolist())
        self.hidden_regions.discard(0)

    def edits_face(self, face):
        region = int(self.fine[face])
        return region != 0 and region not in self.hidden_regions

    def state(self):
        return RegionState(
            self.fine,
            frozenset(self.on),
            frozenset(self.loop_edges),
            frozenset(self.seams),
        )

    def restore(self, state):
        if self.fine is not state.fine:
            self._set_fine(state.fine)
        self.on = set(state.on)
        self.loop_edges = set(state.loop_edges)
        self.seams = set(state.seams)
        self._changed()

    def has_hover(self):
        return self.hovered is not None or bool(self.hovered_loops)

    def border_near(self, face, point):
        nearest, nearest_point, nearest_distance = None, None, numpy.inf
        for pair in self.pairs_of_region.get(int(self.fine[face]), []):
            edges = self.borders[pair]
            closest = closest_points_on_segments(
                self.positions[edges[:, 0]], self.positions[edges[:, 1]], point
            )
            distances = numpy.linalg.norm(closest - point, axis=1)
            index = int(distances.argmin())
            if distances[index] < nearest_distance:
                nearest, nearest_point = pair, closest[index]
                nearest_distance = distances[index]
        return nearest, nearest_point

    def _pixels_apart(self, region, point, other):
        to_world = self.obj.matrix_world
        first = location_3d_to_region_2d(region, region.data, to_world @ Vector(point))
        second = location_3d_to_region_2d(region, region.data, to_world @ Vector(other))
        if first is None or second is None:
            return math.inf
        return (first - second).length

    def _edge_near(self, face, point):
        vertices = numpy.array(self.face_corners[face])
        following = numpy.roll(vertices, -1)
        closest = closest_points_on_segments(
            self.positions[vertices], self.positions[following], point
        )
        index = int(numpy.linalg.norm(closest - point, axis=1).argmin())
        low, high = sorted((int(vertices[index]), int(following[index])))
        return self.regions_of_part[self.joined[face]], low, high

    def cycle_border(self, region, event):
        pointer = numpy.array([event.mouse_x - region.x, event.mouse_y - region.y])
        projection = numpy.array(region.data.perspective_matrix @ self.obj.matrix_world)
        candidates = []
        for pair, edges in self.borders.items():
            if pair[0] in self.hidden_regions:
                continue
            clip = self.positions[edges] @ projection[:, :3].T + projection[:, 3]
            clip = clip[(clip[:, :, 3] > 0).all(axis=1)]
            if not len(clip):
                continue
            projected = clip[:, :, :3] / clip[:, :, 3:]
            pixels = (projected[:, :, :2] + 1) * [region.width / 2, region.height / 2]
            closest = closest_points_on_segments(pixels[:, 0], pixels[:, 1], pointer)
            distances = numpy.linalg.norm(closest - pointer, axis=1)
            index = distances.argmin()
            if distances[index] <= BORDER_FIRST_PIXELS:
                candidates.append(
                    (round(distances[index]), projected[index, :, 2].mean(), pair)
                )
        if candidates:
            pairs = [pair for _, _, pair in sorted(candidates)]
            index = pairs.index(self.hovered) + 1 if self.hovered in pairs else 0
            self.hover(region, None)
            self.hovered = pairs[index % len(pairs)]
            self.hovered_borders = self._clicked_borders(self.hovered)
            self.cycled_at = event.mouse_x, event.mouse_y

    def hover_draw(self, region, hit):
        previous = self.preview
        self.preview = None
        if hit is None:
            return
        part = self.joined[hit.face]
        loops = self.part_loops
        if part not in self.connection_edges:
            area = loops.region(self.regions_of_part[part])
            edges = area.vertices[area.edges]
            plane = (self.vertex_partners[edges] == edges).all(axis=1)
            boundary = edges[(numpy.asarray(area.edge_second_faces) < 0) | plane]
            if self.seams:
                seams = numpy.array(sorted(self.seams))
                boundary = numpy.vstack(
                    (boundary, seams[numpy.isin(seams, area.vertices).all(axis=1)])
                )
            self.connection_edges[part] = boundary
        edges = self.connection_edges[part]
        vertices = self.face_corners[hit.face]
        if len(edges):
            closest = closest_points_on_segments(
                self.positions[edges[:, 0]], self.positions[edges[:, 1]], hit.point
            )
            index = numpy.linalg.norm(closest - hit.point, axis=1).argmin()
            if (
                self._pixels_apart(region, hit.point, closest[index])
                <= BORDER_PICK_PIXELS
            ):
                vertices = edges[index]
        vertex = int(
            vertices[
                numpy.linalg.norm(
                    self.positions[list(vertices)] - hit.point, axis=1
                ).argmin()
            ]
        )
        start = loops.vertex_corner_starts[vertex]
        faces = loops.vertex_faces[start : start + loops.vertex_corner_counts[vertex]]
        parts = set(self.joined[faces].tolist()) - {0}
        if not self.anchors:
            self.preview = Stroke([vertex], parts, set(), False)
            return
        anchor = self.anchors[-1]
        if (
            previous is not None
            and previous.path[0] == anchor.path[0]
            and vertex == previous.path[-1]
            and previous.parts <= parts
        ):
            self.preview = previous
            return
        for common in sorted(anchor.parts & parts):
            self.preview = self.stroke(common, anchor.path, vertex)
            if self.preview is not None:
                break

    def stroke(self, part, path, goal):
        area = self.part_loops.region(self.regions_of_part[part])
        connection = self.part_loops.edge_loops.connect_path(
            area, path, goal, self.seams, self.sides
        )
        if connection is None:
            return None
        path, start, end = connection
        edges = {tuple(sorted(edge)) for edge in zip(path, path[1:])}
        finished = path[0] == goal or (start and end)
        mirror = self.vertex_partners[path]
        if (mirror >= 0).all():
            keys = undirected_edge_keys(mirror[:-1], mirror[1:])
            if numpy.isin(keys, self.sorted_edge_keys).all():
                mirrored = {
                    tuple(sorted(edge))
                    for edge in zip(mirror.tolist(), mirror[1:].tolist())
                }
                joins_start = mirror[0] == path[0]
                joins_end = mirror[-1] == goal
                if mirrored - edges and (start or joins_start) and (end or joins_end):
                    finished = True
                if joins_end and not joins_start and not start:
                    path.reverse()
                edges.update(mirrored)
        return Stroke(path, {part}, edges, finished)

    def connect_borders(self, edges):
        first, second, shared = self.face_pairs
        inside = self.joined[first] == self.joined[second]
        blocked = numpy.array(sorted(self.seams | edges), dtype=numpy.int64)
        cuts = inside & numpy.isin(
            undirected_edge_keys(*shared.T), undirected_edge_keys(*blocked.T)
        )
        open_pairs = inside & ~cuts
        components = lowest_index_part_labels(
            len(self.fine), numpy.column_stack((first[open_pairs], second[open_pairs]))
        )
        separated = components[first] != components[second]
        self.seams = set(map(tuple, shared[cuts & ~separated].tolist()))
        borders = shared[cuts & separated]
        if len(borders):
            fine = nested_fine_labels(components + 1, self.fine)
            self._apply_split(fine, borders)
        self._changed()

    def _hover_loop_under(self, face, point):
        edge = self._edge_near(face, point)
        if edge not in self.loop_candidates:
            self.loop_candidates[edge] = self._loops_through(*edge)
        self.hovered_loop_key = edge
        self.hovered_loops = self.loop_candidates[edge]

    def hover(self, region, hit):
        self.cycled_at = None
        hovered_before, loops_before = self.hovered, self.hovered_loops
        part_before = self.hovered_part
        self.hovered, self.hovered_part = None, None
        self.hovered_loop_key, self.hovered_loops = None, NO_LOOPS
        if hit is not None and self.edits_face(hit.face):
            face, point = hit.face, hit.point
            self.hovered_part = self.regions_of_part[self.joined[face]]
            drawn = self.drawn_loops.get(self.hovered_part)
            pair, closest = self.border_near(face, point)
            if drawn is not None:
                nearest = self._nearest_drawn_loop(drawn, point)
                borders_first = pair is not None and (
                    self._pixels_apart(region, point, closest) <= BORDER_FIRST_PIXELS
                    or numpy.linalg.norm(closest - point) <= nearest.distance
                )
                if borders_first:
                    self.hovered = pair
                elif (
                    self._pixels_apart(region, point, nearest.closest)
                    <= BORDER_PICK_PIXELS
                ):
                    key = (self.hovered_part, nearest.index)
                    if key not in self.loop_candidates:
                        self.loop_candidates[key] = self._loop_and_mirror(
                            drawn.loops[nearest.index]
                        )
                    self.hovered_loop_key = key
                    self.hovered_loops = self.loop_candidates[key]
                else:
                    self._hover_loop_under(face, point)
            elif pair is not None and (
                self._pixels_apart(region, point, closest) <= BORDER_PICK_PIXELS
            ):
                self.hovered = pair
            elif self.loop_worker is None or self.hovered_part in self.drawn_loops:
                self._hover_loop_under(face, point)
        if self.hovered is None:
            self.hovered_borders = frozenset()
        elif self.hovered != hovered_before:
            self.hovered_borders = self._clicked_borders(self.hovered)
        return (
            self.hovered != hovered_before
            or self.hovered_loops is not loops_before
            or self.hovered_part != part_before
        )

    @property
    def part_loops(self):
        if self._part_loops is None:
            self._part_loops = PartLoops(self.loop_inputs)
        return self._part_loops

    def start_loop_worker(self, *, prepared=None):
        self.background_loops = True
        if self.loop_worker is not None:
            self.loop_worker.close()
        missing = [
            part for part in self.regions_of_part[1:] if part not in self.drawn_loops
        ]
        self.loop_worker = None
        if not missing:
            if prepared is not None:
                prepared.close()
            return
        self.loop_worker = prepared or start_loop_preparation(self.arrays)
        self.loop_worker.send_input((self.loop_inputs._replace(mesh=None), missing))

    def finish_loop_worker(self):
        worker, self.loop_worker = self.loop_worker, None
        parts, loops = worker.result()
        if self._part_loops is None:
            self._part_loops = parts
        else:
            self._part_loops.loop_regions.update(parts.loop_regions)
        for part, vertices in loops.items():
            self.drawn_loops[part] = self._drawn_loops(vertices)

    def _drawn_loops(self, loops):
        if not loops:
            return None
        edges = numpy.concatenate(
            [numpy.stack([loop, numpy.roll(loop, -1)], axis=1) for loop in loops]
        )
        loop_of_edge = numpy.repeat(
            numpy.arange(len(loops)), [len(loop) for loop in loops]
        )
        border_edges = numpy.concatenate(
            [numpy.empty((0, 2), dtype=numpy.int64), *self.borders.values()]
        )
        edge_keys = undirected_edge_keys(*edges.astype(numpy.int64).T)
        on_border = numpy.isin(edge_keys, undirected_edge_keys(*border_edges.T))
        # drawn loops along eye socket borders cover the border line
        shape = self._line_shape(edges[~on_border], OFF_BORDER_COLOR, LOOP_LINE_WIDTH)
        return DrawnLoops(edges, loop_of_edge, loops, shape)

    def _nearest_drawn_loop(self, drawn, point):
        on_loops = closest_points_on_segments(
            self.positions[drawn.edges[:, 0]], self.positions[drawn.edges[:, 1]], point
        )
        distances = numpy.linalg.norm(on_loops - point, axis=1)
        index = int(distances.argmin())
        return NearestDrawnLoop(
            int(drawn.loop_of_edge[index]), on_loops[index], distances[index]
        )

    def _mirrored_border(self, pair):
        low, high = (self.region_partners.get(region) for region in pair)
        if low is None or high is None:
            return None
        mirrored = (min(low, high), max(low, high))
        if mirrored == pair or mirrored not in self.borders:
            return None
        return mirrored

    def _loops_through(self, part_regions, tail, head):
        part_region = self.part_loops.region(part_regions)
        quad_loop = self.part_loops.edge_loops.quad_loop(
            self.part_loops.labeled_interior, tail, head
        )
        if quad_loop is not None and mostly_inside(part_region, quad_loop):
            return self._loop_and_mirror(quad_loop)
        loop = self.part_loops.edge_loops.find_loop(part_region, tail, head)
        if loop is None:
            return NO_LOOPS
        return self._loop_and_mirror(loop)

    def _loop_and_mirror(self, loop):
        candidate = self._loop_candidate(loop)
        if candidate is None:
            return NO_LOOPS
        mirrored = self._mirrored_loop(loop)
        if mirrored is None:
            return (candidate,)
        mirror_candidate = self._loop_candidate(mirrored)
        if mirror_candidate is None:
            return (candidate,)
        return (candidate, mirror_candidate)

    def _mirrored_loop(self, loop):
        mirrored = self.vertex_partners[loop]
        if (mirrored < 0).any() or set(mirrored.tolist()) == set(loop):
            return None
        keys = undirected_edge_keys(mirrored, numpy.roll(mirrored, -1))
        if not numpy.isin(keys, self.sorted_edge_keys).all():
            return None
        return mirrored.tolist()

    def _loop_candidate(self, loop):
        loop_region = self.part_loops.around(loop)
        if not all(loop_region.interior[vertex] for vertex in loop):
            return None
        side = loop_side(loop_region, loop)
        if side is None:
            return None
        edges = numpy.stack([loop, numpy.roll(loop, -1)], axis=1)
        shape = self._line_shape(edges, HOVER_COLOR, LINE_WIDTH)
        return LoopCandidate(side, loop, numpy.sort(edges, axis=1), shape)

    def add_loops(self, candidates):
        for hovered in candidates:
            candidate = self._loop_candidate(hovered.vertices)
            if candidate is not None:
                self._split_along(candidate)
        self._changed()

    def _split_along(self, candidate):
        fine = self.fine.copy()
        far_side = numpy.zeros(len(fine), dtype=bool)
        far_side[candidate.relabeled_faces] = True
        split_regions = numpy.intersect1d(fine[far_side], fine[~far_side])
        new_labels = numpy.arange(len(split_regions)) + int(fine.max()) + 1
        relabeled = far_side & numpy.isin(fine, split_regions)
        fine[relabeled] = new_labels[numpy.searchsorted(split_regions, fine[relabeled])]
        self._apply_split(fine, candidate.edges)
        self._join_parts()

    def _apply_split(self, fine, edges):
        on_edges = pair_edges(self.borders, self.on) + edges.tolist()
        self.loop_edges.update(map(tuple, edges.tolist()))
        self._set_fine(fine)
        self.on = on_pairs_with_edges(self.borders, on_edges)

    def _is_loop_border(self, pair):
        return set(map(tuple, self.borders[pair].tolist())) <= self.loop_edges

    def _whole_loop(self, pair):
        loop_pairs = {other for other in self.borders if self._is_loop_border(other)}
        whole = {pair}
        vertices = set(self.borders[pair].ravel().tolist())
        while True:
            touching = {
                other
                for other in loop_pairs - whole
                if not vertices.isdisjoint(self.borders[other].ravel().tolist())
            }
            if not touching:
                return whole
            whole |= touching
            for other in touching:
                vertices.update(self.borders[other].ravel().tolist())

    def _borders_split_by_loops(self, pair):
        parent = list(range(int(self.fine.max()) + 1))
        for low, high in self.borders:
            if self._is_loop_border((low, high)):
                parent[find_root(parent, high)] = find_root(parent, low)
        ends = {find_root(parent, region) for region in pair}
        on = pair in self.on
        split = set()
        for other in self.borders:
            if self._is_loop_border(other) or (other in self.on) != on:
                continue
            low, high = (find_root(parent, region) for region in other)
            if low != high and {low, high} <= ends:
                split.add(other)
        return split

    def _parts_of_border(self, pair):
        return tuple(sorted(int(self.part_of_region[region]) for region in pair))

    def _clicked_borders(self, pair):
        pairs = {pair}
        mirrored = self._mirrored_border(pair)
        same_kind = mirrored is not None and (
            self._is_loop_border(mirrored) == self._is_loop_border(pair)
        )
        if same_kind:
            pairs.add(mirrored)
        if self._is_loop_border(pair):
            return frozenset().union(*map(self._whole_loop, pairs))
        for border in list(pairs):
            pairs |= self._borders_split_by_loops(border)
        if pair not in self.on:
            return frozenset(pairs)
        clicked_parts = {self._parts_of_border(border) for border in pairs}
        return frozenset(
            border
            for border in self.on
            if self._parts_of_border(border) in clicked_parts
        )

    def toggle(self, pair):
        pairs = self._clicked_borders(pair)
        if self._is_loop_border(pair):
            self._remove_loops(sorted(pairs))
        elif pair in self.on:
            self.on -= pairs
        else:
            self.on |= pairs
        self._changed()

    def click(self):
        if self.hovered is not None:
            self.toggle(self.hovered)
        else:
            self.add_loops(self.hovered_loops)

    def _remove_loops(self, pairs):
        on_edges = pair_edges(self.borders, self.on - set(pairs))
        fine = self.fine
        for low, high in pairs:
            self.loop_edges -= set(map(tuple, self.borders[(low, high)].tolist()))
            fine = numpy.where(fine == high, low, fine)
        self._set_fine(fine)
        self.on = on_pairs_with_edges(self.borders, on_edges)

    def _changed(self):
        self.cycled_at = None
        self.anchors.clear()
        self.preview = None
        self.hovered = None
        self.hovered_borders = frozenset()
        self.hovered_loop_key = None
        self.hovered_loops = NO_LOOPS
        self.hovered_part = None
        self._join_parts()
        if self.background_loops:
            self.start_loop_worker()
        self.write()

    def _edge_flags(self, edges):
        flags = numpy.zeros(len(self.edge_order), dtype=bool)
        if edges:
            keys = undirected_edge_keys(*numpy.array(edges).T)
            flags[self.edge_order[numpy.searchsorted(self.sorted_edge_keys, keys)]] = (
                True
            )
        return flags

    def write(self):
        write_regions(
            self.obj.data,
            self.fine,
            self._edge_flags(pair_edges(self.borders, self.on)),
            self._edge_flags(sorted(self.loop_edges)),
            seam_flags=self._edge_flags(sorted(self.seams)),
        )

    def on_border_items(self):
        return self._border_items(
            pair for pair in self.border_shapes if pair in self.on
        )

    def _border_items(self, pairs):
        items = []
        if self.seams:
            shape = self._line_shape(
                numpy.array(sorted(self.seams)), BORDER_COLOR, LINE_WIDTH
            )
            items.append((shape, shape_batch(shape)))
        for pair in pairs:
            if pair[0] in self.hidden_regions:
                continue
            shape = self.border_shapes[pair]
            hovered = pair in self.hovered_borders
            if hovered:
                color = HOVER_COLOR
            elif pair in self.on:
                color = BORDER_COLOR
            else:
                color = OFF_BORDER_COLOR
            if pair not in self.border_batches:
                self.border_batches[pair] = shape_batch(shape)
            items.append(
                (
                    shape._replace(color=color, on_top=hovered),
                    self.border_batches[pair],
                )
            )
        return items

    @property
    def active_stroke(self):
        return self.preview or (self.anchors[-1] if self.anchors else None)

    def draw_stroke_markers(self, context):
        stroke = self.active_stroke
        if stroke is None:
            return
        scale = context.preferences.system.ui_scale
        for vertex in (stroke.path[0], stroke.path[-1]):
            point = location_3d_to_region_2d(
                context.region,
                context.region_data,
                Vector(self._world(self.positions[vertex])),
            )
            if point is None:
                continue
            x, y = point
            radius = 9 * scale / 2
            draw_rounded_box(
                x - radius, y - radius, x + radius, y + radius, (0,) * 4, HOVER_COLOR
            )

    def draw_items(self):
        items = self._border_items(self.border_shapes)
        stroke = self.active_stroke
        if stroke is not None and stroke.edges:
            shape = self._line_shape(
                numpy.array(sorted(stroke.edges)), HOVER_COLOR, LINE_WIDTH
            )
            items.append((shape._replace(on_top=True), shape_batch(shape)))
        drawn = self.drawn_loops.get(self.hovered_part)
        if drawn is not None and len(drawn.shape.positions):
            if self.hovered_part not in self.drawn_loop_batches:
                self.drawn_loop_batches[self.hovered_part] = shape_batch(drawn.shape)
            items.append((drawn.shape, self.drawn_loop_batches[self.hovered_part]))
        for index, loop in enumerate(self.hovered_loops):
            key = (self.hovered_loop_key, index)
            if key not in self.loop_batches:
                self.loop_batches[key] = shape_batch(loop.shape)
            items.append((loop.shape._replace(on_top=True), self.loop_batches[key]))
        return items
