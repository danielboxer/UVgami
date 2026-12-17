import collections
from collections import namedtuple

import numpy

from .engine_run import (
    INTEGER,
    new_run_folder,
    packed_mesh_arrays,
    packed_reader,
    poll_run,
    start_run,
    write_packed,
)
from .mesh import (
    faces_from_arrays,
    find_root,
    lowest_index_part_labels,
    next_corners_in_face,
    undirected_edge_keys,
)
from .preseed import SegmentRegions, resolved_surface_modes, write_face_values

# from collections import namedtuple
# from .engine_run import EngineError, stdout_path
# from .mesh import edge_keys, lowest_index_part_labels
# from .preseed import submesh

INPUT_STEM = "segment"
OUTPUT_NAME = "regions.bin"
# INPUT_NAME = "segment.obj"
# LABELS_NAME = "labels.txt"
# DONE_PREFIX = "done: "
# PIECE_PREFIX = "piece: "

# # EdgeFacePairs = namedtuple(
#     "EdgeFacePairs",
#     [
#         "first",
#         "second",
#         # "lengths",
#         "edges",
#     ],
# )

# SegmentOutput = namedtuple("SegmentOutput", ["labels", "region_count", "piece"])

# # the clicked piece carries the new label, piece is the merge tree ancestor the run ended on
# SplitRegion = namedtuple("SplitRegion", ["labels", "piece"])


def _read_regions(path, face_count, *, fine_cut, include_base):
    take = packed_reader(path.read_bytes())
    region_count, border_count = take(INTEGER, 2).tolist()
    surface_modes = take(INTEGER, face_count)
    labels = take(INTEGER, face_count)
    edges = take(INTEGER, 2 * border_count).reshape(-1, 2).tolist()
    fine_labels = take(INTEGER, face_count) if fine_cut else None
    return SegmentRegions(
        surface_modes,
        [tuple(edge) for edge in edges],
        region_count,
        labels,
        fine_labels,
        hand_edited=False,
        base_labels=take(INTEGER, face_count) if include_base else None,
    )


# def _read_labels(path, face_count):
#     stdout = stdout_path(path.parent).read_text().splitlines()
#     done = [line for line in stdout if line.startswith(DONE_PREFIX)]
#     if len(done) != 1:
#         raise EngineError("segmentation engine printed no region count")
#     # region_count = int(done[0][len(DONE_PREFIX) :])
#     # piece_lines = [line for line in stdout if line.startswith(PIECE_PREFIX)]
#     # piece = int(piece_lines[0][len(PIECE_PREFIX) :]) if piece_lines else None
#     labels = numpy.loadtxt(path, dtype=numpy.int64, ndmin=1)
#     if len(labels) != face_count:
#         raise EngineError(
#             f"segmentation engine labelled {len(labels)} faces, expected {face_count}"
#         )
#     return labels
#     # return SegmentOutput(labels, region_count, piece)
#
#
# # # seed is a face whose piece becomes a region, step moves an earlier run's piece, loop_corner names an edge of the seed
# def start_segmentation(
#     segment_command,
#     workdir,
#     verts,
#     faces,
#     # seed=None,
#     # piece=None,
#     # step=None,
#     # loop_corner=None,
# ):
#     workdir = Path(workdir)
#     workdir.mkdir(parents=True, exist_ok=True)
#     folder = Path(tempfile.mkdtemp(dir=workdir))
#     input_path = folder / INPUT_NAME
#     labels_path = folder / LABELS_NAME
#     write_obj(input_path, verts, faces)
#     args = [*(str(part) for part in segment_command), str(input_path), str(labels_path)]
#     # if seed is not None:
#     #     args += ["--seed", str(seed)]
#     # if step is not None:
#     #     args += ["--piece", str(piece), "--step", step]
#     # if loop_corner is not None:
#     #     args += ["--loop-corner", str(loop_corner)]
#     process = launch(folder, args, None)
#     return EngineRun(process, folder, labels_path, len(faces), _read_labels)


# (face, face, (low, high) vertex pair) per edge two faces share
EdgeFacePairs = namedtuple("EdgeFacePairs", "first second edges")


def fully_marked(labels, marks):
    return marks & ~numpy.isin(labels, labels[~marks])


def edge_face_pairs(corners, totals):
    face_of_corner = numpy.repeat(numpy.arange(len(totals)), totals)
    keys = undirected_edge_keys(corners, corners[next_corners_in_face(totals)])
    order = numpy.argsort(keys, kind="stable")
    keys = keys[order]
    face_of_corner = face_of_corner[order]
    shared = keys[:-1] == keys[1:]
    first = face_of_corner[:-1][shared]
    second = face_of_corner[1:][shared]
    distinct = first != second
    first, second = first[distinct], second[distinct]
    edge_keys = keys[:-1][shared][distinct]
    edges = numpy.stack([edge_keys >> 32, edge_keys & 0xFFFFFFFF], axis=1)
    return EdgeFacePairs(first, second, edges)


def pair_borders(face_pairs, fine_labels):
    first, second = fine_labels[face_pairs.first], fine_labels[face_pairs.second]
    between = (first != second) & (first > 0) & (second > 0)
    low = numpy.minimum(first, second)[between]
    high = numpy.maximum(first, second)[between]
    edges = face_pairs.edges[between]
    borders = {}
    for pair in numpy.unique(numpy.stack([low, high], axis=1), axis=0).tolist():
        on_pair = (low == pair[0]) & (high == pair[1])
        # an edge with three or more faces is listed once per face pair
        borders[tuple(pair)] = numpy.unique(edges[on_pair], axis=0)
    return borders


def pair_edges(borders, pairs):
    edges = [borders[pair] for pair in sorted(pairs)]
    if not edges:
        return []
    return [
        tuple(edge) for edge in numpy.unique(numpy.concatenate(edges), axis=0).tolist()
    ]


def pairs_between_regions(borders, labels, fine_labels):
    region_of_fine = numpy.empty(int(fine_labels.max()) + 1, dtype=numpy.int64)
    region_of_fine[fine_labels] = labels
    return {
        pair for pair in borders if region_of_fine[pair[0]] != region_of_fine[pair[1]]
    }


def joined_labels(fine_labels, borders, on_pairs):
    parent = list(range(int(fine_labels.max()) + 1))
    for low, high in borders:
        if (low, high) not in on_pairs:
            parent[find_root(parent, high)] = find_root(parent, low)
    roots = numpy.array([find_root(parent, fine) for fine in range(len(parent))])
    segmented = fine_labels > 0
    joined_roots, dense = numpy.unique(
        roots[fine_labels[segmented]], return_inverse=True
    )
    labels = numpy.zeros(len(fine_labels), dtype=numpy.int64)
    labels[segmented] = dense + 1
    return labels, len(joined_roots)


def on_pairs_with_edges(borders, edges):
    flagged = set(map(tuple, numpy.asarray(edges).reshape(-1, 2).tolist()))
    return {
        pair
        for pair, pair_edges in borders.items()
        if any(tuple(edge) in flagged for edge in pair_edges.tolist())
    }


# a material patch under this share of the segmented area joins a neighbor in its region
SMALL_MATERIAL_PATCH_SHARE = 0.01


def labels_split_by_material(labels, materials, face_pairs, face_areas):
    first, second = face_pairs.first, face_pairs.second
    joined = (labels[first] == labels[second]) & (materials[first] == materials[second])
    patches = lowest_index_part_labels(
        len(labels), numpy.stack([first[joined], second[joined]], axis=1)
    )
    segmented = labels > 0
    patch_areas = numpy.bincount(patches, weights=face_areas, minlength=len(labels))
    small = patch_areas < SMALL_MATERIAL_PATCH_SHARE * face_areas[segmented].sum()
    first_patch, second_patch = patches[first], patches[second]
    touching = (
        (first_patch != second_patch)
        & (labels[first] == labels[second])
        & segmented[first]
    )
    contacts = collections.Counter()
    for a, b in zip(first_patch[touching].tolist(), second_patch[touching].tolist()):
        if small[a] and not small[b]:
            contacts[a, b] += 1
        if small[b] and not small[a]:
            contacts[b, a] += 1
    neighbor_of = {}
    for (patch, neighbor), count in contacts.items():
        best = neighbor_of.get(patch)
        if best is None or (count, -neighbor) > (contacts[patch, best], -best):
            neighbor_of[patch] = neighbor
    merged_patch = numpy.arange(len(labels))
    merged_patch[list(neighbor_of)] = list(neighbor_of.values())
    merged = merged_patch[patches]
    _, dense = numpy.unique(merged[segmented], return_inverse=True)
    split = numpy.zeros(len(labels), dtype=numpy.int64)
    split[segmented] = dense + 1
    return split


def regions_split_by_material(regions, materials, face_pairs, face_areas):
    labels = labels_split_by_material(regions.labels, materials, face_pairs, face_areas)
    base_labels = regions.base_labels
    if base_labels is not None:
        base_labels = labels_split_by_material(
            base_labels, materials, face_pairs, face_areas
        )
    fine_labels = regions.fine_labels
    if fine_labels is not None:
        fine_labels = nested_fine_labels(labels, fine_labels)
    first, second = labels[face_pairs.first], labels[face_pairs.second]
    material_borders = (
        (first != second)
        & (first > 0)
        & (second > 0)
        & (materials[face_pairs.first] != materials[face_pairs.second])
    )
    border_edges = {tuple(sorted(edge)) for edge in regions.border_edges}
    border_edges |= set(map(tuple, face_pairs.edges[material_borders].tolist()))
    return regions._replace(
        border_edges=sorted(border_edges),
        region_count=len(numpy.unique(labels[labels > 0])),
        labels=labels,
        fine_labels=fine_labels,
        base_labels=base_labels,
    )


def nested_fine_labels(labels, fine_labels):
    span = int(fine_labels.max()) + 1
    pairs = numpy.where(fine_labels > 0, labels * span + fine_labels, 0)
    _, dense = numpy.unique(pairs[pairs > 0], return_inverse=True)
    nested = numpy.zeros(len(fine_labels), dtype=numpy.int64)
    nested[pairs > 0] = dense + 1
    return nested


def segment_job(
    command,
    workdir,
    mesh,
    surface_modes,
    kept_faces,
    # stored_labels=None,
    *,
    fine_cut,
    tree_folder=None,
    segmentation_detail=1.0,
    material_indices=None,
    preview_path=None,
    cancelled=None,
    progress=None,
):
    positions, corners, totals = mesh
    folder = new_run_folder(tree_folder or workdir)
    input_path = folder / f"{INPUT_STEM}.bin"
    write_packed(input_path, packed_mesh_arrays(mesh))
    write_face_values(folder / f"{INPUT_STEM}_modes", surface_modes)
    if kept_faces.any():
        (folder / f"{INPUT_STEM}_kept").write_text(
            "".join(f"{int(kept)}\n" for kept in kept_faces.tolist())
        )
    # if stored_labels is not None and stored_labels.any():
    #     labels[segmented] = stored_labels[segmented]
    output_path = folder / OUTPUT_NAME
    flags = ["--fine"] if fine_cut else []
    if tree_folder:
        trees = tree_folder / "trees.bin"
        pending = folder / "trees.bin"
        flags.extend(["--trees", trees if trees.exists() else pending])
    if segmentation_detail != 1.0:
        flags.extend(["--detail", f"{segmentation_detail:.1f}", "--base"])
    if preview_path is not None:
        flags.extend(["--preview", preview_path])

    def read(path, face_count):
        regions = _read_regions(
            path, face_count, fine_cut=fine_cut, include_base=segmentation_detail != 1.0
        )
        if tree_folder and pending.exists() and not trees.exists():
            pending.rename(trees)
        return regions

    run = start_run(
        folder,
        [*command.args, "segment", input_path, output_path, *flags],
        command.env,
        output_path,
        len(totals),
        read,
    )
    regions = poll_run(run, cancelled, progress)
    if material_indices is None:
        return regions
    points = positions[corners]
    following = positions[corners[next_corners_in_face(totals)]]
    vector_areas = numpy.zeros((len(totals), 3))
    face_of_corner = numpy.repeat(numpy.arange(len(totals)), totals)
    numpy.add.at(vector_areas, face_of_corner, numpy.cross(points, following))
    return regions_split_by_material(
        regions,
        material_indices,
        edge_face_pairs(corners, totals),
        numpy.linalg.norm(vector_areas, axis=1) / 2,
    )


def stored_segment_job(
    command,
    workdir,
    mesh,
    surface_modes,
    fine_labels,
    border_edges,
    cancelled=None,
):
    faces = faces_from_arrays(mesh.corners, mesh.totals)
    resolved = resolved_surface_modes(
        command, workdir, mesh.positions.tolist(), faces, surface_modes, cancelled
    )
    borders = pair_borders(edge_face_pairs(mesh.corners, mesh.totals), fine_labels)
    on_pairs = on_pairs_with_edges(borders, border_edges)
    labels, region_count = joined_labels(fine_labels, borders, on_pairs)
    return SegmentRegions(
        resolved,
        pair_edges(borders, on_pairs),
        region_count,
        labels,
        fine_labels,
        hand_edited=True,
    )


# # splits the region at a node of the engine's merge tree
# def split_region_job(
#     segment_command,
#     workdir,
#     positions,
#     corners,
#     totals,
#     labels,
#     seed,
#     piece,
#     step,
#     cancelled=None,
# ):
#     faces = faces_from_arrays(corners, totals)
#     region_faces = numpy.flatnonzero(labels == labels[seed])
#     sub_verts, sub_faces = submesh(positions.tolist(), faces, region_faces.tolist())
#     sub_seed = int(numpy.searchsorted(region_faces, seed))
#     run = start_segmentation(
#         segment_command,
#         workdir,
#         sub_verts,
#         sub_faces,
#         seed=sub_seed,
#         piece=piece,
#         step=step,
#     )
#     output = poll_run(run, cancelled)
#     if output.region_count < 2:
#         raise EngineError("no piece around the click passes the border check")
#     split = labels.copy()
#     split[region_faces[output.labels == output.labels[sub_seed]]] = labels.max() + 1
#     return SplitRegion(split, output.piece)


# # splits the clicked region along the closed edge loop through one edge of the seed face
# def split_loop_job(
#     segment_command,
#     workdir,
#     positions,
#     corners,
#     totals,
#     labels,
#     seed,
#     corner,
#     cancelled=None,
# ):
#     faces = faces_from_arrays(corners, totals)
#     face_pairs = edge_face_pairs(positions, corners, totals)
#     # the loop runs over the whole loose part, so it can close through other regions
#     part = lowest_index_part_labels(
#         len(faces), numpy.stack([face_pairs.first, face_pairs.second], axis=1)
#     )
#     part_faces = numpy.flatnonzero(part == part[seed])
#     sub_verts, sub_faces = submesh(positions.tolist(), faces, part_faces.tolist())
#     sub_seed = int(numpy.searchsorted(part_faces, seed))
#     run = start_segmentation(
#         segment_command,
#         workdir,
#         sub_verts,
#         sub_faces,
#         seed=sub_seed,
#         loop_corner=corner,
#     )
#     output = poll_run(run, cancelled)
#     in_region = labels[part_faces] == labels[seed]
#     seed_side = output.labels == output.labels[sub_seed]
#     if not (in_region & ~seed_side).any():
#         raise EngineError("the edge loop does not cut the clicked region")
#     split = labels.copy()
#     split[part_faces[in_region & seed_side]] = labels.max() + 1
#     return split
