import numpy


def loop_totals(mesh):
    totals = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    return totals.astype(numpy.int64)


def loop_vertices_and_face_sizes(mesh):
    corners = numpy.empty(len(mesh.loops), dtype=numpy.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    return corners.astype(numpy.int64), loop_totals(mesh)


def vertex_position_array(mesh):
    flat = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", flat)
    return flat.reshape(-1, 3).astype(numpy.float64)


def vertex_normal_array(mesh):
    flat = numpy.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("normal", flat)
    return flat.reshape(-1, 3)
