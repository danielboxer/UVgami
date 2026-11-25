def split_vertices_path(output_path):
    return output_path.with_name(f"{output_path.stem}_split_vertices")


def read_split_vertices(output_path):
    path = split_vertices_path(output_path)
    # optcuts writes the file only when it split a vertex
    if not path.is_file():
        return []
    return [tuple(map(int, line.split())) for line in path.read_text().splitlines()]
