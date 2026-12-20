import bpy

from .utils.mesh import write_face_flags

# faces the isolate modifier deletes, geometry nodes can't read attributes named with a leading dot
HIDDEN_ATTRIBUTE = "uvgami_hidden"
ISOLATE_NAME = "UVgami Isolate"


def _isolate_node_group():
    group = bpy.data.node_groups.get(ISOLATE_NAME)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(ISOLATE_NAME, "GeometryNodeTree")
    for in_out in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            "Geometry", in_out=in_out, socket_type="NodeSocketGeometry"
        )
    nodes = group.nodes
    group_input = nodes.new("NodeGroupInput")
    group_output = nodes.new("NodeGroupOutput")
    hidden = nodes.new("GeometryNodeInputNamedAttribute")
    hidden.data_type = "BOOLEAN"
    hidden.inputs["Name"].default_value = HIDDEN_ATTRIBUTE
    delete = nodes.new("GeometryNodeDeleteGeometry")
    delete.domain = "FACE"
    group.links.new(group_input.outputs[0], delete.inputs["Geometry"])
    group.links.new(hidden.outputs["Attribute"], delete.inputs["Selection"])
    group.links.new(delete.outputs[0], group_output.inputs[0])
    return group


def isolate_faces(obj, hidden):
    mesh = obj.data
    write_face_flags(mesh, HIDDEN_ATTRIBUTE, hidden)
    mesh.update()
    if obj.modifiers.get(ISOLATE_NAME) is not None:
        return
    modifier = obj.modifiers.new(ISOLATE_NAME, "NODES")
    modifier.node_group = _isolate_node_group()
    modifier.show_render = False
    obj.modifiers.move(len(obj.modifiers) - 1, 0)


def remove_isolation(obj):
    modifier = obj.modifiers.get(ISOLATE_NAME)
    if modifier is not None:
        obj.modifiers.remove(modifier)
    attribute = obj.data.attributes.get(HIDDEN_ATTRIBUTE)
    if attribute is not None:
        obj.data.attributes.remove(attribute)
    group = bpy.data.node_groups.get(ISOLATE_NAME)
    if group is not None and group.users == 0:
        bpy.data.node_groups.remove(group)
