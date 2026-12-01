"""Small hand-authored shared primitives, not learned benchmark solutions."""
FOUNDATION = {
    'basic_scene': dict(code='''import bpy

def reset_scene():
    """Clear the current scene and use world coordinates in meters."""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    bpy.context.scene.unit_settings.system='METRIC'
    bpy.context.scene.unit_settings.scale_length=1.0
    bpy.context.scene.frame_set(1)
''', dependencies=[]),
    'basic_material': dict(code='''import bpy

def principled_material(name, color, roughness=0.5, metallic=0.0):
    """Create a Blender 5 Principled material from an RGB or RGBA tuple."""
    rgba=tuple(color[:3])+(float(color[3]) if len(color)>3 else 1.0,)
    material=bpy.data.materials.new(name)
    material.use_nodes=True
    material.diffuse_color=rgba
    shader=material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=rgba
    shader.inputs['Roughness'].default_value=roughness
    shader.inputs['Metallic'].default_value=metallic
    return material
''', dependencies=[]),
    'basic_primitives': dict(code='''import bpy

def box(name, center, size, material=None):
    """Create a box with explicit center and world-space dimensions in meters."""
    if len(size)!=3 or any(float(x)<=0 for x in size):
        raise ValueError('Three positive dimensions required')
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(center))
    obj=bpy.context.object
    obj.name=name
    obj.dimensions=tuple(size)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if material is not None:
        obj.data.materials.append(material)
    return obj
''', dependencies=[]),
}
