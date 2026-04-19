"""
plinth_any_mesh.py
──────────────────
Adds a plinth strip around the base (and optionally top) of any selected mesh.
Corners are properly mitered — no gaps or overlaps.

HOW TO USE
  Install via Edit > Preferences > Add-ons > Install, then enable "Plinth Tool".
  A panel appears in the N-panel → Misc tab → Plinth Tool section.

The plinth is created as a new object named "<original>_Plinth".

REQUIREMENTS
  - The mesh must have a clear floor/ceiling level
  - Works best on clean architectural meshes with upright walls
  - Object can have any rotation/scale (applied automatically)
"""

bl_info = {
    "name":        "Plinth Tool",
    "author":      "Dasha",
    "version":     (1, 0, 0),
    "blender":     (3, 0, 0),
    "location":    "View3D › N-panel › Misc › Plinth Tool",
    "description": "Generate mitered plinth strips around any mesh — floor, cornice, or stair.",
    "category":    "Mesh",
}

import bpy
import bmesh
from mathutils import Vector
from collections import defaultdict


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _get_floor_z(bm):
    return min(v.co.z for v in bm.verts)


def _get_ceiling_z(bm):
    return max(v.co.z for v in bm.verts)


def _perimeter_edges_at_z(bm, target_z, tol):
    result = []
    for edge in bm.edges:
        v0, v1 = edge.verts
        if abs(v0.co.z - target_z) > tol or abs(v1.co.z - target_z) > tol:
            continue
        if any(abs(f.normal.z) < 0.5 for f in edge.link_faces):
            result.append(edge)
    return result


def _wall_normal_for_edge(edge):
    nx, ny, count = 0.0, 0.0, 0
    for face in edge.link_faces:
        if abs(face.normal.z) < 0.5:
            nx += face.normal.x
            ny += face.normal.y
            count += 1
    if count == 0:
        return Vector((0.0, 1.0))
    n = Vector((nx / count, ny / count))
    if n.length > 1e-6:
        n.normalize()
    return n


def _build_edge_loops(edges):
    adj = defaultdict(list)
    for edge in edges:
        v0, v1 = edge.verts
        adj[v0.index].append((v1, edge))
        adj[v1.index].append((v0, edge))

    visited = set()
    loops   = []

    for start_edge in edges:
        if id(start_edge) in visited:
            continue
        visited.add(id(start_edge))

        v0, v1  = start_edge.verts
        chain_v = [v0, v1]
        chain_e = [start_edge]

        cur = v1
        while True:
            cands = [(v, e) for v, e in adj[cur.index] if id(e) not in visited]
            if len(cands) != 1:
                break
            nv, ne = cands[0]
            visited.add(id(ne))
            chain_v.append(nv)
            chain_e.append(ne)
            cur = nv

        closing_edge = None
        for v, e in adj[chain_v[-1].index]:
            if v.index == chain_v[0].index and id(e) not in visited:
                closing_edge = e
                break
        is_closed = closing_edge is not None
        if is_closed:
            visited.add(id(closing_edge))
            chain_e.append(closing_edge)
        else:
            cur = v0
            while True:
                cands = [(v, e) for v, e in adj[cur.index] if id(e) not in visited]
                if len(cands) != 1:
                    break
                nv, ne = cands[0]
                visited.add(id(ne))
                chain_v.insert(0, nv)
                chain_e.insert(0, ne)
                cur = nv

        loops.append(([v.co.copy() for v in chain_v],
                      [_wall_normal_for_edge(e) for e in chain_e],
                      is_closed))
    return loops


def _stair_edges(bm, floor_z, ceil_z, tol):
    """Find *horizontal* edges at intermediate heights that border a wall face.
    Only edges where both verts share the same Z (within tol) are included —
    this excludes vertical riser edges and slanted edges that would corrupt the loops."""
    result = []
    for edge in bm.edges:
        v0, v1 = edge.verts
        # Must be horizontal — both verts at the same Z within tolerance
        if abs(v0.co.z - v1.co.z) > tol:
            continue
        z = (v0.co.z + v1.co.z) * 0.5
        # Not at floor or ceiling level
        if abs(z - floor_z) <= tol:
            continue
        if abs(z - ceil_z) <= tol:
            continue
        # Must touch at least one vertical wall face
        if any(abs(f.normal.z) < 0.5 for f in edge.link_faces):
            result.append(edge)
    return result


def _miter_offset(n1, n2, thickness):
    bisector = n1 + n2
    if bisector.length < 1e-6:
        return n1 * thickness
    bisector.normalize()
    denom = bisector.dot(n1)
    if abs(denom) < 1e-6:
        return n1 * thickness
    return bisector * (thickness / denom)


def _build_plinth_geometry(loops, z_base, height, thickness, flip, top=False):
    sign = 1.0 if flip else -1.0
    z0, z1 = (z_base - height, z_base) if top else (z_base, z_base + height)

    all_v, all_f = [], []
    for vert_positions, edge_normals, is_closed in loops:
        n, ne = len(vert_positions), len(edge_normals)
        if n < 2:
            continue

        miter = []
        for i in range(n):
            if is_closed:
                ox = _miter_offset(edge_normals[(i-1) % ne],
                                   edge_normals[i % ne], thickness) * sign
            elif i == 0:
                ox = edge_normals[0] * (thickness * sign)
            elif i == n - 1:
                ox = edge_normals[ne - 1] * (thickness * sign)
            else:
                ox = _miter_offset(edge_normals[i-1], edge_normals[i], thickness) * sign
            miter.append(ox)

        base = len(all_v)
        for i, pos in enumerate(vert_positions):
            ox, oy = miter[i].x, miter[i].y
            x,  y  = pos.x, pos.y
            all_v += [(x, y, z0), (x, y, z1),
                      (x+ox, y+oy, z0), (x+ox, y+oy, z1)]

        for i in range(n if is_closed else n - 1):
            j  = (i + 1) % n
            b0 = base + i * 4
            b1 = base + j * 4
            all_f.append((b0+2, b0+3, b1+3, b1+2))
            all_f.append((b0+0, b0+2, b1+2, b1+0))
            all_f.append((b0+1, b1+1, b1+3, b0+3))

        if not is_closed:
            bs, be = base, base + (n-1)*4
            all_f.append((bs+0, bs+1, bs+3, bs+2))
            all_f.append((be+2, be+3, be+1, be+0))

    return all_v, all_f


def _build_stair_plinth_geometry(loops, height, thickness, flip):
    """Like _build_plinth_geometry but uses the Z from each vertex position
    rather than a fixed floor Z — the plinth strip follows the stair step profile."""
    sign = 1.0 if flip else -1.0
    all_v, all_f = [], []

    for vert_positions, edge_normals, is_closed in loops:
        n, ne = len(vert_positions), len(edge_normals)
        if n < 2:
            continue

        miter = []
        for i in range(n):
            if is_closed:
                ox = _miter_offset(edge_normals[(i-1) % ne],
                                   edge_normals[i % ne], thickness) * sign
            elif i == 0:
                ox = edge_normals[0] * (thickness * sign)
            elif i == n - 1:
                ox = edge_normals[ne - 1] * (thickness * sign)
            else:
                ox = _miter_offset(edge_normals[i-1], edge_normals[i], thickness) * sign
            miter.append(ox)

        base = len(all_v)
        for i, pos in enumerate(vert_positions):
            ox, oy = miter[i].x, miter[i].y
            x, y, z = pos.x, pos.y, pos.z
            all_v += [(x,    y,    z),          (x,    y,    z + height),
                      (x+ox, y+oy, z),          (x+ox, y+oy, z + height)]

        for i in range(n if is_closed else n - 1):
            j  = (i + 1) % n
            b0 = base + i * 4
            b1 = base + j * 4
            all_f.append((b0+2, b0+3, b1+3, b1+2))   # front
            all_f.append((b0+0, b0+2, b1+2, b1+0))   # top
            all_f.append((b0+1, b1+1, b1+3, b0+3))   # back

        if not is_closed:
            bs, be = base, base + (n-1)*4
            all_f.append((bs+0, bs+1, bs+3, bs+2))
            all_f.append((be+2, be+3, be+1, be+0))

    return all_v, all_f


# ── UV helpers ────────────────────────────────────────────────────────────────

def _uv_density(obj, mat_index=None):
    me = obj.data
    if not me.uv_layers.active:
        return None
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_lay = bm.loops.layers.uv.active
    mw = obj.matrix_world
    total_world = total_uv = 0.0
    for face in bm.faces:
        if mat_index is not None and face.material_index != mat_index:
            continue
        vw = [mw @ v.co for v in face.verts]
        if len(vw) >= 3:
            v0 = vw[0]
            for i in range(1, len(vw) - 1):
                total_world += ((vw[i]-v0).cross(vw[i+1]-v0)).length * 0.5
        uvs = [loop[uv_lay].uv for loop in face.loops]
        a = 0.0
        for i in range(len(uvs)):
            j = (i + 1) % len(uvs)
            a += uvs[i].x * uvs[j].y - uvs[j].x * uvs[i].y
        total_uv += abs(a) * 0.5
    bm.free()
    if total_world < 1e-12 or total_uv < 1e-12:
        return None
    return (total_uv / total_world) ** 0.5


def _scale_uvs_of_obj(obj, factor, mat_index=None):
    me = obj.data
    if not me.uv_layers.active:
        return 0
    uv_data = me.uv_layers.active.data
    if mat_index is None:
        for uv_loop in uv_data:
            uv_loop.uv *= factor
    else:
        for poly in me.polygons:
            if poly.material_index != mat_index:
                continue
            for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
                uv_data[li].uv *= factor
    me.update()
    return 1


# ── Main generate function ────────────────────────────────────────────────────

def run(ps):
    """ps = PlinthSettings property group instance."""
    obj = bpy.context.active_object
    if obj is None or obj.type != 'MESH':
        raise RuntimeError("Select a mesh object first.")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj  = obj.evaluated_get(depsgraph)
    mesh_src  = eval_obj.to_mesh()

    bm = bmesh.new()
    bm.from_mesh(mesh_src)
    bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    floor_z = _get_floor_z(bm)
    ceil_z  = _get_ceiling_z(bm)
    tol     = ps.z_tolerance

    all_verts, all_faces = [], []
    bottom_face_count = top_face_count = stair_face_count = 0

    if ps.add_bottom:
        edges = _perimeter_edges_at_z(bm, floor_z, tol)
        if not edges:
            bm.free(); eval_obj.to_mesh_clear()
            raise RuntimeError("No floor-level edges found. Check Z Tolerance.")
        v, f = _build_plinth_geometry(_build_edge_loops(edges), floor_z,
                                      ps.bottom_height, ps.bottom_thickness,
                                      ps.bottom_flip, top=False)
        off = len(all_verts)
        all_verts.extend(v)
        all_faces.extend(tuple(i + off for i in face) for face in f)
        bottom_face_count = len(f)

    if ps.add_top:
        edges = _perimeter_edges_at_z(bm, ceil_z, tol)
        if not edges:
            bm.free(); eval_obj.to_mesh_clear()
            raise RuntimeError("No ceiling-level edges found. Check Z Tolerance.")
        v, f = _build_plinth_geometry(_build_edge_loops(edges), ceil_z,
                                      ps.top_height, ps.top_thickness,
                                      ps.top_flip, top=True)
        off = len(all_verts)
        all_verts.extend(v)
        all_faces.extend(tuple(i + off for i in face) for face in f)
        top_face_count = len(f)

    if ps.add_stair:
        edges = _stair_edges(bm, floor_z, ceil_z, tol)
        if not edges:
            bm.free(); eval_obj.to_mesh_clear()
            raise RuntimeError("No stair-level edges found. "
                               "Check Z Tolerance or ensure the mesh has wall faces above floor level.")
        v, f = _build_stair_plinth_geometry(
            _build_edge_loops(edges),
            ps.stair_height, ps.stair_thickness, ps.stair_flip,
        )
        off = len(all_verts)
        all_verts.extend(v)
        all_faces.extend(tuple(i + off for i in face) for face in f)
        stair_face_count = len(f)

    bm.free()
    eval_obj.to_mesh_clear()

    if not all_verts:
        raise RuntimeError("Enable at least one plinth type.")

    plinth_base = f"{obj.name}_Plinth"
    for old in [o for o in bpy.data.objects
                if o.name == plinth_base or o.name.startswith(plinth_base + ".")]:
        old_me = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        if old_me and old_me.users == 0:
            bpy.data.meshes.remove(old_me)

    out_mesh = bpy.data.meshes.new(plinth_base)
    out_mesh.from_pydata(all_verts, [], all_faces)
    out_mesh.update()

    bm2 = bmesh.new()
    bm2.from_mesh(out_mesh)
    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)
    bm2.to_mesh(out_mesh)
    bm2.free()

    out_obj = bpy.data.objects.new(plinth_base, out_mesh)
    bpy.context.collection.objects.link(out_obj)

    # ── Assign materials with correct face material_index ─────────────────
    mat_b = ps.bottom_material
    mat_t = ps.top_material
    mat_s = ps.stair_material

    # Build deduplicated slot list
    slots  = []
    slot_b = slot_t = slot_s = None

    def _add_mat(mat):
        if mat in slots:
            return slots.index(mat)
        slots.append(mat)
        return len(slots) - 1

    if mat_b: slot_b = _add_mat(mat_b)
    if mat_t: slot_t = _add_mat(mat_t)
    if mat_s: slot_s = _add_mat(mat_s)

    for mat in slots:
        out_mesh.materials.append(mat)

    # Assign face indices — bottom, then top, then stair
    top_start   = bottom_face_count
    stair_start = bottom_face_count + top_face_count
    if slot_b is not None or slot_t is not None or slot_s is not None:
        for fi, poly in enumerate(out_mesh.polygons):
            if fi < top_start:
                poly.material_index = slot_b if slot_b is not None else 0
            elif fi < stair_start:
                poly.material_index = slot_t if slot_t is not None else 0
            else:
                poly.material_index = slot_s if slot_s is not None else 0

    if ps.auto_unwrap:
        if ps.uv_mode == 'PER_FACE':
            _apply_per_face_uv(out_obj, ps.uv_tiling)
        else:
            _apply_cube_uv(out_obj, ps.uv_tiling)

    # Store plinth name so the UV tiling slider can update it in real time
    ps.last_plinth_name = out_obj.name

    # Keep the source object active so re-generating works correctly
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    print(f"[plinth_any_mesh] Done — '{out_obj.name}'")
    return out_obj.name


# ── UV helpers (must be defined before PlinthSettings uses them as callbacks) ─

def _apply_cube_uv(obj, tiling, mat_index=None):
    """Cube/box UV projection implemented in pure Python — no operators, no context issues.
    Projects each face onto the world-axis plane most aligned with its normal."""
    _apply_uv_tiling_fast(obj, tiling, mat_index)


def _apply_uv_tiling_fast(obj, tiling, mat_index=None):
    """Fast in-place UV re-projection — no mode switching, safe to call from update callbacks."""
    me = obj.data
    me.update()
    if len(me.loops) == 0:
        return
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
        me.update()
    uv = me.uv_layers.active
    if uv is None or len(uv.data) == 0:
        return
    sc = tiling
    for poly in me.polygons:
        if mat_index is not None and poly.material_index != mat_index:
            continue
        n  = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
            co = me.vertices[me.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                uv.data[li].uv = (co.x * sc, co.y * sc)
            elif ax >= ay:
                uv.data[li].uv = (co.y * sc, co.z * sc)
            else:
                uv.data[li].uv = (co.x * sc, co.z * sc)
    me.update()


def _apply_per_face_uv(obj, tiling, mat_index=None):
    """Per-face planar projection — each face is its own UV island.

    U = longest edge of the face (picks the 'along wall' direction automatically,
        regardless of which way the wall runs in world space).
    V = cross(U, normal), flipped so it always points generally upward
        (or along +Y for horizontal faces) — keeps all islands consistently oriented.

    Uses bmesh so mesh data is always fully loaded, avoiding index errors."""
    me       = obj.data
    in_edit  = (obj.mode == 'EDIT')
    bm       = bmesh.from_edit_mesh(me) if in_edit else bmesh.new()
    if not in_edit:
        bm.from_mesh(me)

    uv_lay = bm.loops.layers.uv.verify()

    UP  = Vector((0.0, 0.0, 1.0))
    FWD = Vector((0.0, 1.0, 0.0))

    for face in bm.faces:
        if mat_index is not None and face.material_index != mat_index:
            continue

        n = face.normal
        if n.length < 1e-8:
            continue
        n = n.normalized()

        vcos = [loop.vert.co for loop in face.loops]

        # U direction: for vertical faces (walls) derive it directly from the
        # face normal so every face gets the exact same canonical "along wall"
        # direction — UP × normal — regardless of edge winding order.
        # For near-horizontal faces fall back to the longest edge, then
        # canonicalise it against FWD so top/bottom islands are consistent too.
        canonical_u = UP.cross(n)
        if canonical_u.length > 1e-6:
            # Vertical / wall face — use UP × N directly; no edge ambiguity.
            tangent = canonical_u.normalized()
        else:
            # Horizontal face — longest edge, then align to +Y.
            tangent = max((vcos[(i + 1) % len(vcos)] - vcos[i] for i in range(len(vcos))),
                          key=lambda e: e.length)
            tangent = tangent.normalized() if tangent.length > 1e-8 else Vector((1.0, 0.0, 0.0))
            if tangent.dot(FWD) < 0.0:
                tangent = -tangent

        # V = perpendicular within the face plane
        bitangent = tangent.cross(n)
        if bitangent.length < 1e-8:
            bitangent = UP.copy()
        else:
            bitangent = bitangent.normalized()
            ref = UP if abs(n.dot(UP)) < 0.7 else FWD
            if bitangent.dot(ref) < 0.0:
                bitangent = -bitangent

        origin = vcos[0]
        for loop in face.loops:
            rel = loop.vert.co - origin
            loop[uv_lay].uv = (rel.dot(tangent) * tiling, rel.dot(bitangent) * tiling)

    if in_edit:
        bmesh.update_edit_mesh(me)
    else:
        bm.to_mesh(me)
        bm.free()
        me.update()


def _cb_uv_tiling(self, context):
    """Update callback: rescale UVs in real time.
    Targets all selected mesh objects; falls back to last_plinth_name if nothing is selected."""
    targets = [o for o in context.selected_objects if o.type == 'MESH']
    if not targets:
        plinth_obj = bpy.data.objects.get(self.last_plinth_name)
        if plinth_obj and plinth_obj.type == 'MESH':
            targets = [plinth_obj]
    apply = _apply_per_face_uv if self.uv_mode == 'PER_FACE' else _apply_uv_tiling_fast
    for obj in targets:
        mat_index = obj.active_material_index if self.uv_mat_filter else None
        apply(obj, self.uv_tiling, mat_index)


# ── Settings property group ───────────────────────────────────────────────────

class PlinthSettings(bpy.types.PropertyGroup):
    # Bottom
    add_bottom        : bpy.props.BoolProperty(name="Bottom Plinth", default=True)
    bottom_height     : bpy.props.FloatProperty(name="Height",     default=0.10,  min=0.001, max=2.0,  unit='LENGTH')
    bottom_thickness  : bpy.props.FloatProperty(name="Thickness",  default=0.012, min=0.001, max=1.0,  unit='LENGTH')
    bottom_flip       : bpy.props.BoolProperty(name="Flip Direction", default=False)
    bottom_material   : bpy.props.PointerProperty(name="Material", type=bpy.types.Material)
    # Stair
    add_stair         : bpy.props.BoolProperty(name="Stair Plinth", default=False)
    stair_height      : bpy.props.FloatProperty(name="Height",    default=0.10,  min=0.001, max=2.0, unit='LENGTH')
    stair_thickness   : bpy.props.FloatProperty(name="Thickness", default=0.012, min=0.001, max=1.0, unit='LENGTH')
    stair_flip        : bpy.props.BoolProperty(name="Flip Direction", default=False)
    stair_material    : bpy.props.PointerProperty(name="Material", type=bpy.types.Material)
    # Top
    add_top           : bpy.props.BoolProperty(name="Top Plinth", default=False)
    top_height        : bpy.props.FloatProperty(name="Height",     default=0.10,  min=0.001, max=2.0,  unit='LENGTH')
    top_thickness     : bpy.props.FloatProperty(name="Thickness",  default=0.012, min=0.001, max=1.0,  unit='LENGTH')
    top_flip          : bpy.props.BoolProperty(name="Flip Direction", default=False)
    top_material      : bpy.props.PointerProperty(name="Material", type=bpy.types.Material)
    # General
    z_tolerance       : bpy.props.FloatProperty(name="Z Tolerance", default=0.015, min=0.0001, max=0.5, unit='LENGTH')
    # UV
    auto_unwrap       : bpy.props.BoolProperty(name="Auto Unwrap after Generate", default=True)
    uv_mat_filter     : bpy.props.BoolProperty(
        name="Active Material Only",
        description="Apply UV operations only to faces that use the active material slot",
        default=False,
    )
    uv_mode           : bpy.props.EnumProperty(
        name="UV Mode",
        description="How UVs are projected onto the plinth",
        items=[
            ('PER_FACE', "Per-Face",
             "Each face projected along its own plane — clean, no stretching, consistent scale"),
            ('CUBE',     "Cube",
             "Box/cube projection from world axes — faster but can misalign on angled walls"),
        ],
        default='PER_FACE',
    )
    uv_tiling         : bpy.props.FloatProperty(name="UV Tiling", default=1.0, min=0.001, soft_max=20.0,
                                                 update=_cb_uv_tiling)
    # Internal — name of the last generated plinth object, used by the UV update callback
    last_plinth_name  : bpy.props.StringProperty(name="", default="")


# ── Operators ─────────────────────────────────────────────────────────────────

class PLINTH_OT_generate(bpy.types.Operator):
    """Generate or re-generate plinth on the active mesh object"""
    bl_idname  = "plinth.generate"
    bl_label   = "Generate Plinth"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ps = context.scene.plinth_settings
        try:
            name = run(ps)
            self.report({'INFO'}, f"Plinth created: {name}")
        except RuntimeError as e:
            self.report({'ERROR'}, str(e))
        return {'FINISHED'}


class PLINTH_OT_unify_uv(bpy.types.Operator):
    """Scale UVs on all selected meshes to match the texel density of the active object"""
    bl_idname  = "plinth.unify_uv"
    bl_label   = "Unify UV Scale to Active"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ps  = context.scene.plinth_settings
        ref = context.active_object
        if ref is None or ref.type != 'MESH':
            self.report({'ERROR'}, "Active object must be a mesh.")
            return {'CANCELLED'}
        mat_index = ref.active_material_index if ps.uv_mat_filter else None
        ref_d = _uv_density(ref, mat_index)
        if not ref_d:
            self.report({'ERROR'}, "Active object has no UV map or zero UV area.")
            return {'CANCELLED'}
        adjusted = skipped = 0
        for obj in context.selected_objects:
            if obj is ref or obj.type != 'MESH':
                continue
            obj_mat = obj.active_material_index if ps.uv_mat_filter else None
            d = _uv_density(obj, obj_mat)
            if not d:
                skipped += 1
                continue
            _scale_uvs_of_obj(obj, ref_d / d, obj_mat)
            adjusted += 1
        msg = f"Unified {adjusted} object(s) to match '{ref.name}'"
        if skipped:
            msg += f"  ({skipped} skipped — no UVs)"
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class PLINTH_OT_scale_uv(bpy.types.Operator):
    """Uniformly scale all UV coordinates on all selected mesh objects.
Live preview: drag the slider and UVs update instantly in the viewport."""
    bl_idname  = "plinth.scale_uv"
    bl_label   = "Scale UVs"
    bl_options = {'REGISTER', 'UNDO'}

    factor: bpy.props.FloatProperty(
        name="Scale Factor",
        description=">1 tiles more frequently, <1 tiles less",
        default=2.0, min=0.001, soft_max=100.0,
    )

    # ── helpers ──────────────────────────────────────────────────────────────

    def _snapshot(self, context):
        """Cache the current UV coords of every selected mesh so we can
        re-apply cleanly from them each time the factor changes."""
        self._originals = []
        for obj in context.selected_objects:
            if obj.type != 'MESH':
                continue
            uv_layer = obj.data.uv_layers.active
            if not uv_layer:
                continue
            self._originals.append(
                (obj, [loop.uv.copy() for loop in uv_layer.data])
            )

    def _apply(self):
        """Reproject UVs from the snapshot multiplied by the current factor.
        When _mat_index is set, only loops of matching polygons are scaled;
        the rest are restored to their original values."""
        f = self.factor
        mat_index = getattr(self, '_mat_index', None)
        for obj, orig_uvs in self._originals:
            uv_layer = obj.data.uv_layers.active
            if not uv_layer:
                continue
            uv_data = uv_layer.data
            if mat_index is None:
                for loop, orig in zip(uv_data, orig_uvs):
                    loop.uv = orig * f
            else:
                # Restore everything to original first, then scale filtered polys
                for loop, orig in zip(uv_data, orig_uvs):
                    loop.uv = orig.copy()
                n_orig = len(orig_uvs)
                for poly in obj.data.polygons:
                    if poly.material_index != mat_index:
                        continue
                    for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
                        if li < n_orig:
                            uv_data[li].uv = orig_uvs[li] * f
            obj.data.update()

    # ── operator interface ────────────────────────────────────────────────────

    def invoke(self, context, event):
        ps = context.scene.plinth_settings
        self._mat_index = context.active_object.active_material_index \
                          if (ps.uv_mat_filter and context.active_object) else None
        self._snapshot(context)
        return context.window_manager.invoke_props_dialog(self)

    def check(self, context):
        """Called by Blender on every property change inside the dialog —
        this is what makes the live preview work."""
        self._apply()
        return True   # True = redraw the dialog

    def execute(self, context):
        if hasattr(self, '_originals'):
            # Already live-previewed; just finalise
            self._apply()
        else:
            # Called from a script / F3 without invoke — fall back to simple scale
            for obj in context.selected_objects:
                if obj.type == 'MESH':
                    _scale_uvs_of_obj(obj, self.factor)
        count = len(getattr(self, '_originals', []))
        self.report({'INFO'}, f"Scaled UVs on {count} object(s) ×{self.factor:.3f}")
        return {'FINISHED'}


class PLINTH_OT_unwrap_uv(bpy.types.Operator):
    """Apply cube-projection UVs to all selected mesh objects"""
    bl_idname  = "plinth.unwrap_uv"
    bl_label   = "Unwrap UVs (Cube Projection)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ps           = context.scene.plinth_settings
        prev_active  = context.view_layer.objects.active
        targets      = [o for o in context.selected_objects if o.type == 'MESH']
        for obj in targets:
            mat_index = obj.active_material_index if ps.uv_mat_filter else None
            _apply_cube_uv(obj, ps.uv_tiling, mat_index)
        if prev_active:
            context.view_layer.objects.active = prev_active
        self.report({'INFO'}, f"UV unwrapped {len(targets)} object(s)  (tiling {ps.uv_tiling:.3f})")
        return {'FINISHED'}


class PLINTH_OT_unwrap_per_face(bpy.types.Operator):
    """Apply per-face planar UV projection to all selected mesh objects.
Each face is projected along its own local plane (U = first edge, V = normal × U).
All faces share the same world-space texel density — no stretching, no misalignment."""
    bl_idname  = "plinth.unwrap_per_face"
    bl_label   = "Unwrap UVs (Per-Face)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ps      = context.scene.plinth_settings
        targets = [o for o in context.selected_objects if o.type == 'MESH']
        for obj in targets:
            mat_index = obj.active_material_index if ps.uv_mat_filter else None
            _apply_per_face_uv(obj, ps.uv_tiling, mat_index)
        self.report({'INFO'}, f"Per-face UV applied to {len(targets)} object(s)  (tiling {ps.uv_tiling:.3f})")
        return {'FINISHED'}


# ── Panel ─────────────────────────────────────────────────────────────────────

class PLINTH_PT_panel(bpy.types.Panel):
    """Plinth Tool sidebar panel"""
    bl_label        = "Plinth Tool"
    bl_idname       = "PLINTH_PT_panel"
    bl_space_type   = "VIEW_3D"
    bl_region_type  = "UI"
    bl_category     = "Misc"

    def draw(self, context):
        layout = self.layout
        ps     = context.scene.plinth_settings

        obj = context.active_object
        if obj and obj.type == 'MESH':
            layout.label(text=f"Target: {obj.name}", icon="MESH_DATA")
        else:
            layout.label(text="Select a mesh object", icon="ERROR")
            return

        # ── Bottom plinth ─────────────────────────────────────────────────
        box = layout.box()
        row = box.row()
        row.prop(ps, "add_bottom", text="Bottom Plinth", toggle=True, icon="TRIA_UP")
        if ps.add_bottom:
            col = box.column(align=True)
            col.prop(ps, "bottom_height")
            col.prop(ps, "bottom_thickness")
            col.prop(ps, "bottom_flip")
            col.separator()
            col.prop(ps, "bottom_material", icon="MATERIAL")

        # ── Stair plinth ──────────────────────────────────────────────────
        box = layout.box()
        row = box.row()
        row.prop(ps, "add_stair", text="Stair Plinth", toggle=True, icon="MOD_ARRAY")
        if ps.add_stair:
            col = box.column(align=True)
            col.prop(ps, "stair_height")
            col.prop(ps, "stair_thickness")
            col.prop(ps, "stair_flip")
            col.separator()
            col.prop(ps, "stair_material", icon="MATERIAL")

        # ── Top plinth ────────────────────────────────────────────────────
        box = layout.box()
        row = box.row()
        row.prop(ps, "add_top", text="Top Plinth  (cornice)", toggle=True, icon="TRIA_DOWN")
        if ps.add_top:
            col = box.column(align=True)
            col.prop(ps, "top_height")
            col.prop(ps, "top_thickness")
            col.prop(ps, "top_flip")
            col.separator()
            col.prop(ps, "top_material", icon="MATERIAL")

        # ── General ───────────────────────────────────────────────────────
        box = layout.box()
        box.label(text="General", icon="PREFERENCES")
        col = box.column(align=True)
        col.prop(ps, "z_tolerance")
        col.separator()
        col.prop(ps, "auto_unwrap")
        sub = col.column(align=True)
        sub.enabled = ps.auto_unwrap
        sub.prop(ps, "uv_mode", text="Mode")
        sub.prop(ps, "uv_tiling")

        layout.separator()
        layout.operator("plinth.generate", text="Generate Plinth", icon="MOD_SOLIDIFY")

        # ── UV Tools ─────────────────────────────────────────────────────
        layout.separator()
        box = layout.box()
        box.label(text="UV Tools", icon="UV")
        col = box.column(align=True)
        # Material filter toggle
        row = col.row(align=True)
        row.prop(ps, "uv_mat_filter", text="", icon="MATERIAL")
        sub = row.row()
        sub.enabled = False  # just a label, not interactive
        if ps.uv_mat_filter and context.active_object and context.active_object.active_material:
            sub.label(text=f"Active mat: {context.active_object.active_material.name}")
        else:
            sub.label(text="Active Material Only")
        col.separator(factor=0.5)
        col.label(text="Works on all selected objects:")
        col.operator("plinth.unwrap_per_face", text="Unwrap  (per-face)",         icon="FACE_MAPS")
        col.operator("plinth.unwrap_uv",       text="Unwrap  (cube projection)",  icon="MOD_UVPROJECT")
        col.operator("plinth.unify_uv",        text="Unify Scale  (match active)", icon="ZOOM_ALL")
        col.operator("plinth.scale_uv",        text="Scale UVs…",                 icon="FULLSCREEN_ENTER")


# ── Registration ──────────────────────────────────────────────────────────────

_classes = (PlinthSettings, PLINTH_OT_generate, PLINTH_OT_unwrap_uv,
            PLINTH_OT_unwrap_per_face, PLINTH_OT_unify_uv, PLINTH_OT_scale_uv,
            PLINTH_PT_panel)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.plinth_settings = bpy.props.PointerProperty(type=PlinthSettings)


def unregister():
    if hasattr(bpy.types.Scene, "plinth_settings"):
        del bpy.types.Scene.plinth_settings
    for cls in reversed(_classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass


if __name__ == "__main__":
    register()
