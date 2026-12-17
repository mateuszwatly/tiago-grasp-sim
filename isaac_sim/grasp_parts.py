"""Procedural dishware. Each solid is convex and shares one dynamic rigid body."""
import math


SEGMENTS = 12


def dish(name, radius, height, thickness, mass, handle=None, rectangular=False):
    lip = .004 if not handle and not rectangular and name != "cup" else 0.
    reach = radius + lip
    if handle == "loop":
        reach += .065
    elif handle == "bar":
        reach += .135
    elif rectangular:
        reach *= math.sqrt(2)
    return {
        "mass_kg": mass, "target_only": True, "name": name,
        "collision": {
            "shape": "compound", "radius": radius, "height": height,
            "widths": [reach + radius if handle else 2*(radius+lip), 2*(radius+lip), height],
            "footprint_radius": reach,
            "wall": thickness, "lip": lip, "handle": handle, "rectangular": rectangular,
        },
    }


def dishware():
    specs = [
        dish("small_bowl", .061, .067, .010, .095),
        dish("bowl", .085, .083, .009, .18),
        dish("large_bowl", .106, .09, .008, .24),
        dish("cup", .041, .11, .006, .11),
        dish("mug", .046, .105, .007, .2, "loop"),
        dish("pan", .089, .06, .008, .28, "bar"),
        dish("plate", .102, .034, .007, .15),
        dish("tray", .099, .052, .008, .21, rectangular=True),
        dish("open_box", .078, .105, .007, .16, rectangular=True),
        # Unseen sizes for selection and the last curriculum stage.
        dish("deep_bowl", .094, .117, .011, .25),
        dish("wide_mug", .052, .12, .008, .24, "loop"),
        dish("wide_plate", .12, .04, .009, .25),
        dish("wide_tray", .116, .065, .008, .28, rectangular=True),
    ]
    return {spec["name"]: spec for spec in specs}


def create_compound(stage, path, shape):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    root = UsdGeom.Xform.Define(stage, path)
    root.MakeInvisible()
    radius, height, wall = shape["radius"], shape["height"], shape["wall"]
    bottom, top = -height/2, height/2

    def solid(geom):
        geom.CreateDisplayColorAttr([Gf.Vec3f(.25, .55, .74)])
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim()).CreateCollisionEnabledAttr(False)
        collision = PhysxSchema.PhysxCollisionAPI.Apply(geom.GetPrim())
        collision.CreateRestOffsetAttr(0.)
        collision.CreateContactOffsetAttr(.002)

    def box(name, center, size):
        geom = UsdGeom.Cube.Define(stage, f"{path}/{name}")
        geom.CreateSizeAttr(1.)
        geom.ClearXformOpOrder()
        geom.AddTranslateOp().Set(Gf.Vec3d(*center))
        geom.AddScaleOp().Set(Gf.Vec3f(*size))
        solid(geom)

    if shape["rectangular"]:
        box("base", (0, 0, bottom+wall/2), (2*radius, 2*radius, wall))
        for index, sign in enumerate((-1, 1)):
            offset = sign*(radius-wall/2)
            box(f"end_{index}", (offset, 0, wall/2), (wall, 2*radius, height-wall))
            box(f"side_{index}", (0, offset, wall/2), (2*(radius-wall), wall, height-wall))
    else:
        # A fan of separate trapezoidal prisms keeps the inside accessible.
        base_radius = shape.get("base_radius", radius if shape["handle"] else .84*radius)
        segments = SEGMENTS

        def prism(name, points):
            n = len(points)//2
            faces = [list(reversed(range(n))), list(range(n, 2*n))]
            for i in range(n):
                j = (i+1) % n
                faces.append([i, j, j+n, i+n])
            geom = UsdGeom.Mesh.Define(stage, f"{path}/{name}")
            geom.CreatePointsAttr().Set(points)
            geom.CreateFaceVertexCountsAttr([len(face) for face in faces])
            geom.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
            geom.CreateSubdivisionSchemeAttr("none")
            UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("convexHull")
            solid(geom)

        def point(r, i, z):
            angle = math.tau*i/segments
            return Gf.Vec3f(r*math.cos(angle), r*math.sin(angle), z)

        prism("base", [point(base_radius,i,z) for z in (bottom,bottom+wall) for i in range(segments)])
        # A flared lower wall, straight upper wall and small overhanging lip
        # provide actual contact surfaces. No face spans the opening.
        bands = [("wall", bottom+wall, base_radius, top, radius, wall)]
        lip = shape["lip"]
        if lip:
            neck = max(bottom+wall+.004, top-.032)
            bands = [("lower", bottom+wall, base_radius, neck, radius, wall),
                     ("upper", neck, radius, top-.005, radius, wall),
                     ("lip", top-.005, radius+lip, top, radius+lip, wall+lip)]
        for name, lo, r0, hi, r1, width in bands:
            for i in range(segments):
                prism(f"{name}_{i}", [
                    point(r, j, z) for z, outer in ((lo,r0), (hi,r1))
                    for r, j in ((outer,i), (outer,i+1), (outer-width,i+1), (outer-width,i))
                ])
    length = shape.get("handle_length", .052 if shape["handle"] == "loop" else .135)
    if shape["handle"] == "loop":
        for name, z in (("upper", .32*height), ("lower", -.32*height)):
            box(name, (radius+length/2, 0, z), (length, .018, .013))
        box("grip", (radius+length+.0065, 0, 0), (.013, .018, .64*height+.013))
    if shape["handle"] == "bar":
        box("grip", (radius+length/2, 0, top-.013), (length, .026, .024))


def local_sites(shape):
    """Object-frame surface point, outward axis, local span, grasp type."""
    import numpy as np
    radius, height = shape["radius"], shape["height"]
    top = height/2
    length = shape.get("handle_length", .052 if shape["handle"] == "loop" else .135)
    if shape["handle"] == "loop":
        yield [radius+length+.0065, 0, .012], [0, 1, 0], .018, "handle"
        yield [radius+length-.024, 0, .32*height], [0, 1, 0], .018, "handle"
    elif shape["handle"] == "bar":
        for distance in (.05, .08, .11):
            yield [radius+distance*(length/.135), 0, top-.013], [0, 1, 0], .026, "handle"
    r = radius-shape["wall"]/2
    segments = 4 if shape["rectangular"] else SEGMENTS
    for i in range(segments):
        angle = math.tau*(i if shape["rectangular"] else i+.5)/segments
        radial = np.array([math.cos(angle), math.sin(angle), 0.])
        if shape["handle"] and radial[0] > .85:
            continue
        tangent = np.array([-radial[1], radial[0], 0.])
        for shift in ((-.48, 0., .48) if shape["rectangular"] else (0.,)):
            mid = r if shape["rectangular"] else r*math.cos(math.pi/segments)
            point = mid*(radial+shift*tangent)
            point[2] = top
            yield point, radial, shape["wall"], "edge" if shape["rectangular"] else "rim"
