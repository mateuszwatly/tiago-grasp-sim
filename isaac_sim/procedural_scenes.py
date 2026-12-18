"""Seeded TIAGo scene descriptions. No simulator or ML runtime required."""
import argparse
import json
import math
from pathlib import Path
import random

if __package__:
    from .grasp_parts import dishware
else:
    from grasp_parts import dishware

VERSION = 1
ASSETS = Path(__file__).resolve().parents[1] / "datasets/ycb_grocery/objects.json"
DISHES = dishware()
HELD_OUT = {"peach", "sugar_box", "wide_plate", "wide_tray"}
OVERSIZE = {"master_chef_can", "pudding_box"}
LAYOUTS = ("isolated", "table", "counter", "bin", "shelf")
# Radius, height and thickness intervals in metres. Avoid wafer-thin collision pieces.
RANGES = {
    "small_bowl": (.050,.073, .050,.080, .006,.011),
    "bowl": (.073,.097, .060,.100, .006,.012),
    "large_bowl": (.097,.135, .075,.115, .007,.013),
    "deep_bowl": (.075,.110, .105,.145, .007,.012),
    "plate": (.077,.113, .030,.046, .005,.009),
    "cup": (.033,.047, .076,.128, .005,.008),
    "mug": (.038,.051, .075,.118, .005,.010),
    "wide_mug": (.051,.064, .084,.125, .006,.011),
    "pan": (.070,.109, .044,.080, .006,.011),
    "tray": (.070,.111, .038,.078, .006,.010),
    "open_box": (.050,.092, .066,.135, .005,.011),
}
# Approximate material priors for effective mass and pad contact, not measured properties.
MATERIALS = {"plastic": (.72, .64, .93), "ceramic": (1.12, .70, 1.08),
             "metal": (1., .50, .82), "rubberized": (.9, .92, 1.22)}


def sample_target(rng, name, template, nominal):
    shape = template["collision"]
    if name not in RANGES:
        scale = 1. if nominal or name in HELD_OUT | OVERSIZE else rng.uniform(.86, 1.08)
        spec = dict(scale=scale, footprint=shape["footprint_radius"]*scale,
                    material="original", friction=rng.uniform(.65, 1.15),
                    mass_kg=template["mass_kg"]*scale**3*rng.uniform(.85,1.15))
        if shape["shape"] == "compound":
            # Held-out dishware uses its authored geometry at nominal size.
            spec["collision"] = shape.copy()
        return spec
    material = rng.choice(("metal", "rubberized") if name == "pan" else tuple(MATERIALS))
    factor, low, high = MATERIALS[material]
    limits = RANGES[name]
    r,h,w = [rng.uniform(*limits[i:i+2]) for i in (0,2,4)]
    lip = rng.uniform(.001,.008) if shape["lip"] else 0.
    base = r if shape["handle"] else rng.uniform(.73,.97)*r
    length = 0.
    if shape["handle"] == "loop":
        length = rng.uniform(.046,.070)
    elif shape["handle"] == "bar":
        length = rng.uniform(.095,.145)
    reach = r+lip
    if length:
        reach = math.hypot(r+length+(.013 if shape["handle"]=="loop" else 0.), .013)
    footprint = reach*math.sqrt(2) if shape["rectangular"] else reach
    collision = dict(shape, radius=r, height=h, wall=w, lip=lip, base_radius=base,
                     handle_length=length, footprint_radius=footprint,
                     widths=[reach+r if length else 2*reach, 2*(r+lip), h])
    # Thin shell approximation for mass relative to this object's original model.
    radius = shape["radius"]
    ratio = (r*(r+2*h)*w)/(radius*(radius+2*shape["height"])*shape["wall"])
    return dict(collision=collision, footprint=footprint, material=material,
                friction=rng.uniform(low, high),
                mass_kg=max(.045, min(.65, template["mass_kg"]*ratio*factor*rng.uniform(.9,1.1))))


def make_scene(seed, assets, target=None, layout=None, nominal=False):
    """Return all requested poses, target geometry, physical parameters and furniture."""
    rng = random.Random(seed)
    groceries = sorted(k for k,v in assets.items() if not v.get("obstacle")
                       and not v.get("target_only") and k not in HELD_OUT)
    if target is None:
        target = rng.choice(sorted(RANGES) if rng.random()<.65 else
                            [k for k in groceries if k not in OVERSIZE and k != "tuna_fish_can"])
    groceries = [k for k in groceries if k != target]
    spec = sample_target(rng, target, assets[target], nominal)
    layout = layout or rng.choices(LAYOUTS, weights=(15,35,20,15,15))[0]
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown layout {layout}")
    height = rng.uniform(.515,.585)
    depth, width = rng.uniform(.61,.71), rng.uniform(.78,.97)
    back = .76 + depth/2
    side = width/2
    walls = []

    def panel(x,y,z,dx,dy,dz):
        walls.append(dict(center=[x,y,z], size=[dx,dy,dz]))

    if layout in ("counter","bin","shelf"):
        wall = rng.uniform(.055,.105) if layout=="bin" else rng.uniform(.19,.28)
        if layout=="shelf":
            wall = rng.uniform(.405,.50)
            panel(.76+.08,0,height+wall+.01,depth-.16,width,.02)
        panel(back-.009,0,height+wall/2,.018,width,wall)
        back -= .018
        if layout in ("bin","shelf"):
            for sign in (-1,1):
                panel(.751,sign*(side-.009),height+wall/2,depth-.018,.018,wall)
            side -= .018
        if layout=="bin":
            panel(.76-depth/2+.009,0,height+wall/2,.018,2*side,wall)

    front = .76-depth/2+(.018 if layout=="bin" else 0.)
    objects = []
    count = 1 if layout=="isolated" else rng.randint(2,8)
    for slot in range(count):
        for attempt in range(120):
            kind = target if not slot else rng.choice(groceries)
            radius = spec["footprint"] if not slot else assets[kind]["collision"]["footprint_radius"]
            margin = radius+.018
            xmin, xmax = front+margin, back-margin
            ymax = side-margin
            if xmin > xmax or ymax < 0:
                continue
            if slot == 0:
                spread = .09 if layout=="isolated" else .21
                x = min(xmax,max(xmin,rng.uniform(.68-spread*.45,.68+spread*.55)))
                y = rng.uniform(-min(ymax,spread), min(ymax,spread))
            elif slot == 1 and attempt < 20:
                a = rng.uniform(-math.pi,math.pi)
                d = spec["footprint"]+radius+rng.uniform(.025,.095)
                x = objects[0]["xy"][0]+d*math.cos(a)
                y = objects[0]["xy"][1]+d*math.sin(a)
            else:
                x,y = rng.uniform(xmin,xmax), rng.uniform(-ymax,ymax)
            if not (xmin <= x <= xmax and abs(y)<=ymax):
                continue
            if all(math.dist((x,y),o["xy"]) >= radius+o["footprint"]+.025 for o in objects):
                objects.append(dict(kind=kind, xy=[x,y], yaw=rng.uniform(-math.pi,math.pi),
                                    footprint=radius))
                break
        else:
            if slot == 0:
                raise ValueError(f"No safe target position for {target}, seed {seed}")
            break
    return dict(version=VERSION, seed=seed, layout=layout, target=target, spec=spec,
                objects=objects, table_height=height, depth=depth, width=width, panels=walls,
                table_rgb=[rng.uniform(.15,.7) for _ in range(3)], light=rng.uniform(650,1500))


def focus_scene(seed, assets, target, level):
    # Start with exactly one object, arm reset and pose. Vary pose before physics.
    if level < 2:
        recipe = make_scene(810205 if level == 0 else seed, assets, target, "isolated")
        shape = assets[target]["collision"]
        recipe["spec"] = dict(collision=shape.copy(), footprint=shape["footprint_radius"],
                              material="nominal", friction=.95, mass_kg=assets[target]["mass_kg"])
        recipe["objects"][0]["footprint"] = shape["footprint_radius"]
        recipe["table_height"] = .55
        if level == 0:
            recipe["objects"][0].update(xy=[.68, 0.], yaw=0.)
        return recipe
    return make_scene(seed, assets, target, "isolated" if level < 4 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=810205)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1, help="Spacing for disjoint worker streams")
    parser.add_argument("--layout", choices=LAYOUTS)
    parser.add_argument("--fixed-bowl", action="store_true",
                        help="Repeat the first curriculum scene, including the same arm reset")
    assets = json.loads(ASSETS.read_text()) | DISHES
    parser.add_argument("--target", choices=sorted(k for k,v in assets.items() if not v.get("obstacle")))
    args = parser.parse_args()
    if args.fixed_bowl and (args.target or args.layout):
        parser.error("--fixed-bowl already specifies target and layout")
    if args.count < 1 or args.stride < 1:
        parser.error("count and stride must be positive")
    for i in range(args.count):
        seed = args.seed+i*args.stride
        scene = (focus_scene(seed, assets, "small_bowl", 0) if args.fixed_bowl
                 else make_scene(seed, assets, args.target, args.layout))
        print(json.dumps(scene, separators=(",",":"), allow_nan=False))


if __name__ == "__main__":
    main()
