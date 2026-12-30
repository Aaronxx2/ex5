# Checks region.py on balls of known volume (4/3 x pi x radius^3), with different grays inside,
# and on small dark clots in a bright vessel. Looking at a brain does not prove that its volume is
# right. Here we know the answer.
#
#   python check_region.py                    prints the error of each ball and each clot
#   python check_region.py --image balls.png  also saves what was found, in red

import argparse
from pathlib import Path

import numpy as np

SPACING = np.array([1, 1, 1.3])  # mm, like MRHead
SHAPE = (100, 98, 78)
CENTER = np.array([49.0, 50, 38])
RADIUS = 30.0  # mm
TRUTH = 4 / 3 * np.pi * RADIUS ** 3 / 1000  # cm3
CLOTS = (4, 5, 7, 9)  # half of the width of each clot, in mm
VESSEL = 14.0  # radius, in mm


def distances():
    # From the center of the ball to each voxel, in mm: along x, y, z, and in straight line.
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), axis=-1)
    away = (grid - CENTER) * SPACING
    return away, np.linalg.norm(away, axis=-1)


def blocks(rng, side):
    # Cubes of side x side x side voxels, each one with its own gray.
    grays = rng.uniform(60, 110, [n // side + 1 for n in SHAPE])
    for axis in range(3):
        grays = np.repeat(grays, side, axis=axis)
    return grays[:SHAPE[0], :SHAPE[1], :SHAPE[2]]


def make_balls(seed=0):
    # name -> volume. The ball is always at the same place, in the black.
    rng = np.random.default_rng(seed)
    away, distance = distances()
    x, y = away[..., 0], away[..., 1]
    noise = lambda size: rng.normal(0, size, SHAPE)
    two = np.where(x > 0, 90, 70) + noise(5)  # like the white and the gray matter
    cubes = blocks(rng, 6)
    inside = {
        "one gray": np.full(SHAPE, 100),
        "noise": 100 + noise(15),
        "two grays": two,
        "four grays": np.select([(x > 0) & (y > 0), x > 0, y > 0], [105, 90, 75], 60) + noise(3),
        "from dark to bright": 85 + 25 * x / RADIUS,
        "cubes of all grays": cubes,
        "each voxel its gray": rng.uniform(60, 110, SHAPE),
    }
    air = np.abs(noise(4))
    balls = {name: np.where(distance <= RADIUS, gray, air) for name, gray in inside.items()}

    # Like a head: a dark wall of 4 mm around the ball, then a skin with the grays of the ball,
    # and 6 small bridges of 3 mm that go through the wall.
    for name, gray in (("two grays", two), ("cubes of all grays", cubes)):
        volume = np.where(distance <= RADIUS + 12, 80 + noise(8), air)
        volume = np.where(distance <= RADIUS + 4, 15 + noise(4), volume)
        for axis in range(3):
            others = np.delete(away, axis, axis=-1)
            bridge = (np.linalg.norm(others, axis=-1) < 1.5) & (distance < RADIUS + 6)
            volume[bridge] = 80
        balls[name + ", in a skin"] = np.where(distance <= RADIUS, gray, volume)
    return {name: np.asfortranarray(np.clip(np.round(volume), 0, 255).astype(np.uint8)) for name, volume in balls.items()}


def make_clot(width, off=0.0, seed=0):
    # A body in the air, a vessel full of bright blood that goes through it, and in the vessel a clot
    # with the same gray as the body (the values are the ones of a CT scan). The clot is 2 times longer
    # than wide, `off` mm away from the middle, and a stalk of 2.4 mm holds it to the wall.
    # Returns (volume, the real voxels of the clot).
    away, _ = distances()
    x, y, z = np.moveaxis(away, -1, 0)
    clot = ((x - off) / width) ** 2 + (y / width) ** 2 + (z / (2 * width)) ** 2 <= 1
    stalk = (np.hypot(y, z) <= 1.2) & (x > off) & (np.hypot(x, y) <= VESSEL)
    clot = clot & (np.hypot(x, y) <= VESSEL) | stalk
    volume = np.where(np.hypot(x, y) <= 44, 60, -1000)
    volume = np.where((np.hypot(x, y) <= VESSEL) & ~clot, 400, volume)
    for axis in range(3):  # a scanner is not perfectly sharp
        volume = (np.roll(volume, 1, axis) + 2 * volume + np.roll(volume, -1, axis)) / 4
    volume = volume + np.random.default_rng(seed).normal(0, 20, SHAPE)
    return np.asfortranarray(np.round(volume).astype(np.int16)), clot


def clot_clicks(width, count, seed=0):
    # Random voxels in the middle half of the clot: where a person clicks.
    middle = np.argwhere(np.linalg.norm(distances()[0] / [width, width, 2 * width], axis=-1) <= 0.5)
    return middle[np.random.default_rng(seed).choice(len(middle), count)]


def clicks(count, seed=0):
    # Random voxels of the ball, also near its edge.
    voxels = np.argwhere(distances()[1] <= RADIUS)
    return voxels[np.random.default_rng(seed).choice(len(voxels), count, replace=False)]


def save_image(png_path, found):
    # For each ball: the slice in the middle, and the same with the region in red.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from viewer_parts import paint, to_gray

    figure, areas = plt.subplots(3, 3, figsize=(12, 6.9), dpi=100)
    for area, (name, volume, region, size) in zip(areas.flat, found):
        layer = int(CENTER[2])
        gray = to_gray(volume[:, :, layer].T, 0, 125)
        area.imshow(np.hstack([np.repeat(gray[..., None], 3, axis=2), paint(gray, region.mask[:, :, layer].T)]))
        area.set_title(f"{name}: {size:.1f} cm³", loc="left", fontsize=11)
        area.axis("off")
    figure.suptitle(f"Real volume of the ball: {TRUTH:.1f} cm³", x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(png_path, facecolor="white")


def main(argv=None):
    from region import cubic_cm, find

    parser = argparse.ArgumentParser(description="Check the volumes of region.py on balls of known volume.")
    parser.add_argument("--clicks", type=int, default=20, help="random clicks in each ball (default 20)")
    parser.add_argument("--image", type=Path, help="save a picture of the results")
    args = parser.parse_args(argv)

    print(f"Real volume: {TRUTH:.1f} cm3. {args.clicks} random clicks in each ball.")
    found = []
    for name, volume in make_balls().items():
        regions = [find(volume, voxel) for voxel in clicks(args.clicks)]
        sizes = np.array([cubic_cm(region, SPACING) if region else 0 for region in regions])
        worst = np.max(np.abs(sizes / TRUTH - 1)) * 100
        print(f"{name:32} from {sizes.min():6.1f} to {sizes.max():6.1f} cm3, biggest error {worst:5.1f}%", flush=True)
        found.append((name, volume, regions[0], sizes[0]))
    for width in CLOTS:
        volume, clot = make_clot(width)
        truth = clot.sum() * np.prod(SPACING) / 1000
        regions = [find(volume, voxel) for voxel in clot_clicks(width, args.clicks)]
        sizes = np.array([cubic_cm(region, SPACING) if region else 0 for region in regions])
        worst = np.max(np.abs(sizes / truth - 1)) * 100
        name = f"clot of {truth:.2f} cm3 in a vessel"
        print(f"{name:32} from {sizes.min():6.2f} to {sizes.max():6.2f} cm3, biggest error {worst:5.1f}%", flush=True)
    if args.image:
        save_image(args.image, found)


if __name__ == "__main__":
    main()
