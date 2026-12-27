# Follows a curve: many shapes in a body are not straight (a vessel, the spinal cord, or our
# croissant), and one flat cut shows only a piece of them. From a few points on the shape:
#   - follow: a plane that moves along the curve and always cuts it straight across.
#             It is a list of planes like the others, so Ex0.py makes the video.
#   - unroll: one image of the whole shape, as if the curve was a straight line.
#
# Like in trajectory.py, the points are in voxels and everything is computed in millimeters.
#
# Example (points.csv: a header x,y,z, then one point per row):
#   python curve.py croissant.nrrd points.csv planes.csv --size 80 --step 1 --image unrolled.png

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from make_planes import write_planes
from orientation import read_directions, three_slices
from slicing import length, read_smooth
from trajectory import View, corners, read_spacing, rotation


def spline(points):
    # A smooth curve through all the points (natural cubic spline, the usual one).
    # Returns (function t -> position, function t -> direction, last t). t starts at 0 and
    # grows by the distance between the points.
    points = np.array(points, dtype=float)
    if len(points) < 2:
        raise ValueError("A curve needs at least 2 points.")
    h = length(np.diff(points, axis=0))
    if np.any(h < 1e-6):
        raise ValueError("Two points of the curve, one after the other, are the same.")
    t = np.concatenate([[0], np.cumsum(h)])

    # Between two points the curve is a polynomial of degree 3. `bend` (the second derivative
    # at each point) is chosen so that the pieces join without any corner: this gives one
    # equation per point. At both ends the bend is 0.
    n = len(points)
    equations, result = np.eye(n), np.zeros((n, 3))
    for i in range(1, n - 1):
        equations[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        result[i] = 6 * ((points[i + 1] - points[i]) / h[i] - (points[i] - points[i - 1]) / h[i - 1])
    bend = np.linalg.solve(equations, result)

    def piece(at):
        i = np.clip(np.searchsorted(t, at, side="right") - 1, 0, n - 2)
        return i, (t[i + 1] - at)[:, None], (at - t[i])[:, None], h[i][:, None]

    def position(at):
        i, before, after, size = piece(at)
        return ((bend[i] * before ** 3 + bend[i + 1] * after ** 3) / (6 * size)
                + (points[i] / size - bend[i] * size / 6) * before
                + (points[i + 1] / size - bend[i + 1] * size / 6) * after)

    def direction(at):
        i, before, after, size = piece(at)
        d = ((bend[i + 1] * after ** 2 - bend[i] * before ** 2) / (2 * size)
             + (points[i + 1] - points[i]) / size - (bend[i + 1] - bend[i]) * size / 6)
        return d / length(d)[:, None]

    return position, direction, t[-1]


def best_place(points, new, spacing):
    # Where a new point goes in the list, when the points are not clicked in order: like a new
    # stop in a trip, at the place that makes the shortest detour. 0: before the first one.
    if len(points) < 2:
        return len(points)
    away = length((np.array(points, dtype=float) - new) * spacing)  # from the new point to each point
    pieces = length(np.diff(np.array(points, dtype=float), axis=0) * spacing)
    detours = [away[0], *(away[:-1] + away[1:] - pieces), away[-1]]
    return int(np.argmin(detours))


def walk(points, spacing, step):
    # A point every `step` mm along the curve: (positions in mm, directions, length of the curve in mm).
    if step <= 0:
        raise ValueError("The step must be bigger than 0.")
    position, direction, last = spline(np.array(points, dtype=float) * spacing)
    # t is not exactly the distance on the curve: measure it on 200 small pieces per point.
    t = np.linspace(0, last, 200 * len(points))
    distance = np.concatenate([[0], np.cumsum(length(np.diff(position(t), axis=0)))])
    at = np.interp(np.arange(int(distance[-1] / step + 1e-9) + 1) * step, distance, t)
    return position(at), direction(at), float(distance[-1])


def shortest_turn(u, v):
    # The smallest rotation that brings the direction u on the direction v.
    axis = np.cross(u, v)
    if length(axis) < 1e-12:
        return np.eye(3)
    return rotation(axis, np.degrees(np.arctan2(length(axis), np.dot(u, v))))


def follow(points, spacing, step, size, directions=None):
    # Views (see trajectory.py) of `size` mm, every `step` mm, always across the curve.
    # directions: the sides of the patient (orientation.py), to start with the head up.
    positions, forward, _ = walk(points, spacing, step)

    # The first plane is the usual slice that is the nearest, turned as little as possible.
    turns = []
    for cut in three_slices(directions):
        right, down = [np.eye(3)[axis] * sign for axis, sign in (cut.right, cut.down)]
        turns.append(np.stack([right, down, np.cross(right, down)], axis=1))
    turn = max(turns, key=lambda turn: abs(turn[:, 2] @ forward[0]))
    # The plane is the same from both sides: keep the side where the left is at the usual place.
    faces = forward if turn[:, 2] @ forward[0] >= 0 else -forward

    # Then each plane is the one before, turned as little as possible: the image never spins.
    views = []
    for position, face in zip(positions, faces):
        turn = shortest_turn(turn[:, 2], face) @ turn
        views.append(View(position / spacing, turn, size))
    return views


def unroll(volume, points, spacing, size, angle=0, directions=None):
    # The image of the curve made straight. Column: the distance on the curve. Row: the distance
    # from the curve, on a line of the plane that follows it (angle 0: from top to bottom).
    # Returns (image, size of a pixel in mm).
    pixel = float(np.min(spacing))
    views = follow(points, spacing, pixel, size, directions)
    centers = np.array([view.center for view in views])
    turns = np.array([view.turn for view in views])
    line = np.cos(np.radians(angle)) * turns[:, :, 1] + np.sin(np.radians(angle)) * turns[:, :, 0]
    count = int(size / pixel / 2)
    away = np.arange(-count, count + 1) * pixel  # the curve is the row in the middle
    p = centers[None] + away[:, None, None] * line[None] / spacing  # shape (rows, columns, 3)

    read = np.all((p >= 0) & (p <= np.array(volume.shape) - 1), axis=-1)
    image = np.zeros(read.shape, dtype=volume.dtype)  # outside the volume: black, like the cuts
    image[read] = read_smooth(volume, *p[read].T)
    return image, pixel


def is_points_file(csv_path):
    # A file of points starts with x,y,z. A file of planes does not (see Ex0.py).
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        return [cell.strip().lower() for cell in next(csv.reader(file), [])] == ["x", "y", "z"]


def read_points(csv_path):
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.reader(file) if any(cell.strip() for cell in row)][1:]
    try:
        points = [[float(value) for value in row[:3]] for row in rows]
    except ValueError as error:
        raise ValueError(f"{csv_path}: {error}")
    if any(len(point) != 3 or not np.all(np.isfinite(point)) for point in points):
        raise ValueError(f"{csv_path}: each row must be x,y,z.")
    return points


def main(argv=None):
    from Ex0 import load_volume, to_frame, gray_scale  # not needed by the viewer

    parser = argparse.ArgumentParser(description="Write a CSV of planes that follow a curve (distances in mm).")
    parser.add_argument("nrrd_file", type=Path)
    parser.add_argument("points_file", type=Path, help="CSV file of the points: a header, then x,y,z in voxel indices")
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--size", type=float, default=80, help="side of the plane in mm (default 80)")
    parser.add_argument("--step", type=float, default=1, help="distance between two planes in mm (default 1)")
    parser.add_argument("--image", type=Path, help="also save the unrolled image (PNG)")
    parser.add_argument("--angle", type=float, default=0, help="turn the unrolled image around the curve, in degrees")
    args = parser.parse_args(argv)

    spacing, directions = read_spacing(args.nrrd_file), read_directions(args.nrrd_file)
    points = read_points(args.points_file)
    views = follow(points, spacing, args.step, args.size, directions)
    write_planes(args.csv_file, [corners(view, spacing) for view in views])
    print(f"Curve of {walk(points, spacing, args.step)[2]:.1f} mm")
    print(f"Saved {len(views)} planes: {args.csv_file.resolve()}")
    if args.image:
        from PIL import Image
        volume = load_volume(args.nrrd_file)
        image, _ = unroll(volume, points, spacing, args.size, args.angle, directions)
        low, high = gray_scale(volume)
        Image.fromarray(to_frame(image, low, high, *image.shape)).save(args.image)
        print(f"Saved the unrolled image: {args.image.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
