# Makes CSV files of planes that follow a movement, for Ex0.py and for the viewer:
#   turn:  the plane turns around a point (the pivot), from one angle to another
#   sweep: the plane moves straight through the volume, always with the same direction
#   path:  the plane goes smoothly through a few key planes, given in a CSV file
#
# The angles and the distances are real ones (degrees and millimeters). The voxels of a
# scan are often not cubes (1 x 1 x 1.3 mm in MRHead), so 45 degrees counted in voxels is
# not 45 degrees in the head. Everything is computed in millimeters, and the corners are
# changed to voxel indices at the end, because the CSV file contains voxel indices.
#
# Examples:
#   python trajectory.py turn MRHead_1.nrrd turn.csv --pivot 120 100 65 --axis y --start 0 --stop 180 --step 2
#   python trajectory.py sweep MRHead_1.nrrd sweep.csv --view z --yaw 30 --start -60 --stop 60 --step 1
#   python trajectory.py path MRHead_1.nrrd path.csv --keys keys.csv --frames 40

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import nrrd
import numpy as np

from Ex0 import check_planes, read_planes
from make_planes import write_planes
from slicing import EPS, four_points, length

AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class View:
    # A square plane in the volume.
    center: np.ndarray  # middle of the square, in voxel indices (the pivot of the turns)
    turn: np.ndarray  # 3x3 matrix, its columns are 3 perpendicular directions of length 1, in mm:
    #                   right and down in the image, and the direction the plane faces
    size: float  # side of the square, in mm


def read_spacing(nrrd_path):
    # Size of a voxel in mm along x, y and z (1, 1, 1 if the file does not say it).
    header = nrrd.read_header(str(nrrd_path))
    if header.get("space directions") is not None:
        spacing = length(np.array(header["space directions"], dtype=float))
    else:
        spacing = np.array(header.get("spacings", [1, 1, 1]), dtype=float)
    if len(spacing) != 3 or not np.all(np.isfinite(spacing) & (spacing > 0)):
        return np.ones(3)
    return spacing


def rotation(axis, degrees):
    # Matrix that turns by `degrees` around the direction `axis` (Rodrigues' formula).
    # Right hand rule: the thumb along the axis, the fingers show the direction of the turn.
    x, y, z = np.array(axis, dtype=float) / length(np.array(axis, dtype=float))
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.radians(degrees)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def axis_and_angle(R):
    # The opposite of rotation(): the axis and the angle (0 to 180 degrees) of a matrix.
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if length(axis) > 1e-6:
        return axis / length(axis), np.degrees(angle)
    if angle < 1:
        return np.array([1.0, 0, 0]), 0.0  # no turn: any axis
    # Half a turn: the axis is the biggest column of R + 1.
    columns = (R + np.eye(3)).T
    axis = columns[np.argmax(length(columns))]
    return axis / length(axis), 180.0


def start_turn(view="z", yaw=0, pitch=0, roll=0):
    # view: the plane faces the axis x, y or z of the volume. y goes down in the image when
    # it can (in MRHead y goes from the top of the head to the neck).
    # Then yaw turns around the vertical of the image, pitch around its horizontal, and
    # roll turns the image itself.
    right, down = {"x": ("z", "y"), "y": ("z", "x"), "z": ("x", "y")}[view]
    return turned(np.eye(3)[AXES[right]], np.eye(3)[AXES[down]], yaw, pitch, roll)


def turned(right, down, yaw=0, pitch=0, roll=0):
    # The same from any two perpendicular directions of the image.
    base = np.stack([right, down, np.cross(right, down)], axis=1)
    return base @ rotation([0, 1, 0], yaw) @ rotation([1, 0, 0], pitch) @ rotation([0, 0, 1], roll)


def yaw_pitch_roll(right, down, turn):
    # The opposite of turned(): the 3 angles, in degrees, that give this turn.
    R = np.stack([right, down, np.cross(right, down)], axis=1).T @ turn
    pitch = np.arcsin(np.clip(-R[1, 2], -1, 1))
    if abs(R[1, 2]) > 1 - 1e-9:  # pitch of 90 degrees: yaw and roll do the same thing, use only yaw
        return float(np.degrees(np.arctan2(-R[2, 0], R[0, 0]))), float(np.degrees(pitch)), 0.0
    return (float(np.degrees(np.arctan2(R[0, 2], R[2, 2]))), float(np.degrees(pitch)),
            float(np.degrees(np.arctan2(R[1, 0], R[1, 1]))))


def full_size(shape, spacing):
    # Diagonal of the volume in mm: a square of this size around the center covers it at any angle.
    return float(length((np.array(shape) - 1) * spacing))


def corners(view, spacing):
    # The 4 points of the plane in voxel indices, in the CSV order (a1, b, a2, c).
    right = view.turn[:, 0] * view.size / 2 / spacing
    down = view.turn[:, 1] * view.size / 2 / spacing
    return [view.center - down - right, view.center + down - right,
            view.center - down + right, view.center + down + right]


def axis_direction(view, axis):
    # x, y, z: an axis of the volume. vertical, horizontal: an axis of the image.
    if axis in AXES:
        return np.eye(3)[AXES[axis]]
    return view.turn[:, {"horizontal": 0, "vertical": 1}[axis]]


def steps(start, stop, step):
    # start, start + step, ... never past stop.
    if step <= 0:
        raise ValueError("The step must be bigger than 0.")
    count = int(np.floor(abs(stop - start) / step + 1e-9)) + 1
    return start + np.arange(count) * step * (1 if stop >= start else -1)


def turn_around(view, axis, start, stop, step):
    # Turns the plane around its center, from the angle start to stop (degrees).
    direction = axis_direction(view, axis)
    return [replace(view, turn=rotation(direction, angle) @ view.turn) for angle in steps(start, stop, step)]


def sweep(view, start, stop, step, spacing):
    # Moves the plane in the direction it faces, from start to stop (mm from its center).
    return [replace(view, center=view.center + distance * view.turn[:, 2] / spacing)
            for distance in steps(start, stop, step)]


def path(keys, frames):
    # Goes through the key views, with `frames` images between two keys.
    # Between two keys the plane turns around one axis (the shortest way), and it starts
    # and stops slowly.
    if len(keys) < 2:
        raise ValueError("A path needs at least 2 key planes.")
    if frames < 1:
        raise ValueError("A path needs at least 1 image between two keys.")
    views = [keys[0]]
    for first, last in zip(keys, keys[1:]):
        axis, angle = axis_and_angle(last.turn @ first.turn.T)
        for i in range(1, frames + 1):
            t = i / frames
            t = t * t * (3 - 2 * t)  # 0 to 1, slow at both ends
            views.append(View(first.center + t * (last.center - first.center),
                              rotation(axis, t * angle) @ first.turn,
                              first.size + t * (last.size - first.size)))
    return views


def view_from_points(points, spacing):
    # The opposite of corners(): finds the view of a plane of a CSV file.
    a1, a2, b, c = [np.array(p, dtype=float) for p in four_points(points)]
    right, down = (a2 - a1) * spacing, (b - a1) * spacing
    width, height = length(right), length(down)
    square = (len(points) == 4 and length((c - a2) - (b - a1)) < EPS
              and abs(width - height) < 0.01 and abs(np.dot(right, down)) < 0.01 * width)
    if not square:
        raise ValueError("a key plane must be a square (in mm), like the planes made by this program.")
    u, v = right / width, down / height
    v = v - np.dot(u, v) * u  # exactly perpendicular, after the 6 decimals of the CSV
    v = v / length(v)
    return View((a1 + a2 + b + c) / 4, np.stack([u, v, np.cross(u, v)], axis=1), width)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write a CSV of planes that follow a movement (angles in degrees, distances in mm).")
    parser.add_argument("movement", choices=["turn", "sweep", "path"])
    parser.add_argument("nrrd_file", type=Path)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--pivot", type=float, nargs=3, metavar=("X", "Y", "Z"), help="center of the plane, in voxel indices (default: center of the volume)")
    parser.add_argument("--view", choices=list(AXES), default="z", help="axis of the volume that the first plane faces (default z)")
    parser.add_argument("--yaw", type=float, default=0, help="first turn the plane around the vertical of the image")
    parser.add_argument("--pitch", type=float, default=0, help="then around the horizontal of the image")
    parser.add_argument("--roll", type=float, default=0, help="then turn the image itself")
    parser.add_argument("--size", type=float, help="side of the plane in mm (default: covers the whole volume)")
    parser.add_argument("--axis", choices=[*AXES, "vertical", "horizontal"], default="vertical", help="turn: axis of the turn, from the volume (x, y, z) or from the image (default vertical)")
    parser.add_argument("--start", type=float, default=0, help="turn: first angle, sweep: first distance (default 0)")
    parser.add_argument("--stop", type=float, default=180, help="turn: last angle, sweep: last distance (default 180)")
    parser.add_argument("--step", type=float, default=2, help="angle or distance between two images (default 2)")
    parser.add_argument("--keys", type=Path, help="path: CSV file of the key planes")
    parser.add_argument("--frames", type=int, default=40, help="path: images between two keys (default 40)")
    args = parser.parse_args(argv)

    shape = np.array([int(s) for s in nrrd.read_header(str(args.nrrd_file))["sizes"]])
    spacing = read_spacing(args.nrrd_file)
    print(f"Volume shape: {tuple(int(s) for s in shape)}, voxel size: {tuple(round(float(s), 4) for s in spacing)} mm")

    if args.movement == "path":
        if args.keys is None:
            raise ValueError("path needs the key planes: --keys file.csv")
        keys = []
        for row_number, points in read_planes(args.keys):
            try:
                keys.append(view_from_points(points, spacing))
            except ValueError as error:
                raise ValueError(f"CSV row {row_number}: {error}")
        views = path(keys, args.frames)
    else:
        center = np.array(args.pivot if args.pivot else (shape - 1) / 2, dtype=float)
        size = args.size if args.size is not None else full_size(shape, spacing)
        view = View(center, start_turn(args.view, args.yaw, args.pitch, args.roll), size)
        if args.movement == "turn":
            views = turn_around(view, args.axis, args.start, args.stop, args.step)
        else:
            views = sweep(view, args.start, args.stop, args.step, spacing)

    planes = [corners(view, spacing) for view in views]
    check_planes(list(enumerate(planes, start=2)))  # for example a size of 0
    write_planes(args.csv_file, planes)
    print(f"Saved {len(planes)} planes: {args.csv_file.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
