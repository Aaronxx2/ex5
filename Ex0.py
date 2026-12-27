import argparse
import csv
import os
import sys
import textwrap
import time
from collections import namedtuple
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

import imageio.v2 as imageio
import nrrd
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from slicing import check_shape, four_points, image_size
from versions import numpy_is_enough, open_fastest, open_version

COUNT_COLUMN = "Number of Points (3 or 4)"
# Smallest frame when there is an error to write in it (height, width).
ERROR_SIZE = (240, 320)
# A checked row of the CSV: line in the file, 3 or 4 points, and why it is not valid (or None).
Row = namedtuple("Row", "number points error")


def read_nrrd(read, nrrd_path, **options):
    # read: nrrd.read or nrrd.read_header. A file that is not a volume gives a short message.
    try:
        return read(str(nrrd_path), **options)
    except OSError:
        raise  # missing file: the message is already clear
    except Exception as error:
        raise ValueError(f"{nrrd_path} is not a volume that can be read ({str(error) or type(error).__name__}).")


def read_header(nrrd_path):
    return read_nrrd(nrrd.read_header, nrrd_path)


def load_volume(nrrd_path):
    # Keep the NRRD axis order so points are used as voxel indices (x, y, z).
    volume, header = read_nrrd(nrrd.read, nrrd_path, index_order="F")
    if volume.ndim != 3:
        raise ValueError(f"{nrrd_path}: expected a 3D volume, got {volume.ndim} dimensions.")
    return volume


def read_rows(csv_path):
    # Returns a list of (row_number, points, error), one item per row, in the CSV order.
    # A row that can't be read has no points, and an error that says why. Otherwise error is None.
    # row_number is the line in the file. Empty lines and comments (# ...) are skipped.
    # 3 points = triangle (a, b, c), 4 points = trapezoid (a1, b, a2, c).
    rows = []
    with csv_path.open(newline="", encoding="utf-8-sig") as csv_file:
        # A comment becomes an empty line, so the lines after it keep their number.
        # Excel can add quotes around a comment: "# like, this".
        lines = ("\n" if line.lstrip(' \t"').startswith("#") else line for line in csv_file)
        reader = csv.reader(lines)
        header = None
        for cells in reader:
            if not "".join(cells).strip():
                continue  # empty line, or only commas
            if header is None:
                header = cells
                check_header(header)
                continue
            row = dict(zip_longest(header, cells, fillvalue=""))
            try:
                rows.append((reader.line_num, read_points(row), None))
            except ValueError as error:
                rows.append((reader.line_num, None, str(error)))
    if not rows:
        raise ValueError("The CSV file contains no planes.")
    return rows


def check_header(header):
    # With a wrong header no row can be read: this is an error of the file, not of a row.
    needed = [COUNT_COLUMN] + [f"{axis}{i}" for i in (1, 2, 3) for axis in "xyz"]
    missing = [name for name in needed if name not in header]
    if missing:
        raise ValueError(f"The first row of the CSV must be the header; missing: {', '.join(missing)}.")


def read_points(row):
    # The 3 or 4 points of a CSV row. An empty cell or text instead of a number is an error.
    try:
        point_count = int(row[COUNT_COLUMN])
        if point_count not in (3, 4):
            raise ValueError("expected 3 or 4 points")
        points = [[float(row[f"{axis}{i}"]) for axis in "xyz"] for i in range(1, point_count + 1)]
    except KeyError as error:
        raise ValueError(f"invalid row (no column {error}).")
    except ValueError as error:
        raise ValueError(f"invalid row ({error}).")
    if not np.all(np.isfinite(points)):
        raise ValueError("nan or inf is not a valid coordinate.")
    return points


def read_planes(csv_path):
    # Returns a list of (row_number, points). Stops at the first row that can't be read:
    # for the programs that need every plane (trajectory.py).
    planes = []
    for row_number, points, error in read_rows(csv_path):
        if error:
            raise ValueError(f"CSV row {row_number}: {error}")
        planes.append((row_number, points))
    return planes


def plane_size(points):
    # The (height, width) of the image of a plane. Raises ValueError if the shape is not valid.
    a1, a2, b, c, dab, dbc = check_shape(*four_points(points))
    return image_size(dab, dbc)


def check_planes(planes):
    # Checks every plane and returns the (height, width) of each image, in the CSV order.
    sizes = []
    for row_number, points in planes:
        try:
            sizes.append(plane_size(points))
        except ValueError as error:
            raise ValueError(f"CSV row {row_number}: {error}")
    return sizes


def check_rows(rows):
    # rows: the list of read_rows. Returns (rows, sizes): the rows as Row, with an error also
    # when the shape is not valid, and the (height, width) of each valid image.
    checked, sizes = [], []
    for number, points, error in rows:
        if not error:
            try:
                sizes.append(plane_size(points))
            except ValueError as shape_error:
                error = str(shape_error)
        checked.append(Row(number, points, error))
    return checked, sizes


def frame_size(rows, sizes):
    # All frames of a video must have the same size: take the biggest image,
    # the smaller ones are put in the middle on a black background.
    # Multiple of 16 because video encoders work with blocks of 16 pixels.
    if any(row.error for row in rows):
        sizes = sizes + [ERROR_SIZE]
    return tuple(int(np.ceil(max(size[i] for size in sizes) / 16)) * 16 for i in (0, 1))


def gray_scale(volume):
    # Same gray scale for every frame: 0 is black and the max of the volume is white.
    # So the same value always has the same brightness in the whole video.
    low = min(0, float(volume.min()))
    high = float(volume.max())
    return low, high if high > low else low + 1


def make_frame(row, cut, low, high, frame_height, frame_width):
    # The frame of a CSV row. cut: the function that cuts the volume, cut(a1, a2, b, c) -> image.
    if row.error:
        return error_frame(row.number, row.error, frame_height, frame_width)
    return to_frame(cut(*four_points(row.points)), low, high, frame_height, frame_width)


def gray_levels(values, low, high):
    # Gray scale from low (black) to high (white).
    return np.clip((values - low) / (high - low) * 255, 0, 255).astype(np.uint8)


@lru_cache(maxsize=4)
def gray_table(dtype, low, high):
    # The gray of every value that a voxel of 8 or 16 bits can have. The place in the table is
    # the bits of the value read as a positive number: -1 (int16) is at 65535.
    values = np.arange(256 ** dtype.itemsize, dtype=f"u{dtype.itemsize}").view(dtype)
    return gray_levels(values, low, high)


def to_frame(image, low, high, frame_height, frame_width):
    # The image in gray, in the middle of a black frame.
    if image.dtype.kind in "iu" and image.dtype.itemsize <= 2 and image.dtype.isnative:
        # The formula once per possible value and not once per pixel: about 4 times faster.
        pixels = gray_table(image.dtype, low, high)[image.view(f"u{image.dtype.itemsize}")]
    else:
        pixels = gray_levels(image, low, high)
    frame = np.zeros((frame_height, frame_width), dtype=np.uint8)
    top = (frame_height - pixels.shape[0]) // 2
    left = (frame_width - pixels.shape[1]) // 2
    frame[top:top + pixels.shape[0], left:left + pixels.shape[1]] = pixels
    return frame


def error_frame(row_number, error, frame_height, frame_width):
    # The frame of a plane that is not valid: black, with the row number and the reason.
    size = min(24, max(12, frame_width // 26))
    font = ImageFont.load_default(size)
    text = f"INVALID PLANE\nCSV row {row_number}\n\n" + textwrap.fill(error, int(frame_width * 0.9 / (size * 0.55)))
    picture = Image.new("L", (frame_width, frame_height))
    ImageDraw.Draw(picture).multiline_text((frame_width / 2, frame_height / 2), text, fill=255, font=font,
                                           anchor="mm", align="center")
    return np.array(picture)


def save_video(mp4_file, frames, fps):
    # frames: the images, all of the same size, computed one by one while the video is written.
    # Write in a temporary file first, so an error never leaves a half video.
    temp_file = mp4_file.with_name(mp4_file.stem + ".tmp.mp4")
    try:
        # Not "with": after an error, it leaves the video open, and ffmpeg makes the file later.
        video = imageio.get_writer(temp_file, fps=fps)
        try:
            for frame in frames:
                video.append_data(frame)
        finally:
            video.close()
        os.replace(temp_file, mp4_file)
    except BaseException:
        if temp_file.exists():
            temp_file.unlink()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cut a 3D volume along each plane of a CSV file and save the cuts as a video.")
    parser.add_argument("nrrd_file", type=Path)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("mp4_file", type=Path)
    parser.add_argument("--fps", type=int, default=10, help="frames per second of the video (default 10)")
    fast = parser.add_mutually_exclusive_group()
    fast.add_argument("--gpu", dest="version", action="store_const", const="gpu", default="auto",
                      help="compute the cuts on an NVIDIA graphics card (needs CuPy)")
    fast.add_argument("--numba", dest="version", action="store_const", const="numba",
                      help="compute the cuts on all the cores of the processor (needs Numba)")
    fast.add_argument("--numpy", dest="version", action="store_const", const="numpy",
                      help="compute the cuts with NumPy only. Without --gpu, --numba or --numpy, the program chooses the fastest")
    parser.add_argument("--smooth", action="store_true", help="mix the 8 voxels around each point instead of taking the nearest one")
    args = parser.parse_args(argv)

    volume = load_volume(args.nrrd_file)
    print(f"Volume shape: {volume.shape}")

    # Check every plane before writing anything, and get the size of each image.
    # A plane that is not valid does not stop the program: it gets an error frame.
    rows, sizes = check_rows(read_rows(args.csv_file))
    for row in rows:
        if row.error:
            print(f"Warning: CSV row {row.number}: {row.error}", file=sys.stderr)

    start = time.perf_counter()
    if args.version != "auto":
        try:
            cutter, name = open_version(volume, args.version)
        except ValueError as error:
            raise ValueError(f"--{args.version}: {error}")
    elif numpy_is_enough(sum(height * width for height, width in sizes), args.smooth):
        cutter, name = open_version(volume, "numpy")
    else:
        cutter, name = open_fastest(volume)
    print(f"Cuts with: {name} (ready in {time.perf_counter() - start:.2f} s)")

    cut_time = 0  # time spent computing the cuts only, without the video

    def cut(*points):
        nonlocal cut_time
        start = time.perf_counter()
        image = cutter.extract_slice(*points, smooth=args.smooth)
        cut_time += time.perf_counter() - start
        return image

    scale, size = gray_scale(volume), frame_size(rows, sizes)
    save_video(args.mp4_file, (make_frame(row, cut, *scale, *size) for row in rows), args.fps)
    print(f"Saved video: {args.mp4_file.resolve()} ({len(rows)} frames)")
    if len(sizes) < len(rows):
        print(f"{len(rows) - len(sizes)} of the {len(rows)} planes are not valid: their frames show the error.")
    speed = len(sizes) / cut_time if cut_time > 0 else float("inf")
    print(f"Cuts computed in {cut_time:.2f} s: {speed:.1f} cuts per second (video writing not counted)")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        # Show a short message instead of a Python traceback.
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
