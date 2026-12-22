# Makes the pictures and the video that show what matala 5 adds.
# Needs MRHead_1.nrrd, requirements-gui.txt and matplotlib.
#
#   python make_demo.py MRHead_1.nrrd
#
# Writes speed.png, smooth.png and key_planes.png in docs/images, keys.csv and key_planes.mp4 in demo.

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Ex0 import load_volume, save_video
from make_planes import write_planes
from slicing import four_points
from trajectory import View, corners, path, read_spacing, start_turn
from viewer import gray_limits, open_on_best_device, to_gray, to_square

# Cuts per second in the worst case, measured by benchmark.py: the table of docs/EXPERIMENT.md.
SIZES = [32, 64, 128, 256, 500, 1000]
NUMPY = [8087, 5338, 2336, 221, 48, 11]
CUDA = [7685, 6645, 6319, 7667, 3878, 1147]

INK, GRAY, GRID = "#191919", "#666666", "#e7e7e7"


def draw_speed(png_path):
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    figure, area = plt.subplots(figsize=(8, 4.8), dpi=150)
    area.set_xscale("log")
    area.set_yscale("log")
    area.axhline(30, color=GRAY, linewidth=1.2, dashes=(5, 3), zorder=1)
    area.text(31, 32, "30: the minimum asked in matala 1", color=GRAY, fontsize=9, va="bottom")
    for name, speeds, color in [("NVIDIA card (CUDA)", CUDA, "#257de0"), ("NumPy, 1 core", NUMPY, "#f47230")]:
        area.plot(SIZES, speeds, color=color, linewidth=2, marker="o", markersize=8,
                  markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        area.annotate(f"{name}\n{speeds[-1]:,} per second", (SIZES[-1], speeds[-1]), xytext=(12, 0),
                      textcoords="offset points", va="center", color=INK, fontsize=10)
    area.annotate("", (500, CUDA[4] / 1.3), xytext=(500, NUMPY[4] * 1.3), arrowprops=dict(arrowstyle="<->", color=GRAY))
    area.text(480, 350, "81 times\nfaster", ha="right", va="center", color=INK, fontsize=10)

    area.set_xticks(SIZES, [f"{s}³" for s in SIZES])
    area.set_yticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
    area.minorticks_off()
    area.set_ylim(7, 25000)
    area.grid(axis="y", color=GRID, linewidth=0.8)
    area.set_axisbelow(True)
    area.tick_params(length=0, colors=GRAY)
    area.spines[["top", "right", "left"]].set_visible(False)
    area.spines["bottom"].set_color(GRID)
    area.set_xlabel("Size of the volume (voxels)", color=GRAY)
    figure.suptitle("The bigger the volume, the more the card helps", x=0.014, ha="left", color=INK, fontsize=14, weight="bold")
    area.set_title("Cuts per second, biggest cuts through the volume. Each line of the grid is 10 times more.",
                   loc="left", x=-0.08, color=GRAY, fontsize=9.5, pad=10)
    figure.tight_layout()
    figure.savefig(png_path, facecolor="white")
    plt.close(figure)


def draw_smooth(png_path, cutter, spacing, low, high):
    # The same small part of the same tilted cut, every pixel of the cut 7 times bigger.
    view = View(np.array([128, 100, 64.5]), start_turn("z", 35, 20), 330)
    points = four_points(corners(view, spacing))
    figure, areas = plt.subplots(1, 2, figsize=(10, 5.2), dpi=120)
    for area, smooth, name in zip(areas, (False, True), ("Matala 1: nearest voxel", "Matala 5: smooth (8 voxels mixed)")):
        image = to_gray(cutter.extract_slice(*points, smooth=smooth), low, high)
        area.imshow(image[95:195, 150:250], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        area.set_title(name, loc="left", color=INK, fontsize=12)
        area.axis("off")
    figure.tight_layout()
    figure.savefig(png_path, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(figure)


def key_planes():
    middle, inside = np.array([127.5, 127.5, 64.5]), np.array([128, 105, 64.5])
    return [View(middle, start_turn("z"), 270),           # from the side
            View(middle, start_turn("z", 90), 270),       # from the front
            View(inside, start_turn("z", 90, 90), 230),   # from the top
            View(inside, start_turn("z", 90, 50), 200),   # tilted
            View(inside, start_turn("z"), 130),           # close to the middle of the brain
            View(middle, start_turn("z"), 270)]           # back to the start


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make the pictures and the video of matala 5 (made for MRHead).")
    parser.add_argument("nrrd_file", type=Path)
    args = parser.parse_args(argv)
    here = Path(__file__).parent

    volume, spacing = load_volume(args.nrrd_file), read_spacing(args.nrrd_file)
    cutter, device = open_on_best_device(volume)
    low, high = gray_limits(volume)

    draw_speed(here / "docs/images/speed.png")
    draw_smooth(here / "docs/images/smooth.png", cutter, spacing, low, high)

    keys = key_planes()
    write_planes(here / "demo/keys.csv", [corners(key, spacing) for key in keys])
    views = path(keys, 50)

    def frame(view, pixels):
        image = cutter.extract_slice(*four_points(corners(view, spacing)), smooth=True)
        return to_gray(to_square(image, view, spacing, pixels), low, high)

    save_video(here / "demo/key_planes.mp4", (frame(view, 512) for view in views), 25)
    # The first 5 key planes side by side (the last one is the first again).
    plt.imsave(here / "docs/images/key_planes.png", np.hstack([frame(key, 256) for key in keys[:5]]), cmap="gray", vmin=0, vmax=255)
    print(f"Saved 3 pictures, demo/keys.csv and demo/key_planes.mp4 ({len(views)} images), cuts on: {device}")


if __name__ == "__main__":
    main()
