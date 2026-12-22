# Matala 5: exploring a 3D volume live

Exercise 5 of Introduction to Software Engineering (Ariel University): improve [matala 1](https://github.com/Aaronxx2/matala-1).

Matala 1 cuts a 3D volume (an MRI scan in NRRD format) along a list of planes, and makes a video with one frame per plane. It works, but the planes come from a CSV file, written by hand or by a small script that only turns around the center of the volume, and the result is only seen at the end, in the video.

In matala 5 the volume can be explored live: click on a point, turn the plane around it, prepare a movement, and save it as a video.

![The viewer on MRHead](docs/images/viewer.png)

## What is new

| | Matala 1 | Matala 5 |
|---|---|---|
| Speed, 500³ volume, worst case | 45 cuts per second (NumPy) | about 2 800 cuts per second on an NVIDIA card (CUDA), **about 60 times faster, exactly the same images** |
| Image | nearest voxel | also smooth: mix of the 8 nearest voxels (`--smooth`) |
| Choosing the planes | write the points by hand, or turn around the center of the volume | turn around a chosen point with an exact angle, move straight through the volume, or go smoothly through key planes |
| Angles and distances | in voxels | in real millimeters, even when the voxels are not cubes |
| Seeing the result | open the video at the end | a window with the live cut and its place in 3D |
| Wrong planes | shapes with bases that are not parallel, or with crossed sides, gave a wrong image | refused, with the reason and the line of the file |
| Tests | 113 | 192 |

**Speed.** Under about 64³ the card changes almost nothing; on big volumes it changes everything:

![Cuts per second on the processor and on the card, from 32³ to 1000³](docs/images/speed.png)

**Image.** The same part of a tilted cut, enlarged:

![The same cut with the nearest voxel and with the smooth cut](docs/images/smooth.png)

**Movement.** [`demo/key_planes.mp4`](demo/key_planes.mp4) goes smoothly through 6 key planes: from the side, from the front, from the top, tilted, close to the middle of the brain, and back:

![The key planes of the video](docs/images/key_planes.png)

Everything from matala 1 still works in the same way, with the same commands and the same CSV files. Without an NVIDIA card, everything runs on the processor, only slower. All the numbers, and how they were measured: [docs/EXPERIMENT.md](docs/EXPERIMENT.md).

## Quick start

Python 3.10 or newer. `MRHead_1.nrrd` is not in the repository (see [docs/DATASET.md](docs/DATASET.md) for the download link).

```powershell
python -m pip install -r requirements-gui.txt
python -m pip install -r requirements-gpu.txt   # only with an NVIDIA card (driver for CUDA 13)
python viewer.py MRHead_1.nrrd
```

## The viewer

- **Plane**: click on the image to choose the pivot, then turn the plane with the sliders. The 3D view shows where it is. The mouse wheel zooms.
- **Turn / Sweep**: turns around the pivot from one angle to another, or moves straight through the volume.
- **Key planes**: add a few planes, and the program makes a smooth movement between them.
- **Save CSV** writes the planes for `Ex0.py`, **Save MP4** writes the video. Space starts and stops the movement.

It uses the NVIDIA card when there is one, and the processor otherwise (`--cpu` forces the processor).

On a 500³ volume, the croissant of the course, it shows 61 images per second on the card:

![The viewer on the croissant](docs/images/viewer_croissant.png)

## Movements without the window

Angles are in degrees, distances in mm, the pivot in voxels:

```powershell
python trajectory.py turn MRHead_1.nrrd turn.csv --pivot 120 100 65 --axis y --start 0 --stop 180 --step 2
python trajectory.py sweep MRHead_1.nrrd sweep.csv --view x --start -60 --stop 60 --step 1
python trajectory.py path MRHead_1.nrrd path.csv --keys demo/keys.csv --frames 40
```

The key planes are a CSV of planes in the format below, one row per key plane. They must be squares in mm: the easiest is to copy rows from files made by `trajectory.py` or by the viewer, or to start from `demo/keys.csv` (the squares of `make_planes.py` are squares in voxels, so they are refused when the voxels are not cubes).

## From a CSV to a video (matala 1)

```powershell
python -m pip install -r requirements.txt
python Ex0.py MRHead_1.nrrd planes_100.csv demo.mp4
python Ex0.py MRHead_1.nrrd planes_100.csv demo.mp4 --gpu --smooth   # new: on the card, smooth
```

A plane is given by 3 points (an isosceles triangle) or 4 points (an isosceles trapezoid). The cut follows the professor's algorithm: two points go down the two sides of the shape, and each row of the image is read between them.

![Cuts of MRHead turning around the center of the head](docs/images/rotation.png)

Other commands:

```powershell
python make_planes.py MRHead_1.nrrd my_planes.csv --mode random --count 100   # make a CSV of planes
python benchmark.py --gpu                                                     # cuts per second on 500^3
python -m pytest                                                              # run the tests
```

## Scope

In scope: reading a NRRD volume, checking the shapes, computing the cuts, making movements of the plane, showing them live, writing the MP4 video, measuring the speed.

Out of scope: editing the volume, medical analysis, other file formats.

## CSV format

One plane per row, the same header as the professor's example:

```
Number of Points (3 or 4),x1,y1,z1,x2,y2,z2,x3,y3,z3,x4,y4,z4
3,128,40,40,53,140,40,203,100,120,,,
4,100,60,30,70,180,90,156,60,30,186,180,90
```

Empty lines and lines that start with `#` are skipped.

Coordinates are voxel indices (not millimeters). With 3 points the order is `a, b, c` with `dist(a,b) = dist(a,c)`. With 4 points it is `a1, b, a2, c`, one side after the other: the side `a1 -> b`, then the side `a2 -> c`, with `dist(a1,b) = dist(a2,c)`. The small base is `a1 a2` and the big base is `b c`. This is the order of the professor's example: with it, its trapezoids are isosceles.

## Files

| File | What it does |
|---|---|
| `Ex0.py` | NRRD + CSV -> MP4 |
| `slicing.py` | the checks and the cut (the algorithm), nearest or smooth |
| `slicing_gpu.py` | the same cut as a CUDA kernel, for NVIDIA cards (optional) |
| `trajectory.py` | makes the movements: turn, sweep, path through key planes |
| `viewer.py` | the window: live cut, 3D view, movements, saving (optional) |
| `make_planes.py` | makes CSV files of planes for a volume |
| `benchmark.py` | measures the cuts per second |
| `make_demo.py` | makes the pictures and the video of "What is new" (needs matplotlib) |
| `tests/` | the tests, and `slow_slicing.py`, the first loop version kept as a reference |
| `demo/` | the videos, and the key planes of `key_planes.mp4` |

## Documents

- [SRS.md](SRS.md): what the program must do
- [docs/DESIGN.md](docs/DESIGN.md): the algorithm, the CUDA version, the movements, and the choices we made
- [docs/DATASET.md](docs/DATASET.md): the volumes and the CSV files
- [docs/TESTING.md](docs/TESTING.md): the tests and how to run them
- [docs/EXPERIMENT.md](docs/EXPERIMENT.md): results, speed, videos

## Testing

`python -m pytest` runs the 192 tests in a few seconds (the 27 tests of the CUDA version are skipped without an NVIDIA card, and the 9 tests of the viewer without its packages). They build their own volumes, so they do not need `MRHead_1.nrrd`.

The tests use volumes where the right answer is known in advance:

- **a sphere**: a plane cuts it along a disk of known size, in any direction (`test_sphere.py`);
- **voxels that hold their own coordinates**: each pixel tells which voxel was read (`test_coordinates.py`);
- **the slow version**: the fast NumPy version must give exactly the same images as the loop version that follows the pseudo-code (`test_fast_matches_slow.py`);
- **the CUDA version** must also give exactly the images of the NumPy version (`test_gpu.py`);
- **movements**: every plane goes through the pivot, with exactly the angle asked, and a ball cut at every angle keeps the same area (`test_trajectory.py`);
- **bad inputs and the demo itself**, with real NRRD, CSV and MP4 files (`test_bad_input.py`, `test_ex0.py`).

All the test cases, and the bugs put in on purpose to check that the tests find them: [docs/TESTING.md](docs/TESTING.md).

## Use of AI

I used Claude Code as a coding assistant, much more in matala 5 than in matala 1.

**Matala 1.** The ideas are mine: the approach, the checks on the shapes, the choices in DESIGN.md (rounding, borders, gray scale, frame size) and the test ideas (sphere, voxels that hold their own coordinates, comparison with the slow version). The AI turned my pseudo-code into Python and helped with the NumPy version.

**Matala 5.** I chose what to improve: the CUDA version (an idea of the professor), a window, and movements around a chosen point with an exact angle. The AI proposed the smooth images, the key planes and the computation in millimeters. It also wrote the code of these parts (`slicing_gpu.py`, `trajectory.py`, `viewer.py`, the smooth cut in `slicing.py`), their tests and most of their documentation, and ran the tests and the measurements on my computer.
