# Matala 5: exploring a 3D volume live

Exercise 5 of Introduction to Software Engineering (Ariel University): improve [matala 1](https://github.com/Aaronxx2/matala-1).

Matala 1 cuts a 3D volume (an MRI scan in NRRD format) along a list of planes, and makes a video with one frame per plane. It works, but the planes come from a CSV file, written by hand or by a small script that only turns around the center of the volume, and the result is only seen at the end, in the video.

In matala 5 the volume can be explored live: click on a point, turn the plane around it, prepare a movement, and save it as a video.

![The viewer on MRHead](docs/images/viewer.png)

## Why cut in any direction?

A scan is stored as a pile of flat images, but the shapes inside are tilted, curved, and have a volume. Each tool of the viewer answers one of these problems:

| Problem | Answer |
|---|---|
| The shape is **tilted**: the usual slices cut it in a wrong way | take the plane with the mouse and turn it: the cut follows live |
| The shape is **curved** (a vessel, the spinal cord, our croissant): no flat cut shows all of it | click a few points on it: the plane follows the curve, and the program makes one image of the shape made straight |
| We want a **number**, not only an image: how long, how big? | the distance between two clicks, the length of the curve, and the volume in cm³ of a part chosen with one click |

![The croissant cut flat, made straight, and cut across its curve](docs/images/unrolled.png)

The same croissant three times: a flat cut with the curve in pink, the croissant made straight along this curve, and a cut across it, where the dough is a spiral. The video: [`demo/croissant_curve.mp4`](demo/croissant_curve.mp4).

**Why it matters: a real vessel.** This is the aorta, the biggest artery of the body, on a chest scan. It goes up from the heart, makes an arch, then goes down along the spine (in pink): no flat cut can follow it. The plane that follows the curve is always straight across the vessel, and the bottom image shows 342 mm of aorta as a straight tube.

![The curve of the aorta in the three views, the cut straight across it, and the aorta made straight](docs/images/aorta_path.png)

On the usual slice the arch is cut lengthwise, and looks about 66 mm wide. Straight across, at the same place, it is 24 mm.

![The aorta: 66 mm on the usual slice, 24 mm straight across, and made straight along its curve](docs/images/aorta.png)

The width of the aorta decides if it must be operated, in general from 55 mm ([Cleveland Clinic](https://consultqd.clevelandclinic.org/reassessing-surgical-thresholds-in-ascending-aortic-dilation)). A bent aorta measured on the usual slice can look too wide, so it is measured straight across its center line ([*Pearls and Pitfalls in Cardiovascular Imaging*, case 65](https://cambridge.org/core/product/identifier/CBO9781139152228A079/type/BOOK_PART)).

![The brain found with one click, without the rest of the head](docs/images/viewer_brain.png)

One click in the brain of MRHead: the program finds its edges alone, hides the rest and gives its volume, about 1 360 cm³. Is this volume right? We can't open the head, so `check_region.py` tries the same tool on balls of known volume, with many different grays. The error is under 1%:

![Nine balls of known volume, and what the program found in red](docs/images/region_balls.png)

It also finds a small dark object inside a bright one, like a blood clot in a vessel, with the idea of [Mori et al. (1996)](https://ieeexplore.ieee.org/document/547003): raise the limit until the region leaks, and stop just before. On 3 fake clots of 1.2 to 3.3 cm³ added to the scan of the aorta, the error is under 2%. When the clot is glued to the wall, nothing separates them, and the program prefers to give the whole body, in red, than a small volume that looks right ([docs/EXPERIMENT.md](docs/EXPERIMENT.md)).

## What is new

| | Matala 1 | Matala 5 |
|---|---|---|
| Speed, 500³ volume, worst case | 43 cuts per second (NumPy, 1 core) | about **2 000 on all the cores (Numba, 47 times faster)** and **4 900 on an NVIDIA card (CUDA, 114 times)**, exactly the same images |
| Image | nearest voxel | also smooth: mix of the 8 nearest voxels (`--smooth`) |
| Choosing the planes | write the points by hand, or turn around the center of the volume | turn around a chosen point with an exact angle, move straight through the volume, go smoothly through key planes, or follow a curve |
| Angles and distances | in voxels | in real millimeters, even when the voxels are not cubes, with a tool to measure |
| Curved shapes | cut flat | followed by the plane, and made straight in one image |
| Volume of a part | not known | in cm³, with one click |
| Seeing the result | open the video at the end | a window with the live cut, its place in 3D, and the three usual slices of a medical viewer |
| Left and right | not known | read from the file, and written around each image |
| Wrong planes | one wrong plane stopped the whole program; bases that are not parallel, or crossed sides, gave a wrong image | an error frame with the row and the reason, and the other planes are cut |
| Choosing the version | only NumPy | `Ex0.py` and the viewer take the fastest one by themselves |
| Tests | 113 | 409 |

**Speed.** Numba is the fastest on small volumes, the card on big ones:

![Cuts per second with NumPy, Numba and CUDA, from 32³ to 1000³](docs/images/speed.png)

**Image.** The same part of a tilted cut, enlarged:

![The same cut with the nearest voxel and with the smooth cut](docs/images/smooth.png)

**Movement.** [`demo/key_planes.mp4`](demo/key_planes.mp4) goes smoothly through 6 key planes: from the side, from the front, from the top, tilted, close to the middle of the brain, and back:

![The key planes of the video](docs/images/key_planes.png)

Everything from matala 1 still works in the same way, with the same commands and the same CSV files. No NVIDIA card is needed: with Numba, the viewer is as smooth without one. All the numbers, and how they were measured: [docs/EXPERIMENT.md](docs/EXPERIMENT.md).

## Quick start

Python 3.10 or newer. `MRHead_1.nrrd` is not in the repository (see [docs/DATASET.md](docs/DATASET.md) for the download link).

```powershell
python -m pip install -r requirements-gui.txt
python -m pip install -r requirements-gpu.txt   # only with an NVIDIA card (driver for CUDA 13)
python viewer.py MRHead_1.nrrd
```

## The viewer

- The open tab decides what a click does: add a point (**Curve**), choose a part (**Region**), or move the pivot (the others).
- **Plane**: click on the image to choose the pivot, then turn the plane with the sliders. The 3D view shows where it is. The mouse wheel zooms.
- **Three views** (Ctrl+T): the slices from above, from the front and from the side, all at the pivot. Click or drag on one of them to move the pivot, the wheel goes to the next slice. The orange line shows where the chosen plane crosses each slice: **drag it to turn the plane**.
- **Measure** (Ctrl+D): two clicks on any image give the distance in mm. The bottom of the window shows the voxel under the mouse and its value.
- **Curve** (Ctrl+K, or its tab): each click adds a point on a shape, in any order (each point goes where it makes the shortest detour). The image under the others shows the shape made straight, and its length. **Follow the curve** moves the plane along it, always straight across; a click on the straight image goes there. **Import CSV** also opens a file of points, like `demo/croissant_points.csv` or `demo/aorta_points.csv`.
- **Region** (Ctrl+R, or its tab): one click takes a whole object with all its grays, up to the dark wall around it, or a dark object inside a bright one, like a clot in a vessel. It is in red on the images and in 3D, with its volume in cm³. Click in the brain, in the dark ventricles inside it, or in the dough of the croissant. The two numbers are found alone; the sliders change them when the result is wrong.
- **Letters** around the images: the side of the patient, L (left), R (right), A (front), P (back), S (head), I (feet). As in medical viewers, the left of the patient is on the right of the axial and coronal images, and the chosen plane starts turned in the same way. There are no letters when the file does not give the directions.
- **Turn / Sweep**: turns around the pivot from one angle to another, or moves straight through the volume.
- **Key planes**: add a few planes, and the program makes a smooth movement between them.
- **Import CSV** opens a list of planes made for `Ex0.py`: the same frames as its video, with the error frames, and the place of each shape in 3D. **Save MP4** then writes exactly the video of `Ex0.py`. A CSV can also be dropped on the window.
- **Save CSV** writes the planes for `Ex0.py`, **Save MP4** writes the video. Space starts and stops the movement.

It uses the NVIDIA card when there is one, else all the cores of the processor with Numba, else NumPy (`--cpu`: do not use the card). The bottom of the window shows which one.

![The three views on MRHead, with the chosen plane as an orange line](docs/images/viewer_three.png)

The croissant followed along its curve, and the region of the brain:

![A curve on the croissant: the plane across it, and the unrolled image](docs/images/viewer_curve.png)

![The brain in red on the slices and in 3D, with its volume](docs/images/viewer_region.png)

On a 500³ volume, the croissant of the course, it shows about 70 images per second on the card or with Numba when nothing else runs on the computer (11 with NumPy only):

![The viewer on the croissant](docs/images/viewer_croissant.png)

The CSV of the professor's example, opened with **Import CSV**:

![The second plane of the professor's example in the viewer](docs/images/viewer_csv.png)

## Movements without the window

Angles are in degrees, distances in mm, the pivot in voxels:

```powershell
python trajectory.py turn MRHead_1.nrrd turn.csv --pivot 120 100 65 --axis y --start 0 --stop 180 --step 2
python trajectory.py sweep MRHead_1.nrrd sweep.csv --view x --start -60 --stop 60 --step 1
python trajectory.py path MRHead_1.nrrd path.csv --keys demo/keys.csv --frames 40
python curve.py croissant.nrrd demo/croissant_points.csv curve.csv --size 80 --step 1 --image unrolled.png --angle 90
```

`curve.py` writes the planes that follow a curve, and the unrolled image. Its points are a CSV with the header `x,y,z`, in voxels.

The key planes are a CSV of planes in the format below, one row per key plane. They must be squares in mm: the easiest is to copy rows from files made by `trajectory.py` or by the viewer, or to start from `demo/keys.csv` (the squares of `make_planes.py` are squares in voxels, so they are refused when the voxels are not cubes).

## From a CSV to a video (matala 1)

```powershell
python -m pip install -r requirements.txt
python Ex0.py MRHead_1.nrrd planes_100.csv demo.mp4
python Ex0.py MRHead_1.nrrd planes_100.csv demo.mp4 --smooth   # new: smooth
```

The program takes the fastest version by itself: NumPy for a small job, else the NVIDIA card, else Numba. It prints which one. `--gpu`, `--numba` or `--numpy` forces one; the video is the same.

A plane is given by 3 points (an isosceles triangle) or 4 points (an isosceles trapezoid). The cut follows the professor's algorithm: two points go down the two sides of the shape, and each row of the image is read between them.

![Cuts of MRHead turning around the center of the head](docs/images/rotation.png)

A plane that is not valid does not stop the program: its frame shows the row and the reason. This is the professor's example on the croissant ([`demo/professor_example.mp4`](demo/professor_example.mp4)), its row 4 does not have two equal sides:

![The 4 frames of the professor's example, the third one is an error frame](docs/images/professor_example.png)

Other commands:

```powershell
python make_planes.py MRHead_1.nrrd my_planes.csv --mode random --count 100   # make a CSV of planes
python check_region.py                                                        # errors of the volumes on balls of known size
python benchmark.py --numba --gpu                                                     # cuts per second on 500^3
python -m pytest                                                              # run the tests
```

## Scope

In scope: reading a NRRD volume, checking the shapes, computing the cuts, making movements of the plane, showing them live, following a curve, measuring a distance or the volume of a part, writing the MP4 video, measuring the speed.

Out of scope: editing the volume, medical analysis, other file formats (hospitals use DICOM). This is a course project, not a tool for a diagnosis: the volume of a region is an estimate, and it must be looked at before it is used. The three views follow the axes of the scan: when the head was tilted in the scanner, they are tilted too.

## CSV format

One plane per row, the same header as the professor's example:

```
Number of Points (3 or 4),x1,y1,z1,x2,y2,z2,x3,y3,z3,x4,y4,z4
3,128,40,40,53,140,40,203,100,120,,,
4,100,60,30,70,180,90,156,60,30,186,180,90
```

Empty lines and lines that start with `#` are skipped.

Coordinates are voxel indices (not millimeters). With 3 points the order is `a, b, c` with `dist(a,b) = dist(a,c)`. With 4 points it is `a1, b, a2, c`, one side after the other: the side `a1 -> b`, then the side `a2 -> c`, with `dist(a1,b) = dist(a2,c)`. The small base is `a1 a2` and the big base is `b c`. This is the order of the professor's example: with it, its trapezoids are isosceles.

## Code structure

The code has two layers: the programs, and the core with the algorithm. An arrow means "uses":

```mermaid
flowchart TD
    subgraph programs["Programs: what the user runs"]
        viewer["<b>viewer.py</b>, viewer_parts.py<br/>the window"]
        trajectory["<b>trajectory.py</b><br/>movements in mm"]
        curve["<b>curve.py</b><br/>follows a curve, makes it straight"]
        region["<b>region.py</b><br/>a part of the volume, from one click (optional)"]
        ex0["<b>Ex0.py</b><br/>CSV to video"]
        orientation["<b>orientation.py</b><br/>left, front, head; three slices"]
        make["<b>make_planes.py</b><br/>simple lists of planes"]
    end
    subgraph core["Core: the algorithm"]
        versions["<b>versions.py</b><br/>chooses the fastest version"]
        slicing["<b>slicing.py</b><br/>checks of the shape, cut with NumPy"]
        numba["<b>slicing_numba.py</b><br/>same cut on all the cores (optional)"]
        gpu["<b>slicing_gpu.py</b><br/>same cut with CUDA (optional)"]
    end
    viewer -->|"turns, sweeps, paths"| trajectory
    viewer --> curve
    viewer --> region
    curve -->|"planes in mm"| trajectory
    curve --> orientation
    viewer -->|"reads volume and CSV, writes video"| ex0
    viewer --> versions
    viewer --> orientation
    viewer -->|"checks"| slicing
    trajectory -->|"reads the header and the CSV"| ex0
    orientation -->|"reads the header"| ex0
    make -->|"reads the header"| ex0
    trajectory -->|"writes CSV"| make
    viewer -->|"writes CSV"| make
    ex0 --> versions
    ex0 -->|"checks"| slicing
    versions --> gpu
    versions --> numba
    versions --> slicing
    gpu -->|"same checks"| slicing
    numba -->|"same checks"| slicing
```

- **The core does not know the programs.** `slicing.py` only gets a NumPy array and points: no file, no window. So it can be tested alone, and a faster version can replace it without changing anything else.
- **The fast versions are optional.** `versions.py` imports them only when they are needed, and takes the next one when one is missing. They use the checks of `slicing.py`, so the three versions refuse the same planes. `NumbaVolume` and `GpuVolume` are used in the same way: `extract_slice(a1, a2, b, c, smooth)`.
- `tests/`, `benchmark.py`, `check_region.py` and `make_demo.py` are around this: they use these files, and no file uses them.

### The way of one plane, from the CSV to the video

```mermaid
flowchart LR
    row["CSV row"] --> read["read_rows()<br/>3 or 4 points"]
    read --> check{"check_shape()<br/>valid?"}
    check -->|yes| cut["extract_slice()<br/>the image E"]
    cut --> gray["to_frame()<br/>gray levels, centered"]
    check -->|no| error["error_frame()<br/>row number and reason"]
    gray --> video["save_video()<br/>MP4"]
    error --> video
```

### What is in each file

| File | Main functions and classes |
|---|---|
| `slicing.py` | `check_shape`: is it a valid triangle or trapezoid? `extract_slice`: the cut. `read_nearest`, `read_smooth`: the value at a position |
| `versions.py` | `open_fastest`: the card, else Numba, else NumPy. `open_version`: the one the user asked. `numpy_is_enough`: is the job small? |
| `slicing_numba.py` | `fill_image`: the loop over the pixels, compiled by Numba. `NumbaVolume`: a volume ready for it |
| `slicing_gpu.py` | `KERNEL`: the cut in CUDA C, one thread per row to find the rows, then one thread per pixel. `GpuVolume`: a volume copied to the card, with the same `extract_slice` |
| `Ex0.py` | `load_volume`, `read_header`, `read_rows`: the files. `check_rows`: the errors of each row. `make_frame`: an image of the video, or its error. `save_video`: the MP4. `main`: all the steps in order |
| `trajectory.py` | `View`: a plane as a center, a direction and a size in mm. `turn_around`, `sweep`, `path`: lists of views. `corners`: a view as the 4 points of a CSV row |
| `make_planes.py` | `rotating_planes`, `random_planes`: lists of planes. `write_planes`: the CSV |
| `orientation.py` | `read_directions`: where the axes of the file go in the patient. `letters`: the side in a direction. `three_slices`, `slice_image`: axial, coronal, sagittal |
| `curve.py` | `spline`: a smooth curve through the points. `walk`: a point every mm on it. `follow`: the planes across it. `unroll`: the image of the curve made straight |
| `region.py` | `find`: the object under a click. `dark_limit`: the value between dark and bright. `pieces`: the region with 0, 1, 2... layers taken off. `best_passage`: which one is good. `find_dark`: a small dark object inside a bright one, like a clot. `shrink`, `widen`, `touching`: the steps, compiled by Numba |
| `viewer.py` | `Viewer`: the window, and what each button does |
| `viewer_parts.py` | `SliceView`: one of the three views. `Strip`: the unrolled image. `Scene3D`: the 3D view. `Measure`: the distance. `Number`: a slider with a number box. `view_place`, `row_place`: where a cut is in 3D |
| `check_region.py` | makes balls of known volume with different grays, and clots in a vessel, and measures the error of `region.py` |
| `benchmark.py` | cuts per second with NumPy, Numba and CUDA |
| `make_demo.py` | makes the pictures and the video of "What is new" (needs matplotlib) |

```
ex5/
├── slicing.py  slicing_numba.py  slicing_gpu.py  versions.py    the core
├── Ex0.py  viewer.py  trajectory.py  curve.py  make_planes.py   the programs
├── viewer_parts.py                                              the parts of the window
├── orientation.py  region.py                                    sides of the patient, parts of the volume
├── benchmark.py  check_region.py  make_demo.py                  speed, errors of the volumes, pictures
├── tests/            the tests, and slow_slicing.py: the first loop version, kept as a reference
├── docs/             design, data, tests, experiment
├── demo/             the videos, the points of the curves
├── *.csv             lists of planes
└── requirements*.txt the packages: base, -gui, -numba, -gpu
```

## Documents

- [SRS.md](SRS.md): what the program must do
- [docs/DESIGN.md](docs/DESIGN.md): the algorithm, the Numba and CUDA versions, the movements, the curve, the regions, the sides of the patient, and the choices we made
- [docs/DATASET.md](docs/DATASET.md): the volumes and the CSV files
- [docs/TESTING.md](docs/TESTING.md): the tests and how to run them
- [docs/EXPERIMENT.md](docs/EXPERIMENT.md): results, speed, videos

## Testing

`python -m pytest` runs the 409 tests in less than a minute (the 27 tests of the CUDA version are skipped without an NVIDIA card, and the 29 tests of Numba, the 47 tests of the regions and the 38 tests of the viewer without their packages). They build their own volumes, so they do not need `MRHead_1.nrrd`.

The tests use volumes where the right answer is known in advance:

- **a sphere**: a plane cuts it along a disk of known size, in any direction (`test_sphere.py`);
- **voxels that hold their own coordinates**: each pixel tells which voxel was read (`test_coordinates.py`);
- **the slow version**: the fast NumPy version must give exactly the same images as the loop version that follows the pseudo-code (`test_fast_matches_slow.py`);
- **the Numba and CUDA versions** must also give exactly the images of the NumPy version (`test_numba.py`, `test_gpu.py`);
- **movements**: every plane goes through the pivot, with exactly the angle asked, and a ball cut at every angle keeps the same area (`test_trajectory.py`);
- **left and right**: the 48 ways to store a volume, with voxels that hold their distance to the left of the patient (`test_orientation.py`);
- **a bent tube**: cut across its curve it is always the same disk, and made straight it is a band of the same width (`test_curve.py`);
- **balls of known volume** with different grays, noise, or a skin around: the region must have the volume of the formula 4/3 × π × r³, from any click; and **clots of known volume** in a vessel (`test_region.py`);
- **the viewer**, with real clicks: the distance in mm, the value under the mouse, and the same video as `Ex0.py` for a CSV (`test_viewer.py`);
- **bad inputs and the demo itself**, with real NRRD, CSV and MP4 files (`test_bad_input.py`, `test_ex0.py`).

All the test cases, and the bugs put in on purpose to check that the tests find them: [docs/TESTING.md](docs/TESTING.md).
