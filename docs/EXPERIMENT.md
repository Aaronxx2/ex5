# Experiment

## What we ran

```powershell
python Ex0.py MRHead_1.nrrd planes_100.csv demo/planes_100.mp4
python Ex0.py MRHead_1.nrrd random_100.csv demo/random_100.mp4
python benchmark.py
```

Computers:

- **My PC**: Intel Core Ultra 9 285H (16 cores), Windows, Python 3.11.9.
- **A cloud machine**: Intel Xeon 2.8 GHz, 2 cores, Linux, Python 3.13, NumPy 2.5.

The numbers change by about 10% from one run to the next; for the cloud machine the tables give the range of 2 or 3 runs.

## The videos

[`demo/planes_100.mp4`](../demo/planes_100.mp4): 100 squares turning half a turn around the vertical axis of the head. The head is seen from the side, then from the front, then from the other side.

![Frames 0, 25, 50, 75 of planes_100.mp4](images/rotation.png)

[`demo/random_100.mp4`](../demo/random_100.mp4): 100 random triangles and trapezoids, in all directions. 92 of them have points outside the volume: these parts are black.

![Every 12th frame of random_100.mp4](images/random.png)

[`demo/key_planes.mp4`](../demo/key_planes.mp4) (matala 5, made by `make_demo.py`): 251 smooth images in 10 seconds, through the 6 key planes of `demo/keys.csv`. The first 5:

![The key planes of the video](images/key_planes.png)

What we see:

- The anatomy is in the right place and continuous from one frame to the next in the turning video, so the planes are followed in the CSV order.
- In the first two videos, the images are rather dark: the gray scale goes up to the brightest voxel of the volume (279), while almost all voxels are under 153. This keeps the same gray for the same value in every frame (see DESIGN.md, section 7).
- The triangles of `random_100.mp4` look a little stretched vertically. This is the algorithm: each row moves by 1 along the side, not straight down (DESIGN.md, section 5).
- `professor_example.csv` gives an error frame for row 4: this triangle does not have two equal sides (DATASET.md).

## Speed

Only the cuts are measured, not the reading of the files or the writing of the video.

### On a 500³ volume of bytes (the requirement)

`benchmark.py`, 200 cuts per test:

| Planes | Image size | My PC | Cloud machine |
|---|---|---|---|
| Squares through the whole volume, turning (worst case) | about 500 × 710 pixels | 45.7 | 61 to 66 |
| Random triangles and trapezoids | 135 000 pixels on average | 191.3 | 220 to 233 |

The requirement is at least 30 cuts per second (100 if possible). On my PC the worst case is 1.5 times the minimum, and the random planes are over 100.

### On MRHead

Printed by `Ex0.py` (cloud machine):

| CSV | Cuts per second |
|---|---|
| `planes_100.csv` | 255 to 358 |
| `random_100.csv` | 490 to 565 |

### Before and after

| Version | MRHead, `planes_100.csv` |
|---|---|
| First version, one pixel at a time (`tests/slow_slicing.py`) | about 1 cut per second (100 cuts in 87 s) |
| NumPy version (`slicing.py`) | 255 to 358 cuts per second |

Both versions give exactly the same images (`tests/test_fast_matches_slow.py`).

Most of the time of a cut is now spent on computing the positions of the points and reading the voxels, about 3 to 6 ms each for the biggest cut. The professor said that there is no need to go much over 100, so we stopped here.

### On all the cores (Numba) and on the graphics card (CUDA)

`python benchmark.py --numba --gpu --size N` on my PC, plugged in: Intel Core Ultra 9 285H (16 cores) and NVIDIA GeForce RTX 5070 Ti Laptop (12 GB), driver 617.14, CuPy 14.3.0, Numba 0.68.1. 200 cuts per test, 120 for 500³ and 20 for 1000³. The three versions are measured in the same run, and each number is the median of 3 runs. The CUDA times include the copy of each image back to the PC, but not the copy of the volume (0.1 s, 0.35 s for 1000³). The compilation of Numba (about 1 s the first time, 0.4 s after) is not counted.

Worst case, cuts per second (in brackets: how many times NumPy):

| Volume | NumPy, 1 core | Numba, 16 threads | CUDA |
|---|---|---|---|
| 32³ | 9 841 | 14 149 (1.4) | 9 993 (1.0) |
| 64³ | 6 126 | 14 189 (2.3) | 9 998 (1.6) |
| 128³ | 2 278 | 12 097 (5.3) | 10 275 (4.5) |
| 256³ | 254 | 7 529 (30) | 8 983 (35) |
| 500³ | 47 | 2 058 (44) | 4 858 (103) |
| 1000³ | 10.9 | 287 (26) | 1 056 (97) |

Random planes:

| Volume | NumPy, 1 core | Numba, 16 threads | CUDA |
|---|---|---|---|
| 32³ | 11 760 | 19 158 (1.6) | 11 250 (1.0) |
| 64³ | 9 319 | 18 812 (2.0) | 11 175 (1.2) |
| 128³ | 5 627 | 17 080 (3.0) | 11 021 (2.0) |
| 256³ | 1 720 | 12 963 (7.5) | 10 552 (6.1) |
| 500³ | 180 | 4 331 (24) | 7 285 (40) |
| 1000³ | 37.6 | 1 200 (32) | 3 881 (103) |

![The numbers of the worst case, as a graph](images/speed.png)

- **Up to 128³, Numba is the fastest.** A cut takes less than 0.1 ms, and starting the card takes longer than that. On big volumes the card wins, by 2.4 times at 500³ and 3.7 times at 1000³ in the worst case.
- **Most of the gain is not the card.** NumPy does each step on the whole image and moves big arrays in memory. Numba and CUDA finish a pixel before the next one, like the pseudo-code. In a separate test, Numba on 1 core was already 4.4 times faster than NumPy on the big cuts of the croissant (205 cuts per second instead of 46), and 7.9 times with the smooth cut (91 instead of 11.5).
- The speed of the card changes from one day to the next: the worst case at 500³ gave between 3 243 and 4 868 cuts per second in our runs.
- The kernel uses 64-bit numbers like NumPy, and gives exactly the same images. 32-bit numbers are several times faster on the card, but in a test they changed 30 177 of 5.6 million pixels, so we kept 64 bits.
- For the whole program on MRHead, `--gpu` and `--numba` do not help: the 100 cuts of `planes_100.csv` take 0.3 s with NumPy, and loading CuPy or Numba costs more than that. They are useful for big volumes, or when many cuts are made one after the other, like in the viewer.

**A first kernel, 1.5 times slower.** In the first version, each pixel computed the start, the length and the step of its own row: a square root and three divisions, repeated for the 700 pixels of a row. Now a small kernel does it once per row. On the big cuts of `croissant.nrrd`:

| | First kernel | Now |
|---|---|---|
| Kernel of one cut, nearest | 0.166 ms | 0.049 ms (measured before writing the second kernel, with the rows already on the card) |
| Whole cut, nearest (with the copy to the PC) | 2 708 cuts per second | 4 000 |
| Whole cut, smooth | 2 311 cuts per second | 3 200 |

- The images are the same: 0 pixels changed on 480 cuts.
- The whole cut gains less than the kernel, because Python also has to prepare the cut and bring the image back.
- Starting two kernels instead of one has a cost: under 128³ the new version is 5 to 16% slower.

### Trilinear interpolation and the viewer

`python benchmark.py --numba --gpu --smooth --count 40`, 500³ volume, same computer, median of 3 runs:

| Planes | NumPy, 1 core | Numba, 16 threads | CUDA |
|---|---|---|---|
| Worst case | 11.8 | 782 (66) | 3 840 (325) |
| Random | 65.3 | 2 546 (39) | 5 901 (90) |

![The same cut with the nearest voxel and with the smooth cut](images/smooth.png)

With the nearest voxel, tilted edges have steps like stairs (the skull, the dark ventricle). The mix of 8 voxels removes most of them; it also removes a little of the noise, and it does not add any detail.

The interpolation costs little on the card, and makes the NumPy version about 4 times slower.

In the viewer (cut, 2D image and 3D view), smooth, images per second:

| Volume | CUDA | Numba | NumPy |
|---|---|---|---|
| MRHead | 85 | 95 | not measured |
| 500³ (croissant) | 74 | 70 | 10 |

This is where Numba and the card change something for the user: the image follows the mouse. The cut takes about 1 ms, the rest of the time is the display. So for the viewer, a computer without an NVIDIA card is now as good as one with a card.

The three views, on battery and without the card (Numba, screen of 60 Hz), images per second while the plane turns:

| Volume | One view | Three views, first version | Three views, now |
|---|---|---|---|
| MRHead | 32 | 14 | 46 |
| 500³ (croissant) | 24 | 12 | 31 |

The slices themselves were not the problem. Qt showed the whole window again for each view that changed, and waited for the screen each time. Now the four images are in one drawing area, and the window does not wait for the screen; the single view gains too (52 and 39).

### On a real 500³ volume: the croissant

`benchmark.py` uses random bytes. This is the whole program on `croissant.nrrd` (DATASET.md), 100 planes per CSV made by `make_planes.py`, one run each, same computer. Cuts per second printed by `Ex0.py`:

| Planes | NumPy | Numba | CUDA | NumPy, smooth | Numba, smooth | CUDA, smooth |
|---|---|---|---|---|---|---|
| Turning | 42.5 | 488 | 1 048 | 9.4 | 501 | 1 200 |
| Random | 151 | 1 817 | 1 969 | 62.3 | 1 648 | 1 860 |

- The videos of the three versions are identical, byte for byte, in the 4 cases.
- Numba and CUDA are slower here than in `benchmark.py` (2 058 and 4 858 for the turning planes): here each cut is followed by the writing of a video image, there the cuts follow each other.
- For the whole program, the turning planes take 4.4 s with NumPy, 2.7 s with Numba and 2.5 s with CUDA, and 12.8 s, 2.6 s and 2.4 s with the smooth cut. Reading the file and writing the video take most of the rest.

The automatic choice, whole program (median of 3 runs for the first three columns, one run for the last):

| Job | NumPy | Numba | CUDA | Automatic |
|---|---|---|---|---|
| MRHead, `planes_100.csv` | 1.09 s | 1.55 s | 1.52 s | 1.11 s (NumPy) |
| Croissant, random | 2.04 s | 2.26 s | 2.28 s | 2.03 s (NumPy) |
| Croissant, turning | 3.77 s | 2.60 s | 2.54 s | 2.63 s (CUDA) |

![The viewer on the croissant](images/viewer_croissant.png)

## What we learned

- The first version was correct but 30 times too slow. The same steps on whole arrays were enough, without changing the algorithm.
- Keeping the slow version as a reference made the fast version safe to write: every difference shows in the tests.
- Random planes and the sphere test found two rounding bugs that hand-made examples did not show (DESIGN.md, section 5).
