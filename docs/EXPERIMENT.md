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

### On the graphics card (CUDA)

`python benchmark.py --gpu --size N` on my PC, plugged in: Intel Core Ultra 9 285H and NVIDIA GeForce RTX 5070 Ti Laptop (12 GB), driver 617.14, CuPy 14.3.0. 200 cuts per test, 120 for 500³ and 20 for 1000³. Each number is the median of 3 runs. The CUDA times include the copy of each image back to the PC, but not the copy of the volume (0.1 s, 0.35 s for 1000³).

Cuts per second:

| Volume | Worst case, NumPy | Worst case, CUDA | Gain | Random, NumPy | Random, CUDA | Gain |
|---|---|---|---|---|---|---|
| 32³ | 8 087 | 7 685 | 1.0 | 11 468 | 8 121 | 0.7 |
| 64³ | 5 338 | 6 645 | 1.2 | 7 945 | 7 716 | 1.0 |
| 128³ | 2 336 | 6 319 | 2.7 | 4 994 | 6 786 | 1.4 |
| 256³ | 221 | 7 667 | 35 | 1 364 | 7 961 | 5.8 |
| 500³ | 48 | 3 878 | 81 | 164 | 5 885 | 36 |
| 1000³ | 11.1 | 1 147 | 103 | 36.6 | 3 490 | 95 |

![The same numbers for the worst case, as a graph](images/speed.png)

- The speed on the card changes a lot from one run to the next: the 3 runs of the worst case at 500³ gave 3 243, 3 878 and 4 197 cuts per second.
- The bigger the volume, the bigger the gain. Under about 64³ there is no gain: starting the kernels takes longer than the cut.
- The NumPy version uses one core of the processor, so this is not a comparison with the best possible CPU version.
- The kernel uses 64-bit numbers like NumPy, and gives exactly the same images. In a first test on 60 big cuts, 32-bit numbers were about 2 times faster but changed 101 891 of the 21 million pixels, so we kept 64 bits.
- For the whole program on MRHead, `--gpu` does not help: `planes_100.csv` takes 1.2 s instead of 1.0 s. The 100 cuts take 0.03 s instead of 0.28 s, but loading CuPy costs more than that. The card is useful for big volumes, or when many cuts are made one after the other.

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

`python benchmark.py --gpu --smooth --count 40`, 500³ volume, same computer, median of 3 runs:

| Planes | NumPy | CUDA | Gain |
|---|---|---|---|
| Worst case | 12.0 | 3 153 | 263 |
| Random | 61.6 | 4 885 | 79 |

![The same cut with the nearest voxel and with the smooth cut](images/smooth.png)

With the nearest voxel, tilted edges have steps like stairs (the skull, the dark ventricle). The mix of 8 voxels removes most of them; it also removes a little of the noise, and it does not add any detail.

The interpolation costs little on the card, and makes the NumPy version about 4 times slower.

In the viewer (cut, 2D image and 3D view, one run of 90 images, 40 or 20 on the CPU):

| Volume | Card, smooth | CPU, nearest | CPU, smooth |
|---|---|---|---|
| MRHead | 85 images/s | not measured | not measured |
| 500³ | 74 images/s | 23 images/s | 10 images/s |

This is where the card changes something for the user: the image follows the mouse. On the card the cut takes about 1 ms, the rest of the time is the display.

### On a real 500³ volume: the croissant

`benchmark.py` uses random bytes. This is the whole program on `croissant.nrrd` (DATASET.md), 100 planes per CSV made by `make_planes.py`, one run each, same computer. Cuts per second printed by `Ex0.py`:

| Planes | NumPy | CUDA | NumPy, smooth | CUDA, smooth |
|---|---|---|---|---|
| Turning | 42.5 | 1 048 | 9.4 | 1 200 |
| Random | 151 | 1 969 | 62.3 | 1 860 |

- The videos of the processor and of the card are identical, byte for byte, in the 4 cases.
- On the card this is slower than in `benchmark.py` (about 3 900 for the turning planes): here each cut is followed by the writing of a video image, there the cuts follow each other.
- For the whole program, the turning planes take 4.4 s on the processor and 2.5 s on the card, and 12.8 s and 2.4 s with the smooth cut. Reading the file and writing the video take most of the rest.
- In the viewer: 74 images per second on the card (smooth), 23 on the processor (nearest), 10 on the processor (smooth).

![The viewer on the croissant](images/viewer_croissant.png)

## What we learned

- The first version was correct but 30 times too slow. The same steps on whole arrays were enough, without changing the algorithm.
- Keeping the slow version as a reference made the fast version safe to write: every difference shows in the tests.
- Random planes and the sphere test found two rounding bugs that hand-made examples did not show (DESIGN.md, section 5).
