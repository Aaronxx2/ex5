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
| 32³ | 11 906 | 32 855 (2.8) | 12 188 (1.0) |
| 64³ | 5 314 | 27 822 (5.2) | 7 432 (1.4) |
| 128³ | 2 446 | 19 659 (8.0) | 13 432 (5.5) |
| 256³ | 213 | 9 120 (43) | 12 130 (57) |
| 500³ | 42.6 | 2 015 (47) | 4 858 (114) |
| 1000³ | 10.9 | 298 (27) | 1 200 (110) |

Random planes:

| Volume | NumPy, 1 core | Numba, 16 threads | CUDA |
|---|---|---|---|
| 32³ | 13 098 | 34 709 (2.7) | 14 672 (1.1) |
| 64³ | 7 326 | 35 974 (4.9) | 7 349 (1.0) |
| 128³ | 5 022 | 34 403 (6.9) | 12 748 (2.5) |
| 256³ | 1 351 | 16 586 (12) | 7 139 (5.3) |
| 500³ | 146 | 4 820 (33) | 8 616 (59) |
| 1000³ | 36.2 | 1 145 (32) | 3 842 (106) |

![The numbers of the worst case, as a graph](images/speed.png)

- **Up to 128³, Numba is the fastest.** A cut takes about 0.05 ms, and starting the card takes longer than that. On big volumes the card wins, by 2.4 times at 500³ and 4 times at 1000³ in the worst case.
- **Most of the gain is not the card.** NumPy does each step on the whole image and moves big arrays in memory. Numba and CUDA finish a pixel before the next one, like the pseudo-code. In a separate test, Numba on 1 core was already 4.4 times faster than NumPy on the big cuts of the croissant (205 cuts per second instead of 46), and 7.9 times with the smooth cut (91 instead of 11.5).
- The speed changes from one run to the next, most of all on small volumes and on the card: at 32³ the 3 runs of the worst case on the card gave 7 372, 12 188 and 14 239 cuts per second, and at 500³ we got between 3 243 and 5 489 on different days.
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

**The checks took longer than the cut.** On a small volume, most of the time was not the cut but `check_shape`: about 10 small NumPy arrays for 4 points. With plain Python numbers it takes 0.004 ms instead of 0.041. Old and new code in turns, 5 times each, worst case, cuts per second:

| Volume | NumPy | Numba | CUDA |
|---|---|---|---|
| 32³ | 8 402 → 15 256 | 12 499 → 36 088 | 5 937 → 16 250 |
| 64³ | 4 818 → 7 275 | 10 435 → 37 136 | 5 428 → 15 083 |
| 128³ | 2 192 → 2 548 | 10 581 → 24 783 | 5 264 → 13 729 |

On 32 000 shapes (22 146 valid and 9 854 wrong ones), the old and the new checks give the same numbers and the same messages.

### Trilinear interpolation and the viewer

`python benchmark.py --numba --gpu --smooth --count 40`, 500³ volume, same computer, median of 3 runs:

| Planes | NumPy, 1 core | Numba, 16 threads | CUDA |
|---|---|---|---|
| Worst case | 10.1 | 685 (68) | 3 864 (383) |
| Random | 59.8 | 2 279 (38) | 6 655 (111) |

![The same cut with the nearest voxel and with the smooth cut](images/smooth.png)

With the nearest voxel, tilted edges have steps like stairs (the skull, the dark ventricle). The mix of 8 voxels removes most of them; it also removes a little of the noise, and it does not add any detail.

The interpolation costs little on the card, and makes the NumPy version about 4 times slower.

In the viewer (cut, 2D image and 3D view), smooth cut, images per second while the plane turns, plugged in (median of 3 runs):

| Volume | Views | CUDA | Numba | NumPy |
|---|---|---|---|---|
| MRHead | one | 62 | 67 | 32 |
| MRHead | three | 46 | 61 | 34 |
| 500³ (croissant) | one | 60 | 53 | 11 |
| 500³ (croissant) | three | 51 | 44 | 11 |

This is where Numba and the card change something for the user: on a big volume the image follows the mouse. The cut takes about 1 ms, the rest of the time is the display, so these numbers change with what else the computer is doing. Other programs were running during this table; the best runs on the croissant, with one view, gave about 70 with the card and with Numba. So for the viewer, a computer without an NVIDIA card is almost as good as one with a card.

The first version of the three views was slow. On battery and without the card (Numba, screen of 60 Hz), images per second while the plane turns:

| Volume | One view | Three views, first version | Three views, now |
|---|---|---|---|
| MRHead | 32 | 14 | 46 |
| 500³ (croissant) | 24 | 12 | 31 |

The slices themselves were not the problem. Qt showed the whole window again for each view that changed, and waited for the screen each time. Now the four images are in one drawing area, and the window does not wait for the screen; the single view gains too (52 and 39).

### On a real 500³ volume: the croissant

`benchmark.py` uses random bytes. This is the whole program on `croissant.nrrd` (DATASET.md), 100 planes per CSV made by `make_planes.py`, same computer, plugged in. Cuts per second printed by `Ex0.py` (median of 3 runs, one run for the smooth cut):

| Planes | NumPy | Numba | CUDA | NumPy, smooth | Numba, smooth | CUDA, smooth |
|---|---|---|---|---|---|---|
| Turning | 45.5 | 357 | 1 831 | 11.0 | 379 | 1 744 |
| Random | 135 | 1 537 | 2 502 | 62.4 | 1 669 | 2 415 |

- The videos of the three versions are identical, byte for byte, in the 4 cases.
- Numba and CUDA are slower here than in `benchmark.py` (2 015 and 4 858 for the turning planes): here each cut is followed by the writing of a video image, there the cuts follow each other.
- For the whole program, the turning planes take 3.7 s with NumPy, 2.7 s with Numba and 2.6 s with CUDA, and 10.6 s, 3.1 s and 2.8 s with the smooth cut. Loading the packages, reading the file and writing the video take most of the rest.

**Changing the image to gray took longer than the cut.** With the card, a cut of the croissant takes 0.27 ms, but `to_frame` took 3.1 ms. A voxel of 8 or 16 bits only has 256 or 65 536 possible values, so the gray of each value is now computed once and read in a table: 0.8 ms, with the same gray for every value. With the faster checks, the 100 turning planes take 2.85 s instead of 3.23 s (median of 5 runs, old and new in turns; the computer was slower at that moment than for the tables around).

The automatic choice, whole program (median of 3 runs):

| Job | NumPy | Numba | CUDA | Automatic |
|---|---|---|---|---|
| MRHead, `planes_100.csv` | 1.03 s | 1.61 s | 1.74 s | 1.06 s (NumPy) |
| Croissant, random | 2.27 s | 2.48 s | 2.45 s | 2.04 s (NumPy) |
| Croissant, turning | 3.71 s | 2.73 s | 2.57 s | 2.44 s (CUDA) |

It takes the fastest version in the 3 cases. The differences between the last column and the same version alone are only the changes from one run to the next.

![The viewer on the croissant](images/viewer_croissant.png)

## Following a real vessel: the aorta

`CTA-cardio.nrrd` (DATASET.md) with the 24 points of `demo/aorta_points.csv`, opened in the viewer with **Import CSV**. The widths are measured with **Measure**, from one side of the vessel to the other, at the layer z = 250:

| Image | Width of the aorta |
|---|---|
| Axial slice (the usual one) | 66 mm |
| Plane that follows the curve, at 57 mm from its start | 24 mm |

![The aorta: 66 mm on the usual slice, 24 mm straight across, and made straight along its curve](images/aorta.png)

- The arch of the aorta is almost horizontal, so a horizontal slice cuts it lengthwise. A doctor knows this shape and would not be wrong here, but the same error is smaller and harder to see on a vessel that is only a little bent.
- The 342 mm of aorta are in one image. The bright vessel stays in the middle from one end to the other: the points are well placed.
- The width depends on where we click: 1 or 2 mm between two tries. It is not compared with the measure of a doctor.
- The points were not clicked by hand: a small script, not in the repository, looked for the center of the vessel, all along it. On average the curve is 0.2 mm from the center that this script finds, 1.6 mm at worst. The curve and the images are made by the program.
- One click on the blood with the region tool takes the whole body: the limit of the scan is between the air and the body. A dark object in the blood is found alone, see the next section.

## Is the volume of a region right?

For a brain we do not know the answer, so we use balls of radius 30 mm: 4/3 × π × 30³ = 113.1 cm³. `python check_region.py --clicks 100` puts different grays inside, clicks on random voxels of the ball, also on its edge, and compares:

![Nine balls of known volume, and what the program found in red](images/region_balls.png)

| Ball | Found by 100 clicks | Biggest error |
|---|---|---|
| one gray, noise, two grays, four grays, from dark to bright, cubes of all grays, each voxel its gray | always 112.9 cm³ | 0.1% |
| two grays or cubes of all grays, with a dark wall and a skin that touches the ball by 6 small bridges | always 112.8 cm³ | 0.2% |

We chose the rules by looking at these balls, so we also tried 27 other ones, made with other random numbers (216 clicks): the biggest error was 0.23%.

**The first version failed this test.** It took the voxels of about the same value as the click. On almost the same balls (16 clicks in each), it was right for 94% of the clicks with one gray and 81% with a different gray in each voxel, but only 12% with noise, 6% with two grays and 0% with four. Before that, it had looked good on MRHead, because we had chosen its numbers on this head: one good picture proves nothing.

Where it stops working (ball of two grays, 70 and 90, in a skin of 80):

| Change | Found (113 is right) |
|---|---|
| gray of the wall: 15, 30, 38 | 113, 113, 113 to 114 |
| gray of the wall: 45, 55 | 309, 310: the skin is counted too |
| wall of 4, 2 or 1.3 mm | 113 |
| bridges of 3, 6, 10, 16 mm | 113, 113, 115, 133: a part of a wide bridge is counted |

On real volumes:

| Click | Found |
|---|---|
| 100 random clicks in the brain of MRHead | 1 357 cm³ each time, 0.5 s per click |
| in the ventricles (dark) | 13 cm³ |
| 6 random clicks in the dough of the croissant | 168.5 cm³ each time, about 1 s per click |

These three are not checked against a known answer. The volume depends on the limit. For the brain the program chose 41 and 5 layers. With 44 it is 1 321 cm³, and with 38 the region goes into the skin (3 040 cm³): 5 layers are not enough any more. So on a head the volume is an estimate, and the image must be checked.

### Small dark objects: clots in a vessel

`python check_region.py --clicks 100` also makes clots in a vessel, with the values of a CT scan (body and clot 60, blood 400, noise 20). A stalk of 2.4 mm holds them to the wall. One click near the middle:

| Real volume | Found by 100 clicks | Biggest error |
|---|---|---|
| 0.57 cm³ | always 0.54 cm³ | 4.4% |
| 1.06 cm³ | always 1.01 cm³ | 4.8% |
| 2.87 cm³ | always 2.83 cm³ | 1.3% |
| 6.14 cm³ | always 6.11 cm³ | 0.6% |

Then a harder test, on the real scan of the aorta. A small script, not in the repository, added fake clots to it: irregular shapes, different sizes, grays, noise, blur and contrast. We chose the rules on 50 clots, and measured on 80 other ones, with 6 clicks near the middle of each:

| 80 clots never seen before | Error under 10% | Error under 20% |
|---|---|---|
| the same limit (230) and 1 layer every time | 34% of the clicks | 50% |
| our first version of Mori's idea | 46% | 72% |
| final version, all the clots | 85% | 97% |
| final version, clots of more than 0.3 cm³ | 96% | 98% |
| final version, clots of less than 0.3 cm³ | 58% | 94% |

- The biggest error is 21%, and 9 clicks out of 480 give the whole body.
- **Glued to the wall** (30 other clots, 180 clicks): 144 clicks give the whole body, because the clot and the wall have the same gray. The 36 other ones are right within 14%.
- The found volume is often 3% too small: a part of the stalk is not counted.
- These clots are fake. Real ones can be glued to the wall, or have a gray that is not the same everywhere. We did not try a real one.
- On 300 random clicks in the tissue of the real scan, this search gives a small object 6 times. In the head, it also finds a dark cavity behind the brain stem (6 cm³), where the program took all the dark voxels before.
- The brain, the ventricles, the croissant and the 9 balls give exactly the same volumes as before.

## What we learned

- The first version was correct but 30 times too slow. The same steps on whole arrays were enough, without changing the algorithm.
- Keeping the slow version as a reference made the fast version safe to write: every difference shows in the tests.
- Measure before making faster: twice, the slow part was not the cut but something around it (the checks of the shape, the change to gray), and in the viewer it was the display.
- Random planes and the sphere test found two rounding bugs that hand-made examples did not show (DESIGN.md, section 5).
