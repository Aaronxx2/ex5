# Testing

## How to run

```powershell
python -m pip install -r requirements.txt
python -m pytest            # all the tests
python -m pytest -q tests/test_sphere.py   # one file
python benchmark.py         # speed on a 500^3 volume
```

The tests make their own volumes and files (in a temporary folder), so they do not need `MRHead_1.nrrd`.

## Strategy

The hard part is to know the right image. Looking at a cut of the MRI does not prove it is right. So the tests use volumes where we know the answer in advance, and check the result in four ways:

| Level | Idea | File |
|---|---|---|
| Shape | a sphere looks the same from every direction: a plane cuts it along a disk of known size | `test_sphere.py` |
| Position of every pixel | each voxel holds its own coordinates, so each pixel tells which voxel was read; we check it is on the plane, at the right row and the right place in the row | `test_coordinates.py` |
| Exact cuts | small cuts where the whole image can be written by hand | `test_coordinates.py` |
| Same as the reference | the fast NumPy version must give exactly the images of the slow loop version, which follows the pseudo-code line by line | `test_fast_matches_slow.py` |

Then the bad inputs (`test_bad_input.py`) and the demo program itself, with real NRRD, CSV and MP4 files (`test_ex0.py`).

Random planes always come from a fixed seed, so a test gives the same result every time.

## Do the tests find bugs?

A test that always passes proves nothing. We broke the code on purpose and ran `test_coordinates.py` and `test_sphere.py`:

| Bug put in on purpose | Failed cases |
|---|---|
| `v_ac` 3% too long | 7 |
| rows upside down | 9 |
| columns left-right | 8 |
| round down instead of to the nearest | 9 |
| no step before the first row | 9 |

The sphere test alone did not see the first one: it checks the shape, not the place of each pixel. That is why we have both.

The same for the search of a small dark object (`find_dark` in `region.py`): 6 bugs, one after the other, and `test_region.py` finds each of them. The first version of these tests missed two, so we made them stricter.

Bugs found by the tests in the real code:

- the last step went past `b` and `c`, and the last row went out of the image (`random_100.csv`);
- `48.00000000000001` instead of `48` gave one column too many (`test_sphere.py`);
- three points on one line with `dist(a,b) = dist(a,c)` were accepted as a triangle (`test_bad_input.py`).

## Test cases

| Test | Input | Expected | Requirement |
|---|---|---|---|
| `test_sphere.py::test_plane_through_center_gives_disk_of_radius_R` | square through the center of the sphere, 10 directions | about π·20² white pixels (± half a pixel around the edge) | FR-4 |
| `test_sphere.py::test_plane_away_from_center_gives_smaller_disk` | square at 5, 10, 15, 18 from the center | about π·(20² − d²) white pixels | FR-4 |
| `test_sphere.py::test_plane_outside_sphere_has_no_sphere_pixels` | square at 25 from the center | no white pixel | FR-4 |
| `test_sphere.py::test_same_disk_from_every_angle` | same distance, 6 directions | about the same count | FR-4 |
| `test_sphere.py::test_triangle_disk_is_stretched` | triangle through the center | π·20² × `dab / height` white pixels | FR-4 |
| `test_sphere.py::test_only_known_values` | square bigger than the volume | only 0, 200 and 255 | FR-4, FR-5 |
| `test_coordinates.py::test_every_pixel_comes_from_the_right_place` | 90 random triangles and trapezoids | each voxel read is at most √3/2 from the plane, at the height of its row, and at the place of its column | FR-4 |
| `test_coordinates.py::test_full_rows_when_the_plane_is_inside_the_volume` | squares of side 20 inside the volume | 20 × 21 image with no black pixel | FR-4 |
| `test_coordinates.py::test_flat_square_is_a_slice_of_the_volume` | square in the layer z = 20 | exactly `M[6:31, 5:31, 20]` | FR-4 |
| `test_coordinates.py::test_layer_number_only` | `M = z + 1`, flat triangle at z = 20 | only 0 and 21 | FR-4 |
| `test_coordinates.py::test_rounding_half_goes_up` | flat square at z = 20.5, 19.5, 20.4, 20.6 | layers 21, 20, 20, 21 | FR-6 |
| `test_coordinates.py::test_first_row_is_one_step_after_a` | square starting at x = 5 | row 0 reads x = 6 | FR-4 |
| `test_coordinates.py::test_last_step_is_shorter` | side of length 10.5 | 11 rows, the last one reads x = 16 | FR-4 |
| `test_coordinates.py::test_outside_volume_is_black` | square with y from −10 to 10 | columns 0–9 black, 10–20 read | FR-5 |
| `test_coordinates.py::test_plane_completely_outside_is_all_black` | square far away | all black | FR-5 |
| `test_coordinates.py::test_values_keep_their_type` | 8, 16, 32-bit volume with the maximum value | same type, same maximum | FR-7 |
| `test_coordinates.py::test_csv_points_are_put_in_the_order_of_extract_slice` | 3 points, then 4 points | (a, b, c) becomes (a, a, b, c), (a1, b, a2, c) becomes (a1, a2, b, c) | FR-3 |
| `test_coordinates.py::test_professor_trapezoid_is_valid_side_by_side` | row 5 of the professor's example | accepted (two sides of 502.5) | FR-3 |
| `test_fast_matches_slow.py` (3 tests) | 110 random and 36 turning planes, 2 memory orders | exactly the same images | FR-4, NFR-1 |
| `test_gpu.py` (10 tests, skipped without an NVIDIA card) | random and turning planes, 7 voxel types, nearest and smooth, big images, bad shape, the same video with `--gpu` | exactly the images of the NumPy version | FR-4, NFR-1 |
| `test_bad_input.py::test_bad_shapes_are_rejected` | 14 bad shapes: coincident points, `b = c`, flat triangle, unequal sides, small base too big, bent trapezoid, bases not parallel, crossed sides, too big, nan, inf | error with the reason | FR-2, FR-3, ER-3 |
| `test_bad_input.py::test_almost_isosceles_is_accepted` | sides differ by 0.0005 | accepted | FR-2 |
| `test_bad_input.py::test_just_not_isosceles_is_rejected` | sides differ by 0.002 | rejected | FR-2 |
| `test_bad_input.py::test_negative_coordinates_are_allowed` | triangle half at x < 0 | no error, black part and read part | FR-5 |
| `test_bad_input.py::test_good_4_point_shapes_are_accepted` | trapezoid, square, parallelogram, bases parallel within EPS | no error | FR-3 |
| `test_bad_input.py`, 5 tests on comments and empty lines | `# ...` before and after the header, empty lines, only commas, quotes in a comment | lines skipped, the other planes are all read, errors give the real line of the file | ER-5 |
| `test_bad_input.py::test_bad_rows_give_the_row_number` | 6 bad rows (2 points, text, 5 points, ...) | error with "CSV row 3" | ER-2 |
| `test_bad_input.py::test_nan_and_inf_are_rejected` | `nan`, `inf`, `-inf` | error with the row number | ER-2 |
| `test_bad_input.py::test_empty_csv` | header only | error "no planes" | ER-2 |
| `test_bad_input.py::test_rows_keep_their_order` | 3 rows | rows 2, 3, 4 in this order | FR-8 |
| `test_ex0.py::test_nrrd_types_are_read_with_x_first` | real NRRD files of 8, 16, 32 bits | right shape, type and value | FR-1 |
| `test_ex0.py::test_missing_file_gives_an_error` | NRRD file missing | error | ER-1 |
| `test_ex0.py::test_a_file_that_is_not_a_volume_gives_a_clear_error` | empty file, text, volume cut in the middle | error "not a volume that can be read", no video | ER-1 |
| `test_ex0.py::test_every_program_says_it_in_one_line` | a text file given to the 4 programs of the command line | one line that starts with `Error:`, exit code 1 | ER-1 |
| `test_ex0.py::test_one_frame_per_row` | CSV of 3 rows | MP4 with 3 frames | FR-8 |
| `test_ex0.py::test_bad_planes_get_an_error_frame_and_the_others_are_cut` | 5 rows, row 3 not isosceles, row 5 with text | 5 frames in order, 2 with an error text, 2 warnings with the row number | ER-2, ER-3 |
| `test_ex0.py::test_only_bad_planes_still_make_a_video` | 2 bad rows | 2 error frames | ER-2, ER-3 |
| `test_ex0.py::test_error_text_fits_in_the_frame` | long message, 3 sizes of frame | the text does not touch the border | ER-2 |
| `test_ex0.py::test_professor_example` | `professor_example.csv` | 4 frames, the third is an error frame | ER-3 |
| `test_ex0.py::test_bad_csv_file_stops_and_keeps_an_old_video` | empty file, no plane, no header, other header | error, old file not changed | ER-4 |
| `test_ex0.py::test_error_while_writing_leaves_no_half_video` | error after 0, 1 and 30 frames | old file not changed, no temporary file | ER-4 |
| `test_ex0.py::test_same_value_same_gray_in_every_frame` | value 100 in two images with different maximums | same gray 127 in both | FR-9 |
| `test_ex0.py::test_gray_table_gives_the_same_gray_as_the_formula` | every value of 8 and 16 bits, signed or not, and types without a table | same gray as the formula | FR-9 |
| `test_ex0.py::test_small_image_is_in_the_middle_of_a_black_frame` | 2 × 4 image, 16 × 16 frame | image in the middle, the rest black | FR-10 |
| `test_make_planes.py::test_written_csv_is_read_back_by_ex0` | 12 turning planes, 12 random planes | `Ex0.py` reads 12 rows back and every shape is valid | FR-2, FR-3 |
| `test_smooth.py` (4 tests) | volume that grows regularly, points on the voxels, random volumes | the exact value between the voxels, same as nearest on the voxels, never outside the range | FR-12 |
| `test_trajectory.py` (12 tests) | turns, sweeps and paths in voxels of 1 × 1 × 1.3 mm, a ball of 12 mm | exact angles and distances in mm, planes through the pivot, the disk keeps its area at every angle | FR-13, FR-14 |
| `test_numba.py` (9 tests, skipped without Numba) | 9 voxel types with negative values, biggest value of 32 bits, random and turning planes, nearest and smooth, 1 core, the same video with `--numba` | exactly the images of `slicing.py` | FR-17 |
| `test_versions.py` (5 tests) | small and big jobs, a card that fails, a missing version that the user asked | NumPy for the small job, else the fastest; the next version after a failure; an error when it was asked | FR-18 |
| `test_orientation.py` (6 tests) | the 48 ways to store a volume (order and direction of the axes), two spaces, a file without directions, 20 random planes on each slice | the left, the back and the head of the patient are always on the right side of the image; the line of a plane is on the plane and on the slice | FR-21 |
| `test_curve.py` (9 tests) | points on a circle, on a line and on a twisted curve; a bent tube of radius 4 mm, with voxels that are not cubes | equal steps, the right length, planes across the curve that never spin; the tube is always the same disk, and a band of 8 mm when it is unrolled | FR-23, FR-24 |
| `test_region.py` (15 tests) | 9 balls of radius 30 mm with different grays, noise or a skin around, 5 clicks in each; clicks on the last voxels of the edge; a dark ball; small balls; a ball cut by the edge of the volume; random spots with 4 types of voxels; clots in a vessel, near its wall and glued to it; clicks in the noise | the volume of the formula within 1%, and the right voxels; exactly the region of a slow NumPy version; the volume of the clot within 7% (10% near the wall), and no small volume when the clot is glued | FR-25, FR-26 |
| `test_viewer.py` (32 tests, without a screen) | click on the only bright voxel, turn, path, CSV, MP4; a CSV with 3 good shapes and a wrong one; 30 random shapes in 3D | this voxel becomes the pivot, the files contain the movement; the video is the one of `Ex0.py`, byte for byte; each pixel is at its place, within one voxel; the three views follow a click and the wheel; a line of 12 and 16 mm measures 20 mm; the big image and the slices have the same left; dragging the orange line by 30° turns the plane by 30°; a curve and a region made with real clicks; every tab fits on a screen of 1280 × 720 | FR-15, FR-19 to FR-25, NFR-5 |

## Not tested automatically

- The 3D view of the viewer and how the window looks: checked by using it.
- The video itself after MP4 compression (FR-9, FR-10): checked by watching the videos in `demo/`. The frames before compression are tested.
- The speed (NFR-1): measured with `benchmark.py` and `Ex0.py`, see [EXPERIMENT.md](EXPERIMENT.md). A speed test in pytest would depend on the computer.
