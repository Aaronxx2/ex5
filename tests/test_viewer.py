# The window of viewer.py, without a screen (Qt draws in memory).
# Skipped on a computer without the packages of requirements-gui.txt.

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import imageio.v2 as imageio
import nrrd
import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("OpenGL")

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import curve
import Ex0
import versions
import viewer
from Ex0 import read_planes
from make_planes import random_planes
from slicing import extract_slice, four_points
from trajectory import View, corners, rotation, start_turn

SPACING = [1, 1, 1.3]
SHAPE = (40, 36, 30)
SPOT = (12, 25, 20)  # the only very bright voxel


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path):
    volume = np.full(SHAPE, 50, dtype=np.uint8)
    volume[SPOT] = 250
    nrrd_path = tmp_path / "volume.nrrd"
    nrrd.write(str(nrrd_path), volume, {"spacings": SPACING}, index_order="F")
    window = viewer.Viewer(cpu=True)
    window.guard = lambda function, *args: function(*args)  # an error must stop the test
    window.open_volume(nrrd_path)
    yield window
    window.close()


def test_opens_in_the_middle_of_the_volume(window):
    assert [box.value() for box in window.pivot] == [19.5, 17.5, 14.5]
    assert window.device.startswith(("Numba", "NumPy"))  # not the card
    assert window.item.image.max() > 0


@pytest.mark.parametrize("faces", [0, 1, 2])
def test_click_on_a_point_makes_it_the_pivot(window, faces):
    # Go to the bright voxel with the depth only, look for it on the screen and click there.
    window.smooth.setChecked(False)  # the bright voxel must not be mixed with the others
    window.faces.setCurrentIndex(faces)
    window.roll.box.setValue(20)
    moved = (np.array(SPOT) - window.view.center) * window.spacing
    window.depth.box.setValue(float(moved @ window.view.turn[:, 2]))
    window.white.box.setValue(250)
    row, col = np.unravel_index(window.item.image.argmax(), window.item.image.shape)
    place = window.item.mapToParent(QPointF(col + 0.5, row + 0.5))
    window.move_pivot(place.x(), place.y())
    assert np.allclose([box.value() for box in window.pivot], SPOT, atol=0.8)
    # The bright voxel is now in the middle of the image.
    height, width = window.item.image.shape
    assert window.item.image[height // 2 - 2:height // 2 + 2, width // 2 - 2:width // 2 + 2].max() == 255


def test_click_outside_the_volume_does_nothing(window):
    window.move_pivot(30, 0)
    assert [box.value() for box in window.pivot] == [19.5, 17.5, 14.5]


def test_turn_is_saved_for_ex0(window, tmp_path):
    window.last.setValue(90)
    window.step.setValue(10)
    window.make_movement()
    window.play.setChecked(False)
    assert len(window.views) == 10
    window.time.setValue(4)
    assert window.view is window.views[4]
    window.save_csv(tmp_path / "turn.csv")
    saved = [points for row, points in read_planes(tmp_path / "turn.csv")]
    assert np.allclose(saved, [corners(view, window.spacing) for view in window.views], atol=1e-6)


def test_path_and_video(window, tmp_path):
    window.add_key()
    window.yaw.box.setValue(60)
    window.add_key()
    window.between.setValue(6)
    window.make_path()
    window.play.setChecked(False)
    window.save_mp4(tmp_path / "path.mp4")
    with imageio.get_reader(tmp_path / "path.mp4") as video:
        assert sum(1 for frame in video) == 7


def test_a_ball_is_round_in_the_video():
    # In voxels that are not cubes the cut of a ball is an ellipse; the video shows a disk.
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in (60, 60, 46)], indexing="ij"), axis=-1)
    middle = (np.array([60, 60, 46]) - 1) / 2
    ball = (np.linalg.norm((grid - middle) * SPACING, axis=-1) <= 20).astype(np.uint8)
    view = View(middle, start_turn("x"), 50)
    image = versions.NumpyVolume(ball).extract_slice(*viewer.four_points(corners(view, np.array(SPACING))))
    square = viewer.to_square(image, view, np.array(SPACING), 200)  # 4 pixels per mm
    height, width = [np.ptp(np.nonzero(square.any(axis=axis))[0]) + 1 for axis in (1, 0)]
    assert height == pytest.approx(160, abs=6) and width == pytest.approx(160, abs=6)
    assert np.mean(np.nonzero(square)[0]) == pytest.approx(99.5, abs=2)  # and it is in the middle
    assert np.mean(np.nonzero(square)[1]) == pytest.approx(99.5, abs=2)


def test_gray_limits_ignore_a_few_very_bright_voxels():
    volume = np.full((30, 30, 30), 100, dtype=np.uint16)
    volume[0, 0, :5] = 60000
    assert viewer.gray_limits(volume) == (0, 100)
    assert viewer.gray_limits(np.zeros((5, 5, 5), dtype=np.uint8))[1] > 0  # an empty volume


HEADER = "Number of Points (3 or 4),x1,y1,z1,x2,y2,z2,x3,y3,z3,x4,y4,z4\n"
# A triangle, a trapezoid, a triangle that is not isosceles and a bigger square.
CSV = HEADER + "3,15,2,8,2,28,8,28,28,8,,,\n4,15,5,8,5,25,8,20,5,8,30,25,8\n3,0,0,5,20,0,5,0,9,5,,,\n4,2,2,8,32,2,8,2,32,8,32,32,8\n"


@pytest.mark.parametrize("smooth", [False, True])
def test_imported_csv_gives_the_same_video_as_ex0(window, tmp_path, smooth):
    (tmp_path / "planes.csv").write_text(CSV)
    window.smooth.setChecked(smooth)
    window.import_csv(tmp_path / "planes.csv")
    assert "4 planes, 1 not valid" in window.message.text()
    window.save_mp4(tmp_path / "viewer.mp4")
    options = ["--smooth"] if smooth else []
    Ex0.main([str(tmp_path / name) for name in ("volume.nrrd", "planes.csv", "ex0.mp4")] + options)
    assert (tmp_path / "viewer.mp4").read_bytes() == (tmp_path / "ex0.mp4").read_bytes()


def test_imported_csv_on_the_screen_and_back(window, tmp_path):
    (tmp_path / "planes.csv").write_text(CSV)
    window.import_csv(tmp_path / "planes.csv")
    for i in range(4):
        window.time.setValue(i)
        assert window.frame_text.text() == f"{i + 1} / 4"
        assert window.item.image.shape == window.frame_size
        assert window.scene.plane.visible() == (i != 2)  # an error has no place in 3D
    assert not window.black.isEnabled() and not window.csv_action.isEnabled()
    # Moving the plane goes back to the normal view, and the CSV is still there.
    window.yaw.box.setValue(30)
    assert isinstance(window.view, View) and window.black.isEnabled()
    window.time.setValue(0)
    assert window.view.number == 2
    window.make_movement()
    window.play.setChecked(False)
    assert window.csv_action.isEnabled() and window.black.isEnabled()


def test_a_wrong_csv_changes_nothing(window, tmp_path):
    (tmp_path / "planes.csv").write_text("a,b\n1,2\n")
    before = window.view
    with pytest.raises(ValueError, match="header"):
        window.import_csv(tmp_path / "planes.csv")
    assert window.view is before and window.views == []


def test_csv_shape_is_at_the_right_place_in_3d():
    # The value of each voxel is its position, so the image says where each pixel comes from.
    shape = (60, 50, 40)
    grid = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float64) for s in shape], indexing="ij"))
    spacing, middle = np.array(SPACING), np.array([10, 20, 30])
    for points in random_planes(shape, 30, 0):
        images = [extract_slice(axis + 1, *four_points(points), smooth=True) for axis in grid]
        corner, right, down, border = viewer.row_place(points, spacing, middle)
        inside = images[0] > 0
        y, x = np.nonzero(inside)
        expected = (np.stack([image[inside] for image in images], axis=-1) - 1 - middle) * spacing
        # At most one pixel away: the columns are rounded to whole pixels.
        assert np.abs(corner + x[:, None] * right + y[:, None] * down - expected).max() <= 1.31


def missing(volume, version):
    if version != "numpy":
        raise ValueError("not installed")
    return versions.NumpyVolume(volume), "NumPy"


def test_without_card_and_numba_the_viewer_uses_numpy(monkeypatch):
    monkeypatch.setattr(versions, "open_version", missing)
    cutter, device = viewer.open_fastest(np.ones((5, 5, 5), dtype=np.uint8))
    assert device == "NumPy"
    assert cutter.extract_slice([0, 0, 0], [0, 3, 0], [3, 0, 0], [3, 3, 0], smooth=True).max() == 1


def test_three_views_follow_the_pivot(window):
    window.three_action.trigger()
    assert all(part.scene() is window.picture.scene() for part in window.slices)
    window.white.box.setValue(250)
    window.set_pivot(SPOT)
    for widget in window.slices:
        # The bright voxel is on the three slices, where the two lines cross.
        row, col = np.unravel_index(widget.item.image.argmax(), widget.item.image.shape)
        assert widget.item.image[row, col] == 255
        place = widget.item.mapToParent(QPointF(col + 0.5, row + 0.5))
        assert [line.value() for line in widget.lines] == pytest.approx([place.x(), place.y()])
    assert np.allclose(window.view.center, SPOT)  # and the free plane goes through it


def test_click_on_a_slice_moves_everything(window):
    window.show()
    window.three_action.trigger()
    QApplication.processEvents()
    widget = window.slices[0]  # no directions in the file: facing x, z to the right, y down
    place = widget.box.mapViewToScene(QPointF(20 * SPACING[2], 25))
    QTest.mouseClick(window.picture.viewport(), Qt.LeftButton, pos=window.picture.mapFromScene(place))
    assert [box.value() for box in window.pivot] == pytest.approx([19.5, 25, 20], abs=0.5)
    assert window.slices[2].title.text == "Facing z, z = 20"
    widget.box.scrolled.emit(1)
    assert window.pivot[0].value() == 20.5
    for _ in range(100):
        widget.box.scrolled.emit(1)
    assert window.pivot[0].value() == SHAPE[0] - 1  # stays in the volume


def test_letters_follow_the_plane(window):
    def texts():
        return [item.text() for item in window.sides.items]
    assert texts() == [""] * 4  # the file does not say where the sides are
    window.directions = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])  # like MRHead
    window.redraw()
    assert texts() == ["A", "P", "S", "I"]  # the head from its side
    window.roll.box.setValue(90)
    assert texts() == ["S", "I", "P", "A"]


def test_three_views_with_a_csv(window, tmp_path):
    (tmp_path / "planes.csv").write_text(CSV)
    window.three_action.trigger()
    window.import_csv(tmp_path / "planes.csv")
    assert any(widget.plane.isVisible() for widget in window.slices)
    window.time.setValue(2)  # the row with an error
    assert not any(widget.plane.isVisible() for widget in window.slices)


def test_three_views_can_be_closed_and_opened_again(window):
    window.show()
    big = window.area.width()
    for _ in range(2):
        window.three_action.trigger()
        QApplication.processEvents()
        assert window.area.width() < 0.6 * big
        window.three_action.trigger()
        QApplication.processEvents()
        assert window.area.width() == pytest.approx(big, abs=2)
        assert all(part.scene() is None for part in window.slices)


def click(window, box, x, y):
    # A real click of the mouse on a point of an image.
    position = window.picture.mapFromScene(box.mapViewToScene(QPointF(x, y)))
    QTest.mouseClick(window.picture.viewport(), Qt.LeftButton, pos=position)


@pytest.mark.parametrize("vectors", [
    [[0, 1, 0], [0, 0, -1], [-1.3, 0, 0]],  # like MRHead
    [[1, 0, 0], [0, 1, 0], [0, 0, 2]],
    [[0, 0, -1], [2, 0, 0], [0, 1, 0]],
    [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],  # the mirror of a normal volume
])
def test_left_and_right_are_the_same_on_the_big_image_and_on_the_slices(window, tmp_path, vectors):
    volume = np.random.default_rng(0).integers(1, 200, (30, 34, 38), dtype=np.uint8)
    nrrd.write(str(tmp_path / "v.nrrd"), volume, {"space": "left-posterior-superior", "space directions": np.array(vectors)},
               index_order="F")
    window.open_volume(tmp_path / "v.nrrd")
    window.three_action.trigger()
    for face, expected in [(0, ["R", "L", "A", "P"]), (1, ["R", "L", "S", "I"]), (2, ["A", "P", "S", "I"])]:
        window.faces.setCurrentIndex(face)
        assert window.faces.currentText() == window.slices[face].cut.name
        assert [item.text() for item in window.sides.items] == expected
        assert [item.text() for item in window.slices[face].sides.items] == expected
        assert np.linalg.det(window.view.turn) == pytest.approx(1)
        # The same place of the patient is at the same place of the two images.
        part, pivot = window.slices[face], window.chosen_pivot()
        middle = [line.value() for line in part.lines]
        for right, down in [(0, 0), (7, -4), (-5, 9)]:
            assert np.allclose(window.voxel(right, down), part.voxel(middle[0] + right, middle[1] + down))


def test_measure_in_mm(window):
    window.show()
    window.three_action.trigger()
    window.measure_action.trigger()
    QApplication.processEvents()
    pivot = window.chosen_pivot()
    facing_x = window.slices[0].box  # z to the right (1.3 mm per voxel), y down
    for box, start in [(window.area, (-8, -6)), (facing_x, (6, 5))]:
        click(window, box, *start)
        assert not window.measure.finished
        click(window, box, start[0] + 12, start[1] + 16)
        assert window.measure.finished
        assert window.measure.length == pytest.approx(20, abs=0.4)  # 12, 16, 20; the mouse is on whole pixels
        assert window.measure.text.toPlainText() == f"{window.measure.length:.1f} mm"
    assert np.all(window.chosen_pivot() == pivot)  # these clicks do not move the pivot
    window.yaw.box.setValue(10)
    assert window.measure.length is None  # the image is not the same any more
    window.measure_action.trigger()
    click(window, facing_x, 26, 25)
    assert window.chosen_pivot()[2] == pytest.approx(20, abs=0.5)


def test_measure_on_a_csv_uses_the_size_of_the_voxels(window, tmp_path):
    # A square facing x: its sides are along y (1 mm) and z (1.3 mm).
    (tmp_path / "planes.csv").write_text(HEADER + "4,9,5,5,9,25,5,9,5,25,9,25,25\n3,0,0,5,20,0,5,0,9,5,,,\n")
    window.import_csv(tmp_path / "planes.csv")
    points = [window.voxel(x, y) for x, y in [(100, 100), (110, 100), (100, 110)]]
    assert np.linalg.norm((points[1] - points[0]) * SPACING) == pytest.approx(13)
    assert np.linalg.norm((points[2] - points[0]) * SPACING) == pytest.approx(10)
    window.time.setValue(1)
    assert window.voxel(100, 100) is None  # an error frame has no place in the volume


def test_the_window_fits_on_a_small_screen(window):
    # A projector of 1280 x 720 (or 1920 x 1080 at 150%), without the title and the task bar.
    window.three_action.trigger()
    for i in range(window.tabs.count()):
        window.tabs.setCurrentIndex(i)
        assert window.minimumSizeHint().height() <= 640 and window.minimumSizeHint().width() <= 1280


def test_value_under_the_mouse(window, tmp_path):
    window.show()
    window.three_action.trigger()
    window.set_pivot(SPOT)
    QApplication.processEvents()
    for part in window.slices:
        window.mouse_moved(part.box.mapViewToScene(QPointF(*[line.value() for line in part.lines])))
        assert window.under_mouse.text().split() == ["x", "12", "y", "25", "z", "20", "value", "250"]
    window.mouse_moved(window.area.mapViewToScene(QPointF(0, 0)))
    assert "value 250" in window.under_mouse.text()
    # On a CSV: the bright voxel is on the third row of this square, in its fourth column.
    (tmp_path / "planes.csv").write_text(HEADER + "4,12,22,17,12,32,17,12,22,27,12,32,27\n")
    window.smooth.setChecked(False)
    window.import_csv(tmp_path / "planes.csv")
    QApplication.processEvents()
    row, col = np.unravel_index(window.item.image.argmax(), window.item.image.shape)
    window.mouse_moved(window.area.mapViewToScene(QPointF(col + 0.5, row + 0.5)))
    assert "value 250" in window.under_mouse.text()
    window.mouse_moved(QPointF(-50, -50))
    assert window.under_mouse.text() == ""


# ---- The tools: turning the plane with the mouse, the curve and the region ----

def drag(window, box, start, stop):
    viewport = window.picture.viewport()
    places = [window.picture.mapFromScene(box.mapViewToScene(QPointF(*(np.array(start) + t * (np.array(stop) - start)))))
              for t in np.linspace(0, 1, 6)]
    QTest.mousePress(viewport, Qt.LeftButton, pos=places[0])
    for place in places[1:]:
        # QTest.mouseMove does not say that the button is down.
        QApplication.sendEvent(viewport, QMouseEvent(QEvent.MouseMove, QPointF(place), viewport.mapToGlobal(QPointF(place)),
                                                     Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    QTest.mouseRelease(viewport, Qt.LeftButton, pos=places[-1])
    QApplication.processEvents()


def open_three_views(window):
    window.show()
    window.three_action.trigger()
    QApplication.processEvents()


def test_dragging_the_orange_line_turns_the_plane(window):
    open_three_views(window)
    window.faces.setCurrentIndex(0)
    part = window.slices[1]  # facing y: z to the right, x down
    pivot, before = window.chosen_pivot(), window.view.turn
    assert np.allclose(np.abs(part.line[1]), [1, 0])  # the plane facing x is a horizontal line there
    middle = part.middle()
    angle = np.radians(30)
    drag(window, part.box, middle + [14, 0], middle + 14 * np.array([np.cos(angle), np.sin(angle)]))
    assert np.allclose(window.view.turn, rotation(part.through, 30) @ before, atol=0.06)  # whole pixels of the screen
    assert np.allclose(np.degrees(np.arctan2(*part.line[1][::-1])) % 180, 30, atol=3)
    assert np.all(window.chosen_pivot() == pivot)
    # Not on the line, or near the pivot: moves the pivot, as before.
    turn = window.view.turn
    drag(window, part.box, middle + [0, -10], middle + [4, -12])
    assert np.all(window.view.turn == turn)
    assert not np.allclose(window.chosen_pivot(), pivot, atol=1)


def test_turning_starts_from_the_image_of_a_movement(window):
    open_three_views(window)
    window.make_movement()
    window.play.setChecked(False)
    window.time.setValue(20)
    turn = window.view.turn
    window.start_turning()
    window.turn_plane(np.array([0, 1.0, 0]), 0)
    assert np.allclose(window.view.turn, turn, atol=0.003)
    assert window.slices[0].can_turn


def test_the_plane_of_a_csv_does_not_turn(window, tmp_path):
    open_three_views(window)
    (tmp_path / "planes.csv").write_text(HEADER + "4,9,5,5,9,25,5,9,5,25,9,25,25\n")
    window.import_csv(tmp_path / "planes.csv")
    assert any(part.plane.isVisible() for part in window.slices)
    assert not any(part.can_turn for part in window.slices)


def test_curve_with_clicks(window, tmp_path):
    open_three_views(window)
    window.curve_action.trigger()
    assert window.tabs.currentWidget() is window.curve_tab
    part = window.slices[1]  # z to the right (1.3 mm), x down
    for place in [(5, 8), (15, 14), (30, 12)]:
        click(window, part.box, *place)
    points = np.array(window.curve_points)
    assert np.allclose(points * SPACING, [[8, 17.5, 5], [14, 17.5, 15], [12, 17.5, 30]], atol=0.6)
    assert window.point_list.count() == 3
    assert window.unrolled.shape[1] == pytest.approx(27, abs=2)  # the length in mm, 1 mm per pixel
    assert window.strip.scene() is not None

    window.curve_size.box.setValue(20)
    window.follow_curve()
    window.play.setChecked(False)
    assert len(window.views) == window.unrolled.shape[1]
    window.time.setValue(10)
    assert window.view.size == 20 and window.strip.line.value() == 10
    assert np.allclose(window.slices[0].pivot, window.view.center)  # the slices go with the plane
    # A click on the unrolled image goes there.
    window.go_on_curve(17.2)
    assert window.time.value() == 17 and window.view is window.views[17]
    # The CSV is the same as the one of curve.py, for Ex0.py.
    window.save_csv(tmp_path / "curve.csv")
    planes = read_planes(tmp_path / "curve.csv")
    views = curve.follow(points, window.spacing, 1, 20)
    assert np.allclose([p for _, p in planes], [corners(view, window.spacing) for view in views], atol=1e-5)

    window.remove_point()
    assert len(window.curve_points) == 2
    window.clear_curve()
    assert window.strip.scene() is None and not window.follow_button.isEnabled()
    window.set_pivot(SPOT)
    assert window.view.size == window.size_box.value()


@pytest.fixture
def ball_window(window, tmp_path):
    # A bright ball of radius 9 voxels in a gray box.
    pytest.importorskip("numba")
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), axis=-1)
    ball = np.linalg.norm(grid - [20, 18, 15], axis=-1) <= 9
    nrrd.write(str(tmp_path / "ball.nrrd"), np.where(ball, 200, 40).astype(np.uint8), {"spacings": SPACING}, index_order="F")
    window.open_volume(tmp_path / "ball.nrrd")
    window.ball = ball
    return window


def test_region_with_a_click(ball_window, tmp_path):
    window = ball_window
    open_three_views(window)
    window.region_action.trigger()
    assert window.tabs.currentWidget() is window.region_tab
    click(window, window.slices[0].box, 17, 16)
    assert np.array_equal(window.region.mask, window.ball)
    assert f"{window.region.count * 1.3 / 1000:.1f} cm³" in window.region_text.text()
    # In red on the slices and on the plane, exactly where the ball is.
    for image in (window.item.image, *[part.item.image for part in window.slices]):
        assert image.ndim == 3
        red = image[..., 0] > image[..., 1]
        assert 0 < red.sum() < red.size
        assert image[red][:, 1].min() > image[~red][:, 1].min()  # the ball is also the brightest part
    # Everything else is hidden.
    window.alone.setChecked(True)
    assert window.item.image.ndim == 2 and set(np.unique(window.item.image)) >= {0}
    assert np.count_nonzero(window.item.image) == red_count(window)
    window.alone.setChecked(False)
    # The video has the colors too.
    window.save_mp4(tmp_path / "region.mp4")
    frame = imageio.mimread(tmp_path / "region.mp4", memtest=False)[0].astype(int)
    assert (frame[..., 0] - frame[..., 1]).max() > 40
    window.clear_region()
    assert window.item.image.ndim == 2 and window.region_text.text() == ""


def red_count(window):
    window.alone.setChecked(False)
    image = window.item.image
    count = np.count_nonzero(image[..., 0] > image[..., 1])
    window.alone.setChecked(True)
    return count


def test_region_with_numbers_chosen_by_hand(ball_window):
    window = ball_window
    window.choose_region(np.array([20.0, 18, 15]))
    assert 40 < window.limit.value() < 200 and window.passage.value() == 0
    window.limit.box.setValue(40)  # the gray around the ball is bright too: everything
    assert window.region_timer.isActive()
    window.find_region()
    assert window.region.count == window.volume.size
    window.passage.box.setValue(2)
    window.limit.box.setValue(100)
    window.find_region()
    assert window.region.passage == 2 and 0.9 * window.ball.sum() < window.region.count <= window.ball.sum()
    window.choose_region(np.array([20.0, 18, 15]))  # a new click finds the numbers again
    assert np.array_equal(window.region.mask, window.ball)


def test_only_one_tool_at_a_time_and_a_new_volume_clears_them(ball_window, tmp_path):
    window = ball_window
    for tool in window.tools:
        tool.trigger()
        assert [t.isChecked() for t in window.tools] == [t is tool for t in window.tools]
        assert all(part.box.tool for part in window.slices)
    window.choose_region(np.array([20.0, 18, 15]))
    window.add_point(np.array([5.0, 5, 5]))
    window.add_point(np.array([25.0, 25, 20]))
    window.open_volume(tmp_path / "ball.nrrd")
    assert window.region is None and window.curve_points == [] and window.strip.scene() is None
    assert not any(tool.isChecked() for tool in window.tools)
    assert not any(part.box.tool for part in window.slices)


def test_points_of_a_curve_from_a_csv(window, tmp_path):
    (tmp_path / "points.csv").write_text("x,y,z\n5,10,5\n20,18,12\n30,20,25\n")
    window.import_csv(tmp_path / "points.csv")
    assert np.allclose(window.curve_points, [[5, 10, 5], [20, 18, 12], [30, 20, 25]])
    assert np.allclose(window.chosen_pivot(), [20, 18, 12])
    assert window.follow_button.isEnabled() and not window.from_csv
    (tmp_path / "bad.csv").write_text("x,y,z\n5,10,5\n")
    with pytest.raises(ValueError, match="at least 2 points"):
        window.import_csv(tmp_path / "bad.csv")
    assert len(window.curve_points) == 3  # nothing changed


def test_the_open_tab_decides_what_a_click_does(window):
    window.show()
    assert not window.three_action.isChecked()
    window.tabs.setCurrentWidget(window.curve_tab)  # without the button at the top
    QApplication.processEvents()
    assert window.curve_action.isChecked() and window.three_action.isChecked()
    part = window.slices[1]
    click(window, part.box, 5, 8)
    click(window, part.box, 25, 14)
    assert len(window.curve_points) == 2
    # Measure comes before, then the curve is back.
    window.measure_action.trigger()
    click(window, part.box, 10, 20)
    assert len(window.curve_points) == 2 and window.measure.length is not None
    window.measure_action.trigger()
    assert window.curve_action.isChecked() and not window.measure_action.isChecked()
    # The orange line still turns, and this adds no point.
    turn, middle = window.view.turn, part.middle()
    direction = part.line[1]
    drag(window, part.box, middle + 9 * direction, middle + 9 * direction + 5 * np.array([-direction[1], direction[0]]))
    assert not np.allclose(window.view.turn, turn)
    assert len(window.curve_points) == 2
    # The other tabs move the pivot, and so does a second click on the button of the tool.
    for leave in (lambda: window.tabs.setCurrentIndex(1), window.curve_action.trigger):
        window.tabs.setCurrentWidget(window.curve_tab)
        leave()
        assert not any(tool.isChecked() for tool in window.tools) and not part.box.tool
    click(window, part.box, 12, 9)
    assert len(window.curve_points) == 2
    assert np.allclose(window.chosen_pivot() * SPACING, [9, window.chosen_pivot()[1], 12], atol=0.7)


def test_a_click_between_two_points_bends_the_curve(window):
    window.show()
    window.tabs.setCurrentWidget(window.curve_tab)
    QApplication.processEvents()
    part = window.slices[1]
    click(window, part.box, 5, 8)
    click(window, part.box, 30, 8)
    assert "straight line" in window.strip.title.text
    click(window, part.box, 17, 16)
    assert np.allclose([point[2] * 1.3 for point in window.curve_points], [5, 17, 30], atol=0.7)
    assert "mm" in window.strip.title.text
    assert window.point_list.currentRow() == 1
    window.remove_point()  # the last click, not the last of the list
    assert np.allclose([point[2] * 1.3 for point in window.curve_points], [5, 30], atol=0.7)
