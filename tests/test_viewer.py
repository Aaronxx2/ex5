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

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

import viewer
from Ex0 import read_planes
from trajectory import View, corners, start_turn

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
    image = viewer.NumpyVolume(ball).extract_slice(*viewer.four_points(corners(view, np.array(SPACING))))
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


def test_without_card_and_numba_the_viewer_uses_numpy(monkeypatch):
    def missing(volume):
        raise ImportError("not installed")
    monkeypatch.setattr(viewer, "on_card", missing)
    monkeypatch.setattr(viewer, "on_all_cores", missing)
    cutter, device = viewer.open_on_best_device(np.ones((5, 5, 5), dtype=np.uint8))
    assert device == "NumPy"
    assert cutter.extract_slice([0, 0, 0], [0, 3, 0], [3, 0, 0], [3, 3, 0], smooth=True).max() == 1
