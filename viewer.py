# The viewer: cuts a volume live, prepares movements and saves them as CSV or MP4.
# It also opens a CSV of planes, and shows and saves the same video as Ex0.py.
# Needs: python -m pip install -r requirements-gui.txt (and requirements-gpu.txt for the card)
#
#   python viewer.py MRHead_1.nrrd
#
# This file only contains the window. The planes and the movements come from trajectory.py,
# the frames of a CSV from Ex0.py, and the cuts from the fastest version (versions.py).

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence, QMatrix4x4, QPalette, QSurfaceFormat
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGraphicsSimpleTextItem, QGroupBox, QHBoxLayout, QLabel, QListWidget, QMainWindow,
                               QMessageBox, QProgressDialog, QPushButton, QSlider, QSpinBox, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget)

from Ex0 import Row, check_rows, frame_size, gray_scale, load_volume, make_frame, plane_size, read_rows, save_video
from make_planes import write_planes
from orientation import along, letters, plane_line, read_directions, slice_image, three_slices
from slicing import check_shape, four_points
from trajectory import View, corners, full_size, path, read_spacing, sweep, turn_around, turned
from versions import open_fastest

ACCENT = "#ffb454"


# ---- Without the window: also used by the tests ----

def gray_limits(volume):
    # Black and white levels that show the inside well: a few very bright voxels must not
    # make everything else dark, so white is under the brightest 0.5% of the voxels.
    sample = volume.ravel(order="K")[::max(1, volume.size // 500_000)]
    low = min(0.0, float(sample.min()))
    inside = sample[sample > low]
    high = float(np.percentile(inside, 99.5)) if inside.size else low + 1
    return low, max(high, low + 1e-6)


def to_gray(image, low, high):
    # float32 is enough for 256 grays, and a big image has a million pixels.
    gray = image.astype(np.float32)
    gray -= low
    gray *= 255 / max(high - low, 1e-6)
    return np.clip(gray, 0, 255, out=gray).astype(np.uint8)


def pixel_size(view, spacing):
    # Width and height of a pixel of the cut, in mm. They are not the same when the voxels
    # are not cubes: the cut moves by 1 voxel, which is not the same distance in every direction.
    a1, a2, b, c, dab, dbc = check_shape(*four_points(corners(view, spacing)))
    return view.size / dbc, view.size / dab


def to_square(image, view, spacing, pixels):
    # The cut as an image of pixels x pixels with the real proportions (nearest pixel).
    width, height = pixel_size(view, spacing)
    position = (np.arange(pixels) + 0.5) / pixels * view.size  # mm from the corner
    rows = np.clip(np.round(position / height - 1), 0, image.shape[0] - 1).astype(int)  # row y is at y + 1
    cols = np.clip(np.round(position / width), 0, image.shape[1] - 1).astype(int)
    return image[np.ix_(rows, cols)]


def view_place(view, spacing, middle):
    # Where the image of a view is in the 3D scene, in mm from the middle of the volume:
    # (corner, step of a column, step of a row, border).
    width, height = pixel_size(view, spacing)
    right, down = view.turn[:, 0], view.turn[:, 1]
    corner = (view.center - middle) * spacing - (right + down) * view.size / 2
    side_u, side_v = right * view.size, down * view.size
    return corner, right * width, down * height, np.array([corner, corner + side_u, corner + side_u + side_v, corner + side_v])


def row_place(points, spacing, middle):
    # The same for a shape of a CSV. In the image the rows are centered (slicing.py), so when
    # the shape leans, going down one row is not exactly going down its side.
    a1, a2, b, c, dab, dbc = check_shape(*four_points(points))
    along = (c - b) / dbc  # one step on a row
    small = np.linalg.norm(a2 - a1)
    down = (b - a1) / dab + along * (dbc - small) / dab / 2  # rows get longer on both sides
    corner = a1 + down - along * (dbc - small) / 2  # pixel (0, 0): the first row is at one step
    border = (np.array([a1, a2, c, b]) - middle) * spacing
    return (corner - middle) * spacing, along * spacing, down * spacing, border


def surface_points(volume, level, count=9000):
    # Voxels on the outside of the object, for the 3D view: brighter than `level`, the first
    # or the last ones on a line along x, y or z.
    step = [max(1, s // 90) for s in volume.shape]
    solid = np.asarray(volume[::step[0], ::step[1], ::step[2]]) > level
    outside = np.zeros_like(solid)
    for axis in range(3):
        for side in (solid, np.flip(solid, axis)):
            first = np.zeros_like(solid)
            has_one = side.any(axis=axis, keepdims=True)
            np.put_along_axis(first, side.argmax(axis=axis, keepdims=True), has_one, axis=axis)
            outside |= first if side is solid else np.flip(first, axis)
    points = np.argwhere(outside) * step
    if len(points) > count:
        points = points[np.random.default_rng(0).choice(len(points), count, replace=False)]
    return points


# ---- The window ----

class Number(QWidget):
    # A slider and a number box that always show the same value.
    changed = Signal(float)

    def __init__(self, low, high, value=0.0, step=1.0, unit="", decimals=1):
        super().__init__()
        self.slider = QSlider(Qt.Horizontal)
        self.box = QDoubleSpinBox(decimals=decimals, suffix=unit, singleStep=step, keyboardTracking=False)
        self.box.setMinimumWidth(92)
        self.scale = 10 ** decimals
        self.set_range(low, high, value)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.box)
        self.slider.valueChanged.connect(lambda v: self.box.setValue(v / self.scale))
        self.box.valueChanged.connect(self._box_changed)

    def _box_changed(self, value):
        self.slider.blockSignals(True)
        self.slider.setValue(round(value * self.scale))
        self.slider.blockSignals(False)
        self.changed.emit(value)

    def set_range(self, low, high, value):
        # Does not send `changed`.
        self.blockSignals(True)
        self.box.setRange(low, high)
        self.slider.setRange(round(low * self.scale), round(high * self.scale))
        self.box.setValue(value)
        self.slider.setValue(round(value * self.scale))
        self.blockSignals(False)

    def value(self):
        return self.box.value()

    def set_value(self, value):
        # Does not send `changed`: used when several numbers change at the same time.
        self.set_range(self.box.minimum(), self.box.maximum(), value)


class Sides:
    # The letters on the 4 sides of an image: which side of the patient is there.
    HELP = ("Sides of the patient: L left, R right, A front (anterior), P back (posterior), "
            "S head (superior), I feet (inferior)")

    def __init__(self, box):
        self.box = box
        self.items = [QGraphicsSimpleTextItem(box) for _ in range(4)]  # left, right, top, bottom
        for item in self.items:
            item.setBrush(QColor("#8fd3ff"))
            item.setZValue(100)
            font = item.font()
            font.setPointSize(12)
            font.setBold(True)
            item.setFont(font)
        box.sigResized.connect(self.place)

    def show(self, right, down, directions):
        # right, down: the directions of the image, in mm along x, y and z. None: no letters.
        for item, side in zip(self.items, (None,) * 4 if right is None else (-right, right, -down, down)):
            item.setText("" if side is None else letters(side, directions))
        self.place()

    def place(self, *_):
        width, height = self.box.width(), self.box.height()
        sizes = [(item.boundingRect().width(), item.boundingRect().height()) for item in self.items]
        places = [(6, (height - sizes[0][1]) / 2), (width - sizes[1][0] - 6, (height - sizes[1][1]) / 2),
                  ((width - sizes[2][0]) / 2, 4), ((width - sizes[3][0]) / 2, height - sizes[3][1] - 4)]
        for item, place in zip(self.items, places):
            item.setPos(*place)


class Measure:
    # A distance on one of the images: a first click, a second click, and the length in mm.
    def __init__(self):
        self.line = pg.PlotDataItem(pen=pg.mkPen("#7dff9b", width=1), symbol="+", symbolSize=12,
                                    symbolPen=pg.mkPen("#7dff9b", width=1.5), symbolBrush=None)
        self.text = pg.TextItem(color="#7dff9b", anchor=(0, 1), fill=pg.mkBrush(0, 0, 0, 160))
        self.line.setZValue(50)
        self.text.setZValue(51)
        self.box = None  # the image that has the line
        self.length = None
        self.finished = False

    def clear(self):
        if self.box is not None:
            self.box.removeItem(self.line)
            self.box.removeItem(self.text)
        self.box, self.length, self.finished = None, None, False

    def click(self, box, place, point):
        # place: on the image. point: the same in the volume, in mm.
        if self.box is not box or self.finished:
            self.clear()
            self.box, self.start = box, (place, point)
            box.addItem(self.line, ignoreBounds=True)
            box.addItem(self.text, ignoreBounds=True)
            self.draw(place, point)
        else:
            self.draw(place, point)
            self.finished = True

    def move(self, box, place, point):
        # The line follows the mouse until the second click.
        if self.box is box and not self.finished:
            self.draw(place, point)

    def draw(self, place, point):
        self.length = float(np.linalg.norm(point - self.start[1]))
        self.line.setData(*zip(self.start[0], place))
        self.text.setText(f"{self.length:.1f} mm")
        self.text.setPos(*place)


class SliceBox(pg.ViewBox):
    # The mouse on a slice: click or drag to choose the point, wheel to change the layer.
    pointed = Signal(float, float)
    scrolled = Signal(int)
    measuring = False  # then the clicks are for the measure

    def mouseClickEvent(self, event):
        if event.button() == Qt.LeftButton and not self.measuring:
            self.point(event)

    def mouseDragEvent(self, event, axis=None):
        if event.button() == Qt.LeftButton and not self.measuring:
            self.point(event)

    def point(self, event):
        event.accept()
        place = self.mapToView(event.pos())
        self.pointed.emit(place.x(), place.y())

    def wheelEvent(self, event, axis=None):
        event.accept()
        self.scrolled.emit(1 if event.delta() > 0 else -1)


class SliceView(pg.GraphicsLayout):
    # One of the three slices through the pivot (see orientation.py).
    # It is a part of the picture and not a widget: Qt draws the whole window again for each
    # widget that changes, so 4 widgets were 2 times slower than 4 parts of one widget.
    moved = Signal(object)  # the new pivot

    def __init__(self):
        super().__init__()
        self.setToolTip("Click or drag: moves the pivot. Wheel: next slice.\n" + Sides.HELP)
        self.title = self.addLabel("", row=0, col=0, color="#9aa3ad", size="9pt")
        self.box = SliceBox(lockAspect=True, invertY=True, enableMenu=False)
        self.addItem(self.box, row=1, col=0)
        self.item = pg.ImageItem(axisOrder="row-major")
        self.box.addItem(self.item)
        pen = pg.mkPen("#8fd3ff", width=1, style=Qt.DotLine)
        self.lines = [pg.InfiniteLine(angle=90, pen=pen), pg.InfiniteLine(angle=0, pen=pen)]
        self.plane = pg.InfiniteLine(angle=0, pen=pg.mkPen(ACCENT, width=1.5))  # the chosen plane, seen from its side
        for line in (*self.lines, self.plane):
            self.box.addItem(line)
        self.sides = Sides(self.box)
        self.box.pointed.connect(self.point)
        self.box.scrolled.connect(self.scroll)

    def set_volume(self, volume, spacing, directions, cut):
        self.volume, self.spacing, self.cut = volume, spacing, cut
        right, down = [np.eye(3)[axis] * sign for axis, sign in (cut.right, cut.down)]
        self.sides.show(right, down, directions)
        width, height = [volume.shape[axis] * spacing[axis] for axis, _ in (cut.right, cut.down)]
        # The middle of the first voxel is at 0.
        self.place = QRectF(-spacing[cut.right[0]] / 2, -spacing[cut.down[0]] / 2, width, height)
        self.box.setRange(self.place, padding=0.02)

    def show_pivot(self, pivot, low, high):
        self.pivot = pivot
        self.item.setImage(to_gray(slice_image(self.volume, pivot, self.cut), low, high), autoLevels=False, levels=(0, 255))
        self.item.setRect(self.place)
        for line, arrow in zip(self.lines, (self.cut.right, self.cut.down)):
            line.setValue(along(arrow, pivot[arrow[0]], self.volume.shape) * self.spacing[arrow[0]])
        axis = self.cut.through[0]
        self.title.setText(f"{self.cut.name}, {'xyz'[axis]} = {pivot[axis]:.0f}")

    def show_plane(self, point, normal):
        line = None if point is None else plane_line(point, normal, self.pivot, self.cut, self.volume.shape, self.spacing)
        self.plane.setVisible(line is not None)
        if line is not None:
            self.plane.setAngle(float(np.degrees(np.arctan2(line[1][1], line[1][0]))))
            self.plane.setPos(line[0].tolist())

    def voxel(self, right, down):
        # The position in the volume of a point of the image (in mm).
        voxel = self.pivot.copy()
        for arrow, place in ((self.cut.right, right), (self.cut.down, down)):
            voxel[arrow[0]] = along(arrow, place / self.spacing[arrow[0]], self.volume.shape)
        return voxel

    def point(self, right, down):
        self.move_to(self.voxel(right, down))

    def scroll(self, steps):
        axis, sign = self.cut.through
        pivot = self.pivot.copy()
        pivot[axis] += sign * steps
        self.move_to(pivot)

    def move_to(self, pivot):
        self.moved.emit(np.clip(pivot, 0, np.array(self.volume.shape) - 1))


class Scene3D(gl.GLViewWidget):
    # The box of the volume, its surface as points, and the plane with its image inside.

    def __init__(self):
        super().__init__()
        self.setBackgroundColor("#14171c")
        self.setMinimumSize(320, 260)
        self.plane = None

    def set_volume(self, volume, spacing, level):
        self.clear()
        self.spacing = spacing
        self.middle = (np.array(volume.shape) - 1) / 2
        half = self.middle * spacing
        # y goes down in the image (top of the head at y = 0), so it also goes down here.
        self.world = QMatrix4x4(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1)

        points = (surface_points(volume, level) - self.middle) * spacing
        cloud = gl.GLScatterPlotItem(pos=points.astype(np.float32), color=(0.55, 0.65, 0.8, 0.35), size=2)
        self.add(cloud)

        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        edges = [(i, j) for i in range(8) for j in range(i) if np.sum(signs[i] != signs[j]) == 1]
        lines = np.array([signs[k] * half for edge in edges for k in edge])
        self.add(gl.GLLinePlotItem(pos=lines, color=(0.6, 0.65, 0.7, 0.5), width=1, mode="lines", antialias=True))
        # One color per axis, starting from the voxel (0, 0, 0): x red, y green, z blue.
        for k, color in enumerate([(1, 0.35, 0.35, 1), (0.4, 0.9, 0.4, 1), (0.4, 0.6, 1, 1)]):
            end = -half.copy()
            end[k] = half[k]
            self.add(gl.GLLinePlotItem(pos=np.array([-half, end]), color=color, width=2.5, antialias=True))

        self.plane = gl.GLImageItem(np.zeros((2, 2, 4), dtype=np.ubyte))
        self.plane.setGLOptions("translucent")
        self.addItem(self.plane)
        self.border = gl.GLLinePlotItem(pos=np.zeros((5, 3)), color=QColor(ACCENT), width=2, antialias=True)
        self.add(self.border)
        # From the same side as the image: a plane facing z is seen with x to the right.
        self.setCameraPosition(distance=3.6 * float(np.linalg.norm(half)), elevation=18, azimuth=-60)

    def add(self, item):
        item.setTransform(self.world)
        self.addItem(item)

    def show_plane(self, image, corner, right, down, border):
        # image: gray levels. The rest is given by view_place or row_place.
        # This view is small: 1 pixel out of 2 or 3 is enough for a big image.
        jump = max(1, round(max(image.shape) / 400))
        image, right, down = image[::jump, ::jump], right * jump, down * jump
        rgba = np.empty((image.shape[1], image.shape[0], 4), dtype=np.ubyte)  # x first
        rgba[..., :3] = image.T[..., None]
        rgba[..., 3] = np.where(image.T > 0, 255, 25)  # the black part lets see behind
        self.plane.setData(rgba)
        columns = [right, down, np.cross(right, down), corner]
        place = QMatrix4x4(*[float(columns[j][i]) for i in range(3) for j in range(4)], 0, 0, 0, 1)
        self.plane.setTransform(self.world * place)
        self.border.setData(pos=np.array([*border, border[0]]))
        self.set_plane_visible(True)

    def set_plane_visible(self, visible):
        self.plane.setVisible(visible)
        self.border.setVisible(visible)


class Viewer(QMainWindow):
    def __init__(self, cpu=False):
        super().__init__()
        self.cpu = cpu
        self.cutter = None  # no volume yet
        self.view = None  # what is on the screen: a View, or a Row of a CSV
        self.views = []  # the movement, one view (or row) per image
        self.from_csv = False
        self.keys = []
        self.setWindowTitle("Volume cutter")
        self.resize(1360, 860)
        self.setAcceptDrops(True)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

        right = QSplitter(Qt.Vertical)
        self.scene = Scene3D()
        right.addWidget(self.scene)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.make_plane_tab(), "Plane")
        self.tabs.addTab(self.make_movement_tab(), "Turn / Sweep")
        self.tabs.addTab(self.make_keys_tab(), "Key planes")
        right.addWidget(self.tabs)
        right.setStretchFactor(0, 1)

        self.body = QSplitter(Qt.Horizontal)
        self.body.addWidget(self.make_image_panel())
        self.body.addWidget(right)
        self.body.setStretchFactor(0, 1)
        self.body.setSizes([900, 460])
        self.setCentralWidget(self.body)
        self.body.setEnabled(False)

        self.make_actions()
        self.message = QLabel("Open a .nrrd file, or drop it here.")
        self.under_mouse = QLabel()  # always the same width, so the rest of the bar does not move
        self.under_mouse.setMinimumWidth(self.fontMetrics().horizontalAdvance("x 9999  y 9999  z 9999   value -99999.9   "))
        self.speed = QLabel()
        self.statusBar().addWidget(self.message, 1)
        self.statusBar().addPermanentWidget(self.under_mouse)
        self.statusBar().addPermanentWidget(self.speed)

    # -- Building the window

    def make_actions(self):
        bar = self.addToolBar("File")
        bar.setMovable(False)

        def action(text, shortcut, function, on=False):
            item = QAction(text, self)
            item.setShortcut(QKeySequence(shortcut))
            item.setToolTip(f"{text} ({shortcut})")
            item.triggered.connect(lambda: self.guard(function))
            item.setEnabled(on)
            bar.addAction(item)
            return item

        action("Open volume", "Ctrl+O", self.ask_volume, on=True)
        self.import_action = action("Import CSV", "Ctrl+I", self.ask_import)
        self.csv_action = action("Save CSV", "Ctrl+S", self.ask_csv)
        self.mp4_action = action("Save MP4", "Ctrl+M", self.ask_mp4)
        self.three_action = action("Three views", "Ctrl+T", self.show_three_views)
        self.three_action.setCheckable(True)
        self.three_action.setToolTip("Three views (Ctrl+T): from above, from the front and from the side, at the pivot")
        self.measure_action = action("Measure", "Ctrl+D", self.set_measuring)
        self.measure_action.setCheckable(True)
        self.measure_action.setToolTip("Measure (Ctrl+D): two clicks on an image give the distance in mm")

    def make_image_panel(self):
        self.picture = pg.GraphicsLayoutWidget()
        self.picture.setBackground("#000000")
        self.area = self.picture.addViewBox(row=1, col=1, lockAspect=True, invertY=True, enableMenu=False)
        self.item = pg.ImageItem(axisOrder="row-major")
        self.area.addItem(self.item)
        # The pivot is always in the middle of the plane.
        self.cross = pg.TargetItem(pos=(0, 0), size=16, movable=False, pen=pg.mkPen(ACCENT, width=1.5),
                                   brush=pg.mkBrush(0, 0, 0, 0))
        self.area.addItem(self.cross)
        self.picture.scene().sigMouseClicked.connect(self.image_clicked)
        self.picture.setToolTip("Click: chooses the pivot. Wheel: zoom.\n" + Sides.HELP)
        self.picture.scene().sigMouseMoved.connect(self.mouse_moved)
        self.sides = Sides(self.area)
        self.measure = Measure()

        self.slices = [SliceView() for _ in range(3)]  # shown when the user asks for them
        for part in self.slices:
            part.moved.connect(self.set_pivot)

        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.play.setShortcut(QKeySequence("Space"))
        self.play.toggled.connect(self.set_playing)
        self.time = QSlider(Qt.Horizontal)
        self.time.valueChanged.connect(self.show_frame)
        self.frame_text = QLabel("No movement")
        self.fps = QSpinBox(minimum=1, maximum=60, value=20, suffix=" fps")
        self.fps.valueChanged.connect(lambda fps: self.timer.setInterval(round(1000 / fps)))
        line = QHBoxLayout()
        for widget in (self.play, self.time, self.frame_text, self.fps):
            line.addWidget(widget, 1 if widget is self.time else 0)
        self.set_views([])

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(self.picture, 1)
        layout.addLayout(line)
        return panel

    def make_plane_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        where = QGroupBox("Pivot (click on the image to choose it)")
        form = QFormLayout(where)
        self.pivot = [Number(0, 1) for _ in range(3)]
        for name, box in zip("xyz", self.pivot):
            form.addRow(f"{name} (voxel)", box)
        self.depth = Number(-100, 100, unit=" mm")
        self.depth.setToolTip("Moves the plane forward or backward, from the pivot")
        form.addRow("Depth", self.depth)

        how = QGroupBox("Direction")
        form = QFormLayout(how)
        self.faces = QComboBox()
        self.faces.addItems([cut.name for cut in three_slices(None)])  # the names change with the file
        self.faces.setCurrentIndex(2)
        self.yaw, self.pitch, self.roll = [Number(-180, 180, unit="°") for _ in range(3)]
        form.addRow("Start", self.faces)
        form.addRow("Yaw (left-right)", self.yaw)
        form.addRow("Pitch (up-down)", self.pitch)
        form.addRow("Roll", self.roll)

        look = QGroupBox("Image")
        form = QFormLayout(look)
        self.size_box = Number(1, 100, unit=" mm")
        self.black, self.white = Number(0, 1), Number(0, 1)
        self.smooth = QCheckBox("Smooth (mix the 8 nearest voxels)")
        form.addRow("Plane size", self.size_box)
        form.addRow("Black level", self.black)
        form.addRow("White level", self.white)
        form.addRow(self.smooth)

        for number in (*self.pivot, self.depth, self.yaw, self.pitch, self.roll, self.size_box):
            number.changed.connect(self.plane_changed)
        for number in (self.black, self.white):
            number.changed.connect(self.levels_changed)
        self.smooth.toggled.connect(self.redraw)
        self.faces.currentIndexChanged.connect(self.reset_direction)

        for group in (where, how, look):
            layout.addWidget(group)
        layout.addStretch(1)
        return page

    def make_movement_tab(self):
        page = QWidget()
        form = QFormLayout(page)
        self.movement = QComboBox()
        self.movement.addItems(["Turn around the pivot", "Sweep through the volume"])
        self.axis = QComboBox()
        for text, axis in [("Vertical of the image", "vertical"), ("Horizontal of the image", "horizontal"),
                           ("x axis of the volume", "x"), ("y axis of the volume", "y"), ("z axis of the volume", "z")]:
            self.axis.addItem(text, axis)
        self.first, self.last, self.step = [QDoubleSpinBox(decimals=2, minimum=-3600, maximum=3600) for _ in range(3)]
        self.step.setMinimum(0.01)
        make = QPushButton("Make the movement")
        make.clicked.connect(lambda: self.guard(self.make_movement))
        note = QLabel("The movement starts from the plane of the first tab. It counts from this plane: "
                      "0 is the plane itself.")
        note.setWordWrap(True)
        form.addRow("Movement", self.movement)
        form.addRow("Axis", self.axis)
        form.addRow("From", self.first)
        form.addRow("To", self.last)
        form.addRow("Step", self.step)
        form.addRow(make)
        form.addRow(note)
        self.movement.currentIndexChanged.connect(self.movement_changed)
        self.movement_changed(0)
        return page

    def make_keys_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        note = QLabel("Add the plane you see, move it, add it again... The path goes smoothly from one to the next.")
        note.setWordWrap(True)
        self.key_list = QListWidget()
        self.key_list.itemClicked.connect(lambda item: self.show_view(self.keys[self.key_list.row(item)]))
        self.add_button, remove = QPushButton("Add this plane"), QPushButton("Remove")
        self.add_button.clicked.connect(self.add_key)
        remove.clicked.connect(self.remove_key)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(remove)
        self.between = QSpinBox(minimum=1, maximum=1000, value=40)
        self.make_path_button = QPushButton("Make the path")
        self.make_path_button.setEnabled(False)
        self.make_path_button.clicked.connect(lambda: self.guard(self.make_path))
        form = QFormLayout()
        form.addRow("Images between two planes", self.between)
        layout.addWidget(note)
        layout.addWidget(self.key_list, 1)
        layout.addLayout(buttons)
        layout.addLayout(form)
        layout.addWidget(self.make_path_button)
        return page

    # -- Opening a volume

    def guard(self, function, *args):
        # Runs a command of the user, and shows its error instead of stopping the program.
        try:
            return function(*args)
        except Exception as error:
            QMessageBox.warning(self, "Volume cutter", str(error) or type(error).__name__)

    def open_volume(self, nrrd_path):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            volume = load_volume(nrrd_path)
            spacing = read_spacing(nrrd_path)
            directions = read_directions(nrrd_path)
            cutter, device = open_fastest(volume, self.cpu)
            low, high = gray_limits(volume)
            self.scene.set_volume(volume, spacing, low + 0.15 * (high - low))
        finally:
            QApplication.restoreOverrideCursor()
        self.cutter, self.device, self.spacing, self.name = cutter, device, spacing, Path(nrrd_path).stem
        self.shape, self.scale = volume.shape, gray_scale(volume)
        self.volume, self.directions, self.starts = volume, directions, three_slices(directions)
        for i, (part, cut) in enumerate(zip(self.slices, self.starts)):
            part.set_volume(volume, spacing, directions, cut)
            self.faces.setItemText(i, cut.name)
        self.set_views([])
        self.keys.clear()
        self.show_keys()

        diagonal = full_size(volume.shape, spacing)
        for box, size in zip(self.pivot, volume.shape):
            box.set_range(0, size - 1, (size - 1) / 2)
        self.depth.set_range(-diagonal / 2, diagonal / 2, 0)
        self.size_box.set_range(min(5, diagonal), diagonal, diagonal)
        top = max(high, float(volume.max()))
        self.black.set_range(min(low, float(volume.min())), top, low)
        self.white.set_range(min(low, float(volume.min())), top, high)
        self.smooth.blockSignals(True)
        self.smooth.setChecked(device != "NumPy")  # too slow to follow the mouse
        self.smooth.blockSignals(False)

        self.body.setEnabled(True)
        for action in (self.import_action, self.csv_action, self.mp4_action, self.three_action, self.measure_action):
            action.setEnabled(True)
        size = " x ".join(str(s) for s in volume.shape)
        voxel = " x ".join(f"{s:.3g}" for s in spacing)
        self.message.setText(f"{Path(nrrd_path).name}   {size} voxels of {voxel} mm, {volume.dtype}")
        self.setWindowTitle(f"{Path(nrrd_path).name} - Volume cutter")
        self.reset_direction()
        self.fit_image()

    def ask_volume(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open a volume", "", "Volumes (*.nrrd)")
        if name:
            self.open_volume(Path(name))

    # -- Opening a CSV of planes: same frames as Ex0.py

    def ask_import(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open a CSV of planes", "", "Planes (*.csv)")
        if name:
            self.import_csv(Path(name))

    def import_csv(self, csv_path):
        if self.cutter is None:
            raise ValueError("Open a volume first, then the CSV of planes.")
        rows, sizes = check_rows(read_rows(csv_path))
        self.frame_size = frame_size(rows, sizes)
        self.fps.setValue(10)  # like Ex0.py
        self.set_views(rows)
        self.fit_image()
        self.csv_action.setEnabled(False)  # it would be the same file
        text = f"{csv_path.name}: {len(rows)} planes"
        if len(sizes) < len(rows):
            text += f", {len(rows) - len(sizes)} not valid (their image shows the error)"
        self.message.setText(text)

    def dragEnterEvent(self, event):
        if any(url.toLocalFile().lower().endswith((".nrrd", ".csv")) for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = [url.toLocalFile() for url in event.mimeData().urls()]
        # The volume first: the planes are for this volume.
        for extension, function in ((".nrrd", self.open_volume), (".csv", self.import_csv)):
            for name in files:
                if name.lower().endswith(extension):
                    self.guard(function, Path(name))
                    break

    # -- Showing a plane

    def chosen_pivot(self):
        return np.array([box.value() for box in self.pivot])

    def chosen_view(self):
        # The plane described by the first tab.
        # It starts like one of the three slices, so the left and the right are on the same side.
        start = self.starts[self.faces.currentIndex()]
        right, down = [np.eye(3)[axis] * sign for axis, sign in (start.right, start.down)]
        turn = turned(right, down, self.yaw.value(), self.pitch.value(), self.roll.value())
        pivot = self.chosen_pivot()
        center = pivot + self.depth.value() * turn[:, 2] / self.spacing
        return View(center, turn, self.size_box.value())

    def plane_changed(self):
        if self.cutter is not None:
            self.play.setChecked(False)
            self.show_slices()
            self.show_view(self.chosen_view())

    def levels_changed(self):
        if self.cutter is not None:
            self.show_slices()
            self.redraw()

    # -- The three slices at the pivot

    def show_three_views(self):
        self.measure.clear()
        # The free plane is always at the bottom right; alone, it takes all the place.
        for part, (row, col) in zip(self.slices, ((0, 0), (0, 1), (1, 0))):
            if self.three_action.isChecked():
                self.picture.addItem(part, row, col)
            else:
                self.picture.removeItem(part)
        QTimer.singleShot(0, self.fit_image)  # when the parts have their new size
        self.show_slices()
        self.redraw()

    def show_slices(self):
        if self.three_action.isChecked():
            for part in self.slices:
                part.show_pivot(self.chosen_pivot(), self.black.value(), self.white.value())

    def show_directions(self, point, right, down):
        # The letters around the image, and the line of the plane on the three slices.
        self.sides.show(right, down, self.directions)
        if self.three_action.isChecked():
            for part in self.slices:
                part.show_plane(point, None if point is None else np.cross(right, down))

    def reset_direction(self):
        for number in (self.yaw, self.pitch, self.roll):
            number.set_value(0)
        self.plane_changed()

    def show_view(self, view):
        self.measure.clear()  # it was for the old image
        self.view = view
        if isinstance(view, Row) != self.from_csv:
            self.from_csv = not self.from_csv
            # The frames of a CSV have no pivot, and always the gray scale of Ex0.py.
            for widget in (self.black, self.white, self.add_button):
                widget.setEnabled(not self.from_csv)
            self.cross.setVisible(not self.from_csv)
            self.fit_image()
        self.redraw()

    def fit_image(self):
        if self.from_csv:
            height, width = self.frame_size
            place = QRectF(0, 0, width, height)
        else:
            # The corners of the plane are outside the volume: no need to see them.
            side = 0.75 * full_size(self.shape, self.spacing)
            place = QRectF(-side / 2, -side / 2, side, side)
        self.area.setRange(place, padding=0)

    def cut_points(self, *points):
        return self.cutter.extract_slice(*points, smooth=self.smooth.isChecked())

    def cut(self, view):
        return self.cut_points(*four_points(corners(view, self.spacing)))

    def csv_frame(self, row):
        return make_frame(row, self.cut_points, *self.scale, *self.frame_size)

    def redraw(self):
        if self.cutter is None:
            return
        if self.from_csv:
            self.redraw_csv()
            return
        start = time.perf_counter()
        image = self.cut(self.view)
        self.speed.setText(f"{self.device}   cut: {(time.perf_counter() - start) * 1000:.1f} ms")
        gray = to_gray(image, self.black.value(), self.white.value())
        width, height = pixel_size(self.view, self.spacing)
        self.item.setImage(gray, autoLevels=False, levels=(0, 255))
        # In mm from the pivot. Pixel (0, 0) is one step under the corner (see slicing.py).
        half = self.view.size / 2
        self.item.setRect(QRectF(-half - width / 2, -half + height / 2, gray.shape[1] * width, gray.shape[0] * height))
        self.scene.show_plane(gray, *view_place(self.view, self.spacing, self.scene.middle))
        self.show_directions(self.view.center, self.view.turn[:, 0], self.view.turn[:, 1])

    def redraw_csv(self):
        row = self.view
        start = time.perf_counter()
        frame = self.csv_frame(row)
        self.speed.setText(f"{self.device}   frame: {(time.perf_counter() - start) * 1000:.1f} ms")
        self.item.setImage(frame, autoLevels=False, levels=(0, 255))
        self.item.setRect(QRectF(0, 0, frame.shape[1], frame.shape[0]))
        self.csv_place = None
        if row.error:
            self.scene.set_plane_visible(False)
            self.show_directions(None, None, None)
            return
        height, width = plane_size(row.points)  # the frame without its black border
        top, left = (frame.shape[0] - height) // 2, (frame.shape[1] - width) // 2
        corner, right, down, border = row_place(row.points, self.spacing, self.scene.middle)
        self.csv_place = corner - (left + 0.5) * right - (top + 0.5) * down, right, down
        self.scene.show_plane(frame[top:top + height, left:left + width], corner, right, down, border)
        self.show_directions(np.array(row.points[0]), right, down)

    # -- The mouse on the images

    def voxel(self, right, down):
        # The position in the volume of a point of the big image; None on an error frame.
        if not self.from_csv:
            return self.view.center + (right * self.view.turn[:, 0] + down * self.view.turn[:, 1]) / self.spacing
        if self.csv_place is None:
            return None
        corner, step_right, step_down = self.csv_place
        return self.scene.middle + (corner + right * step_right + down * step_down) / self.spacing

    def place_under(self, scene_position):
        # (image, place on the image, position in the volume), or None outside the images.
        images = [(self.area, self.voxel)]
        if self.three_action.isChecked():
            images += [(part.box, part.voxel) for part in self.slices]
        for box, voxel_at in images:
            if box.sceneBoundingRect().contains(scene_position):
                place = box.mapSceneToView(scene_position)
                voxel = voxel_at(place.x(), place.y())
                return None if voxel is None else (box, (place.x(), place.y()), voxel)
        return None

    def mouse_moved(self, scene_position):
        found = self.place_under(scene_position) if self.view is not None else None
        text = ""
        if found:
            box, place, voxel = found
            self.measure.move(box, place, voxel * self.spacing)
            nearest = np.floor(voxel + 0.5).astype(int)
            if np.all(voxel >= 0) and np.all(voxel <= np.array(self.shape) - 1):
                text = "x {}  y {}  z {}   value {:g}   ".format(*nearest, self.volume[tuple(nearest)])
        self.under_mouse.setText(text)

    def set_measuring(self):
        for part in self.slices:
            part.box.measuring = self.measure_action.isChecked()
        self.measure.clear()

    def image_clicked(self, event):
        if self.cutter is None or event.button() != Qt.LeftButton:
            return
        if self.measure_action.isChecked():
            found = self.place_under(event.scenePos())
            if found:
                box, place, voxel = found
                self.measure.click(box, place, voxel * self.spacing)
            return
        if self.from_csv:
            return
        if not self.area.sceneBoundingRect().contains(event.scenePos()):
            return  # on one of the three slices
        position = self.area.mapSceneToView(event.scenePos())
        self.move_pivot(position.x(), position.y())

    def move_pivot(self, right, down):
        # The point of the image at (right, down) mm from the middle becomes the pivot.
        moved = right * self.view.turn[:, 0] + down * self.view.turn[:, 1]
        point = self.view.center + moved / self.spacing
        if self.play.isChecked() or np.any(point < 0) or np.any(point > [b.box.maximum() for b in self.pivot]):
            return  # outside the volume
        self.set_pivot(point)

    def set_pivot(self, point):
        for box, value in zip(self.pivot, point):
            box.set_value(value)
        self.depth.set_value(0)
        self.plane_changed()

    # -- Movements

    def movement_changed(self, index):
        turn = index == 0
        self.axis.setEnabled(turn)
        for box, value in zip((self.first, self.last, self.step), (0, 180, 2) if turn else (-60, 60, 1)):
            box.setSuffix("°" if turn else " mm")
            box.setValue(value)

    def make_movement(self):
        view, numbers = self.chosen_view(), [box.value() for box in (self.first, self.last, self.step)]
        if self.movement.currentIndex() == 0:
            views = turn_around(view, self.axis.currentData(), *numbers)
        else:
            views = sweep(view, *numbers, self.spacing)
        self.set_views(views)
        self.play.setChecked(True)

    def add_key(self):
        self.keys.append(replace(self.view))
        self.show_keys()

    def remove_key(self):
        row = self.key_list.currentRow()
        if row >= 0:
            del self.keys[row]
            self.show_keys()

    def show_keys(self):
        self.key_list.clear()
        for i, key in enumerate(self.keys, start=1):
            place = ", ".join(f"{value:.0f}" for value in key.center)
            self.key_list.addItem(f"{i}.  center ({place}), {key.size:.0f} mm")
        self.make_path_button.setEnabled(len(self.keys) >= 2)

    def make_path(self):
        self.set_views(path(self.keys, self.between.value()))
        self.play.setChecked(True)

    def set_views(self, views):
        self.play.setChecked(False)
        self.views = views
        self.time.blockSignals(True)
        self.time.setRange(0, max(0, len(views) - 1))
        self.time.setValue(0)
        self.time.blockSignals(False)
        for widget in (self.play, self.time):
            widget.setEnabled(len(views) > 1)
        self.frame_text.setText(f"1 / {len(views)}" if views else "No movement")
        if self.cutter is not None:
            self.csv_action.setEnabled(True)
        if views:
            self.show_view(views[0])

    def show_frame(self, i):
        self.frame_text.setText(f"{i + 1} / {len(self.views)}")
        self.show_view(self.views[i])

    def next_frame(self):
        self.time.setValue((self.time.value() + 1) % len(self.views))

    def set_playing(self, playing):
        self.play.setText("Pause" if playing else "Play")
        if playing:
            self.timer.start(round(1000 / self.fps.value()))
        else:
            self.timer.stop()

    # -- Saving

    def views_to_save(self):
        return self.views or [self.view]

    def ask_file(self, title, extension):
        self.play.setChecked(False)
        name, _ = QFileDialog.getSaveFileName(self, title, f"{self.name}.{extension}", f"*.{extension}")
        return Path(name) if name else None

    def ask_csv(self):
        csv_path = self.ask_file("Save the planes for Ex0.py", "csv")
        if csv_path:
            self.save_csv(csv_path)

    def save_csv(self, csv_path):
        views = self.views_to_save()
        write_planes(csv_path, [corners(view, self.spacing) for view in views])
        self.message.setText(f"Saved {len(views)} planes: {csv_path}")

    def ask_mp4(self):
        mp4_path = self.ask_file("Save the video", "mp4")
        if mp4_path:
            self.save_mp4(mp4_path)

    def save_mp4(self, mp4_path):
        # Same images as on the screen: real proportions, and the chosen black and white levels.
        # With a CSV: the same video as Ex0.py.
        views = self.views_to_save()
        from_csv = isinstance(views[0], Row)
        if not from_csv:
            biggest = max(view.size for view in views)
            pixels = min(1024, max(64, int(np.ceil(biggest / self.spacing.min() / 16)) * 16))  # multiple of 16, see Ex0.py
        progress = QProgressDialog("Saving the video...", "Cancel", 0, len(views), self)
        progress.setWindowModality(Qt.WindowModal)

        class Cancelled(Exception):
            pass

        def frames():
            for i, view in enumerate(views):
                progress.setValue(i)
                if progress.wasCanceled():
                    raise Cancelled
                if from_csv:
                    yield self.csv_frame(view)
                    continue
                image = to_square(self.cut(view), view, self.spacing, pixels)
                yield to_gray(image, self.black.value(), self.white.value())

        try:
            save_video(mp4_path, frames(), self.fps.value())
            self.message.setText(f"Saved {len(views)} images: {mp4_path}")
        except Cancelled:
            self.message.setText("Video cancelled, nothing was saved.")
        finally:
            progress.close()


def dark_theme(app):
    app.setStyle("Fusion")
    colors = {QPalette.Window: "#1d2127", QPalette.WindowText: "#dfe3e8", QPalette.Base: "#14171c",
              QPalette.AlternateBase: "#1d2127", QPalette.Text: "#dfe3e8", QPalette.Button: "#2a2f37",
              QPalette.ButtonText: "#dfe3e8", QPalette.Highlight: ACCENT, QPalette.HighlightedText: "#14171c",
              QPalette.ToolTipBase: "#2a2f37", QPalette.ToolTipText: "#dfe3e8"}
    palette = QPalette()
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor("#6b727c"))
    app.setPalette(palette)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cut a volume live and prepare movements.")
    parser.add_argument("nrrd_file", type=Path, nargs="?")
    parser.add_argument("--cpu", action="store_true", help="do not use the graphics card")
    args = parser.parse_args(argv)

    # Do not wait for the screen each time a part of the window is drawn: with several parts
    # (image, 3D) these waits add up, and the image follows the mouse less well.
    surface = QSurfaceFormat.defaultFormat()
    surface.setSwapInterval(0)
    QSurfaceFormat.setDefaultFormat(surface)
    app = QApplication(sys.argv[:1])
    dark_theme(app)
    window = Viewer(args.cpu)
    window.show()
    if args.nrrd_file:
        window.guard(window.open_volume, args.nrrd_file)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
