# The viewer: cuts a volume live, prepares movements and saves them as CSV or MP4.
# It also opens a CSV of planes, and shows and saves the same video as Ex0.py.
# Needs: python -m pip install -r requirements-gui.txt (and requirements-gpu.txt for the card)
#
#   python viewer.py MRHead_1.nrrd
#
# This file only contains the window, and its parts are in viewer_parts.py. The planes and the
# movements come from trajectory.py and curve.py, the regions from region.py, the frames of a
# CSV from Ex0.py, and the cuts from the fastest version (versions.py).

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PIL import Image
from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QKeySequence, QPalette, QSurfaceFormat
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QMainWindow,
                               QMessageBox, QProgressDialog, QPushButton, QSlider, QSpinBox, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget)

from curve import best_place, follow, is_points_file, read_points, unroll, walk
from Ex0 import Row, check_rows, frame_size, gray_scale, load_volume, make_frame, plane_size, read_rows, save_video
from make_planes import write_planes
from orientation import read_directions, three_slices
from slicing import four_points
from trajectory import (View, corners, full_size, path, read_spacing, rotation, sweep, turn_around, turned,
                        yaw_pitch_roll)
from versions import open_fastest, open_version
from viewer_parts import (ACCENT, Measure, Number, Scene3D, Sides, SliceView, Strip, gray_limits, paint, pixel_size,
                          row_place, scrolling, to_gray, to_square, view_place)


class Viewer(QMainWindow):
    def __init__(self, cpu=False):
        super().__init__()
        self.cpu = cpu
        self.cutter = None  # no volume yet
        self.view = None  # what is on the screen: a View, or a Row of a CSV
        self.views = []  # the movement, one view (or row) per image
        self.from_csv = False
        self.keys = []
        self.curve_points = []  # in voxels
        self.curve_views = []  # the planes that follow the curve, when it is the movement
        self.region = None
        self.region_voxel = None  # where the user clicked
        self.setWindowTitle("Volume cutter")
        self.resize(1360, 860)
        self.setAcceptDrops(True)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

        right = QSplitter(Qt.Vertical)
        self.scene = Scene3D()
        right.addWidget(self.scene)
        self.tabs = QTabWidget()
        self.plane_tab, movement_tab, keys_tab, self.curve_tab, self.region_tab = [
            scrolling(page) for page in (self.make_plane_tab(), self.make_movement_tab(), self.make_keys_tab(),
                                         self.make_curve_tab(), self.make_region_tab())]
        for page, name in ((self.plane_tab, "Plane"), (movement_tab, "Turn / Sweep"), (keys_tab, "Key planes"),
                           (self.curve_tab, "Curve"), (self.region_tab, "Region")):
            self.tabs.addTab(page, name)
        right.addWidget(self.tabs)
        right.setStretchFactor(0, 1)
        right.setSizes([260, 560])

        self.body = QSplitter(Qt.Horizontal)
        self.body.addWidget(self.make_image_panel())
        self.body.addWidget(right)
        self.body.setStretchFactor(0, 1)
        self.body.setSizes([900, 460])
        self.setCentralWidget(self.body)
        self.body.setEnabled(False)

        self.make_actions()
        self.tabs.currentChanged.connect(self.tab_opened)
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
        # The tools: what a click on an image does. Only one at a time.
        self.measure_action = action("Measure", "Ctrl+D", lambda: self.choose_tool(self.measure_action))
        self.measure_action.setToolTip("Measure (Ctrl+D): two clicks on an image give the distance in mm")
        self.curve_action = action("Curve", "Ctrl+K", lambda: self.choose_tool(self.curve_action))
        self.curve_action.setToolTip("Curve (Ctrl+K): each click adds a point. The plane follows the curve, and unrolls it")
        self.region_action = action("Region", "Ctrl+R", lambda: self.choose_tool(self.region_action))
        self.region_action.setToolTip("Region (Ctrl+R): a click colors all the voxels of this part, and gives their volume")
        self.tools = [self.measure_action, self.curve_action, self.region_action]
        for tool in self.tools:
            tool.setCheckable(True)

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
            part.turn_started.connect(self.start_turning)
            part.turned.connect(self.turn_plane)
        self.strip = Strip()  # shown when there is a curve
        self.strip.chosen.connect(self.go_on_curve)
        self.strip.scrolled.connect(lambda steps: self.go_on_curve(self.strip.line.value() + steps * self.curve_step.value()))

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

    def make_curve_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        note = QLabel("While this tab is open, each click on an image adds a point. Click along a shape "
                      "(a vessel, the croissant...), in any order: first the two ends, then between them. "
                      "The wheel changes the layer.")
        note.setWordWrap(True)
        self.point_list = QListWidget()
        remove, clear = QPushButton("Remove"), QPushButton("Clear")
        remove.clicked.connect(self.remove_point)
        clear.clicked.connect(self.clear_curve)
        buttons = QHBoxLayout()
        buttons.addWidget(remove)
        buttons.addWidget(clear)
        self.curve_size = Number(5, 100, 80, unit=" mm")
        self.curve_size.setToolTip("Side of the plane that follows the curve")
        self.curve_step = QDoubleSpinBox(decimals=2, minimum=0.1, maximum=100, value=1, singleStep=0.5, suffix=" mm")
        self.curve_angle = Number(-90, 90, unit="°")
        self.curve_angle.setToolTip("Turns the unrolled image around the curve")
        self.curve_size.changed.connect(self.curve_changed)
        self.curve_angle.changed.connect(self.curve_changed)
        form = QFormLayout()
        form.addRow("Width", self.curve_size)
        form.addRow("Step", self.curve_step)
        form.addRow("Turn the unrolled image", self.curve_angle)
        self.follow_button = QPushButton("Follow the curve")
        self.follow_button.clicked.connect(lambda: self.guard(self.follow_curve))
        self.unrolled_button = QPushButton("Save the unrolled image")
        self.unrolled_button.clicked.connect(lambda: self.guard(self.ask_unrolled))
        layout.addWidget(note)
        layout.addWidget(self.point_list, 1)
        layout.addLayout(buttons)
        layout.addLayout(form)
        layout.addWidget(self.follow_button)
        layout.addWidget(self.unrolled_button)
        return page

    def make_region_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        note = QLabel("While this tab is open, click on an object: it takes all of it, with all its grays, up to "
                      "the dark wall around it. The two numbers are found alone; change them if the result is wrong.")
        note.setWordWrap(True)
        self.limit = Number(0, 100, step=1)
        self.limit.setToolTip("The value between dark and bright. Higher: only the brightest parts")
        self.passage = Number(0, 8, 0, step=1, decimals=0)
        self.passage.setToolTip("Layers of voxels taken off, then put back. Higher: closes thicker passages to the other objects")
        self.alone = QCheckBox("Hide everything else")
        self.region_text = QLabel()
        self.region_text.setWordWrap(True)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear_region)
        form = QFormLayout()
        form.addRow("Dark limit", self.limit)
        form.addRow("Closes passages of", self.passage)
        form.addRow(self.alone)
        for widget in (note, form, self.region_text, clear):
            layout.addLayout(widget) if widget is form else layout.addWidget(widget)
        layout.addStretch(1)
        # A slider sends many values: wait until it stops a little.
        self.region_timer = QTimer(self, singleShot=True, interval=150)
        self.region_timer.timeout.connect(lambda: self.guard(self.find_region))
        for number in (self.limit, self.passage):
            number.changed.connect(self.search_again)
        self.alone.toggled.connect(self.region_changed)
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
        self.tabs.setCurrentWidget(self.plane_tab)
        self.tab_opened()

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

        self.curve_size.set_range(min(5, diagonal), diagonal, diagonal / 4)
        self.limit.set_range(low, high, low)
        self.passage.set_value(0)

        self.body.setEnabled(True)
        for action in (self.import_action, self.csv_action, self.mp4_action, self.three_action, *self.tools):
            action.setEnabled(True)
        size = " x ".join(str(s) for s in volume.shape)
        voxel = " x ".join(f"{s:.3g}" for s in spacing)
        self.message.setText(f"{Path(nrrd_path).name}   {size} voxels of {voxel} mm, {volume.dtype}")
        self.setWindowTitle(f"{Path(nrrd_path).name} - Volume cutter")
        self.reset_direction()
        self.clear_curve()
        self.clear_region()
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
        if is_points_file(csv_path):
            self.import_points(csv_path)
            return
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

    def import_points(self, csv_path):
        # The points of a curve, like demo/croissant_points.csv.
        points = [np.array(point) for point in read_points(csv_path)]
        walk(points, self.spacing, 1)  # refuses a bad curve before anything changes
        self.curve_points = points
        self.set_pivot(self.inside(points[len(points) // 2]))
        self.curve_changed()
        self.tabs.setCurrentWidget(self.curve_tab)
        self.message.setText(f"{csv_path.name}: a curve of {len(points)} points")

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

    def inside(self, voxel):
        # The nearest point that is in the volume.
        return np.clip(voxel, 0, np.array(self.shape) - 1)

    def chosen_pivot(self):
        return np.array([box.value() for box in self.pivot])

    def start_directions(self):
        start = self.starts[self.faces.currentIndex()]
        return [np.eye(3)[axis] * sign for axis, sign in (start.right, start.down)]

    def chosen_view(self):
        # The plane described by the first tab.
        # It starts like one of the three slices, so the left and the right are on the same side.
        turn = turned(*self.start_directions(), self.yaw.value(), self.pitch.value(), self.roll.value())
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
            self.show_unrolled()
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
        self.share_height()
        self.show_slices()
        self.redraw()

    def share_height(self):
        # Row 0: two slices, row 1: the third one and the plane, row 2: the unrolled image.
        shown = self.three_action.isChecked(), True, self.strip.scene() is not None
        for row, stretch in enumerate((3, 3, 2)):
            self.picture.ci.layout.setRowStretchFactor(row, stretch if shown[row] else 0)
        QTimer.singleShot(0, self.fit_image)  # when the parts have their new size

    def show_slices(self):
        if self.three_action.isChecked():
            # On a curve, the slices go with the plane.
            pivot = self.chosen_pivot() if self.place_on_curve() is None else self.inside(self.view.center)
            for part in self.slices:
                part.show_pivot(pivot, self.black.value(), self.white.value(),
                                self.region and self.region.mask, self.alone.isChecked())

    def show_directions(self, point, right, down):
        # The letters around the image, and the line of the plane on the three slices.
        self.sides.show(right, down, self.directions)
        if self.three_action.isChecked():
            for part in self.slices:
                part.show_plane(point, None if point is None else np.cross(right, down), can_turn=not self.from_csv)

    def reset_direction(self):
        for number in (self.yaw, self.pitch, self.roll):
            number.set_value(0)
        self.plane_changed()

    def show_view(self, view):
        self.measure.clear()  # it was for the old image
        was_on_curve = self.place_on_curve() is not None
        self.view = view
        on_curve = self.place_on_curve()
        self.strip.show_distance(None if on_curve is None else on_curve * self.followed_step)
        if was_on_curve != (on_curve is not None):
            self.fit_image()  # this plane is smaller
        if was_on_curve or on_curve is not None:
            self.show_slices()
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
            if self.place_on_curve() is not None:
                side = min(side, self.view.size)
            place = QRectF(-side / 2, -side / 2, side, side)
        self.area.setRange(place, padding=0)

    def cut_points(self, *points):
        return self.cutter.extract_slice(*points, smooth=self.smooth.isChecked())

    def cut(self, view):
        return self.cut_points(*four_points(corners(view, self.spacing)))

    def cut_region(self, view):
        # Where the region is on this plane, or None. Never smooth: a voxel is inside or not.
        if self.region is None:
            return None
        return self.region_cutter.extract_slice(*four_points(corners(view, self.spacing)))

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
        gray = paint(to_gray(image, self.black.value(), self.white.value()), self.cut_region(self.view), self.alone.isChecked())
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
        if self.three_action.isChecked() and self.cutter is not None:
            ready = [part.hover(found[1] if found and part.box is found[0] else None) for part in self.slices]
            usual = Qt.CrossCursor if any(tool.isChecked() for tool in self.tools) else Qt.ArrowCursor
            self.picture.viewport().setCursor(Qt.PointingHandCursor if any(ready) else usual)

    def choose_tool(self, chosen):
        # The user clicked on the button of a tool. The curve and the region have their own tab.
        page = {self.curve_action: self.curve_tab, self.region_action: self.region_tab}.get(chosen)
        if page:
            # Changing the tab calls tab_opened. When the tab is already there, call it here.
            page = page if chosen.isChecked() else self.plane_tab
            if self.tabs.currentWidget() is not page:
                self.tabs.setCurrentWidget(page)
                return
        self.tab_opened(measure=self.measure_action.isChecked() and chosen is self.measure_action)

    def tab_opened(self, *_, measure=False):
        # The open tab decides what a click on an image does: add a point of the curve, choose
        # the region, or else move the pivot. "Measure" comes before, until it is switched off.
        page = self.tabs.currentWidget()
        self.measure_action.setChecked(measure)
        self.curve_action.setChecked(page is self.curve_tab and not measure)
        self.region_action.setChecked(page is self.region_tab and not measure)
        for part in self.slices:
            part.box.tool = any(tool.isChecked() for tool in self.tools)
            part.hover(None)
        self.measure.clear()
        if self.curve_action.isChecked() and not self.three_action.isChecked():
            self.three_action.trigger()  # one image is not enough to follow a shape in 3D

    def image_clicked(self, event):
        if self.cutter is None or event.button() != Qt.LeftButton:
            return
        if any(tool.isChecked() for tool in self.tools):
            found = self.place_under(event.scenePos())
            if found:
                box, place, voxel = found
                if self.measure_action.isChecked():
                    self.measure.click(box, place, voxel * self.spacing)
                elif np.all(voxel >= 0) and np.all(voxel <= np.array(self.shape) - 1):
                    self.guard(self.add_point if self.curve_action.isChecked() else self.choose_region, voxel)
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

    # -- Turning the plane with the mouse: the orange line on the three slices

    def start_turning(self):
        self.play.setChecked(False)
        if any(self.view is view for view in self.views):  # an image of a movement: start from this plane
            for box, value in zip(self.pivot, self.inside(self.view.center)):
                box.set_value(value)
            self.depth.set_value(0)
        self.turn_start = self.view.turn
        self.show_slices()

    def turn_plane(self, axis, degrees):
        # From the start of the drag, so the small errors of the 3 numbers (0.1 degree) do not add up.
        turn = rotation(axis, degrees) @ self.turn_start
        for number, value in zip((self.yaw, self.pitch, self.roll), yaw_pitch_roll(*self.start_directions(), turn)):
            number.set_value(value)
        self.plane_changed()

    # -- The curve (curve.py)

    def add_point(self, voxel):
        if any(np.linalg.norm((voxel - point) * self.spacing) < 0.5 for point in self.curve_points):
            return  # two clicks at the same place
        place = best_place(self.curve_points, voxel, self.spacing)
        self.curve_points.insert(place, voxel)
        self.set_pivot(voxel)  # the other slices show this layer
        self.curve_changed()
        self.point_list.setCurrentRow(place)  # so "Remove" takes off this one

    def remove_point(self):
        row = self.point_list.currentRow()
        if self.curve_points:
            del self.curve_points[row]  # -1, the last one, when nothing is chosen
            self.curve_changed()

    def clear_curve(self):
        self.curve_points = []
        self.curve_changed()

    def curve_changed(self, *_):
        points = self.curve_points
        ready = len(points) >= 2
        positions = walk(points, self.spacing, self.spacing.min())[0] / self.spacing if ready else np.empty((0, 3))
        for part in self.slices:
            part.show_curve(points, positions)
        self.scene.show_curve(positions)
        self.point_list.clear()
        self.point_list.addItems([f"{i}.  ({', '.join(f'{v:.0f}' for v in point)})" for i, point in enumerate(points, start=1)])
        for button in (self.follow_button, self.unrolled_button):
            button.setEnabled(ready)
        shown = self.strip.scene() is not None
        if ready:
            self.unrolled, self.unrolled_pixel = unroll(self.volume, points, self.spacing, self.curve_size.value(),
                                                        self.curve_angle.value(), self.directions)
        if ready and not shown:
            self.picture.addItem(self.strip, row=2, col=0, colspan=2)
        elif shown and not ready:
            self.picture.removeItem(self.strip)
        if ready != shown:
            self.share_height()
        self.show_unrolled()

    def show_unrolled(self):
        if len(self.curve_points) >= 2:
            self.strip.show_image(self.unrolled_gray(), self.unrolled_pixel, walk(self.curve_points, self.spacing, 1)[2])
            if len(self.curve_points) == 2:
                self.strip.title.setText("2 points make a straight line: click between them to bend it")

    def unrolled_gray(self):
        return to_gray(self.unrolled, self.black.value(), self.white.value())

    def follow_curve(self):
        self.followed_step = self.curve_step.value()
        self.curve_views = follow(self.curve_points, self.spacing, self.followed_step, self.curve_size.value(), self.directions)
        self.set_views(self.curve_views)
        self.play.setChecked(True)

    def place_on_curve(self):
        # The number of the plane on the screen when it follows the curve, or None.
        if self.views is not self.curve_views:
            return None
        return next((i for i, view in enumerate(self.curve_views) if view is self.view), None)

    def go_on_curve(self, distance):
        # The user clicked on the unrolled image.
        self.play.setChecked(False)
        if self.views is not self.curve_views or not self.views:
            self.guard(self.follow_curve)
            self.play.setChecked(False)
        i = min(max(round(distance / self.followed_step), 0), len(self.views) - 1)
        self.time.setValue(i)
        self.show_frame(i)  # also when the slider was already there

    def ask_unrolled(self):
        image_path = self.ask_file("Save the unrolled image", "png")
        if image_path:
            Image.fromarray(self.unrolled_gray()).save(image_path)
            self.message.setText(f"Saved the unrolled image: {image_path}")

    # -- The region (region.py)

    def choose_region(self, voxel):
        self.region_voxel = tuple(int(i) for i in np.floor(voxel + 0.5))
        self.asked = None
        self.find_region()

    def search_again(self, *_):
        # The user moved a slider: use these two numbers.
        self.asked = self.limit.value(), int(self.passage.value())
        if self.region_voxel:
            self.region_timer.start()

    def find_region(self):
        try:
            from region import cubic_cm, find, grow
        except ImportError:
            raise ValueError("The regions need Numba: python -m pip install -r requirements-numba.txt")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.region = (grow(self.volume, self.region_voxel, *self.asked) if self.asked
                           else find(self.volume, self.region_voxel))
            if self.region:
                self.limit.set_value(self.region.limit)
                self.passage.set_value(self.region.passage)
                self.region_cutter = open_version(self.region.mask, "numba")[0]
        finally:
            QApplication.restoreOverrideCursor()
        if self.region:
            share = 100 * self.region.count / self.volume.size
            self.region_text.setText(f"<b style='font-size:16pt'>{cubic_cm(self.region, self.spacing):,.1f} cm³</b><br>"
                                     f"{self.region.count:,} voxels ({share:.1f}% of the scan), values "
                                     f"{'over' if self.region.bright else 'under'} {self.region.limit:.0f}")
        else:
            self.region_text.setText("Nothing is left here: close thinner passages, or change the dark limit.")
        self.region_changed()

    def clear_region(self):
        self.region = self.region_voxel = None
        self.region_text.setText("")
        self.region_changed()

    def region_changed(self, *_):
        self.scene.show_region(self.region and self.region.mask, self.alone.isChecked())
        self.show_slices()
        self.redraw()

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
                inside = self.cut_region(view)
                if inside is not None:
                    inside = to_square(inside, view, self.spacing, pixels)
                yield paint(to_gray(image, self.black.value(), self.white.value()), inside, self.alone.isChecked())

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
    # On a small screen (a projector): not bigger than the screen, with some room for the title.
    window.resize(window.size().boundedTo(window.screen().availableSize() - QSize(0, 40)))
    window.show()
    if args.nrrd_file:
        window.guard(window.open_volume, args.nrrd_file)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
