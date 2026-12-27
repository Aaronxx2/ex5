# The parts of the window of viewer.py: the images, the three slices, the unrolled image, the
# 3D view, and the small functions they use. Nothing here knows the whole window.

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMatrix4x4
from PySide6.QtWidgets import (QDoubleSpinBox, QFrame, QGraphicsSimpleTextItem, QHBoxLayout, QScrollArea, QSlider,
                               QWidget)

from orientation import along, letters, plane_line, slice_image
from slicing import check_shape, four_points
from trajectory import corners

ACCENT = "#ffb454"  # the plane
CURVE = "#ff7ad9"
REGION = (255, 70, 70)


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


def paint(gray, inside, alone=False):
    # Puts the region in red on a gray image. inside: the same cut of the region (not 0 = inside).
    # alone=True: everything else becomes black, and the region stays gray.
    if inside is None:
        return gray
    if alone:
        return np.where(inside, gray, np.uint8(0))
    image = np.repeat(gray[..., None], 3, axis=2)
    spots = inside != 0
    image[spots] = image[spots] * 0.6 + np.array(REGION) * 0.4
    return image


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


# ---- The parts of the window ----

def scrolling(page):
    # The page of a tab, with a scroll bar when the window is too small for it. Without this, the
    # window can't be smaller than its biggest tab, and goes out of a small screen.
    area = QScrollArea(widgetResizable=True, frameShape=QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setMinimumWidth(page.minimumSizeHint().width() + area.verticalScrollBar().sizeHint().width())
    area.setWidget(page)
    return area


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
    # A drag that starts on the orange line turns the plane instead.
    pointed = Signal(float, float)
    scrolled = Signal(int)
    grabbed = Signal(float, float)
    turned = Signal(float, float)
    tool = False  # True when the clicks are for a tool: measure, curve or region. The line still turns.
    turning = False

    def on_line(self, right, down):
        return False  # changed by SliceView

    def mouseClickEvent(self, event):
        if event.button() == Qt.LeftButton and not self.tool:
            self.point(event)

    def mouseDragEvent(self, event, axis=None):
        if event.button() != Qt.LeftButton:
            return
        if event.isStart():
            start = self.mapToView(event.buttonDownPos())
            self.turning = self.on_line(start.x(), start.y())
            if self.turning:
                self.grabbed.emit(start.x(), start.y())
        if self.turning:
            event.accept()
            place = self.mapToView(event.pos())
            self.turned.emit(place.x(), place.y())
        elif not self.tool:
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
    turn_started = Signal()
    turned = Signal(object, float)  # the plane turns: axis (in mm along x, y, z) and degrees since the start

    def __init__(self):
        super().__init__()
        self.setToolTip("Click or drag: moves the pivot. Wheel: next slice.\n"
                        "Drag the orange line: turns the plane.\n" + Sides.HELP)
        self.title = self.addLabel("", row=0, col=0, color="#9aa3ad", size="9pt")
        self.box = SliceBox(lockAspect=True, invertY=True, enableMenu=False)
        self.addItem(self.box, row=1, col=0)
        self.item = pg.ImageItem(axisOrder="row-major")
        self.box.addItem(self.item)
        pen = pg.mkPen("#8fd3ff", width=1, style=Qt.DotLine)
        self.lines = [pg.InfiniteLine(angle=90, pen=pen), pg.InfiniteLine(angle=0, pen=pen)]
        self.plane = pg.InfiniteLine(angle=0, pen=pg.mkPen(ACCENT, width=1.5))  # the chosen plane, seen from its side
        # Two handles on this line, to show that it can turn.
        self.handles = pg.ScatterPlotItem(size=10, pen=pg.mkPen(ACCENT, width=1.5), brush=pg.mkBrush(0, 0, 0, 200))
        self.curve = pg.PlotDataItem(pen=pg.mkPen(CURVE, width=2))
        self.points = pg.ScatterPlotItem(size=8, pen=pg.mkPen(None), brush=pg.mkBrush(CURVE))
        for item in (*self.lines, self.plane, self.handles, self.curve, self.points):
            self.box.addItem(item, ignoreBounds=True)
        self.can_turn = False
        self.sides = Sides(self.box)
        self.box.pointed.connect(self.point)
        self.box.scrolled.connect(self.scroll)
        self.box.on_line = self.on_line
        self.box.grabbed.connect(self.grab)
        self.box.turned.connect(self.turn)

    def set_volume(self, volume, spacing, directions, cut):
        self.volume, self.spacing, self.cut = volume, spacing, cut
        right, down = [np.eye(3)[axis] * sign for axis, sign in (cut.right, cut.down)]
        self.through = np.cross(right, down)
        self.sides.show(right, down, directions)
        width, height = [volume.shape[axis] * spacing[axis] for axis, _ in (cut.right, cut.down)]
        # The middle of the first voxel is at 0.
        self.place = QRectF(-spacing[cut.right[0]] / 2, -spacing[cut.down[0]] / 2, width, height)
        self.box.setRange(self.place, padding=0.02)

    def show_pivot(self, pivot, low, high, region=None, alone=False):
        # region: a volume that is not 0 in the region, or None.
        self.pivot = pivot
        gray = to_gray(slice_image(self.volume, pivot, self.cut), low, high)
        inside = None if region is None else slice_image(region, pivot, self.cut)
        self.item.setImage(paint(gray, inside, alone), autoLevels=False, levels=(0, 255))
        self.item.setRect(self.place)
        for line, arrow in zip(self.lines, (self.cut.right, self.cut.down)):
            line.setValue(along(arrow, pivot[arrow[0]], self.volume.shape) * self.spacing[arrow[0]])
        axis = self.cut.through[0]
        self.title.setText(f"{self.cut.name}, {'xyz'[axis]} = {pivot[axis]:.0f}")

    def show_plane(self, point, normal, can_turn=True):
        line = None if point is None else plane_line(point, normal, self.pivot, self.cut, self.volume.shape, self.spacing)
        self.can_turn = can_turn and line is not None
        self.plane.setVisible(line is not None)
        self.handles.setVisible(self.can_turn)
        if line is not None:
            self.line = line
            self.plane.setAngle(float(np.degrees(np.arctan2(line[1][1], line[1][0]))))
            self.plane.setPos(line[0].tolist())
            away = 0.3 * min(self.place.width(), self.place.height()) * line[1]
            self.handles.setData(pos=np.array([line[0] - away, line[0] + away]))

    def show_curve(self, points, positions):
        # Both in voxels. The curve is drawn on all the slices, also when it goes in front or behind.
        def on_image(voxels):
            return [along(arrow, np.asarray(voxels)[:, arrow[0]], self.volume.shape) * self.spacing[arrow[0]]
                    for arrow in (self.cut.right, self.cut.down)]
        self.points.setData(*on_image(points) if len(points) else ([], []))
        self.curve.setData(*on_image(positions) if len(positions) else ([], []))

    # -- Turning the plane with the orange line

    def middle(self):
        # The pivot on the image, in mm.
        return np.array([line.value() for line in self.lines])

    def on_line(self, right, down):
        # Is the mouse on the orange line? Near the pivot, the drag moves the pivot as usual.
        if not self.can_turn:
            return False
        pixel = max(self.box.viewPixelSize())  # mm
        x, y = np.array([right, down]) - self.line[0]
        away = abs(x * self.line[1][1] - y * self.line[1][0])
        return bool(away < 8 * pixel and np.hypot(*(np.array([right, down]) - self.middle())) > 20 * pixel)

    def hover(self, place):
        # The line is thicker when the mouse can take it. Returns True then. place: None when it is not here.
        ready = place is not None and self.on_line(*place)
        self.plane.setPen(pg.mkPen(ACCENT, width=4 if ready else 1.5))
        return ready

    def angle(self, right, down):
        x, y = np.array([right, down]) - self.middle()
        return float(np.degrees(np.arctan2(y, x)))

    def grab(self, right, down):
        self.turn_started.emit()  # first: it can move the pivot
        self.start = self.angle(right, down)

    def turn(self, right, down):
        self.turned.emit(self.through, self.angle(right, down) - self.start)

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


class Strip(pg.GraphicsLayout):
    # The unrolled image, under the others. The line shows where the plane is on the curve.
    chosen = Signal(float)  # the user goes to this distance on the curve, in mm
    scrolled = Signal(int)

    def __init__(self):
        super().__init__()
        self.setToolTip("The shape made straight along the curve. Click or drag: goes there.")
        self.title = self.addLabel("", row=0, col=0, color="#9aa3ad", size="9pt")
        self.box = SliceBox(lockAspect=True, invertY=True, enableMenu=False)
        self.addItem(self.box, row=1, col=0)
        self.item = pg.ImageItem(axisOrder="row-major")
        self.line = pg.InfiniteLine(angle=90, pen=pg.mkPen(ACCENT, width=1.5))
        self.box.addItem(self.item)
        self.box.addItem(self.line, ignoreBounds=True)
        self.box.pointed.connect(lambda right, down: self.chosen.emit(right))
        self.box.scrolled.connect(self.scrolled)

    def show_image(self, gray, pixel, total):
        self.item.setImage(gray, autoLevels=False, levels=(0, 255))
        height, width = gray.shape
        place = QRectF(-pixel / 2, -height * pixel / 2, width * pixel, height * pixel)
        self.item.setRect(place)
        self.box.setRange(place, padding=0.02)
        self.title.setText(f"Unrolled along the curve: {total:.1f} mm")

    def show_distance(self, distance):
        # None: the plane on the screen is not one of the curve.
        self.line.setVisible(distance is not None)
        if distance is not None:
            self.line.setValue(distance)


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
        self.cloud = gl.GLScatterPlotItem(pos=points.astype(np.float32), color=(0.55, 0.65, 0.8, 0.35), size=2)
        self.add(self.cloud)
        self.region = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), color=(1, 0.3, 0.25, 0.3), size=2.5)
        self.region.setGLOptions("translucent")  # by default the colors add up to white
        self.curve = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=QColor(CURVE), width=3, antialias=True)
        for item in (self.region, self.curve):
            self.add(item)
            item.setVisible(False)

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

    def show_curve(self, positions):
        self.curve.setVisible(len(positions) > 1)
        if len(positions) > 1:
            self.curve.setData(pos=(positions - self.middle) * self.spacing)

    def show_region(self, mask, alone=False):
        self.region.setVisible(mask is not None)
        self.cloud.setVisible(not (alone and mask is not None))
        if mask is not None:
            points = (surface_points(mask, 0, count=25000) - self.middle) * self.spacing
            self.region.setData(pos=points.astype(np.float32))

    def show_plane(self, image, corner, right, down, border):
        # image: gray levels, or colors. The rest is given by view_place or row_place.
        # This view is small: 1 pixel out of 2 or 3 is enough for a big image.
        jump = max(1, round(max(image.shape) / 400))
        image, right, down = image[::jump, ::jump], right * jump, down * jump
        rgba = np.empty((image.shape[1], image.shape[0], 4), dtype=np.ubyte)  # x first
        colors = image if image.ndim == 3 else image[..., None]
        rgba[..., :3] = colors.swapaxes(0, 1)
        rgba[..., 3] = np.where(rgba[..., :3].any(axis=2), 255, 25)  # the black part lets see behind
        self.plane.setData(rgba)
        columns = [right, down, np.cross(right, down), corner]
        place = QMatrix4x4(*[float(columns[j][i]) for i in range(3) for j in range(4)], 0, 0, 0, 1)
        self.plane.setTransform(self.world * place)
        self.border.setData(pos=np.array([*border, border[0]]))
        self.set_plane_visible(True)

    def set_plane_visible(self, visible):
        self.plane.setVisible(visible)
        self.border.setVisible(visible)
