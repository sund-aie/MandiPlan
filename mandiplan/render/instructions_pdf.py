"""The written guide on paper: A4 pages, the plate drawn at its full size, and a box for
each step with its picture.

Everything is laid out in millimetres and drawn through a ``QPainter`` on a
``QPdfWriter`` in its own device units, so the plate's drawing is the plate's size on
the page; a 50 mm bar beside it says whether the page was printed at 100%.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QMarginsF, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QPageLayout,
    QPageSize,
    QPainter,
    QPainterPath,
    QPdfWriter,
    QPen,
    QPolygonF,
)

from ..constants import ATTRIBUTION

PAGE_W_MM, PAGE_H_MM = 210.0, 297.0
MARGIN_MM = 15.0
FOOTER_MM = 9.0
RESOLUTION_DPI = 600
#: The picture in a step's box, mm, 4:3.
PICTURE_W_MM = 76.0
PICTURE_H_MM = 57.0
SCALE_BAR_MM = 50.0

INK = QColor(28, 30, 34)
MUTED = QColor(110, 114, 122)
RULE = QColor(200, 204, 210)
PANEL = QColor(244, 246, 249)
CUT_RED = QColor(196, 40, 40)
KIND_COLOURS = {
    "cut": QColor(196, 40, 40),
    "press": QColor(36, 92, 176),
    "tray": QColor(24, 128, 88),
    "twist": QColor(132, 70, 160),
    "finish": QColor(70, 74, 82),
}
KIND_WORDS = {"cut": "cut", "press": "press key", "tray": "tray", "twist": "twist gauge", "finish": "check"}
#: What the colours in each kind of step's picture are.
LEGENDS = {
    "press": "Blue: key {piece}.  Colour: the plate.  Grey: the bender's arch (top) and post (bottom).",
    "tray": "Blue: tray {piece}.  Colour: the plate, lying on it bone face down.",
    "twist": "Blue: gauge {piece}.  Colour: the plate, lying on it.",
    "finish": "The plate with every bend made.",
}

_WRAP = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop) | int(Qt.TextFlag.TextWordWrap)


class _Pages:
    """A4 pages written top to bottom, in millimetres."""

    def __init__(self, path: Path, title: str, footer: str):
        if QGuiApplication.instance() is None:
            raise RuntimeError("The written guide needs the application running, for its fonts.")
        self.writer = QPdfWriter(str(path))
        self.writer.setResolution(RESOLUTION_DPI)
        self.writer.setPageLayout(
            QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait,
                        QMarginsF(0, 0, 0, 0), QPageLayout.Unit.Millimeter)
        )
        self.writer.setTitle(title)
        self.writer.setCreator("MandiPlan")
        self.writer.setAuthor(ATTRIBUTION)
        self.painter = QPainter(self.writer)
        self.painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.k = RESOLUTION_DPI / 25.4  # device units per millimetre
        self.footer = footer
        self.page = 1
        self.y = MARGIN_MM
        self._draw_footer()

    # -- units and fonts -------------------------------------------------------

    def u(self, mm: float) -> float:
        return float(mm) * self.k

    def rect(self, x, y, w, h) -> QRectF:
        return QRectF(self.u(x), self.u(y), self.u(w), self.u(h))

    @staticmethod
    def font(size_pt: float, bold: bool = False) -> QFont:
        font = QFont("Helvetica")
        font.setPointSizeF(size_pt)
        font.setBold(bold)
        return font

    @property
    def bottom(self) -> float:
        return PAGE_H_MM - MARGIN_MM - FOOTER_MM

    @property
    def width(self) -> float:
        return PAGE_W_MM - 2.0 * MARGIN_MM

    # -- the flow of the page ------------------------------------------------------

    def new_page(self) -> None:
        self.writer.newPage()
        self.page += 1
        self.y = MARGIN_MM
        self._draw_footer()

    def room(self, height_mm: float) -> None:
        """Start a new page unless ``height_mm`` still fits on this one."""
        if self.y + height_mm > self.bottom and self.y > MARGIN_MM + 1.0:
            self.new_page()

    def _draw_footer(self) -> None:
        p = self.painter
        p.setPen(QPen(MUTED))
        p.setFont(self.font(6.5))
        y = PAGE_H_MM - MARGIN_MM - 4.0
        p.drawText(self.rect(MARGIN_MM, y, self.width - 20.0, 5.0), _WRAP, self.footer)
        p.drawText(self.rect(MARGIN_MM, y, self.width, 5.0),
                   int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop), f"page {self.page}")

    def measure(self, text: str, width_mm: float, font: QFont) -> float:
        self.painter.setFont(font)
        box = self.painter.boundingRect(QRectF(0, 0, self.u(width_mm), self.u(1000.0)), _WRAP, text)
        return box.height() / self.k

    def text_at(self, x, y, width, text, font, colour=INK) -> float:
        """Wrapped text from ``(x, y)``; returns its height, mm."""
        height = self.measure(text, width, font)
        self.painter.setFont(font)
        self.painter.setPen(QPen(colour))
        self.painter.drawText(self.rect(x, y, width, height + 1.0), _WRAP, text)
        return height

    def write(self, text: str, size: float = 10.0, bold: bool = False, colour=INK, gap: float = 1.6,
              indent: float = 0.0) -> None:
        font = self.font(size, bold)
        height = self.measure(text, self.width - indent, font)
        self.room(height)
        self.text_at(MARGIN_MM + indent, self.y, self.width - indent, text, font, colour)
        self.y += height + gap

    def heading(self, text: str, size: float = 14.0) -> None:
        self.room(30.0)
        self.y += 2.0
        self.write(text, size, True, gap=2.4)

    def items(self, lines, numbered: bool = False, size: float = 10.0, indent: float = 0.0) -> None:
        font = self.font(size)
        for i, line in enumerate(lines, 1):
            mark = f"{i}." if numbered else "•"
            height = self.measure(line, self.width - indent - 6.0, font)
            self.room(height)
            self.text_at(MARGIN_MM + indent, self.y, 6.0, mark, font)
            self.text_at(MARGIN_MM + indent + 6.0, self.y, self.width - indent - 6.0, line, font)
            self.y += height + 1.4

    def rule(self) -> None:
        self.painter.setPen(QPen(RULE, self.u(0.25)))
        self.painter.drawLine(QPointF(self.u(MARGIN_MM), self.u(self.y)),
                              QPointF(self.u(MARGIN_MM + self.width), self.u(self.y)))
        self.y += 2.0

    def finish(self) -> None:
        self.painter.end()


# -- the plate at full size -----------------------------------------------------


def _mark_centre(anchor) -> tuple[float, float]:
    """The middle of a mark's letters on the plate, mm, as the model etches them."""
    import vtk

    glyphs = vtk.vtkVectorText()
    glyphs.SetText(str(anchor.get("text", "")))
    glyphs.Update()
    x0, x1, y0, y1, _, _ = glyphs.GetOutput().GetBounds()
    height = float(anchor.get("height_mm", 1.0))
    scale = height / max(y1 - y0, 1e-6)
    origin = np.asarray(anchor["origin"], dtype=float)
    along = np.asarray(anchor.get("along", (1.0, 0.0, 0.0)), dtype=float)
    across = np.cross(np.asarray(anchor.get("outward", (0.0, 0.0, 1.0)), dtype=float), along)
    middle = origin + 0.5 * (x0 + x1) * scale * along + 0.5 * (y0 + y1) * scale * across
    return float(middle[0]), float(middle[1])


def draw_plate(pages: _Pages, drawing: dict) -> None:
    """The plate seen from its outer face, 1:1: its outline and holes, the marks on it, its
    holes' numbers, where it is cut, and which keys work on which bridge."""
    loops = drawing["loops"]
    holes = np.asarray(drawing["holes"], dtype=float).reshape(-1, 2)
    holes_x, holes_y = holes[:, 0], holes[:, 1]
    first, count = int(drawing["first"]), int(drawing["count"])
    seat = float(drawing.get("seat_mm", 0.0))
    half_width = max(float(np.abs(np.concatenate([l[:, 1] for l in loops])).max()), 1.0) if loops else 4.0
    x_lo = min(float(l[:, 0].min()) for l in loops) if loops else float(holes_x.min()) - 4.0
    x_hi = max(float(l[:, 0].max()) for l in loops) if loops else float(holes_x.max()) + 4.0
    cut = count < len(holes_x)
    keys_at = drawing.get("keys_at", {})
    rows_needed = max((len(v) for v in keys_at.values()), default=0)
    # Split into rows the page's width holds, between holes.
    room = pages.width - 4.0
    rows, start = [], x_lo
    while start < x_hi - 1e-6:
        end = min(start + room, x_hi)
        if end < x_hi:
            inside = [0.5 * (a + b) for a, b in zip(holes_x[:-1], holes_x[1:]) if start + 10.0 < 0.5 * (a + b) <= end]
            end = inside[-1] if inside else end
        rows.append((start, end))
        start = end
    p = pages.painter
    band = 2.0 * half_width
    above, below = 6.5, 4.0 + (4.0 if cut else 0.0) + 3.6 * rows_needed
    for row_lo, row_hi in rows:
        pages.room(above + band + below + 4.0)
        top = pages.y + above
        centre_y = top + half_width
        left = MARGIN_MM + 2.0 + 0.5 * (room - (row_hi - row_lo)) if len(rows) == 1 else MARGIN_MM + 2.0

        def px(x):
            return pages.u(left + (x - row_lo))

        def py(y):
            return pages.u(centre_y - y)

        p.save()
        p.setClipRect(QRectF(px(row_lo) - pages.u(0.6), pages.u(top - above), pages.u(row_hi - row_lo + 1.2),
                             pages.u(above + band + below)))
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        for loop in loops:
            path.moveTo(px(loop[0, 0]), py(loop[0, 1]))
            for x, y in loop[1:]:
                path.lineTo(px(x), py(y))
            path.closeSubpath()
        colour = QColor.fromRgbF(*[0.55 + 0.45 * c for c in drawing.get("colour", (0.7, 0.7, 0.7))])
        p.setPen(QPen(INK, pages.u(0.18)))
        p.setBrush(QBrush(colour))
        p.drawPath(path)
        if cut:
            # What is cut off, shaded, and the cut through the middle of its bridge.
            kept_lo = 0.5 * (holes_x[first - 1] + holes_x[first]) if first > 0 else x_lo - 1.0
            last = first + count - 1
            kept_hi = 0.5 * (holes_x[last] + holes_x[last + 1]) if last < len(holes_x) - 1 else x_hi + 1.0
            shade = QColor(255, 255, 255, 170)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(shade))
            if first > 0:
                p.drawRect(QRectF(px(x_lo - 1.0), py(half_width + 1.0), px(kept_lo) - px(x_lo - 1.0), pages.u(band + 2.0)))
            if last < len(holes_x) - 1:
                p.drawRect(QRectF(px(kept_hi), py(half_width + 1.0), px(x_hi + 1.0) - px(kept_hi), pages.u(band + 2.0)))
            pen = QPen(CUT_RED, pages.u(0.35))
            pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setFont(pages.font(6.5, True))
            for x in [v for v, live in ((kept_lo, first > 0), (kept_hi, last < len(holes_x) - 1)) if live]:
                p.drawLine(QPointF(px(x), py(half_width + 2.5)), QPointF(px(x), py(-half_width - 1.5)))
                p.drawText(QRectF(px(x) - pages.u(5), py(half_width + 6.0), pages.u(10), pages.u(3.2)),
                           int(Qt.AlignmentFlag.AlignCenter), "cut")
        # The screw seats on the outer face, round each hole.
        if seat > 0.0:
            p.setPen(QPen(MUTED, pages.u(0.12)))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for x, y in holes:
                p.drawEllipse(QPointF(px(x), py(y)), pages.u(0.5 * seat), pages.u(0.5 * seat))
        # The maker's marks, the letters as the model etches them, at their size.
        letters = np.asarray(drawing.get("mark_triangles", np.zeros((0, 3, 2))), dtype=float)
        if len(letters):
            shape = QPainterPath()
            shape.setFillRule(Qt.FillRule.WindingFill)
            for corner in letters:
                shape.addPolygon(QPolygonF([QPointF(px(x), py(y)) for x, y in corner]))
                shape.closeSubpath()
            p.fillPath(shape, QBrush(INK))
        for anchor in () if len(letters) else drawing.get("marks", ()):
            text = str(anchor.get("text", ""))
            mx, my = _mark_centre(anchor)
            font = pages.font(6.0)
            font.setPixelSize(max(int(pages.u(float(anchor.get("height_mm", 1.0)) / 0.72)), 1))
            p.setFont(font)
            p.setPen(QPen(INK))
            box = QRectF(px(mx) - pages.u(6), py(my) - pages.u(3), pages.u(12), pages.u(6))
            p.drawText(box, int(Qt.AlignmentFlag.AlignCenter), text)
        # The holes' numbers: as the plate is used above, along the whole plate below.
        p.setFont(pages.font(7.5, True))
        for i, (x, y) in enumerate(holes):
            if first <= i < first + count:
                p.setPen(QPen(INK))
                p.drawText(QRectF(px(x) - pages.u(4), py(half_width + 5.2), pages.u(8), pages.u(4)),
                           int(Qt.AlignmentFlag.AlignCenter), str(i - first + 1))
        y_next = half_width + 0.6
        if cut:
            p.setFont(pages.font(6.0))
            p.setPen(QPen(MUTED))
            for i, x in enumerate(holes_x):
                p.drawText(QRectF(px(x) - pages.u(4), py(-y_next), pages.u(8), pages.u(3.4)),
                           int(Qt.AlignmentFlag.AlignCenter), str(i + 1))
            y_next += 3.8
        # Under each bridge, the keys that work on it, in the order they are used.
        p.setFont(pages.font(6.2, True))
        for bridge, names in keys_at.items():
            x = 0.5 * (holes_x[first + bridge] + holes_x[first + bridge + 1])
            for j, (name, kind) in enumerate(names):
                p.setPen(QPen(KIND_COLOURS.get(kind, INK)))
                p.drawText(QRectF(px(x) - pages.u(5), py(-(y_next + 0.3 + 3.4 * j)), pages.u(10), pages.u(3.4)),
                           int(Qt.AlignmentFlag.AlignCenter), name)
        p.restore()
        pages.y = top + band + below + 2.0


def draw_scale_bar(pages: _Pages) -> None:
    p = pages.painter
    pages.room(14.0)
    x0, y = MARGIN_MM + 2.0, pages.y + 3.0
    p.setPen(QPen(INK, pages.u(0.3)))
    p.drawLine(QPointF(pages.u(x0), pages.u(y)), QPointF(pages.u(x0 + SCALE_BAR_MM), pages.u(y)))
    for i in range(int(SCALE_BAR_MM / 10.0) + 1):
        x = x0 + 10.0 * i
        p.drawLine(QPointF(pages.u(x), pages.u(y - 1.6)), QPointF(pages.u(x), pages.u(y + 1.6)))
    p.setFont(pages.font(8.0, True))
    p.drawText(pages.rect(x0 + SCALE_BAR_MM + 3.0, y - 2.0, pages.width - SCALE_BAR_MM - 6.0, 5.0),
               int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
               f"{SCALE_BAR_MM:.0f} mm: measure this bar. If it is not {SCALE_BAR_MM:.0f} mm, the page was not "
               "printed at 100%.")
    pages.y = y + 6.0


# -- the steps -------------------------------------------------------------------------


def _tick(pages: _Pages, x: float, y: float, size: float, colour: QColor) -> None:
    p = pages.painter
    pen = QPen(colour, pages.u(0.45))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    path = QPainterPath(QPointF(pages.u(x), pages.u(y + 0.55 * size)))
    path.lineTo(pages.u(x + 0.35 * size), pages.u(y + 0.9 * size))
    path.lineTo(pages.u(x + size), pages.u(y + 0.1 * size))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)


def draw_strip(pages: _Pages, x: float, y: float, width: float, distances, holes, done, colour) -> float:
    """The plate as cut, its holes in a row, those of this step filled in, and a tick over
    each bridge already bent. Returns its height, mm."""
    p = pages.painter
    d = np.asarray(distances, dtype=float)
    if len(d) < 2:
        return 0.0
    span = float(d[-1] - d[0])
    scale = min((width - 8.0) / max(span, 1e-6), 1.0)
    left = x + 4.0 + 0.5 * ((width - 8.0) - span * scale)
    radius = min(1.6, 0.42 * float(np.min(np.diff(d))) * scale)
    cy = y + 4.2
    p.setPen(QPen(RULE, pages.u(1.4 * radius)))
    p.drawLine(QPointF(pages.u(left), pages.u(cy)), QPointF(pages.u(left + span * scale), pages.u(cy)))
    every = 1 if len(d) <= 24 else 2
    for i, value in enumerate(d):
        cx = left + (value - d[0]) * scale
        on = (i + 1) in holes
        p.setPen(QPen(colour if on else MUTED, pages.u(0.25)))
        p.setBrush(QBrush(colour if on else QColor(255, 255, 255)))
        p.drawEllipse(QPointF(pages.u(cx), pages.u(cy)), pages.u(radius), pages.u(radius))
        if on or (i % every == 0) or i == len(d) - 1:
            p.setFont(pages.font(6.0, on))
            p.setPen(QPen(colour if on else MUTED))
            p.drawText(QRectF(pages.u(cx - 4), pages.u(cy + radius + 0.3), pages.u(8), pages.u(3)),
                       int(Qt.AlignmentFlag.AlignCenter), str(i + 1))
    for bridge in done:
        if 0 <= bridge < len(d) - 1:
            cx = left + (0.5 * (d[bridge] + d[bridge + 1]) - d[0]) * scale
            _tick(pages, cx - 0.9, cy - radius - 2.6, 1.8, MUTED)
    return 10.5


def _picture_image(pixels) -> QImage | None:
    if pixels is None:
        return None
    pixels = np.ascontiguousarray(pixels[:, :, :3], dtype=np.uint8)
    height, width, _ = pixels.shape
    return QImage(pixels.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()


def draw_step(pages: _Pages, step, picture, distances, done) -> None:
    """One step in a box: what to take, a picture of it, what to do, how to know it is right."""
    colour = KIND_COLOURS.get(step.kind, INK)
    image = _picture_image(picture)
    x, w = MARGIN_MM, pages.width
    pad = 3.0
    text_x = x + pad + (PICTURE_W_MM + 4.0 if image is not None else 0.0)
    text_w = w - (text_x - x) - pad
    does_font, body_font, small_font = pages.font(10.0, True), pages.font(9.5), pages.font(8.8)
    does_h = pages.measure(step.does, text_w, does_font)
    action_h = [pages.measure(a, text_w - 5.0, body_font) for a in step.actions]
    column_h = does_h + 2.0 + sum(h + 1.2 for h in action_h)
    legend = LEGENDS.get(step.kind, "").format(piece=step.piece) if image is not None else ""
    legend_font = pages.font(7.0)
    # The legend wraps under the picture, as wide as it is.
    legend_h = pages.measure(legend, PICTURE_W_MM, legend_font) if legend else 3.2
    body_h = max(column_h, PICTURE_H_MM + 0.8 + legend_h if image is not None else 0.0)
    check_h = pages.measure(step.check, w - 2 * pad - 7.0, body_font)
    note_h = [pages.measure(n, w - 2 * pad - 7.0, small_font) for n in step.notes]
    strip_h = 10.5 if step.holes else 0.0
    header_h = 8.0
    total = header_h + 2.0 + strip_h + body_h + 3.0 + check_h + sum(h + 1.4 for h in note_h) + pad + 1.0
    pages.room(total + 3.0)
    top = pages.y
    p = pages.painter
    p.setPen(QPen(RULE, pages.u(0.3)))
    p.setBrush(QBrush(QColor(255, 255, 255)))
    p.drawRoundedRect(pages.rect(x, top, w, total), pages.u(2.0), pages.u(2.0))
    # The header band: the step, and the piece it is done with.
    band = QPainterPath()
    band.addRoundedRect(pages.rect(x, top, w, header_h), pages.u(2.0), pages.u(2.0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(colour))
    p.drawPath(band)
    p.drawRect(pages.rect(x, top + header_h - 2.0, w, 2.0))
    p.setPen(QPen(QColor(255, 255, 255)))
    p.setFont(pages.font(12.0, True))
    p.drawText(pages.rect(x + pad, top, w - 2 * pad, header_h),
               int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), f"Step {step.number}   {step.title}")
    p.setFont(pages.font(9.0, True))
    right = KIND_WORDS.get(step.kind, "")
    if len(step.holes) == 2:
        right = f"{right}   ·   holes {step.holes[0]} and {step.holes[1]}"
    p.drawText(pages.rect(x + pad, top, w - 2 * pad, header_h),
               int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), right)
    y = top + header_h + 2.0
    if strip_h:
        draw_strip(pages, x, y, w, distances, step.holes if step.kind != "finish" else (), done, colour)
        y += strip_h
    if image is not None:
        target = pages.rect(x + pad, y, PICTURE_W_MM, PICTURE_H_MM)
        p.drawImage(target, image)
        p.setPen(QPen(RULE, pages.u(0.2)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(target)
        if legend:
            pages.text_at(x + pad, y + PICTURE_H_MM + 0.4, PICTURE_W_MM, legend, legend_font, MUTED)
    yy = y + pages.text_at(text_x, y, text_w, step.does, does_font, colour) + 2.0
    for i, (action, height) in enumerate(zip(step.actions, action_h), 1):
        pages.text_at(text_x, yy, 5.0, f"{i}.", body_font)
        pages.text_at(text_x + 5.0, yy, text_w - 5.0, action, body_font)
        yy += height + 1.2
    y += body_h + 3.0
    _tick(pages, x + pad, y + 0.3, 3.0, KIND_COLOURS["tray"])
    pages.text_at(x + pad + 5.0, y, w - 2 * pad - 7.0, step.check, pages.font(9.5, True))
    y += check_h + 1.4
    for note, height in zip(step.notes, note_h):
        p.setPen(QPen(KIND_COLOURS["cut"]))
        p.setFont(pages.font(9.0, True))
        p.drawText(pages.rect(x + pad, y, 5.0, 4.0), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop), "!")
        pages.text_at(x + pad + 5.0, y, w - 2 * pad - 7.0, note, small_font, INK)
        y += height + 1.4
    pages.y = top + total + 4.0


def draw_order(pages: _Pages, steps) -> None:
    """Every step in a table: the piece, the holes, what it does."""
    columns = [("Step", 11.0), ("Piece", 17.0), ("Holes", 17.0), ("What it does", pages.width - 45.0)]
    font, bold = pages.font(9.0), pages.font(9.0, True)
    p = pages.painter

    def header():
        x = MARGIN_MM
        p.setPen(QPen(MUTED))
        for title, width in columns:
            pages.text_at(x + 1.0, pages.y, width - 2.0, title, bold, MUTED)
            x += width
        pages.y += 5.0
        pages.rule()

    pages.room(20.0)
    header()
    for step in steps:
        holes = f"{step.holes[0]}–{step.holes[1]}" if len(step.holes) == 2 else ""
        cells = [str(step.number), step.piece or "—", holes, step.does]
        height = max(pages.measure(text, width - 2.0, font) for text, (_, width) in zip(cells, columns))
        if pages.y + height + 2.0 > pages.bottom:
            pages.new_page()
            header()
        x = MARGIN_MM
        for i, (text, (_, width)) in enumerate(zip(cells, columns)):
            colour = KIND_COLOURS.get(step.kind, INK) if i == 1 else INK
            pages.text_at(x + 1.0, pages.y, width - 2.0, text, bold if i == 1 else font, colour)
            x += width
        pages.y += height + 1.0
        p.setPen(QPen(RULE, pages.u(0.15)))
        p.drawLine(QPointF(pages.u(MARGIN_MM), pages.u(pages.y)), QPointF(pages.u(MARGIN_MM + pages.width), pages.u(pages.y)))
        pages.y += 1.0


# -- the whole of it --------------------------------------------------------------------


def write_instructions_pdf(path, instructions, drawing: dict, pictures: dict | None = None,
                           distances=None, stock_distances=None) -> Path:
    """Lay out ``instructions`` (:class:`mandiplan.bending_instructions.Instructions`) as a
    PDF at ``path``. ``drawing`` is the plate at full size (see :func:`draw_plate`),
    ``pictures`` each step's picture by step number, and ``distances`` the plate's holes
    along it as cut, mm, for each step's row of holes; ``stock_distances`` the same along
    the whole plate, for the cut."""
    path = Path(path)
    pictures = pictures or {}
    pages = _Pages(path, instructions.title, instructions.disclaimer)
    try:
        pages.write(instructions.title, 20.0, True, gap=2.0)
        pages.write(instructions.plate, 11.0, gap=1.2)
        if instructions.files:
            pages.write("Printed from: " + ", ".join(instructions.files), 8.5, colour=MUTED, gap=1.0)
        pages.write(ATTRIBUTION, 8.5, colour=MUTED, gap=3.0)
        pages.heading("What you need")
        pages.items(instructions.you_need)
        pages.heading("The order")
        pages.write("Do the steps one at a time, in this order. Each step has its own box further on.", 9.5,
                    colour=MUTED)
        draw_order(pages, instructions.steps)

        pages.new_page()
        pages.heading("Know your plate", 16.0)
        pages.write("Its two faces", 11.0, True, gap=1.0)
        pages.items(instructions.faces)
        pages.write("Hole 1", 11.0, True, gap=1.0)
        pages.items(instructions.hole_one)
        pages.write("The plate at its real size", 11.0, True, gap=1.0)
        pages.write(
            "Print this page at 100% (“Actual size”, not “Fit to page”). Lay your plate on the "
            "drawing outer face up: every hole should sit on its circle along the whole length. Bold numbers are "
            "the holes as the keys count them"
            + ("; grey numbers count along the whole plate, for cutting" if drawing["count"] < len(drawing["holes"]) else "")
            + ". Under each bridge are the keys that work on it.",
            9.5, gap=2.0,
        )
        draw_plate(pages, drawing)
        draw_scale_bar(pages)
        pages.write("Reading the names on the pieces", 11.0, True, gap=1.0)
        pages.items(instructions.names)

        pages.new_page()
        pages.heading("Before you start: the fit test", 16.0)
        pages.items(instructions.fit_test, numbered=True)

        pages.new_page()
        pages.heading("The steps", 16.0)
        done: list[int] = []
        for step in instructions.steps:
            row = stock_distances if step.whole_plate and stock_distances is not None else distances
            draw_step(pages, step, pictures.get(step.number), row if row is not None else [],
                      [] if step.whole_plate else done)
            if step.kind in ("press", "tray", "twist") and len(step.holes) == 2:
                done.append(step.holes[0] - 1)

        pages.heading("If something goes wrong")
        for problem, answer in instructions.trouble:
            pages.write(problem, 10.0, True, gap=0.6)
            pages.write(answer, 9.5, gap=2.2, indent=4.0)
        if instructions.warnings:
            pages.heading("What the app warns of")
            pages.items(instructions.warnings, size=9.0)
        pages.y += 4.0
        pages.write(instructions.disclaimer, 9.0, True, colour=MUTED)
    finally:
        pages.finish()
    return path
