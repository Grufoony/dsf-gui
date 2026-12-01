"""
map_widget.py
─────────────
Custom PySide6 widget that combines a slippy-map basemap (see BASEMAPS) with
a QPainter-based road-network edge overlay.

Coordinate systems
──────────────────
World pixels (wx, wy)
    Mercator pixel coordinates at the current zoom level.
    tile (tx, ty) spans world pixels [tx*256, (tx+1)*256) × [ty*256, (ty+1)*256).
    Stable across pans; only change on zoom.

Screen pixels (sx, sy)
    Relative to this widget's top-left corner.
    sx = wx − cx + width()/2      (cx = world-pixel x of map centre)
    sy = wy − cy + height()/2

Reference pixels
    World pixels at the fixed zoom _REF_ZOOM. Edge geometry is stored in these
    once per network; any zoom is reached by scaling with 2**(zoom − _REF_ZOOM).

Performance notes
──────────────────
- Geometry is projected once per network (set_edges), with numpy, into
  reference pixels: one QPolygonF and one bounding box per edge. Zooming only
  changes the painter's scale, so nothing is rebuilt per zoom level.
- Roads are drawn into an off-screen layer (a QPixmap) that paintEvent blits.
  The layer is redrawn only when the data, zoom, size or road filter changes,
  or the view leaves it; a pan is a blit. While dragging, the layer is drawn
  with a margin around the viewport so most drag frames need no redraw.
- When redrawn, only edges whose bounding box meets the view are drawn (one
  numpy test), sorted so the pen changes only when the colour or width does.
- Minor roads are left out when zoomed out (see _CLASS_MIN_ZOOM), like a
  street map, unless "all roads" is on.
- Hit testing (hover + click) is the same numpy bounding-box test, then exact
  point-segment distance on the few edges near the cursor.
- Placeholder tiles (scaled-up parent tiles shown while the real tile is
  still loading) are cached per (layer, zoom, tx, ty) so the crop/scale
  work isn't repeated on every repaint during a pan.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import requests
from PySide6.QtCore import (
    QObject,
    QPoint,
    QPointF,
    QRectF,
    QRunnable,
    Qt,
    QThreadPool,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QCursor,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

from .database import ramp_color, road_classes

# Zoom at which edge geometry is stored (see "Reference pixels" above).
_REF_ZOOM = 12

# Lowest zoom at which each road class (database.road_classes: 0 = motorway …
# 3 = minor street) is drawn. The most important class present is always drawn.
_CLASS_MIN_ZOOM = (0, 10, 13, 14)

# Networks this small draw every road at every zoom: there is nothing to gain.
_LOD_MIN_EDGES = 5000

# Opacity of road strokes.
_EDGE_ALPHA = 230

# Extra room drawn around the viewport while dragging, in screen pixels.
_DRAG_MARGIN = 256

# ── Basemaps ──────────────────────────────────────────────────────────────────
#
# Each style: menu label; URL templates for the base and for a labels-only layer
# drawn above the roads (or None); "{r}" in a template becomes "@2x" on a scaled
# display; loading-area colour (the style's land colour); required credit line.
# CARTO tiles carry an "API key required" watermark without a key, so those
# styles are offered only when a key is found: the CARTO_API_KEY environment
# variable, else map_key.txt in the project folder (git-ignored). Free for
# non-commercial use: carto.com/basemaps/apikey.


def _carto_key() -> str:
    key = os.environ.get("CARTO_API_KEY", "").strip()
    if key:
        return key
    try:
        return (Path(__file__).resolve().parent / "map_key.txt").read_text().strip()
    except OSError:
        return ""


_ESRI = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
    "{name}/MapServer/tile/{{z}}/{{y}}/{{x}}"
)
_ESRI_CREDIT = "© Esri, HERE, Garmin, © OpenStreetMap contributors"
_CARTO_KEY = _carto_key()
_CARTO = "https://basemaps.cartocdn.com/{name}/{{z}}/{{x}}/{{y}}{{r}}.png?key=" + (
    _CARTO_KEY
)
_CARTO_CREDIT = "© OpenStreetMap contributors © CARTO"

BASEMAPS: dict[str, dict] = {}
if _CARTO_KEY:
    for _key, _label, _name, _bg in (
        ("carto_dark", "Dark Matter (CARTO)", "dark", (14, 14, 14)),
        ("carto_light", "Positron (CARTO)", "light", (250, 250, 248)),
        ("carto_voyager", "Voyager (CARTO)", "rastertiles/voyager", (251, 248, 243)),
    ):
        BASEMAPS[_key] = {
            "label": _label,
            "base": _CARTO.format(name=f"{_name}_nolabels"),
            "labels": _CARTO.format(name=f"{_name}_only_labels"),
            "bg": _bg,
            "credit": _CARTO_CREDIT,
        }
BASEMAPS["esri_dark"] = {
    "label": "Dark gray (Esri)",
    "base": _ESRI.format(name="World_Dark_Gray_Base"),
    "labels": _ESRI.format(name="World_Dark_Gray_Reference"),
    "bg": (78, 78, 80),
    "credit": _ESRI_CREDIT,
}
BASEMAPS["esri_light"] = {
    "label": "Light gray (Esri)",
    "base": _ESRI.format(name="World_Light_Gray_Base"),
    "labels": _ESRI.format(name="World_Light_Gray_Reference"),
    "bg": (235, 235, 235),
    "credit": _ESRI_CREDIT,
}
BASEMAPS["osm"] = {
    "label": "OpenStreetMap",
    "base": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    "labels": None,
    "bg": (242, 239, 233),
    "credit": "© OpenStreetMap contributors",
}

# ── Coordinate helpers ────────────────────────────────────────────────────────


def lat_lon_to_world(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """Latitude / longitude → world-pixel coordinates at *zoom*."""
    n = 256 << zoom  # 256 × 2**zoom
    x = (lon + 180.0) / 360.0 * n
    lr = math.radians(lat)
    y = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
    return x, y


def world_to_lat_lon(wx: float, wy: float, zoom: int) -> tuple[float, float]:
    """World-pixel coordinates → latitude / longitude."""
    n = 256 << zoom
    lon = wx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * wy / n))))
    return lat, lon


# ── Async tile loader ─────────────────────────────────────────────────────────
#
# IMPORTANT – Qt threading rule:
#   QPixmap can only be created / manipulated in the main GUI thread.
#   Worker threads must NOT touch QPixmap.
#
# Fix: the worker emits the raw PNG bytes; _on_tile_ready (main thread)
#      converts them to QPixmap safely.


class _TileSig(QObject):
    # Carries raw image bytes so the worker never touches QPixmap.
    ready = Signal(str, int, int, int, bytes)  # layer, zoom, tx, ty, image bytes


class _TileJob(QRunnable):
    def __init__(self, layer: str, zoom: int, tx: int, ty: int, sig: _TileSig):
        super().__init__()
        self._layer = layer  # URL template, with {z} {x} {y} left to fill
        self._z, self._tx, self._ty = zoom, tx, ty
        self._sig = sig
        self.setAutoDelete(True)

    @Slot()
    def run(self):
        url = self._layer.format(z=self._z, x=self._tx, y=self._ty)
        payload = b""
        try:
            r = requests.get(
                url,
                headers={"User-Agent": "RoadVizPy/1.0"},
                timeout=15,
            )
            if r.status_code == 200 and r.content:
                payload = r.content
        except Exception:  # noqa: BLE001, S110 - a tile fetch on a worker
            # thread; any network failure just leaves payload empty below
            pass
        try:
            # Emit raw bytes — QPixmap is created in the main thread below.
            # Failures are reported too, as an empty payload: _on_tile_ready
            # clears the key from _pending before it tries to decode, which is
            # what makes a failed tile retryable. Without this it stays pending
            # for the life of the process, is never re-requested, and blocks
            # anything waiting for the tile queue to drain.
            self._sig.ready.emit(self._layer, self._z, self._tx, self._ty, payload)
        except RuntimeError:
            # The map widget was destroyed while this job sat in the queue,
            # i.e. the app is shutting down. Nothing left to deliver to.
            pass


# ── Map widget ────────────────────────────────────────────────────────────────


class MapWidget(QWidget):
    """
    Slippy map + road-network edge overlay.

    Public signals
    ──────────────
    edge_clicked(edge: dict, index: int)
        Emitted when the user clicks near a road edge.
    """

    edge_clicked = Signal(dict, int)

    def __init__(self, parent=None):
        super().__init__(parent)

        # ── Map state ──────────────────────────────────────────────────────
        self.zoom: int = 13
        self._cx: float = 0.0  # world-pixel x of viewport centre
        self._cy: float = 0.0  # world-pixel y of viewport centre

        # ── Edge data ──────────────────────────────────────────────────────
        self.edges: list[dict] = []
        self.highlighted_edge_id = None
        self.highlighted_node: tuple[float, float] | None = None  # (lon, lat)
        # Per edge: position on the colour scale in [0, 1], and occupancy
        # (density / jam density), which drives the line width.
        self._ramp_t = np.zeros(0, dtype=np.float32)
        self._occupancy = np.zeros(0, dtype=np.float32)
        self._show_all_roads = False

        # ── Geometry, in reference pixels (built once per network) ─────────
        self._polys: list[QPolygonF] = []
        # All points of all edges, flattened; edge i is [_offsets[i], _offsets[i+1])
        self._px = np.zeros(0)
        self._py = np.zeros(0)
        self._offsets = np.zeros(1, dtype=np.int64)
        # (minx, miny, maxx, maxy) per edge; NaN for edges with < 2 points,
        # which makes every comparison False and keeps them out of everything.
        self._bbox = np.zeros((0, 4))
        # Lowest zoom at which each edge is drawn (from its road class)
        self._min_zoom = np.zeros(0, dtype=np.int8)
        self._autostrada = np.zeros(0, dtype=bool)
        self._id_to_idx: dict = {}

        # Colour lookup table, from the one ramp the legend uses too
        self._lut = [QColor(*ramp_color(i / 255), _EDGE_ALPHA) for i in range(256)]

        # ── Road layer cache ───────────────────────────────────────────────
        self._layer: QPixmap | None = None
        # (zoom, device pixel ratio, x0, y0, w, h): what the layer covers, in
        # world pixels; None forces a redraw.
        self._layer_key: tuple | None = None

        # ── Tile cache ─────────────────────────────────────────────────────
        # Keyed by (layer, z, tx, ty), layer being the tile URL template, so
        # each style (and @2x) has its own tiles and a late tile of a style no
        # longer shown is kept, not drawn.
        self._raw: dict[tuple, QPixmap] = {}
        # {(layer, z, tx, ty): scaled placeholder pixmap} — avoids redoing
        # the crop/scale work on every repaint while a tile loads.
        self._placeholder_cache: dict[tuple, QPixmap] = {}
        self._pending: set[tuple] = set()
        self.basemap: str = next(iter(BASEMAPS))
        # An off-screen copy made by snapshot(): the image size, and image pixels
        # per map pixel (drawn like a screen with that scaling). None otherwise.
        self._snapshot_size: tuple[int, int] | None = None
        self._snapshot_scale: float | None = None
        self._snapshot_retina = False  # a snapshot using @2x tiles
        # Tiles come from this many zoom levels above self.zoom (a snapshot
        # drawn at scale s takes them about log2(s) levels up, to stay sharp).
        self._tile_dz = 0

        # ── Tile thread pool ───────────────────────────────────────────────
        self._sig = _TileSig()
        self._sig.ready.connect(self._on_tile_ready)
        self._pool = QThreadPool()
        self._pool.setMaxThreadCount(8)

        # ── Drag state ─────────────────────────────────────────────────────
        self._drag_start: QPoint | None = None
        self._drag_cx: float = 0.0
        self._drag_cy: float = 0.0

        self.setMouseTracking(True)
        self.setMinimumSize(400, 300)
        self.setFocusPolicy(Qt.StrongFocus)

    # ── Public API ────────────────────────────────────────────────────────────

    def set_center(self, lat: float, lon: float, zoom: int | None = None):
        """Pan (and optionally zoom) to the given coordinate."""
        if zoom is not None:
            self.zoom = max(0, min(19, zoom))
        self._cx, self._cy = lat_lon_to_world(lat, lon, self.zoom)
        self.update()
        self._request_tiles()

    def set_edges(self, edges: list[dict]):
        """
        Install a network: project its geometry once into reference pixels.
        Every edge starts at the bottom of the colour scale until
        set_edge_values is called.
        """
        self.edges = edges
        n = len(edges)
        counts = np.fromiter((len(e["geometry"]) for e in edges), np.int64, n)
        self._offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=self._offsets[1:])

        pts = np.array(
            [pt for e in edges for pt in e["geometry"]], dtype=np.float64
        ).reshape(-1, 2)
        # Vectorised lat_lon_to_world at _REF_ZOOM
        scale = float(256 << _REF_ZOOM)
        lon, lat = pts[:, 0], pts[:, 1]
        lr = np.radians(lat)
        self._px = (lon + 180.0) / 360.0 * scale
        self._py = (1.0 - np.log(np.tan(lr) + 1.0 / np.cos(lr)) / math.pi) / 2.0 * scale

        self._bbox = np.full((n, 4), np.nan)
        nonempty = np.flatnonzero(counts > 0)
        if nonempty.size:
            starts = self._offsets[nonempty]
            self._bbox[nonempty, 0] = np.minimum.reduceat(self._px, starts)
            self._bbox[nonempty, 1] = np.minimum.reduceat(self._py, starts)
            self._bbox[nonempty, 2] = np.maximum.reduceat(self._px, starts)
            self._bbox[nonempty, 3] = np.maximum.reduceat(self._py, starts)
        self._bbox[counts < 2] = np.nan

        xs, ys = self._px.tolist(), self._py.tolist()
        offsets = self._offsets.tolist()
        self._polys = [
            QPolygonF(
                [QPointF(xs[k], ys[k]) for k in range(offsets[i], offsets[i + 1])]
            )
            if counts[i] >= 2
            else QPolygonF()
            for i in range(n)
        ]

        classes = road_classes(edges)
        if n <= _LOD_MIN_EDGES:
            self._min_zoom = np.zeros(n, dtype=np.int8)
        else:
            self._min_zoom = np.array(_CLASS_MIN_ZOOM, dtype=np.int8)[classes]
            # Never open on an empty map: the most important class present is
            # drawn at every zoom, even if it is only local streets.
            self._min_zoom[classes == classes.min()] = 0
        self._autostrada = np.array(
            ["autostrada" in (e.get("name") or "").lower() for e in edges], dtype=bool
        )
        self._id_to_idx = {e["id"]: i for i, e in enumerate(edges)}
        self._ramp_t = np.zeros(n, dtype=np.float32)
        self._occupancy = np.zeros(n, dtype=np.float32)
        self._invalidate_layer()

    def set_edge_values(self, ramp_t, occupancy):
        """
        Per-edge position on the colour scale in [0, 1] (see
        database.edge_ramp_positions) and occupancy in [0, 1] (density / jam
        density), which drives line width. Anything not one value per edge
        counts as all zeros.
        """
        n = len(self.edges)
        t = np.asarray(ramp_t, dtype=np.float32)
        occ = np.asarray(occupancy, dtype=np.float32)
        self._ramp_t = t if t.shape == (n,) else np.zeros(n, dtype=np.float32)
        self._occupancy = occ if occ.shape == (n,) else np.zeros(n, dtype=np.float32)
        self._invalidate_layer()

    def set_show_all_roads(self, show: bool):
        """Draw every road at every zoom, instead of only the main ones zoomed out."""
        self._show_all_roads = show
        self._invalidate_layer()

    def set_basemap(self, key: str):
        """Switch to the BASEMAPS style *key*."""
        self.basemap = key
        self.update()
        self._request_tiles()

    def pending_tile_count(self) -> int:
        """Tiles still in flight for the current viewport."""
        return len(self._pending)

    def request_visible_tiles(self) -> None:
        """Fetch any visible tile that is not cached yet (used before recording)."""
        self._request_tiles()

    def missing_tile_count(self) -> int:
        """Visible tiles neither cached nor in flight: their download failed."""
        tx0, ty0, tx1, ty1 = self._visible_tile_range()
        z = self.zoom + self._tile_dz
        return sum(
            (layer, z, tx, ty) not in self._raw
            and (layer, z, tx, ty) not in self._pending
            for layer in self._layers()
            if layer is not None
            for tx in range(tx0, tx1 + 1)
            for ty in range(ty0, ty1 + 1)
        )

    def snapshot(self, width: int, height: int) -> MapWidget:
        """
        An off-screen copy of this map for a width × height image: the whole
        view, scaled to fill the image (lines, highlight and credit in
        proportion, tiles from a higher zoom so they stay sharp), plus more
        map on the sides where the image's shape differs from the view's.
        It shares this map's tile cache and fetches what it lacks on
        request_visible_tiles(); render_snapshot() draws the image.
        """
        s = min(width / max(1, self.width()), height / max(1, self.height()))
        shot = MapWidget()
        shot._snapshot_size = (width, height)
        shot._snapshot_scale = s
        dz = round(math.log2(s))
        # @2x tiles (CARTO) double the detail at the same zoom, so their names
        # keep their size on the map; a zoom level up has names half as big.
        # Use them for the first doubling, higher zooms beyond.
        retina = dz >= 1 and "{r}" in BASEMAPS[self.basemap]["base"]
        shot._snapshot_retina = retina
        shot._tile_dz = min(max(dz - retina, -self.zoom), 19 - self.zoom)
        shot._raw = self._raw
        shot.basemap = self.basemap
        shot.setMinimumSize(0, 0)
        # In map pixels; the 1e-6 keeps an exact fit from rounding up a pixel.
        shot.resize(math.ceil(width / s - 1e-6), math.ceil(height / s - 1e-6))
        if self.edges:
            shot.set_edges(self.edges)
            shot.set_edge_values(self._ramp_t, self._occupancy)
        shot.set_show_all_roads(self._show_all_roads)
        shot.zoom, shot._cx, shot._cy = self.zoom, self._cx, self._cy
        shot.highlighted_edge_id = self.highlighted_edge_id
        shot.highlighted_node = self.highlighted_node
        return shot

    def render_snapshot(self) -> QImage:
        """The image of a snapshot() copy, at the size it was made for."""
        w, h = self._snapshot_size
        img = QImage(w, h, QImage.Format_ARGB32)
        img.setDevicePixelRatio(self._snapshot_scale)
        self.render(img)
        img.setDevicePixelRatio(1.0)
        return img

    def release(self) -> None:
        """Drop queued tile downloads and the road layer (a snapshot done with)."""
        self._pool.clear()
        self._pending.clear()
        self._layer = None
        self._layer_key = None

    def fit_bounds(
        self,
        lat_min: float,
        lon_min: float,
        lat_max: float,
        lon_max: float,
        padding: int = 50,
    ):
        """Zoom/pan so the given bounding box fits the viewport."""
        clat = (lat_min + lat_max) / 2
        clon = (lon_min + lon_max) / 2
        for z in range(18, 0, -1):
            wx1, wy1 = lat_lon_to_world(lat_min, lon_min, z)
            wx2, wy2 = lat_lon_to_world(lat_max, lon_max, z)
            if (
                abs(wx2 - wx1) + 2 * padding < self.width()
                and abs(wy1 - wy2) + 2 * padding < self.height()
            ):
                self.zoom = z
                break
        self.set_center(clat, clon)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _w2s(self, wx: float, wy: float) -> tuple[float, float]:
        """World pixel → screen pixel."""
        return wx - self._cx + self.width() * 0.5, wy - self._cy + self.height() * 0.5

    def _s2w(self, sx: float, sy: float) -> tuple[float, float]:
        """Screen pixel → world pixel."""
        return sx + self._cx - self.width() * 0.5, sy + self._cy - self.height() * 0.5

    def _ref_scale(self) -> float:
        """Reference pixels → world pixels at the current zoom."""
        return 2.0 ** (self.zoom - _REF_ZOOM)

    def _shown(self) -> np.ndarray:
        """Edges drawn (and clickable) at the current zoom."""
        if self._show_all_roads:
            return np.ones(len(self.edges), dtype=bool)
        return self._min_zoom <= self.zoom

    def _in_box(self, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        """Shown edges whose bounding box meets a box given in reference pixels."""
        b = self._bbox
        return np.flatnonzero(
            (b[:, 2] >= x0)
            & (b[:, 0] <= x1)
            & (b[:, 3] >= y0)
            & (b[:, 1] <= y1)
            & self._shown()
        )

    def _base_width(self) -> float:
        return max(1.0, 3.0 + self.zoom - 13)

    def _visible_tile_range(self) -> tuple[int, int, int, int]:
        w, h = self.width(), self.height()
        left, top = self._cx - w * 0.5, self._cy - h * 0.5
        mt = (1 << (self.zoom + self._tile_dz)) - 1
        ts = 256 / 2.0**self._tile_dz  # tile size in map pixels
        tx0 = max(0, int(left / ts))
        ty0 = max(0, int(top / ts))
        tx1 = min(mt, int((left + w) / ts))
        ty1 = min(mt, int((top + h) / ts))
        return tx0, ty0, tx1, ty1

    def _dpr(self) -> float:
        """Device pixel ratio drawn for: the screen's, or a snapshot's scale."""
        return self._snapshot_scale or self.devicePixelRatioF()

    def _layers(self) -> tuple[str, str | None]:
        """URL templates of the current style's base and labels layers."""
        bm = BASEMAPS[self.basemap]
        if self._snapshot_scale is None:
            retina = self._dpr() > 1
        else:
            retina = self._snapshot_retina  # chosen by snapshot()
        r = "@2x" if retina else ""
        labels = bm["labels"]
        return (
            bm["base"].replace("{r}", r),
            labels.replace("{r}", r) if labels else None,
        )

    def _request_tiles(self):
        tx0, ty0, tx1, ty1 = self._visible_tile_range()
        z = self.zoom + self._tile_dz
        for layer in self._layers():
            if layer is None:
                continue
            for tx in range(tx0, tx1 + 1):
                for ty in range(ty0, ty1 + 1):
                    key = (layer, z, tx, ty)
                    if key not in self._raw and key not in self._pending:
                        self._pending.add(key)
                        self._pool.start(_TileJob(layer, z, tx, ty, self._sig))

    @Slot(str, int, int, int, bytes)
    def _on_tile_ready(self, layer: str, z: int, tx: int, ty: int, data: bytes):
        """
        Called in the main thread via a queued signal connection.
        QPixmap is created here — the only safe place.
        """
        key = (layer, z, tx, ty)
        self._pending.discard(key)
        pm = QPixmap()
        if pm.loadFromData(data):
            # An @2x tile is 512 px: drawn into the same 256 logical px.
            pm.setDevicePixelRatio(pm.width() / 256)
            self._raw[key] = pm
            # This tile may now serve as a source for placeholders at other
            # zoom levels (or be drawn directly itself); either way any
            # cached placeholder crops that predate it are stale. Tile loads
            # are infrequent relative to repaints, so this is cheap.
            self._placeholder_cache.clear()
            self.update()

    def _placeholder_tile(self, layer: str, tx: int, ty: int) -> QPixmap | None:
        """Return a scaled parent tile while the real one loads (cached)."""
        z = self.zoom + self._tile_dz
        cache_key = (layer, z, tx, ty)
        cached = self._placeholder_cache.get(cache_key)
        if cached is not None:
            return cached

        for dz in range(1, 5):
            pz = z - dz
            if pz < 0:
                break
            ptx, pty = tx >> dz, ty >> dz
            src = self._raw.get((layer, pz, ptx, pty))
            if src is None:
                continue
            size = src.width()  # in device pixels: 512 for an @2x tile
            portion = size >> dz
            ox = (tx % (1 << dz)) * portion
            oy = (ty % (1 << dz)) * portion
            cropped = src.copy(ox, oy, portion, portion)
            result = cropped.scaled(
                size, size, Qt.IgnoreAspectRatio, Qt.FastTransformation
            )
            result.setDevicePixelRatio(src.devicePixelRatio())
            self._placeholder_cache[cache_key] = result
            return result
        return None

    # ── Painting ──────────────────────────────────────────────────────────────

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        bm = BASEMAPS[self.basemap]
        p.fillRect(self.rect(), QColor(*bm["bg"]))
        base, labels = self._layers()

        self._draw_tiles(p, base, placeholders=True)

        if self.edges:
            self._draw_road_layer(p)
        # Names go above the roads so congestion does not hide them. No
        # placeholders: scaled-up text looks wrong; labels just appear.
        if labels:
            self._draw_tiles(p, labels, placeholders=False)
        if self.edges:
            self._draw_edge_highlight(p)

        if self.highlighted_node:
            self._draw_node_highlight(p)

        self._draw_credit(p, bm["credit"], dark=sum(bm["bg"]) < 384)
        p.end()

    def _draw_tiles(self, p: QPainter, layer: str, placeholders: bool):
        left = self._cx - self.width() * 0.5
        top = self._cy - self.height() * 0.5
        tx0, ty0, tx1, ty1 = self._visible_tile_range()
        z = self.zoom + self._tile_dz
        ts = 256 / 2.0**self._tile_dz  # tile size in map pixels
        if self._tile_dz:
            p.save()
            # Smooth scaling; no antialiasing, which would leave seams.
            p.setRenderHint(QPainter.Antialiasing, False)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                pm = self._raw.get((layer, z, tx, ty))
                if pm is None and placeholders:
                    pm = self._placeholder_tile(layer, tx, ty)
                if not pm:
                    continue
                if self._tile_dz:
                    target = QRectF(tx * ts - left, ty * ts - top, ts, ts)
                    p.drawPixmap(target, pm, QRectF(pm.rect()))
                else:
                    p.drawPixmap(int(tx * 256 - left), int(ty * 256 - top), pm)
        if self._tile_dz:
            p.restore()

    def _draw_credit(self, p: QPainter, text: str, dark: bool):
        """The tile provider's required attribution, bottom-right."""
        p.save()
        font = p.font()
        font.setPointSizeF(7.5)
        p.setFont(font)
        fm = p.fontMetrics()
        w, h = fm.horizontalAdvance(text) + 10, fm.height() + 2
        rect = QRectF(self.width() - w, self.height() - h, w, h)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 140) if dark else QColor(255, 255, 255, 180))
        p.drawRect(rect)
        p.setPen(QColor(210, 210, 210) if dark else QColor(60, 60, 60))
        p.drawText(rect, Qt.AlignCenter, text)
        p.restore()

    def _invalidate_layer(self):
        self._layer_key = None
        self.update()

    def _draw_road_layer(self, p: QPainter):
        """Blit the road layer, redrawing it first if it no longer covers the view."""
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        left, top = self._cx - w * 0.5, self._cy - h * 0.5
        dpr = self._dpr()
        key = self._layer_key
        covered = (
            key is not None
            and key[0] == self.zoom
            and key[1] == dpr
            and key[2] <= left + 0.5
            and key[3] <= top + 0.5
            and key[2] + key[4] >= left + w - 0.5
            and key[3] + key[5] >= top + h - 0.5
        )
        if not covered:
            margin = _DRAG_MARGIN if self._drag_start is not None else 0
            lw, lh = w + 2 * margin, h + 2 * margin
            x0, y0 = left - margin, top - margin
            layer = QPixmap(round(lw * dpr), round(lh * dpr))
            layer.setDevicePixelRatio(dpr)
            layer.fill(Qt.transparent)
            lp = QPainter(layer)
            lp.setRenderHint(QPainter.Antialiasing)
            self._draw_roads(lp, x0, y0, lw, lh)
            lp.end()
            self._layer = layer
            self._layer_key = (self.zoom, dpr, x0, y0, lw, lh)
            key = self._layer_key
        p.drawPixmap(QPointF(key[2] - left, key[3] - top), self._layer)

    def _draw_roads(self, p: QPainter, x0: float, y0: float, w: float, h: float):
        """
        Draw the shown edges meeting the world-pixel rect (x0, y0, w, h) onto
        *p*, whose origin is that rect's top-left corner.
        """
        f = self._ref_scale()
        pad = 4.0 * self._base_width()  # widest stroke, so none is cut off
        vis = self._in_box(
            (x0 - pad) / f, (y0 - pad) / f, (x0 + w + pad) / f, (y0 + h + pad) / f
        )
        if vis.size == 0:
            return

        # Widths scale with occupancy, so a full edge is wide whatever its size.
        occ = np.minimum(self._occupancy[vis], 2.0)
        widths = np.maximum(1.0, self._base_width() * (0.5 + occ))
        width_q = np.round(widths * 4.0).astype(np.int64)  # quarter pixels
        colour = np.clip((self._ramp_t[vis] * 255.0 + 0.5).astype(np.int64), 0, 255)
        # Quiet roads first, so the loaded ones end up on top of them; sorted,
        # the pen only has to change when the colour or width does.
        pen_key = colour * 4096 + width_q
        order = np.argsort(pen_key, kind="stable")

        p.translate(-x0, -y0)
        p.scale(f, f)
        pen = QPen()
        if self.zoom >= 15:
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
        else:
            # Below zoom 15 lines are a few pixels wide and round ends do not
            # show, but they make the strokes 30-50% slower to draw. Square,
            # not flat: flat ends leave notches where short edges meet.
            pen.setCapStyle(Qt.SquareCap)
            pen.setJoinStyle(Qt.BevelJoin)

        polys, lut, autostrada = self._polys, self._lut, self._autostrada
        last = -1
        for i, k, c, q in zip(
            vis[order].tolist(),
            pen_key[order].tolist(),
            colour[order].tolist(),
            width_q[order].tolist(),
        ):
            if k != last:
                pen.setColor(lut[c])
                pen.setWidthF(q / 4.0 / f)  # the painter scales by f
                p.setPen(pen)
                last = k
            p.drawPolyline(polys[i])

            # Autostrada dashed overlay
            if autostrada[i]:
                dash = QPen(pen)
                dash.setStyle(Qt.CustomDashLine)
                dash.setDashPattern([3.0, 3.0])
                dash.setCapStyle(Qt.RoundCap)
                p.setPen(dash)
                p.drawPolyline(polys[i])
                p.setPen(pen)

    def _draw_edge_highlight(self, p: QPainter):
        """The selected edge, white and wider, over the road layer."""
        i = self._id_to_idx.get(self.highlighted_edge_id)
        if i is None or self._polys[i].isEmpty():
            return
        f = self._ref_scale()
        occ = min(float(self._occupancy[i]), 2.0)
        width = max(1.0, self._base_width() * (0.5 + occ)) * 1.5
        pen = QPen(QColor(255, 255, 255, 230), width / f)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.save()
        p.translate(-self._cx + self.width() * 0.5, -self._cy + self.height() * 0.5)
        p.scale(f, f)
        p.setPen(pen)
        p.drawPolyline(self._polys[i])
        p.restore()

    def _draw_node_highlight(self, p: QPainter):
        lon, lat = self.highlighted_node  # type: ignore[misc]
        wx, wy = lat_lon_to_world(lat, lon, self.zoom)
        sx, sy = self._w2s(wx, wy)
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.setBrush(QColor(255, 255, 255, 180))
        p.drawEllipse(QPointF(sx, sy), 10, 10)

    # ── Mouse / wheel ─────────────────────────────────────────────────────────

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag_start = e.position().toPoint()
            self._drag_cx = self._cx
            self._drag_cy = self._cy
            self.setCursor(QCursor(Qt.ClosedHandCursor))

    def mouseMoveEvent(self, e):
        if self._drag_start is not None:
            d = e.position().toPoint() - self._drag_start
            self._cx = self._drag_cx - d.x()
            self._cy = self._drag_cy - d.y()
            self.update()
        else:
            near = self._is_near_edge(e.position().x(), e.position().y())
            self.setCursor(QCursor(Qt.PointingHandCursor if near else Qt.ArrowCursor))

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._drag_start is not None:
            dist = (e.position().toPoint() - self._drag_start).manhattanLength()
            self._drag_start = None
            self.setCursor(QCursor(Qt.ArrowCursor))
            if dist < 5:
                self._handle_click(e.position().x(), e.position().y())
            else:
                self._request_tiles()

    def wheelEvent(self, e):
        dy = e.angleDelta().y()
        if dy == 0:
            return
        new_z = min(19, self.zoom + 1) if dy > 0 else max(0, self.zoom - 1)
        if new_z == self.zoom:
            return

        # Keep the world point under the cursor stationary
        mx, my = e.position().x(), e.position().y()
        bwx, bwy = self._s2w(mx, my)
        scale = 2 ** (new_z - self.zoom)

        self.zoom = new_z
        # new_center = scaled_mouse_world − mouse_screen_offset
        self._cx = bwx * scale - mx + self.width() * 0.5
        self._cy = bwy * scale - my + self.height() * 0.5

        self._placeholder_cache.clear()
        self.update()
        self._request_tiles()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._request_tiles()

    def showEvent(self, e):
        super().showEvent(e)
        self._request_tiles()

    # ── Hit testing ───────────────────────────────────────────────────────────

    def _nearest_edge(self, sx: float, sy: float, thr: float) -> int | None:
        """
        Index of the shown edge closest to screen point (sx, sy), if it is
        within *thr* screen pixels.
        """
        if not self.edges:
            return None
        f = self._ref_scale()
        wx, wy = self._s2w(sx, sy)
        rx, ry, rt = wx / f, wy / f, thr / f
        px, py, off = self._px, self._py, self._offsets
        best_d, best_i = math.inf, None
        for i in self._in_box(rx - rt, ry - rt, rx + rt, ry + rt).tolist():
            a, b = off[i], off[i + 1]
            ax, ay = px[a : b - 1], py[a : b - 1]
            dx, dy = px[a + 1 : b] - ax, py[a + 1 : b] - ay
            lsq = dx * dx + dy * dy
            # Projection of the point on each segment, clamped to it; a
            # zero-length segment has a zero numerator too, so t is 0.
            t = np.clip(
                ((rx - ax) * dx + (ry - ay) * dy) / np.where(lsq > 0, lsq, 1.0), 0, 1
            )
            d = float(np.hypot(rx - ax - t * dx, ry - ay - t * dy).min())
            if d < best_d:
                best_d, best_i = d, i
        if best_i is not None and best_d * f < thr:
            return best_i
        return None

    def _is_near_edge(self, sx: float, sy: float, thr: float = 8.0) -> bool:
        return self._nearest_edge(sx, sy, thr) is not None

    def _handle_click(self, sx: float, sy: float, thr: float = 10.0):
        i = self._nearest_edge(sx, sy, thr)
        if i is not None:
            self.highlighted_edge_id = self.edges[i]["id"]
            self.edge_clicked.emit(self.edges[i], i)
            self.update()
