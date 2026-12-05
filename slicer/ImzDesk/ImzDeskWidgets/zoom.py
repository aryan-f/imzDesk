"""Deep zoom of the optical image in the yellow view.

The optical image is loaded from an overview level. When the yellow view is
zoomed in past what that level shows, the visible part is read tile by tile
from a finer pyramid level in the background and shown as a "detail" volume
over the overview. The detail volume observes the same registration transform
as the overview, so landmarks, linked views and the cursor read-out are
unaffected. Tiles are kept in a small least-recently-used cache.
"""

from __future__ import annotations

import logging
from collections import OrderedDict

import numpy as np
import qt
import vtk

import slicer

log = logging.getLogger(__name__)

VIEW = "Yellow"
CACHE_BYTES = 384 * 2**20


class DeepZoom:
    """Streams full-resolution tiles of the optical image into the yellow view."""

    def __init__(self, optical_view) -> None:
        self.view = optical_view
        self.node = None
        self.plan = None
        self.shown_plan = None
        self.tiles: OrderedDict = OrderedDict()
        self.cache_bytes = 0
        self.pending: dict = {}
        self.enabled = True
        self._monitor = None
        self._slice_node = None
        self._observer = None
        self._timer = qt.QTimer()
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.connect("timeout()", self.update)

    @property
    def monitor(self):
        if self._monitor is None:
            from .common import JobMonitor

            self._monitor = JobMonitor(3)
        return self._monitor

    # -- lifecycle -------------------------------------------------------------------------
    def start(self) -> None:
        """Watch the yellow view (after the overview was loaded)."""
        self._unobserve()
        node = slicer.mrmlScene.GetSingletonNode(VIEW, "vtkMRMLSliceNode")
        if node is None:
            return
        self._slice_node = node
        self._observer = node.AddObserver(vtk.vtkCommand.ModifiedEvent, self._on_modified)
        self.schedule()

    def clear(self) -> None:
        """Forget the image: stop reading, drop tiles and the detail volume."""
        self._timer.stop()
        self._unobserve()
        for job in self.pending.values():
            job.cancel()
        self.pending.clear()
        self.tiles.clear()
        self.cache_bytes = 0
        self.plan = self.shown_plan = None
        if self.node is not None and slicer.mrmlScene.IsNodePresent(self.node):
            slicer.mrmlScene.RemoveNode(self.node)
        self.node = None

    def forget(self) -> None:
        """Drop references after a scene close."""
        self._timer.stop()
        self._observer = self._slice_node = None
        self.pending.clear()
        self.tiles.clear()
        self.cache_bytes = 0
        self.plan = self.shown_plan = None
        self.node = None

    def _unobserve(self) -> None:
        if self._slice_node is not None and self._observer is not None:
            self._slice_node.RemoveObserver(self._observer)
        self._slice_node = self._observer = None

    def _on_modified(self, caller=None, event=None) -> None:
        self.schedule()

    def schedule(self) -> None:
        """Update after the view has settled for a moment."""
        self._timer.start()

    # -- planning --------------------------------------------------------------------------
    def _composite(self):
        lm = slicer.app.layoutManager()
        widget = lm.sliceWidget(VIEW) if lm is not None else None
        return widget.sliceLogic().GetSliceCompositeNode() if widget is not None else None

    def _showing_optical(self) -> bool:
        comp = self._composite()
        opt = self.view.registered
        if comp is None or opt is None:
            return False
        lm = slicer.app.layoutManager()
        widget = lm.sliceWidget(VIEW)
        return comp.GetBackgroundVolumeID() == opt.GetID() and widget.isVisible()

    def viewport(self):
        """Visible level-0 region ``(y0, x0, y1, x1)`` and level-0 pixels per screen pixel."""
        from ImzDeskLib.geometry import ras_to_yx

        node = self._slice_node
        if node is None or self.view.transform_node is None:
            return None
        w, h, _d = node.GetDimensions()
        if w < 2 or h < 2:
            return None
        xy_to_ras = slicer.util.arrayFromVTKMatrix(node.GetXYToRAS())
        to_world = slicer.util.arrayFromTransformMatrix(self.view.transform_node)
        m = np.linalg.solve(to_world, xy_to_ras)
        corners = np.array([[0, 0, 0, 1], [w, 0, 0, 1], [0, h, 0, 1], [w, h, 0, 1]], float)
        local = (m @ corners.T).T[:, :3]
        yx = ras_to_yx(self.view.level0_spacing, local)
        scale = min(
            np.hypot(*(yx[1] - yx[0])) / w,
            np.hypot(*(yx[2] - yx[0])) / h,
        )
        y0, x0 = yx.min(axis=0) + 0.5
        y1, x1 = yx.max(axis=0) + 0.5
        return (float(y0), float(x0), float(y1), float(x1)), float(scale)

    def update(self) -> None:
        """Plan the tiles the view needs; read missing ones or show the mosaic."""
        from ImzDeskLib.deepzoom import plan_tiles

        if not self.enabled or not self.view.loaded or self.view.downsample is None:
            return
        if not self._showing_optical():
            self._set_shown(False)
            return
        vp = self.viewport()
        if vp is None:
            return
        bounds, scale = vp
        optical = self.view.logic.image.optical
        plan = plan_tiles(bounds, scale, optical.level_shapes, max(self.view.downsample))
        self.plan = plan
        if plan is None:
            self._set_shown(False)
            return
        if plan == self.shown_plan:
            self._set_shown(True)
            return
        wanted = set(plan.tiles)
        for key, job in list(self.pending.items()):
            if key not in wanted:
                job.cancel()
                del self.pending[key]
        missing = [k for k in plan.tiles if k not in self.tiles and k not in self.pending]
        cy, cx = (plan.ty0 + plan.ty1) / 2, (plan.tx0 + plan.tx1) / 2
        missing.sort(key=lambda k: (k[1] + 0.5 - cy) ** 2 + (k[2] + 0.5 - cx) ** 2)
        for key in missing:
            self._read(key)
        if not missing and not any(k in self.pending for k in wanted):
            self._show(plan)

    def _read(self, key) -> None:
        from ImzDeskLib.deepzoom import tile_box

        optical = self.view.logic.image.optical
        level, ty, tx = key
        y, x, h, w = tile_box(optical.level_shapes[level], ty, tx)

        def work(job):
            job.report()
            return np.ascontiguousarray(optical.read_region(y, x, h, w, level=level))

        def done(job) -> None:
            if self.pending.get(key) is not job:
                return
            del self.pending[key]
            try:
                pixels = job.result()
            except Exception:
                if not job.cancelled:
                    log.exception("could not read optical tile %s", key)
                return
            self._store(key, pixels)
            plan = self.plan
            if plan is not None and all(k in self.tiles for k in plan.tiles):
                self._show(plan)

        self.pending[key] = self.monitor.submit("optical tile", work, done)

    def _store(self, key, pixels) -> None:
        self.tiles[key] = pixels
        self.tiles.move_to_end(key)
        self.cache_bytes += pixels.nbytes
        keep = set(self.plan.tiles) if self.plan is not None else set()
        for old in list(self.tiles):
            if self.cache_bytes <= CACHE_BYTES:
                break
            if old not in keep:
                self.cache_bytes -= self.tiles.pop(old).nbytes

    # -- display ---------------------------------------------------------------------------
    def _show(self, plan) -> None:
        from ImzDeskLib.deepzoom import assemble, level_downsample, mosaic_geometry

        optical = self.view.logic.image.optical
        for key in plan.tiles:
            self.tiles.move_to_end(key)
        mosaic = assemble(plan, self.tiles, optical.level_shapes[plan.level])
        downsample = level_downsample(optical.level_shapes[0], optical.level_shapes[plan.level])
        spacing, origin = mosaic_geometry(self.view.level0_spacing, downsample, plan)
        scene = slicer.mrmlScene
        if self.node is None or not scene.IsNodePresent(self.node):
            self.node = scene.AddNewNodeByClass("vtkMRMLVectorVolumeNode", "optical detail")
            self.node.SetHideFromEditors(True)
            self.node.SetSelectable(False)
        slicer.util.updateVolumeFromArray(self.node, mosaic[np.newaxis])
        self.view.logic.place_volume(self.node, spacing, origin)
        if self.node.GetDisplayNode() is None:
            self.node.CreateDefaultDisplayNodes()
        self.node.GetDisplayNode().SetInterpolate(True)
        self.node.SetAndObserveTransformNodeID(self.view.transform_node.GetID())
        self.shown_plan = plan
        self._set_shown(True)

    def _set_shown(self, on: bool) -> None:
        comp = self._composite()
        if comp is None:
            return
        node_id = self.node.GetID() if on and self.node is not None else None
        if comp.GetForegroundVolumeID() != node_id:
            comp.SetForegroundVolumeID(node_id)
        if on:
            comp.SetForegroundOpacity(1.0)

    @property
    def active(self) -> bool:
        """Whether detail tiles are shown in the yellow view."""
        comp = self._composite()
        return (
            comp is not None
            and self.node is not None
            and comp.GetForegroundVolumeID() == self.node.GetID()
        )
