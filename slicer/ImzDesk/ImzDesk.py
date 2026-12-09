"""imzDesk: inspect, register, annotate and model mass spectrometry images in 3D Slicer."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import qt
import vtk
from slicer.i18n import tr as _
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)
from slicer.util import VTKObservationMixin

import slicer

log = logging.getLogger(__name__)

# Slicer logs Python at DEBUG level. numba (used by UMAP) then sends tens of
# thousands of debug messages per fit from a worker thread into the error log,
# which slows Slicer down and coincided with a crash; HTTP and file-lock
# libraries are chatty while models download.
for _name in ("numba", "httpx2", "httpcore2", "httpx", "httpcore", "urllib3", "filelock"):
    logging.getLogger(_name).setLevel(logging.WARNING)

SEGMENT_PREFIX = "imzDesk_"
BACKGROUND_SEGMENT = f"{SEGMENT_PREFIX}0"
WAND_BIN_WIDTH = 1.0
MODULE_DIR = Path(__file__).resolve().parent


def _requirements(module_dir: Path):
    import slicer.packaging

    return slicer.packaging.load_requirements(module_dir / "Resources" / "requirements.txt")


def dependencies_satisfied(module_dir: Path) -> bool:
    """Whether every Python package the module needs is installed."""
    import slicer.packaging

    return slicer.packaging.pip_check(_requirements(module_dir))


def install_dependencies(module_dir: Path) -> None:
    """Install the missing Python packages (the caller already asked the user)."""
    import slicer.packaging

    slicer.packaging.pip_ensure(
        _requirements(module_dir), prompt_install=False, requester="imzDesk"
    )


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    """``"#rrggbb"`` → floats in [0, 1]."""
    c = color.lstrip("#")
    return tuple(int(c[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def rgb_to_hex(rgb) -> str:
    """Floats in [0, 1] → ``"#RRGGBB"``."""
    return "#" + "".join(f"{round(max(0.0, min(1.0, v)) * 255):02X}" for v in rgb[:3])


EFFECTS = {"Magic wand": "MagicWand.py", "Selection": "Selection.py"}


def register_effects() -> None:
    """Add the magic wand and the marquee/lasso effect to the Segment Editor (once per session)."""
    try:
        import qSlicerSegmentationsEditorEffectsPythonQt as effects
    except ImportError:
        return
    factory = slicer.qSlicerSegmentEditorEffectFactory.instance()
    registered = {e.name for e in factory.registeredEffects()}
    for name, script in EFFECTS.items():
        if name in registered:
            continue
        instance = effects.qSlicerSegmentEditorScriptedEffect(None)
        instance.setPythonSource(str(MODULE_DIR / "ImzDeskEffects" / script).replace("\\", "/"))
        instance.self().register()


#
# Module
#


class ImzDesk(ScriptedLoadableModule):
    """Module definition shown in Slicer's module list."""

    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = _("imzDesk")
        self.parent.categories = [_("Mass Spectrometry")]
        self.parent.dependencies = ["Segmentations", "SegmentEditor", "Markups", "Plots"]
        self.parent.contributors = ["Aryan Farahmand (Med-i Lab, Queen's University)"]
        self.parent.helpText = _(
            "Browse a workspace of imzML mass spectrometry images, view them as TIC, "
            "ion or false-RGB images, register optical images, paint semantic "
            "segmentation labels and evaluate PCA-LDA or foundation-model classifiers. Everything is "
            "stored in <code>.imzDesk</code> folders next to the images and can be "
            'read in Python with the <a href="https://pypi.org/project/imzdesk/">imzdesk</a> package.'
        )
        self.parent.acknowledgementText = _(
            "Developed at the Med-i Lab / Perk Lab, Queen's University."
        )
        slicer.app.connect("startupCompleted()", register_effects)


#
# Widget
#

IMAGE_PAGES = ["display", "probing", "labels", "optical", "metadata"]
PAINT_TOOLS = ("marquee", "lasso", "wand", "brush", "eraser")
DOCS_URL = "https://aryan-f.github.io/imzDesk/workbench/"
SHORTCUTS = [
    (
        _("Tools"),
        [
            ("V", _("Navigate: drag to pan, scroll to zoom")),
            ("P", _("Probe: click a pixel or paint a region; Shift adds a probe, Ctrl grows one")),
            ("C", _("Crop")),
            ("M / Shift+M", _("Marquee / next marquee (rectangular, elliptical)")),
            ("L / Shift+L", _("Lasso / next lasso (freehand, polygonal, magnetic)")),
            ("W", _("Magic wand")),
            ("B", _("Brush")),
            ("E", _("Eraser")),
            ("K", _("Landmarks")),
            ("Esc", _("Drop the shape being drawn / back to Navigate / cancel the crop")),
            ("Enter", _("Close the lasso / apply the crop")),
            ("Backspace", _("Remove the lasso's last corner or point")),
        ],
    ),
    (
        _("Images"),
        [
            ("← / →", _("Previous / next image")),
            ("Right-drag", _("Pan, whatever the tool")),
            ("F", _("Fit the image to the view")),
            ("S", _("Spectrum plot")),
            ("Click on the plot", _("Ion image at that m/z")),
            ("Ctrl+O", _("Open a workspace")),
        ],
    ),
    (
        _("Labels"),
        [
            ("1 – 9", _("Pick a class")),
            ("Alt+↑ / Alt+↓", _("Move the selected class up / down")),
            ("[ / ]", _("Smaller / larger brush")),
            ("Ctrl+Z / Ctrl+Shift+Z", _("Undo / redo")),
        ],
    ),
    (
        _("Workbench"),
        [
            ("Ctrl+1 / Ctrl+2", _("Images / Modeling")),
            ("Ctrl+B", _("Show or hide the image list")),
            ("Ctrl+Alt+B", _("Show or hide the side panel")),
            ("Ctrl+S", _("Save now (everything is saved automatically)")),
        ],
    ),
]


class ImzDeskWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """The workbench: owns the panels and connects them to the logic.

    While the module is open, :class:`ImzDeskWidgets.shell.Shell` replaces
    Slicer's interface with imzDesk's tool bar, image browser (left) and
    inspector (right, the module panel).
    """

    def __init__(self, parent=None) -> None:
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic: ImzDeskLogic | None = None
        self.entries = []
        self.monitor = None
        self.shell = None
        self.browser = None
        self.inspector = None
        self.display_page = self.labels_page = self.optical_page = None
        self.probing_page = self.probe_brush = None
        self.spectrum_header = None
        self.metadata_page = self.setup_page = self.dashboard = None
        self.interaction = None
        self.mode = "images"
        self.tool = "navigate"
        self.layout_mode = "split"
        self.spectrum_visible = False
        self.linked = True
        self.opacity = 0.5
        self.colormap = "Inferno"
        self.clip = (1.0, 99.0)
        self._generation = 0
        self._jobs: dict[str, object] = {}
        self._segmentation = None
        self._modeling_dirty = True
        self._label_timer = None
        self._locked_before = None  # label raster after the last edit, while classes are locked
        self._enforcing_locks = False
        self._reverting = False

    @property
    def module_dir(self) -> Path:
        return Path(os.path.dirname(slicer.modules.imzdesk.path))

    # -- setup ---------------------------------------------------------------------------
    def setup(self) -> None:
        ScriptedLoadableModuleWidget.setup(self)
        reload_box = getattr(self, "reloadCollapsibleButton", None)
        if reload_box is not None:
            reload_box.collapsed = True
            reload_box.visible = False
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)
        if dependencies_satisfied(self.module_dir):
            self._build()
        else:
            self._build_installer()

    def _build_installer(self) -> None:
        box = qt.QWidget()
        lay = qt.QVBoxLayout(box)
        lay.setContentsMargins(16, 16, 16, 16)
        title = qt.QLabel(_("One more step"))
        f = qt.QFont(title.font)
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.3)
        title.setFont(f)
        lay.addWidget(title)
        reqs = ", ".join(str(r) for r in _requirements(self.module_dir))
        text = qt.QLabel(
            _(
                "imzDesk needs a few Python packages that are not installed in Slicer yet "
                "({reqs}). They will be downloaded from PyPI into Slicer's own Python "
                "environment."
            ).format(reqs=reqs)
        )
        text.wordWrap = True
        lay.addWidget(text)
        button = qt.QPushButton(_("Install and continue"))
        lay.addWidget(button)
        lay.addStretch(1)
        self.layout.addWidget(box)

        def install():
            with slicer.util.tryWithErrorDisplay(
                _("Installing the packages failed."), waitCursor=True
            ):
                install_dependencies(self.module_dir)
                box.deleteLater()
                self._build()
                if slicer.util.selectedModule() == "ImzDesk":
                    self.enter()

        button.connect("clicked()", install)

    def _build(self) -> None:
        from ImzDeskWidgets.browser import ImageBrowser
        from ImzDeskWidgets.common import JobMonitor, setting
        from ImzDeskWidgets.display import COLORMAPS, DisplayPage
        from ImzDeskWidgets.inspector import Inspector
        from ImzDeskWidgets.labels import LabelsPage
        from ImzDeskWidgets.metadata import MetadataPage
        from ImzDeskWidgets.modeling import Dashboard, ModelingSetupPage
        from ImzDeskWidgets.optical import OpticalPage
        from ImzDeskWidgets.probing import ProbeBrush, ProbingPage
        from ImzDeskWidgets.shell import Shell
        from ImzDeskWidgets.style import stylesheet
        from ImzDeskWidgets.viewer import ViewInteraction

        register_effects()
        self.logic = ImzDeskLogic()
        self.monitor = JobMonitor(2)
        self.logic.run_modal = self.monitor.run_modal

        self.colormap = setting("Colormap", "Inferno")
        if self.colormap not in COLORMAPS:
            self.colormap = "Inferno"
        self.layout_mode = setting("LayoutMode", "split")
        if self.layout_mode not in ("msi", "split", "overlay"):
            self.layout_mode = "split"
        self.spectrum_visible = setting("SpectrumVisible", "false") in (True, "true")
        from ImzDeskWidgets.shell import TOOL_VARIANTS

        self.tool_variants = {}
        for tool, variants in TOOL_VARIANTS.items():
            keys = [v[0] for v in variants]
            chosen = setting(f"{tool.capitalize()}Shape", keys[0])
            self.tool_variants[tool] = chosen if chosen in keys else keys[0]
        self.linked = setting("Linked", "true") in (True, "true")
        try:
            self.opacity = min(1.0, max(0.0, float(setting("Opacity", 0.5))))
        except (TypeError, ValueError):
            self.opacity = 0.5

        css = stylesheet()
        self.browser = ImageBrowser(self)
        self.browser.styleSheet = css
        self.inspector = Inspector()
        self.inspector.styleSheet = css
        self.probe_brush = ProbeBrush(self)
        self.display_page = self.inspector.add(DisplayPage(self))
        # in the order of the work: render and probe the image, register the optical
        # image, annotate
        self.probing_page = self.inspector.add(ProbingPage(self))
        self.optical_page = self.inspector.add(OpticalPage(self))
        self.labels_page = self.inspector.add(LabelsPage(self))
        self.metadata_page = self.inspector.add(MetadataPage(self))
        self.setup_page = self.inspector.add(ModelingSetupPage(self))
        self.inspector.set_visible_pages(IMAGE_PAGES)
        self.inspector.on_page = self._update_landmark_visibility
        self.layout.addWidget(self.inspector, 1)
        self.dashboard = Dashboard(self)
        self.dashboard.styleSheet = css
        from ImzDeskWidgets.spectrum import NORMALIZATION_LABELS, SpectrumHeader

        self.spectrum_header = SpectrumHeader(self)
        self.spectrum_header.styleSheet = css
        norm = setting("SpectrumNormalization", "")
        spectrum = self.logic.spectrum
        spectrum.normalization = norm if norm in NORMALIZATION_LABELS else None
        spectrum.header = self.spectrum_header
        spectrum.on_pick = self.show_ion_at
        spectrum.on_change = self._sync_spectrum_controls
        spectrum.submit = self._submit
        spectrum.regions_visible = setting("ProbesVisible", "true") in (True, "true")
        self.display_page.fill_colormaps()
        self.display_page.set_colormap(self.colormap)
        self.optical_page.opacity.value = self.opacity
        self.optical_page.link_check.checked = self.linked

        self.interaction = ViewInteraction(self._on_click, self._on_cursor, self._on_view_resized)
        self.shell = Shell(self)
        self.shell.build()
        self.monitor.listeners.append(self._on_jobs)

        self._label_timer = qt.QTimer()
        self._label_timer.setSingleShot(True)
        self._label_timer.setInterval(1000)
        self._label_timer.connect("timeout()", self._save_labels)

        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self._on_scene_close)
        self.update_pages()
        self.sync()

        last = setting("Workspace", "")
        if last and os.path.isdir(last):
            self.open_workspace(last)

    def cleanup(self) -> None:
        self.removeObservers()
        if self.monitor is not None:
            self.monitor.shutdown()
        if self.shell is not None:
            self.shell.exit()
        if self.interaction is not None:
            self.interaction.restore()
        if self.probe_brush is not None:
            self.probe_brush.uninstall()

    def enter(self) -> None:
        if self.shell is None:
            return
        self.shell.enter()
        self.labels_page.ensure_editor_node()
        self.refresh_views(fit=True)
        self.sync()

    def exit(self) -> None:
        if self.shell is None:
            return
        self.flush_saves()
        self.set_tool("navigate")
        self.interaction.restore()
        self.probe_brush.uninstall()
        self.shell.exit()

    def leave(self) -> None:
        """Show Slicer's own interface (the Data module)."""
        slicer.util.selectModule("Data")

    def _on_scene_close(self, caller=None, event=None) -> None:
        self._unobserve_segmentation()
        if self.logic is not None:
            self.logic.forget_nodes()
        self.tool = "navigate"
        self.update_pages()
        self.sync()

    # -- workspace -------------------------------------------------------------------------
    def recent_workspaces(self) -> list[str]:
        from ImzDeskWidgets.common import json_setting

        return [p for p in json_setting("RecentWorkspaces", []) if isinstance(p, str)]

    def choose_workspace(self) -> None:
        start = str(self.logic.workspace.root) if self.logic.workspace else os.path.expanduser("~")
        path = qt.QFileDialog.getExistingDirectory(
            slicer.util.mainWindow(), _("Open a workspace folder"), start
        )
        if path:
            self.open_workspace(path)

    def open_workspace(self, path: str) -> None:
        from ImzDeskWidgets.common import set_json_setting, set_setting

        if not os.path.isdir(path):
            slicer.util.errorDisplay(_("{path} is not a folder.").format(path=path))
            return
        self.flush_saves()
        self.close_image()
        with slicer.util.tryWithErrorDisplay(_("Could not open the workspace."), waitCursor=True):
            self.logic.open_workspace(path)
            set_setting("Workspace", path)
            recent = [path] + [p for p in self.recent_workspaces() if p != path]
            set_json_setting("RecentWorkspaces", recent[:8])
        self.refresh_workspace()

    def refresh_workspace(self) -> None:
        ws = self.logic.workspace
        if ws is None:
            self.entries = []
            self.browser.set_entries(None, [])
            return
        with slicer.util.WaitCursor():
            self.entries = ws.scan()
        self.browser.set_entries(ws.root, self.entries)
        self._modeling_dirty = True
        if self.mode == "modeling":
            self._refresh_modeling()
        mw = slicer.util.mainWindow()
        if mw is not None and self.shell is not None and self.shell.active:
            mw.windowTitle = f"imzDesk — {ws.root.name}"
        self.sync()

    # -- images ----------------------------------------------------------------------------
    def _submit(self, kind: str, label: str, work, done) -> None:
        """Run ``work(job)`` in the background; ``done(result)`` runs unless a newer
        job of the same ``kind`` was started or another image was opened meanwhile."""
        from ImzDeskLib.jobs import Cancelled

        previous = self._jobs.get(kind)
        if previous is not None:
            previous.cancel()
        generation = self._generation

        def finish(job) -> None:
            if self._jobs.get(kind) is job:
                del self._jobs[kind]
            if job.cancelled or generation != self._generation:
                return
            try:
                result = job.result()
            except Cancelled:
                return
            except Exception as exc:
                log.exception("%s failed", label)
                slicer.util.errorDisplay(f"{label.rstrip('…')}: {exc}")
                return
            done(result)

        self._jobs[kind] = self.monitor.submit(label, work, on_done=finish)

    def open_entry(self, entry, then=None) -> None:
        """Open ``entry`` in the background; ``then()`` runs once it is shown."""
        from ImzDeskLib.jobs import Cancelled

        if self.logic.entry is not None and self.logic.entry.id == entry.id:
            if then is not None:
                then()
            return
        self.flush_saves()
        self._generation += 1
        generation = self._generation
        for job in self._jobs.values():
            job.cancel()
        self._jobs = {}
        self.browser.set_current(entry.id)
        if self.shell.toolbar is not None:
            self.shell.toolbar.title.text = entry.name
            self.shell.toolbar.folder.text = _("opening…")

        def work(job):
            from ImzDeskLib.cache import open_image, tic_values

            job.report(0.0, _("Opening {name}").format(name=entry.name))
            image, cache = open_image(entry.path, entry.ibd_path)
            try:
                tic = tic_values(image, cache, lambda f: job.report(f))
            except BaseException:
                image.close()
                raise
            return image, cache, tic

        def finish(job) -> None:
            stale = generation != self._generation
            try:
                image, cache, tic = job.result()
            except Cancelled:
                return
            except Exception as exc:
                log.exception("opening %s failed", entry.id)
                if not stale:
                    self.browser.set_current(self.logic.entry.id if self.logic.entry else None)
                    self.sync()
                    slicer.util.errorDisplay(
                        _("Could not open {name}: {error}").format(name=entry.name, error=exc)
                    )
                return
            if stale:
                image.close()
                return
            self._show_entry(entry, image, cache, tic)
            if then is not None:
                then()

        self._jobs["open"] = self.monitor.submit(
            _("Opening {name}").format(name=entry.name), work, on_done=finish
        )

    def _show_entry(self, entry, image, cache, tic) -> None:
        if self.tool == "crop":
            self.set_tool("navigate")
        self._unobserve_segmentation()
        with slicer.util.tryWithErrorDisplay(_("Could not show {name}.").format(name=entry.name)):
            self.logic.load(entry, image, cache, tic, colormap=self.colormap, clip=self.clip)
            self.labels_page.attach(self.logic.segmentation_node, self.logic.volume_node)
            self._observe_segmentation()
        self.display_page.set_mode("aggregate")
        self.update_pages()
        if self.tool == "landmark":
            self.set_tool("navigate")
        elif self.tool in PAINT_TOOLS:
            self.labels_page.set_tool(self.tool)
        self.refresh_views(fit=True)
        self._load_optical()
        self.set_save_state("idle")
        self.sync()

    def _load_optical(self) -> None:
        image = self.logic.image
        if image is None or image.optical_path is None:
            return
        optical = self.logic.optical

        def done(result) -> None:
            optical.load(*result)
            self.optical_page.update()
            self.refresh_views()
            self.sync()

        self._submit("optical", _("Reading the optical image…"), optical.read, done)

    def close_image(self) -> None:
        self.flush_saves()
        self._generation += 1
        self._unobserve_segmentation()
        if self.tool != "navigate":
            self.set_tool("navigate")
        self.logic.close_image()
        self.browser.set_current(None)
        self.update_pages()
        self.sync()

    def step(self, delta: int) -> None:
        """Open the previous (-1) or next (+1) image of the browser."""
        entries = self.browser.visible_entries()
        if not entries:
            return
        ids = [e.id for e in entries]
        current = self.browser.current_id
        i = ids.index(current) if current in ids else -1
        j = (i + delta) % len(entries) if i >= 0 else 0
        self.open_entry(entries[j])

    def previous_image(self) -> None:
        self.step(-1)

    def next_image(self) -> None:
        self.step(1)

    def update_pages(self) -> None:
        """Show the open image (or none) in every inspector page."""
        image = self.logic.image if self.logic else None
        entry = self.logic.entry if self.logic else None
        self.display_page.update_image(image, entry)
        self.probing_page.update_image(image)
        self._sync_spectrum_controls()  # the probes went with the previous image
        ws = self.logic.workspace if self.logic else None
        self.metadata_page.load(image, ws.settings.metadata_fields if (ws and image) else [])
        self.optical_page.update()
        self.labels_page.editor.enabled = image is not None

    # -- display ---------------------------------------------------------------------------
    def has_image(self) -> bool:
        return self.logic is not None and self.logic.image is not None

    def set_display(self, mode: str) -> None:
        if not self.has_image():
            return
        self.display_page.set_mode(mode)
        method = self.display_page.method()
        if method != "ion":
            self.logic.spectrum.set_marker(None)
        if method == "tic":
            self.logic.show_tic()
        elif method == "ion":
            self.show_ion()
        elif self.logic.rgb_node is not None:
            self.logic.show_rgb()
        elif not self.compute_rgb(self.display_page.rgb.params()):
            # dependencies declined: do not leave False RGB selected
            self.set_display("aggregate")

    def set_colormap(self, name: str) -> None:
        from ImzDeskWidgets.common import set_setting

        self.colormap = name
        set_setting("Colormap", name)
        self.logic.set_colormap(name)

    def set_clip(self, lo: float, hi: float) -> None:
        self.clip = (lo, hi)
        self.logic.set_clip(lo, hi)

    def show_ion(self) -> None:
        if not self.has_image():
            return
        mz, tol = self.display_page.ion_mz.value, self.display_page.ion_tol.value
        self.display_page.set_mode("select")
        logic = self.logic

        def work(job):
            job.report(0.1, _("Ion image at m/z {mz:g}").format(mz=mz))
            return logic.ion_values(mz, tol)

        def done(values) -> None:
            logic.show_scalar(values, f"m/z {mz:g} ± {tol:g}")
            logic.spectrum.set_marker(mz)

        self._submit("display", _("Ion image at m/z {mz:g}…").format(mz=mz), work, done)

    def compute_rgb(self, params) -> bool:
        """Render false RGB in the background; ``False`` when it cannot start."""
        from ImzDeskLib.features import false_rgb
        from ImzDeskWidgets.foundation import ensure_foundation
        from ImzDeskWidgets.rgb import ensure_umap

        if not self.has_image():
            return False
        # every path that renders false RGB checks its dependencies here
        if params.method == "umap" and not ensure_umap():
            return False
        if params.features != "bins" and not ensure_foundation():
            return False
        self.display_page.set_mode("rgb")
        logic = self.logic
        image, cache = logic.image, logic.cache
        token = None
        if params.features != "bins":
            from ImzDeskLib.foundation import MODELS, has_embeddings
            from ImzDeskWidgets.foundation import hf_token

            token = hf_token()
            card = MODELS[params.features]
            what = _("{method} of {model} embeddings").format(
                method=params.method.upper(), model=card.title
            )
            if not has_embeddings(cache, params.features):
                what += " · " + _("embedding every spectrum first")
        else:
            what = params.method.upper()

        def work(job):
            return false_rgb(
                image,
                cache,
                params,
                lambda f: job.report(f),
                token=token,
                status=lambda m: job.report(None, m),
            )

        def done(rgb) -> None:
            logic.set_rgb(rgb, params)
            logic.show_rgb()
            if self.display_page.mode.value == "rgb":
                self.display_page.set_mode("rgb")

        self._submit("display", _("False RGB ({method})…").format(method=what), work, done)
        return True

    def label_background(self) -> None:
        """Give the selected class to the pixels on bare glass in the optical image."""
        from ImzDeskLib.tissue import background_mask

        if not self.has_image():
            return
        page = self.labels_page
        name = page.current_class()
        image = self.logic.image
        if name is None:
            slicer.util.infoDisplay(_("Select the class to give the background first."))
            return
        if not image.optical_links:
            slicer.util.infoDisplay(
                _("Link an optical image (Optical page) to find the tissue in it.")
            )
            return
        optical, transform = image.optical, image.transform
        if transform is None:
            slicer.util.infoDisplay(
                _("Register the optical image first (Optical page): the tissue is found in it.")
            )
            return

        def work(job):
            job.report(0.0, _("Finding the tissue in the optical image"))
            return background_mask(optical, transform, image.shape, lambda f: job.report(f))

        def done(mask) -> None:
            mask = mask & image.mask & image.crop_mask
            if not mask.any():
                page.background_hint.text = _("No bare glass found under the image.")
                return
            page.label_selected(mask)
            page.background_hint.text = _("{n} pixels of bare glass labeled {name}.").format(
                n=int(mask.sum()), name=name
            )

        self._submit("labels", _("Finding the slide's background…"), work, done)

    def set_spectrum_visible(self, on: bool) -> None:
        from ImzDeskWidgets.common import set_setting

        on = bool(on)
        if on == self.spectrum_visible:
            self.sync()
            return
        self.spectrum_visible = on
        set_setting("SpectrumVisible", "true" if on else "false")
        self.refresh_views()
        self.sync()

    def show_mean_spectrum(self) -> None:
        self.set_mean_visible(True)

    def set_mean_visible(self, on: bool) -> None:
        """Plot the mean of every spectrum (computed once per image), or take it off."""
        if not self.has_image():
            self._sync_spectrum_controls()
            return
        logic = self.logic
        if not on:
            logic.spectrum.hide_mean()
            return
        if logic.spectrum.mean_shown:
            self._sync_spectrum_controls()
            return

        def work(job):
            return logic.mean_spectrum(lambda f: job.report(f, _("Mean spectrum")))

        def done(result) -> None:
            self.set_spectrum_visible(True)
            logic.spectrum.show_mean(*result)

        self._submit("mean", _("Mean spectrum…"), work, done)

    def set_spectrum_normalization(self, method: str | None) -> None:
        """Show spectra raw (``None``) or each normalised on its own (``"tic"`` …)."""
        from ImzDeskWidgets.common import set_setting

        set_setting("SpectrumNormalization", method or "")
        self.logic.spectrum.set_normalization(method)
        self._sync_spectrum_controls()

    def reset_spectrum_zoom(self) -> None:
        self.logic.spectrum.reset_zoom()

    def show_ion_at(self, mz: float) -> None:
        """Show the ion image at ``mz`` (a click on the spectrum plot)."""
        if not self.has_image():
            return
        spin = self.display_page.ion_mz
        spin.blockSignals(True)
        spin.value = round(float(mz), spin.decimals)
        spin.blockSignals(False)
        self.show_ion()

    def _sync_spectrum_controls(self) -> None:
        if self.logic is None:
            return
        spectrum = self.logic.spectrum
        shown = spectrum.mean_shown
        if self.spectrum_header is not None:
            self.spectrum_header.sync(spectrum.normalization, shown)
        if self.probing_page is not None:
            b = self.probing_page.mean_button
            b.blockSignals(True)
            b.checked = shown
            b.blockSignals(False)
            self.probing_page.update_probes(spectrum.probes, spectrum.selected)
            self.probing_page.show_visible(spectrum.regions_visible)

    # -- probes ----------------------------------------------------------------------------
    def clear_probes(self) -> None:
        if self.logic is not None:
            self.logic.spectrum.clear_probes()

    def remove_probe(self, probe) -> None:
        if self.logic is not None:
            self.logic.spectrum.remove_probe(probe)

    def select_probe(self, probe) -> None:
        if self.logic is not None:
            self.logic.spectrum.select(probe)

    def set_probes_visible(self, on: bool) -> None:
        """Show or hide the probes on the image (remembered)."""
        from ImzDeskWidgets.common import set_setting

        set_setting("ProbesVisible", "true" if on else "false")
        if self.logic is not None:
            self.logic.spectrum.set_regions_visible(on)
            self._sync_spectrum_controls()

    def set_probe_brush(self, diameter: int) -> None:
        if self.probe_brush is not None:
            self.probe_brush.set_diameter(diameter)

    def change_brush(self, delta: int) -> None:
        """[ and ]: the size of the brush of the tool in use."""
        if self.tool == "probe":
            self.probing_page.change_brush(delta)
        else:
            self.labels_page.change_brush(delta)

    def add_probe_region(self, mask, mode: str = "replace") -> None:
        """Probe the pixels of ``mask`` (a stroke of the probe brush); see
        :meth:`ImzDeskWidgets.spectrum.SpectrumView.add_region`."""
        if not self.has_image():
            return
        try:
            probe = self.logic.spectrum.add_region(mask, mode)
        except Exception as exc:
            log.exception("probe failed")
            slicer.util.errorDisplay(_("Could not read the spectra: {error}").format(error=exc))
            return
        if probe is None:
            slicer.util.showStatusMessage(_("No spectrum under the brush."), 2000)
            return
        if not self.spectrum_visible:
            self.set_spectrum_visible(True)

    def compare_probes(self) -> None:
        """Compare probes A and B of the Probing page, bin by bin, in the background."""
        from ImzDeskLib.features import cached_binned
        from ImzDeskLib.probing import binned_rows, compare, region_indices, sample

        if not self.has_image():
            return
        page = self.probing_page
        chosen = page.comparison()
        if chosen is None:
            return
        a, b, width, normalization = chosen
        if a is b:
            slicer.util.errorDisplay(_("Pick two different probes to compare."))
            return
        logic = self.logic
        image, cache = logic.image, logic.cache
        ia = sample(region_indices(image, a.mask), seed=1)
        ib = sample(region_indices(image, b.mask), seed=2)

        def work(job):
            cached = cached_binned(image, cache, width) if cache is not None else None
            edges = image.bin_edges(width)
            rows = []
            for k, idx in enumerate((ia, ib)):
                rows.append(
                    binned_rows(
                        image,
                        idx,
                        width,
                        cached,
                        lambda f, k=k: job.report((k + f) / 2.2, _("Comparing probes")),
                    )
                )
            job.report(0.95, _("Comparing probes"))
            return compare(rows[0], rows[1], (edges[:-1] + edges[1:]) / 2, normalization)

        def done(volcano) -> None:
            page.set_busy(False)
            page.show_result(volcano, a, b, width)

        page.set_busy(True)
        self._submit("compare", _("Comparing probes…"), work, done)

    # -- tools -----------------------------------------------------------------------------
    def set_tool(self, tool: str) -> None:
        """Make ``tool`` the active tool (see :data:`ImzDeskWidgets.shell.TOOLS`)."""
        if self.logic is None:
            return
        if not self.has_image() or self.mode != "images":
            tool = "navigate"
        if tool == "landmark" and not self.logic.optical.loaded:
            slicer.util.showStatusMessage(_("Associate an optical image first."), 3000)
            self.inspector.show_page("optical")
            tool = "navigate"
        previous = self.tool
        if previous == "crop" and tool != "crop":
            self._finish_crop(apply=True)
        self.tool = tool
        self.labels_page.set_tool(tool)
        if tool in PAINT_TOOLS:
            self.logic.set_segmentation_visible(True)
            self.inspector.show_page("labels")
        elif tool == "crop" and previous != "crop":
            self.logic.edit_crop()
            self.inspector.show_page("display")
        elif tool == "probe":
            self.inspector.show_page("probing")
            if not self.spectrum_visible:
                self.set_spectrum_visible(True)
        elif tool == "landmark":
            if self.layout_mode != "split":
                self.set_layout_mode("split")
            self.inspector.show_page("optical")
        self.optical_page.set_placing(tool == "landmark")
        if self.interaction is not None:
            painting = tool in PAINT_TOOLS or tool == "probe"
            self.interaction.set_pan(not painting, free_modifiers=tool == "probe")
            self.interaction.click_enabled = tool == "landmark"
        self.probe_brush.set_active(tool == "probe")
        self.sync()

    def _finish_crop(self, apply: bool) -> None:
        if not self.has_image():
            return
        if apply:
            with slicer.util.tryWithErrorDisplay(_("Could not save the crop.")):
                changed = self.logic.apply_crop()
                if changed:
                    self.set_save_state("saved")
                    self._crop_changed()
        else:
            self.logic.cancel_crop()

    def _crop_changed(self) -> None:
        self.display_page.update_crop(self.logic.image)
        self._modeling_dirty = True
        if self.logic.background == "rgb" and self.logic.rgb_params is not None:
            self.compute_rgb(self.logic.rgb_params)

    def reset_crop(self) -> None:
        if not self.has_image():
            return
        if self.tool == "crop":
            self.logic.cancel_crop()
            self.tool = "navigate"
            self.set_tool("navigate")
        self.logic.clear_crop()
        self._crop_changed()
        self.set_save_state("saved")

    def set_tool_variant(self, tool: str, variant: str) -> None:
        """Pick a variant of a tool with several (the marquee's or lasso's shape) and use it."""
        from ImzDeskWidgets.common import set_setting

        self.tool_variants[tool] = variant
        set_setting(f"{tool.capitalize()}Shape", variant)
        self.set_tool(tool)

    def cycle_tool_variant(self, tool: str) -> None:
        """Use the next variant of ``tool`` (Shift+M, Shift+L), as Photoshop does."""
        from ImzDeskWidgets.shell import TOOL_VARIANTS

        if not self.has_image() or self.mode != "images":
            return
        keys = [v[0] for v in TOOL_VARIANTS[tool]]
        if self.tool == tool:
            variant = keys[(keys.index(self.tool_variants[tool]) + 1) % len(keys)]
        else:
            variant = self.tool_variants[tool]
        self.set_tool_variant(tool, variant)

    def escape(self) -> None:
        if self.labels_page.cancel_shape():
            return
        if self.tool == "crop":
            self.logic.cancel_crop()
            self.tool = "navigate"
            self.set_tool("navigate")
        elif self.tool != "navigate":
            self.set_tool("navigate")

    def confirm(self) -> None:
        if self.labels_page.finish_shape():
            return
        if self.tool == "crop":
            self.set_tool("navigate")

    def undo(self) -> None:
        if self.has_image():
            self.labels_page.undo()

    def redo(self) -> None:
        if self.has_image():
            self.labels_page.redo()

    def delete_selection(self) -> None:
        if self.labels_page.undo_shape_point():
            return
        if self.mode == "modeling":
            self.dashboard.delete_selected()
        elif self.inspector.current == "optical":
            self.optical_page.remove_selected_pair()
        elif self.inspector.current == "probing":
            self.probing_page.remove_selected()

    # -- views -----------------------------------------------------------------------------
    def effective_layout(self) -> str:
        """The image layout actually shown: ``"msi"`` without a loaded optical image."""
        if self.mode != "images" or not self.has_image() or not self.logic.optical.loaded:
            return "msi"
        return self.layout_mode

    def set_layout_mode(self, mode: str) -> None:
        from ImzDeskWidgets.common import set_setting

        self.layout_mode = mode
        set_setting("LayoutMode", mode)
        if self.tool == "landmark" and mode != "split":
            self.set_tool("navigate")
        self.refresh_views()
        self.sync()

    def set_overlay_opacity(self, value: float) -> None:
        from ImzDeskWidgets.common import set_setting

        self.opacity = max(0.0, min(1.0, float(value)))
        set_setting("Opacity", self.opacity)
        comp = self._composite("Red")
        if comp is not None:
            comp.SetForegroundOpacity(self.opacity)
        self.sync()

    def set_linked(self, on: bool) -> None:
        from ImzDeskWidgets.common import set_setting

        self.linked = bool(on)
        set_setting("Linked", "true" if self.linked else "false")
        if self.interaction is not None:
            self.interaction.set_linked(self.linked and self.effective_layout() == "split")
        self.sync()

    @staticmethod
    def _composite(name: str):
        lm = slicer.app.layoutManager()
        widget = lm.sliceWidget(name) if lm is not None else None
        return widget.sliceLogic().GetSliceCompositeNode() if widget is not None else None

    def refresh_views(self, fit: bool = False) -> None:
        """Arrange the view layout and the layers each view shows."""
        from ImzDeskWidgets.views import (
            LAYOUT_MODELING,
            apply_layout,
            register_dashboard,
            set_layout,
        )

        if self.logic is None or slicer.app.layoutManager() is None:
            return
        logic = self.logic
        layout = self.effective_layout()
        if self.mode == "modeling":
            register_dashboard(self.dashboard)
            changed = apply_layout(LAYOUT_MODELING)
        else:
            changed = set_layout(layout == "split", self.spectrum_visible and self.has_image())
        red = self._composite("Red")
        if red is not None:
            bg = logic.background_node()
            red.SetBackgroundVolumeID(bg.GetID() if bg is not None else None)
            optical = logic.optical.registered if logic.optical.loaded else None
            if layout == "overlay" and optical is not None:
                red.SetForegroundVolumeID(optical.GetID())
                red.SetForegroundOpacity(self.opacity)
            else:
                red.SetForegroundVolumeID(None)
            pred = logic.prediction_node if self.mode == "modeling" else None
            red.SetLabelVolumeID(pred.GetID() if pred is not None else None)
            red.SetLabelOpacity(max(logic.label_opacity, 0.3))
        if layout == "split":
            yellow = self._composite("Yellow")
            if yellow is not None:
                yellow.SetBackgroundVolumeID(logic.optical.registered.GetID())
                if not logic.optical.zoom.active:
                    yellow.SetForegroundVolumeID(None)
                logic.optical.zoom.schedule()
                yellow.SetLabelVolumeID(None)
        self._update_landmark_visibility()
        if self.shell is not None and self.shell.active:
            self.interaction.configure()
            self.interaction.set_pan(self.tool not in PAINT_TOOLS)
            self.interaction.clear_annotations()
        self.interaction.set_linked(self.linked and layout == "split")
        if self.spectrum_visible and self.has_image():
            logic.spectrum.ensure_chart()
        if changed or fit:
            qt.QTimer.singleShot(0, self.fit_view)
            qt.QTimer.singleShot(150, self.fit_view)

    def _update_landmark_visibility(self, page: str | None = None) -> None:
        """Landmarks show only while registering: on the optical page or with the tool."""
        if self.logic is None or self.inspector is None:
            return
        page = page or self.inspector.current
        on = self.mode == "images" and (page == "optical" or self.tool == "landmark")
        self.logic.optical.set_points_visible(on)

    def _on_view_resized(self, name: str) -> None:
        if name == "Red" or not self.linked:
            self.fit_view(names=(name,))

    def fit_view(self, names=("Red", "Yellow")) -> None:
        """Zoom so the MSI fills its view (and the optical image fills its own).

        Fitted views stay fitted when they are resized, until the user pans or zooms.
        """
        if not self.has_image():
            return
        self.interaction.autofit.update(names)
        bounds = self.logic.msi_bounds()
        if "Red" in names:
            self.interaction.fit(bounds, ["Red"])
        if self.effective_layout() == "split":
            if self.linked:
                self.interaction.set_linked(True)
            elif "Yellow" in names:
                self.interaction.fit(self.logic.optical.bounds() or bounds, ["Yellow"])

    # -- interaction -----------------------------------------------------------------------
    def _on_click(self, view: str, ras, shift: bool) -> None:
        if not self.has_image() or self.mode != "images":
            return
        if self.tool == "landmark":
            self.logic.optical.add_point(view, ras)

    def _on_cursor(self, view, ras) -> None:
        if self.shell is None:
            return
        if view is None or not self.has_image():
            self.shell.set_cursor_text("")
            return
        if view == "Yellow":
            yx = self.logic.optical.optical_pixel(ras)
            self.shell.set_cursor_text(
                _("Optical  x {x}  y {y}").format(x=yx[1], y=yx[0]) if yx is not None else ""
            )
            return
        yx = self.logic.ras_to_pixel(ras)
        if yx is None:
            self.shell.set_cursor_text("")
            return
        y, x = yx
        parts = [f"x {x}   y {y}"]
        value = self.logic.pixel_value(y, x)
        if value is not None:
            parts.append(value)
        name = self.logic.class_at(y, x)
        if name:
            parts.append(name)
        self.shell.set_cursor_text("   ·   ".join(parts))

    # -- saving ----------------------------------------------------------------------------
    def set_save_state(self, state: str, message: str = "") -> None:
        if self.shell is not None and self.shell.toolbar is not None:
            self.shell.toolbar.set_save_state(state, message)
        if state == "error" and message:
            slicer.util.showStatusMessage(_("Not saved: {error}").format(error=message), 8000)

    def _observe_segmentation(self) -> None:
        node = self.logic.segmentation_node
        if node is None:
            return
        seg = node.GetSegmentation()
        for name in (
            "SegmentAdded",
            "SegmentRemoved",
            "SegmentModified",
            "SourceRepresentationModified",
            "SegmentsOrderModified",
        ):
            event = getattr(slicer.vtkSegmentation, name, None)
            if event is not None:
                self.addObserver(seg, event, self._on_labels_changed)
        self._segmentation = seg
        self.locks_changed()

    def _unobserve_segmentation(self) -> None:
        if self._segmentation is not None:
            self.removeObservers(self._on_labels_changed)
            self._segmentation = None
        if self._label_timer is not None and self._label_timer.isActive():
            self._label_timer.stop()
            self._save_labels()

    def _on_labels_changed(self, caller=None, event=None) -> None:
        self._protect_background()
        self._enforce_locks()
        self.labels_modified()

    def locks_changed(self) -> None:
        """Classes were locked or unlocked, or another image is shown: remember its labels."""
        self._locked_before = None
        self._enforce_locks()

    def reverting_labels(self, revert) -> None:
        """Run ``revert`` (undo or redo), which may change locked classes' pixels."""
        self._reverting = True
        try:
            revert()
        finally:
            self._reverting = False
        self._locked_before = None
        self._enforce_locks()

    def _enforce_locks(self) -> None:
        """Give locked classes back the pixels an edit took from them.

        The label raster is kept after every edit while some class is locked;
        an edit that changed a locked pixel is corrected at once, before the
        views are drawn again.
        """
        from ImzDeskLib.locks import keep_locked

        if self._enforcing_locks or self._reverting:  # undo rebuilds segments: wait for its end
            return
        if self._segmentation is None or not self.has_image():
            return
        locked = self.labels_page.locked
        if not locked:
            self._locked_before = None
            return
        try:
            labels, _classes = self.logic.labels_from_segmentation()
        except RuntimeError:  # a segment being rebuilt cannot be exported yet
            log.debug("labels not readable yet", exc_info=True)
            return
        before = self._locked_before
        if before is not None and before.shape == labels.shape:
            fixed = keep_locked(before, labels, locked)
            if fixed is not None:
                self._enforcing_locks = True
                try:
                    self.logic.write_labels(fixed, labels)
                finally:
                    self._enforcing_locks = False
                labels = fixed
                slicer.util.showStatusMessage(_("Locked classes keep their pixels."), 2000)
        self._locked_before = labels

    def _protect_background(self) -> None:
        """Background keeps its name, whatever renamed it (e.g. Slicer's own modules)."""
        from imzdesk.sidecar import BACKGROUND_NAME

        seg = self._segmentation
        segment = seg.GetSegment(BACKGROUND_SEGMENT) if seg is not None else None
        if segment is not None and segment.GetName() != BACKGROUND_NAME:
            segment.SetName(BACKGROUND_NAME)
            slicer.util.showStatusMessage(_("Background keeps its name."), 3000)

    def labels_modified(self) -> None:
        if not self.has_image():
            return
        self.set_save_state("pending")
        self._label_timer.start()

    def _save_labels(self) -> None:
        if not self.has_image() or self.logic.segmentation_node is None:
            return
        try:
            self.logic.save_labels()
        except Exception as exc:
            log.exception("saving the labels failed")
            self.set_save_state("error", str(exc))
            return
        self.set_save_state("saved")
        self.entry_changed()

    def flush_saves(self) -> None:
        """Write every pending change now."""
        if self._label_timer is not None and self._label_timer.isActive():
            self._label_timer.stop()
            self._save_labels()
        if self.metadata_page is not None:
            self.metadata_page.flush()
            self.optical_page.flush()

    def entry_changed(self) -> None:
        if self.logic is not None and self.logic.entry is not None:
            self.browser.mark(self.logic.entry)
        self._modeling_dirty = True

    def metadata_changed(self) -> None:
        self._modeling_dirty = True

    def optical_changed(self) -> None:
        """The optical image was associated, replaced or removed."""
        if self.tool == "landmark":
            self.set_tool("navigate")
        self.optical_page.update()
        self.entry_changed()
        self.refresh_views()
        self._load_optical()
        self.sync()

    # -- modeling --------------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        """Switch between the ``"images"`` and ``"modeling"`` workspaces."""
        if mode == self.mode or self.logic is None:
            self.sync()
            return
        self.flush_saves()
        if mode == "modeling":
            self.set_tool("navigate")
            self.mode = "modeling"
            self.inspector.set_visible_pages(["experiment"])
            self._refresh_modeling()
            self.dashboard.refresh()
        else:
            self.mode = "images"
            self.inspector.set_visible_pages(IMAGE_PAGES)
            self.inspector.show_page("display")
            self.logic.remove_prediction()
            self.logic.set_segmentation_visible(True)
        if self.shell is not None and self.shell.dock is not None:
            self.shell.apply_sidebars()
        self.refresh_views(fit=True)
        self.sync()

    def _refresh_modeling(self) -> None:
        if self._modeling_dirty:
            self.setup_page.refresh()
            self._modeling_dirty = False

    def show_run_image(self, run, image_id: str, overlay: str) -> None:
        """Show an evaluated image of ``run`` with its prediction, its labels or neither."""
        entry = next((e for e in self.entries if e.id == image_id), None)
        if entry is None:
            slicer.util.errorDisplay(
                _("{image} is not in the workspace any more.").format(image=image_id)
            )
            return

        def apply() -> None:
            logic = self.logic
            raster = None
            if overlay == "prediction":
                try:
                    raster = run.prediction(image_id) if run.has_prediction(image_id) else None
                except Exception as exc:  # unreadable file
                    logging.warning("prediction of %s in %s: %s", image_id, run.id, exc)
                if raster is None:
                    slicer.util.showStatusMessage(
                        _("{run} has no stored prediction for {image}").format(
                            run=run.title, image=entry.name
                        ),
                        6000,
                    )
            if raster is not None:
                logic.show_prediction(raster, f"{run.title} prediction")
                logic.set_segmentation_visible(False)
            else:
                logic.remove_prediction()
                logic.set_segmentation_visible(overlay == "labels")
            self.refresh_views()

        self.open_entry(entry, then=apply)

    # -- help ------------------------------------------------------------------------------
    def show_shortcuts(self) -> None:
        rows = []
        for group, keys in SHORTCUTS:
            rows.append(f"<tr><td colspan=2 style='padding-top:8px'><b>{group}</b></td></tr>")
            for key, text in keys:
                rows.append(
                    f"<tr><td style='padding-right:18px'><code>{key}</code></td><td>{text}</td></tr>"
                )
        box = qt.QMessageBox(slicer.util.mainWindow())
        box.windowTitle = _("Keyboard shortcuts")
        box.textFormat = qt.Qt.RichText
        box.text = "<table>" + "".join(rows) + "</table>"
        box.exec_()

    def open_docs(self) -> None:
        qt.QDesktopServices.openUrl(qt.QUrl(DOCS_URL))

    # -- state -----------------------------------------------------------------------------
    def _on_jobs(self, jobs) -> None:
        if self.shell is not None and self.shell.job_status is not None:
            self.shell.job_status.update(jobs)

    def sync(self) -> None:
        """Show the current state in the tool bar and the pages."""
        if self.shell is not None and self.shell.toolbar is not None:
            self.shell.toolbar.sync()
        if self.display_page is not None:
            b = self.probing_page.spectrum_button
            b.blockSignals(True)
            b.checked = self.spectrum_visible
            b.blockSignals(False)
            o = self.optical_page.opacity
            o.blockSignals(True)
            o.value = self.opacity
            o.blockSignals(False)
            lc = self.optical_page.link_check
            lc.blockSignals(True)
            lc.checked = self.linked
            lc.blockSignals(False)


#
# Logic
#


class ImzDeskLogic(ScriptedLoadableModuleLogic):
    """Everything the panel does, usable without it (e.g. from the Python console)."""

    def __init__(self) -> None:
        from ImzDeskWidgets.optical import OpticalView
        from ImzDeskWidgets.spectrum import SpectrumView

        ScriptedLoadableModuleLogic.__init__(self)
        self.workspace = None
        self.entry = None
        self.image = None
        self.cache = None
        self.volume_node = None
        self.rgb_node = None
        self.rgb_params = None
        self.segmentation_node = None
        self.crop_roi = None
        self.prediction_node = None
        self.prediction_colors = None
        self.background = "scalar"
        self.clip = (1.0, 99.0)
        self.scalar_name = "TIC"
        self._labels_cache = None
        self.label_opacity = 0.5
        self.spectrum = SpectrumView(self)
        self.optical = OpticalView(self)
        self._new_ids: dict[str, int] = {}
        self._wand_features = None

        def run_modal(label, fn, cancellable=True):
            from ImzDeskLib.jobs import Job

            return fn(Job(label))

        self.run_modal = run_modal

    # -- workspace / image ---------------------------------------------------------------
    def open_workspace(self, path: str | os.PathLike) -> None:
        from ImzDeskLib.workspace import Workspace

        self.workspace = Workspace(path)

    def load(
        self, entry, image=None, cache=None, tic=None, colormap: str = "Inferno", clip=None
    ) -> None:
        """Show ``entry``: its TIC volume and label segmentation.

        ``image``, ``cache`` and ``tic`` may come from a worker thread that
        already opened the image; otherwise the image is opened here.
        """
        from ImzDeskLib.cache import open_image, tic_values

        self.close_image()
        if image is None:
            image, cache = open_image(entry.path, entry.ibd_path)
        if tic is None:
            tic = tic_values(image, cache)
        self.entry, self.image, self.cache = entry, image, cache
        if clip is not None:
            self.clip = tuple(clip)
        self.scalar_name = "TIC"
        self._tic = self._scalar = image.raster(tic)
        self.volume_node = self.create_volume(f"{image.name} TIC", self._tic, image.mpp)
        self.set_colormap(colormap)
        self.segmentation_node = self.create_segmentation(f"{image.name} labels")
        self._labels_cache = (image.labels, {c.id: c.name for c in self.classes()})
        self.background = "scalar"
        if image.crop is not None:
            self.show_crop_outline()

    def close_image(self) -> None:
        """Remove the current image's nodes from the scene and release its files."""
        self.spectrum.clear()
        self.optical.clear()
        for node in (
            self.segmentation_node,
            self.volume_node,
            self.rgb_node,
            self.crop_roi,
            self.prediction_node,
            self.prediction_colors,
        ):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        if self.image is not None:
            self.image.close()
        self.forget_nodes()

    def forget_nodes(self) -> None:
        self.entry = self.image = self.cache = None
        self.volume_node = self.segmentation_node = self.rgb_node = None
        self.crop_roi = self.prediction_node = self.prediction_colors = None
        self.rgb_params = None
        self._new_ids = {}
        self._wand_features = None
        self._labels_cache = None
        self.spectrum.forget()
        self.optical.forget()

    # -- volumes ---------------------------------------------------------------------------
    @staticmethod
    def spacing_mm(mpp) -> tuple[float, float]:
        """``(x, y)`` voxel size in mm; unknown resolutions are shown as 100 µm."""
        from ImzDeskLib.geometry import spacing_mm

        return spacing_mm(mpp)

    @staticmethod
    def place_volume(node, spacing, origin=(0.0, 0.0)) -> None:
        """Give a one-slice volume its geometry (see :mod:`ImzDeskLib.geometry`)."""
        sx, sy = spacing
        node.SetSpacing(sx, sy, max(sx, sy))
        node.SetOrigin(origin[0], origin[1], 0.0)
        directions = vtk.vtkMatrix4x4()
        directions.SetElement(0, 0, -1)
        directions.SetElement(1, 1, -1)
        node.SetIJKToRASDirectionMatrix(directions)

    def create_volume(self, name: str, raster: np.ndarray, mpp) -> slicer.vtkMRMLScalarVolumeNode:
        """A one-slice volume showing ``raster`` (``(h, w)``) with physical spacing.

        Rows run top to bottom and columns left to right in the axial view
        (IJK → RAS directions ``diag(-1, -1, 1)``, as for 2D images read by ITK).
        """
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", name)
        self._fill_scalar(node, raster)
        self.place_volume(node, self.spacing_mm(mpp))
        node.CreateDefaultDisplayNodes()
        node.GetDisplayNode().SetInterpolate(False)
        self._window(node, raster)
        return node

    @staticmethod
    def _fill_scalar(node, raster) -> None:
        values = np.nan_to_num(np.asarray(raster, dtype=np.float32), nan=0.0)
        slicer.util.updateVolumeFromArray(node, values[np.newaxis])

    def _window(self, node, raster) -> None:
        """Window the display to the :attr:`clip` percentiles of the pixels inside the crop."""
        raster = np.asarray(raster, dtype=np.float32)
        valid = np.isfinite(raster)
        if self.image is not None and raster.shape == self.image.shape:
            valid &= self.image.crop_mask
        values = raster[valid]
        lo, hi = np.percentile(values, list(self.clip)) if values.size else (0.0, 1.0)
        display = node.GetDisplayNode()
        display.AutoWindowLevelOff()
        display.SetWindowLevelMinMax(float(lo), float(max(hi, lo + 1e-6)))

    def set_clip(self, lo: float, hi: float) -> None:
        """Map the ``lo``–``hi`` percentiles of the scalar image to the ends of the colormap."""
        self.clip = (float(lo), float(max(hi, lo + 0.1)))
        if self.volume_node is not None:
            self._window(self.volume_node, self._scalar)

    def show_scalar(self, raster: np.ndarray, name: str) -> None:
        """Replace the scalar image (TIC or ion image) and show it."""
        self.scalar_name = name
        self._fill_scalar(self.volume_node, raster)
        self.volume_node.SetName(f"{self.image.name} {name}")
        self._window(self.volume_node, raster)
        self._scalar = raster
        self.background = "scalar"
        self.show_background()

    def show_tic(self) -> None:
        """Show the TIC image."""
        self.show_scalar(self._tic, "TIC")

    def ion_values(self, mz: float, tolerance: float) -> np.ndarray:
        """Ion image raster (safe in a worker thread)."""
        from ImzDeskLib.features import ion_image

        return ion_image(self.image, mz, tolerance)

    def mean_spectrum(self, progress=None) -> tuple[np.ndarray, np.ndarray]:
        """Mean spectrum of the image, cached (safe in a worker thread)."""
        stacked = self.cache.array(
            "mean", lambda: np.vstack(self.image.mean_spectrum(progress=progress))
        )
        return stacked[0], stacked[1]

    def set_rgb(self, rgb: np.ndarray, params=None) -> None:
        """Store a false-RGB rendering ``(h, w, 3)`` in its vector volume."""
        if self.rgb_node is None or not slicer.mrmlScene.IsNodePresent(self.rgb_node):
            self.rgb_node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLVectorVolumeNode", f"{self.image.name} false RGB"
            )
            slicer.util.updateVolumeFromArray(self.rgb_node, rgb[np.newaxis])
            self.place_volume(self.rgb_node, self.spacing_mm(self.image.mpp))
            self.rgb_node.CreateDefaultDisplayNodes()
            self.rgb_node.GetDisplayNode().SetInterpolate(False)
        else:
            slicer.util.updateVolumeFromArray(self.rgb_node, rgb[np.newaxis])
        self.rgb_params = params

    def show_rgb(self) -> None:
        """Show the false-RGB volume."""
        if self.rgb_node is not None:
            self.background = "rgb"
            self.show_background()

    def background_node(self):
        """The volume currently shown as the MSI."""
        if self.background == "rgb" and self.rgb_node is not None:
            return self.rgb_node
        return self.volume_node

    def set_colormap(self, name: str) -> None:
        if self.volume_node is None:
            return
        color = slicer.mrmlScene.GetFirstNodeByName(name)
        if color is not None:
            self.volume_node.GetDisplayNode().SetAndObserveColorNodeID(color.GetID())

    def red_composite(self):
        lm = slicer.app.layoutManager()
        if lm is None or lm.sliceWidget("Red") is None:
            return None
        return lm.sliceWidget("Red").sliceLogic().GetSliceCompositeNode()

    def show_background(self, fit: bool = False) -> None:
        """Show the MSI in the red view (keeping the optical overlay and prediction)."""
        comp = self.red_composite()
        node = self.background_node()
        if comp is None or node is None:
            return
        first = comp.GetBackgroundVolumeID() is None
        comp.SetBackgroundVolumeID(node.GetID())
        if self.prediction_node is not None:
            comp.SetLabelVolumeID(self.prediction_node.GetID())
        if fit or first:
            from ImzDeskWidgets.views import fit_slice

            fit_slice("Red")

    def show(self) -> None:
        """Show the image alone in the red slice view."""
        from ImzDeskWidgets.views import set_layout

        set_layout(False, False)
        self.show_background(fit=True)

    def ras_to_pixel(self, ras) -> tuple[int, int] | None:
        """MSI pixel under a RAS point, or ``None`` outside the image."""
        from ImzDeskLib.geometry import ras_to_yx

        if self.image is None:
            return None
        y, x = np.round(ras_to_yx(self.spacing_mm(self.image.mpp), ras)[0]).astype(int)
        h, w = self.image.shape
        return (int(y), int(x)) if 0 <= y < h and 0 <= x < w else None

    def msi_bounds(self):
        """``(R0, R1, A0, A1)`` of the MSI."""
        if self.volume_node is None:
            return None
        b = [0.0] * 6
        self.volume_node.GetRASBounds(b)
        return b[0], b[1], b[2], b[3]

    def pixel_value(self, y: int, x: int) -> str | None:
        """What the MSI shows at ``(y, x)``, formatted for the status bar."""
        if self.image is None or not self.image.mask[y, x]:
            return _("no spectrum") if self.image is not None else None
        if self.background == "rgb":
            return None
        return f"{self.scalar_name} {float(self._scalar[y, x]):.4g}"

    def class_at(self, y: int, x: int) -> str | None:
        """Name of the class painted at ``(y, x)`` (from the last saved or shown labels)."""
        if self._labels_cache is None or self.segmentation_node is None:
            return None
        labels, names = self._labels_cache
        cid = int(labels[y, x])
        return names.get(cid)

    def displayed_values(self, view_widget=None) -> np.ndarray:
        """What the red view shows as the MSI: ``(h, w)`` scalars or ``(h, w, 3)`` colours.

        Scalars are clipped to the display window, as rendered, so the contrast
        setting decides what counts as similar. Pixels without a spectrum are ``nan``.
        """
        node = None
        if view_widget is not None:
            node = view_widget.sliceLogic().GetBackgroundLayer().GetVolumeNode()
        if node not in (self.volume_node, self.rgb_node):
            node = self.background_node()
        values = slicer.util.arrayFromVolume(node)[0].astype(np.float32)
        display = node.GetDisplayNode()
        if values.ndim == 2 and display is not None and hasattr(display, "GetWindow"):
            lo = display.GetLevel() - display.GetWindow() / 2
            hi = display.GetLevel() + display.GetWindow() / 2
            if hi > lo:
                values = np.clip(values, lo, hi)
        values[~self.image.mask] = np.nan
        return values

    def wand_features(self):
        """Spectra in 1-Da bins for the magic wand (memory-mapped, computed once)."""
        from ImzDeskLib.features import binned

        if self._wand_features is None:
            image, cache = self.image, self.cache
            self._wand_features = self.run_modal(
                _("Binning spectra for the magic wand…"),
                lambda job: binned(image, cache, WAND_BIN_WIDTH, None, lambda f: job.report(f)),
            )
        return self._wand_features

    # -- crop ------------------------------------------------------------------------------
    def _roi(self):
        if self.crop_roi is None or not slicer.mrmlScene.IsNodePresent(self.crop_roi):
            from ImzDeskWidgets.views import slice_node_id

            self.crop_roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", "Crop")
            self.crop_roi.CreateDefaultDisplayNodes()
            display = self.crop_roi.GetDisplayNode()
            display.SetFillOpacity(0.0)
            display.SetPropertiesLabelVisibility(False)
            display.SetSelectedColor(1.0, 1.0, 1.0)
            display.SetColor(1.0, 1.0, 1.0)
            red = slice_node_id("Red")
            if red:
                display.SetViewNodeIDs([red])
        return self.crop_roi

    def _place_roi(self, crop) -> None:
        from ImzDeskLib.geometry import crop_to_ras

        (r, a), (rr, ra) = crop_to_ras(crop, self.spacing_mm(self.image.mpp))
        roi = self._roi()
        roi.SetXYZ(r, a, 0.0)
        roi.SetRadiusXYZ(rr, ra, max(rr, ra))

    def edit_crop(self) -> None:
        """Show an editable box around the current crop (or the whole image)."""
        c = self.image.crop
        h, w = self.image.shape
        self._place_roi((c.y0, c.x0, c.y1, c.x1) if c else (0, 0, h, w))
        self.crop_roi.SetLocked(False)
        self.crop_roi.GetDisplayNode().SetHandlesInteractive(True)
        self.crop_roi.SetDisplayVisibility(True)

    def apply_crop(self) -> bool:
        """Save the crop given by the box and lock the box; returns whether the crop changed.

        A box around the whole image clears the crop.
        """
        from ImzDeskLib.geometry import ras_to_crop

        if self.crop_roi is None or not slicer.mrmlScene.IsNodePresent(self.crop_roi):
            return False
        bounds = [0.0] * 6
        self.crop_roi.GetRASBounds(bounds)
        crop = ras_to_crop(bounds[:4], self.spacing_mm(self.image.mpp), self.image.shape)
        h, w = self.image.shape
        new = None if crop == (0, 0, h, w) else crop
        c = self.image.crop
        old = (c.y0, c.x0, c.y1, c.x1) if c is not None else None
        if new != old:
            self.image.save_crop(new)
        if self.image.crop is None:
            self._remove_roi()
        self._crop_changed()
        return new != old

    def cancel_crop(self) -> None:
        """Stop editing the crop without saving the box."""
        if self.image is not None and self.image.crop is not None:
            self.show_crop_outline()
        else:
            self._remove_roi()

    def _remove_roi(self) -> None:
        if self.crop_roi is not None and slicer.mrmlScene.IsNodePresent(self.crop_roi):
            slicer.mrmlScene.RemoveNode(self.crop_roi)
        self.crop_roi = None

    def clear_crop(self) -> None:
        """Use the whole image again."""
        self.image.save_crop(None)
        self._remove_roi()
        self._crop_changed()

    def show_crop_outline(self) -> None:
        """Draw the stored crop as a locked box."""
        c = self.image.crop
        if c is None:
            return
        self._place_roi((c.y0, c.x0, c.y1, c.x1))
        self.crop_roi.SetLocked(True)
        self.crop_roi.GetDisplayNode().SetHandlesInteractive(False)

    def _crop_changed(self) -> None:
        if self.image.crop is not None:
            self.show_crop_outline()
        self._window(self.volume_node, self._scalar)

    # -- labels ----------------------------------------------------------------------------
    def classes(self) -> list:
        """Classes shown for the current image."""
        from ImzDeskLib.workspace import merge_classes

        labels = self.image.labels
        return merge_classes(
            self.image.label_classes,
            self.workspace.settings.classes if self.workspace else [],
            set(np.unique(labels).tolist()),
        )

    def create_segmentation(self, name: str) -> slicer.vtkMRMLSegmentationNode:
        """A segmentation with one segment per class, filled from the label file."""
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
        node.CreateDefaultDisplayNodes()
        node.SetReferenceImageGeometryParameterFromVolumeNode(self.volume_node)
        self._apply_label_opacity(node.GetDisplayNode())
        # labels belong to the MSI: keep them out of the optical (yellow) view
        from ImzDeskWidgets.views import slice_node_id

        red = slice_node_id("Red")
        if red:
            node.GetDisplayNode().SetViewNodeIDs([red])
        segmentation = node.GetSegmentation()
        labels = self.image.labels
        for c in self.classes():
            sid = f"{SEGMENT_PREFIX}{c.id}"
            segmentation.AddEmptySegment(sid, c.name, hex_to_rgb(c.color))
            mask = labels == c.id
            if mask.any():
                slicer.util.updateSegmentBinaryLabelmapFromArray(
                    mask[np.newaxis].astype(np.uint8), node, sid, self.volume_node
                )
        return node

    def labels_from_segmentation(self) -> tuple[np.ndarray, list]:
        """Label raster and classes for the segments currently in the scene.

        Segments created in the editor get a new class id, which they keep
        until the image is closed. Where segments overlap, the later wins;
        pixels in no segment are unlabeled (255).
        """
        from imzdesk import UNLABELED, LabelClass

        segmentation = self.segmentation_node.GetSegmentation()
        labels = np.full(self.image.shape, UNLABELED, np.uint8)
        classes = []
        for sid, cid in self.segment_class_ids():
            segment = segmentation.GetSegment(sid)
            classes.append(
                LabelClass(id=cid, name=segment.GetName(), color=rgb_to_hex(segment.GetColor()))
            )
            arr = slicer.util.arrayFromSegmentBinaryLabelmap(
                self.segmentation_node, sid, self.volume_node
            )
            if arr is not None:
                labels[arr[0] > 0] = cid
        return labels, classes

    def write_labels(self, labels: np.ndarray, current: np.ndarray | None = None) -> None:
        """Make the segments match the label raster ``labels``.

        Only the segments whose pixels differ from ``current`` (by default, the
        raster of the segments now) are written.
        """
        if current is None:
            current, _classes = self.labels_from_segmentation()
        for sid, cid in self.segment_class_ids():
            pixels = labels == cid
            if np.array_equal(pixels, current == cid):
                continue
            slicer.util.updateSegmentBinaryLabelmapFromArray(
                pixels[None].astype(np.uint8), self.segmentation_node, sid, self.volume_node
            )

    def segment_class_ids(self) -> list[tuple[str, int]]:
        """``(segment id, class id)`` of every segment, in the editor's order.

        Segments created in the editor get a new class id, which they keep
        until the image is closed.
        """
        segmentation = self.segmentation_node.GetSegmentation()
        settings = self.workspace.settings if self.workspace else None
        out, taken = [], set()
        for i in range(segmentation.GetNumberOfSegments()):
            sid = segmentation.GetNthSegmentID(i)
            if sid.startswith(SEGMENT_PREFIX) and sid[len(SEGMENT_PREFIX) :].isdigit():
                taken.add(int(sid[len(SEGMENT_PREFIX) :]))
        taken |= set(self._new_ids.values())
        for i in range(segmentation.GetNumberOfSegments()):
            sid = segmentation.GetNthSegmentID(i)
            if sid.startswith(SEGMENT_PREFIX) and sid[len(SEGMENT_PREFIX) :].isdigit():
                cid = int(sid[len(SEGMENT_PREFIX) :])
            elif sid in self._new_ids:
                cid = self._new_ids[sid]
            else:
                cid = settings.next_class_id(taken) if settings else max(taken | {0}) + 1
                self._new_ids[sid] = cid
                taken.add(cid)
            out.append((sid, cid))
        return out

    def move_class(self, segment_id: str, delta: int) -> bool:
        """Move a class up (``delta < 0``) or down the list, here and in the workspace.

        Returns whether it moved.
        """
        from ImzDeskLib.workspace import reorder_classes

        node = self.segmentation_node
        if node is None or not segment_id:
            return False
        segmentation = node.GetSegmentation()
        index = segmentation.GetSegmentIndex(segment_id)
        target = index + delta
        if index < 0 or not 0 <= target < segmentation.GetNumberOfSegments():
            return False
        if BACKGROUND_SEGMENT in (segment_id, segmentation.GetNthSegmentID(target)):
            return False  # Background stays first
        segmentation.SetSegmentIndex(segment_id, target)
        if self.workspace is not None:
            settings = self.workspace.settings
            order = [cid for _sid, cid in self.segment_class_ids()]
            reordered = reorder_classes(settings.classes, order)
            if [c.id for c in reordered] != [c.id for c in settings.classes]:
                settings.classes = reordered
                self.workspace.save_settings(settings)
        return True

    def set_label_opacity(self, opacity: float) -> None:
        """Opacity of the painted labels, fill and outline."""
        self.label_opacity = float(opacity)
        node = self.segmentation_node
        if node is not None and node.GetDisplayNode() is not None:
            self._apply_label_opacity(node.GetDisplayNode())

    def _apply_label_opacity(self, display) -> None:
        display.SetOpacity2DFill(self.label_opacity)
        display.SetOpacity2DOutline(self.label_opacity)

    def has_unsaved_labels(self) -> bool:
        if self.image is None or self.segmentation_node is None:
            return False
        if not slicer.mrmlScene.IsNodePresent(self.segmentation_node):
            return False
        labels, _classes = self.labels_from_segmentation()
        return not np.array_equal(labels, self.image.labels)

    def save_labels(self) -> None:
        """Write the label raster and the classes it uses (Background always).

        Classes new to the workspace are added to it; renamed or recoloured
        ones are changed there and in the other images' label files.
        """
        from imzdesk import BACKGROUND

        labels, classes = self.labels_from_segmentation()
        used = set(np.unique(labels).tolist()) | {BACKGROUND}
        self.image.save_labels(labels, [c for c in classes if c.id in used])
        self._labels_cache = (labels, {c.id: c.name for c in classes})
        if self.workspace is not None:
            settings = self.workspace.settings
            by_id = {c.id: c for c in settings.classes}
            changed = [c for c in classes if c.id in by_id and by_id[c.id] != c]
            added = [c for c in classes if c.id not in by_id]
            if changed or added:
                for c in changed + added:
                    by_id[c.id] = c
                settings.classes = list(by_id.values())
                self.workspace.save_settings(settings)
            if changed:
                self.workspace.update_image_classes(changed, skip=self.image.path)

    def set_segmentation_visible(self, on: bool) -> None:
        """Show or hide the painted labels."""
        node = self.segmentation_node
        if node is not None and node.GetDisplayNode() is not None:
            node.GetDisplayNode().SetVisibility(on)

    # -- predictions -----------------------------------------------------------------------
    def show_prediction(self, raster: np.ndarray, name: str) -> None:
        """Show a predicted label raster as a label layer over the image."""
        self.remove_prediction()
        scene = slicer.mrmlScene
        colors = scene.AddNewNodeByClass("vtkMRMLColorTableNode", f"{name} colors")
        colors.SetTypeToUser()
        colors.SetNumberOfColors(256)
        for i in range(256):
            colors.SetColor(i, "", 0.0, 0.0, 0.0, 0.0)  # 255 (no prediction) stays clear
        for c in self.classes():
            r, g, b = hex_to_rgb(c.color)
            colors.SetColor(c.id, c.name, r, g, b, 1.0)
        node = scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", name)
        slicer.util.updateVolumeFromArray(node, np.asarray(raster, np.uint8)[np.newaxis])
        self.place_volume(node, self.spacing_mm(self.image.mpp))
        node.CreateDefaultDisplayNodes()
        node.GetDisplayNode().SetAndObserveColorNodeID(colors.GetID())
        self.prediction_node, self.prediction_colors = node, colors
        comp = self.red_composite()
        if comp is not None:
            comp.SetLabelVolumeID(node.GetID())
            comp.SetLabelOpacity(max(self.label_opacity, 0.3))

    def remove_prediction(self) -> None:
        for node in (self.prediction_node, self.prediction_colors):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        self.prediction_node = self.prediction_colors = None

    # -- metadata --------------------------------------------------------------------------
    def save_metadata(self, subject_id: str, fields: dict[str, str]) -> None:
        from imzdesk import ImageMetadata

        self.image.save_metadata(ImageMetadata(subject_id=subject_id, fields=fields))


#
# Test
#


def write_test_imzml(path: Path, shape=(6, 8), mpp=(25.0, 50.0)) -> Path:
    """Write a tiny continuous-mode imzML with two tissue types.

    Spectrum ``(y, x)`` has a peak at m/z 200 of height ``1 + 10 * y + x``, and
    a peak of height 50 at m/z 100 in the left half or at m/z 300 in the right half.
    """
    import uuid

    h, w = shape
    mz = np.array([100.0, 200.0, 300.0], dtype=np.float32)
    ibd = path.with_suffix(".ibd")
    uid = uuid.uuid4()
    blob = bytearray(uid.bytes)
    mz_offset = len(blob)
    blob += mz.tobytes()
    spectra = []
    for y in range(h):
        for x in range(w):
            left = x < w // 2
            inten = np.array([50.0 * left, 1 + 10 * y + x, 50.0 * (not left)], dtype=np.float32)
            spectra.append((x + 1, y + 1, len(blob), float(inten.sum())))
            blob += inten.tobytes()
    ibd.write_bytes(bytes(blob))
    items = []
    for i, (x, y, off, tic) in enumerate(spectra):
        items.append(f"""
<spectrum id="s{i}" defaultArrayLength="0" index="{i}">
 <referenceableParamGroupRef ref="spectrum"/>
 <cvParam cvRef="MS" accession="MS:1000285" name="total ion current" value="{tic}"/>
 <scanList count="1"><scan>
  <cvParam cvRef="IMS" accession="IMS:1000050" name="position x" value="{x}"/>
  <cvParam cvRef="IMS" accession="IMS:1000051" name="position y" value="{y}"/>
 </scan></scanList>
 <binaryDataArrayList count="2">
  <binaryDataArray encodedLength="0"><referenceableParamGroupRef ref="mzArray"/>
   <cvParam cvRef="IMS" accession="IMS:1000103" name="external array length" value="3"/>
   <cvParam cvRef="IMS" accession="IMS:1000102" name="external offset" value="{mz_offset}"/>
   <binary/></binaryDataArray>
  <binaryDataArray encodedLength="0"><referenceableParamGroupRef ref="intensityArray"/>
   <cvParam cvRef="IMS" accession="IMS:1000103" name="external array length" value="3"/>
   <cvParam cvRef="IMS" accession="IMS:1000102" name="external offset" value="{off}"/>
   <binary/></binaryDataArray>
 </binaryDataArrayList>
</spectrum>""")
    path.write_text(
        f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1">
<fileDescription><fileContent>
 <cvParam cvRef="IMS" accession="IMS:1000030" name="continuous"/>
 <cvParam cvRef="IMS" accession="IMS:1000080" name="universally unique identifier" value="{{{uid}}}"/>
 <cvParam cvRef="MS" accession="MS:1000128" name="profile spectrum"/>
</fileContent></fileDescription>
<referenceableParamGroupList count="3">
 <referenceableParamGroup id="spectrum"><cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/></referenceableParamGroup>
 <referenceableParamGroup id="mzArray">
  <cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/>
  <cvParam cvRef="MS" accession="MS:1000521" name="32-bit float"/>
  <cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>
 </referenceableParamGroup>
 <referenceableParamGroup id="intensityArray">
  <cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/>
  <cvParam cvRef="MS" accession="MS:1000521" name="32-bit float"/>
  <cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>
 </referenceableParamGroup>
</referenceableParamGroupList>
<scanSettingsList count="1"><scanSettings id="ss">
 <cvParam cvRef="IMS" accession="IMS:1000042" name="max count of pixels x" value="{w}"/>
 <cvParam cvRef="IMS" accession="IMS:1000043" name="max count of pixels y" value="{h}"/>
 <cvParam cvRef="IMS" accession="IMS:1000046" name="pixel size (x)" value="{mpp[1]}"/>
 <cvParam cvRef="IMS" accession="IMS:1000047" name="pixel size y" value="{mpp[0]}"/>
</scanSettings></scanSettingsList>
<run id="run"><spectrumList count="{len(spectra)}">{"".join(items)}
</spectrumList></run>
</mzML>
""",
        encoding="ISO-8859-1",
    )
    return path


class ImzDeskTest(ScriptedLoadableModuleTest):
    """End-to-end checks of the logic in a real Slicer scene."""

    def setUp(self):
        import tempfile

        slicer.mrmlScene.Clear()
        self.root = Path(tempfile.mkdtemp(prefix="imzdesk-test-"))

    def runTest(self):
        for test in (
            self.test_load_annotate_save,
            self.test_display_crop_spectrum_wand,
            self.test_optical_registration,
            self.test_modeling,
            self.test_widget,
        ):
            self.setUp()
            test()
        self.delayDisplay("Test passed")

    def _workspace(self, n=1):
        from imzdesk import Image, ImageMetadata

        paths = []
        for i in range(n):
            (self.root / f"cohort{i}").mkdir()
            path = write_test_imzml(self.root / f"cohort{i}" / f"s{i}.imzML")
            Image(path).save_metadata(ImageMetadata(subject_id=f"P{i}"))
            paths.append(path)
        logic = ImzDeskLogic()
        logic.open_workspace(self.root)
        return logic, paths

    def test_load_annotate_save(self):
        from imzdesk import UNLABELED, Image, LabelClass

        logic, (path,) = self._workspace()
        labels = np.full((6, 8), UNLABELED, np.uint8)
        labels[1:3, 2:5] = 2
        labels[0] = 0  # Background
        Image(path).save_labels(labels, [LabelClass(id=2, name="Tumour", color="#FF0000")])
        entries = logic.workspace.scan()
        self.assertEqual([e.id for e in entries], ["cohort0/s0.imzML"])
        logic.load(entries[0])

        vol = logic.volume_node
        arr = slicer.util.arrayFromVolume(vol)
        self.assertEqual(arr.shape, (1, 6, 8))
        self.assertEqual(arr[0, 4, 3], 1 + 10 * 4 + 3 + 50)
        np.testing.assert_allclose(vol.GetSpacing()[:2], (0.05, 0.025))
        # pixel (y=4, x=3) sits at RAS (-x * sx, -y * sy, 0)
        ijk_to_ras = vtk.vtkMatrix4x4()
        vol.GetIJKToRASMatrix(ijk_to_ras)
        ras = ijk_to_ras.MultiplyPoint((3, 4, 0, 1))
        np.testing.assert_allclose(ras[:3], (-0.15, -0.1, 0.0), atol=1e-9)
        self.assertEqual(logic.ras_to_pixel(ras[:3]), (4, 3))
        self.assertIsNone(logic.ras_to_pixel((1.0, 1.0, 0.0)))

        seg = logic.segmentation_node.GetSegmentation()
        names = [seg.GetNthSegment(i).GetName() for i in range(seg.GetNumberOfSegments())]
        # Background (0) always, first; Tumour only this image knows so far
        self.assertEqual(names, ["Background", "Tumour"])
        self.assertEqual(seg.GetNthSegmentID(0), BACKGROUND_SEGMENT)
        self.assertFalse(logic.has_unsaved_labels())
        self.assertFalse(logic.move_class(BACKGROUND_SEGMENT, 1))  # Background stays first
        self.assertFalse(logic.move_class(seg.GetNthSegmentID(1), -1))

        sid = seg.AddEmptySegment("", "Necrosis", (0.0, 0.0, 1.0))
        mask = np.zeros((1, 6, 8), np.uint8)
        mask[0, 5, :] = 1
        slicer.util.updateSegmentBinaryLabelmapFromArray(mask, logic.segmentation_node, sid, vol)
        self.assertTrue(logic.has_unsaved_labels())
        logic.save_labels()
        self.assertFalse(logic.has_unsaved_labels())

        saved = Image(path)
        new_id = next(c.id for c in saved.label_classes if c.name == "Necrosis")
        self.assertEqual(new_id, 1)  # the workspace's first free id
        self.assertTrue((saved.labels[5] == new_id).all())
        self.assertTrue((saved.labels[1:3, 2:5] == 2).all())
        self.assertTrue((saved.labels[0] == 0).all() and saved.labels[3, 0] == UNLABELED)
        ws_names = [c.name for c in logic.workspace.settings.classes]
        self.assertEqual(ws_names, ["Background", "Tumour", "Necrosis"])

        # an empty class is listed by the workspace, not in the image's file
        seg.AddEmptySegment("", "Stroma", (0.5, 0.5, 0.0))
        logic.save_labels()
        self.assertNotIn("Stroma", [c.name for c in Image(path).label_classes])
        self.assertIn("Stroma", [c.name for c in logic.workspace.settings.classes])

        logic.close_image()
        self.assertIsNone(logic.image)

    def test_display_crop_spectrum_wand(self):
        from ImzDeskLib.processing import RgbParams
        from ImzDeskLib.wand import intensity_wand, spectral_wand

        logic, _paths = self._workspace()
        logic.load(logic.workspace.scan()[0])
        image = logic.image

        ion = logic.ion_values(200.0, 0.5)
        np.testing.assert_allclose(ion[4, 3], 1 + 10 * 4 + 3)
        logic.show_scalar(ion, "m/z 200")
        np.testing.assert_allclose(slicer.util.arrayFromVolume(logic.volume_node)[0], ion)
        logic.show_tic()

        from ImzDeskLib.features import false_rgb

        rgb = false_rgb(image, logic.cache, RgbParams())
        logic.set_rgb(rgb, RgbParams())
        logic.show_rgb()
        self.assertIs(logic.background_node(), logic.rgb_node)
        self.assertEqual(slicer.util.arrayFromVolume(logic.rgb_node).shape, (1, 6, 8, 3))
        self.assertEqual(logic.displayed_values().shape, (6, 8, 3))

        # crop through the ROI box
        logic.edit_crop()
        from ImzDeskLib.geometry import crop_to_ras

        (r, a), (rr, ra) = crop_to_ras((1, 2, 4, 6), logic.spacing_mm(image.mpp))
        logic.crop_roi.SetXYZ(r, a, 0)
        logic.crop_roi.SetRadiusXYZ(rr, ra, rr)
        logic.apply_crop()
        c = image.crop
        self.assertEqual((c.y0, c.x0, c.y1, c.x1), (1, 2, 4, 6))
        logic.clear_crop()
        self.assertIsNone(image.crop)
        self.assertIsNone(logic.crop_roi)

        # spectra
        logic.spectrum.show_pixel(2, 3)
        self.assertEqual(logic.spectrum.pixel, (2, 3))
        table = slicer.util.arrayFromTableColumn(logic.spectrum.table, "Intensity")
        np.testing.assert_allclose(table, [50, 24, 0])
        mz, mean = logic.mean_spectrum()
        self.assertEqual(mz.shape, mean.shape)
        logic.spectrum.show_mean(mz, mean)
        point = logic.spectrum.ensure_point()
        point.AddControlPoint(-0.25, -0.1, 0)  # pixel (y=4, x=5)
        self.assertEqual(logic.spectrum.pixel, (4, 5))

        # magic wand: spectra of the left half are alike, unlike the right half
        features = logic.wand_features()
        mask = spectral_wand(features, image.pixel_index, (0, 0), 0.6, contiguous=False)
        self.assertTrue(mask[:, :4].all())
        self.assertFalse(mask[:, 4:].any())
        logic.show_tic()
        values = logic.displayed_values()
        self.assertTrue(intensity_wand(values, (0, 0), 0.05)[0, 0])
        logic.close_image()

    def test_optical_registration(self):
        from PIL import Image as PILImage

        from imzdesk import AffineTransform

        logic, (path,) = self._workspace()
        optical_path = path.with_name("s0_optical.png")
        pixels = np.zeros((60, 80, 3), np.uint8)
        pixels[:, :40] = (200, 50, 50)
        PILImage.fromarray(pixels).save(optical_path)
        entry = logic.workspace.scan()[0]
        self.assertEqual(entry.optical_candidates()[0].name, "s0_optical.png")
        logic.load(entry)
        logic.image.link_optical(optical_path)

        data, downsample = logic.optical.read()
        self.assertEqual(data.shape, (60, 80, 3))
        logic.optical.load(data, downsample)
        self.assertTrue(logic.optical.loaded)

        # three pairs: optical (y, x) = 10 × MSI (y, x)
        from ImzDeskLib.geometry import spacing_mm, yx_to_ras

        msi_m = yx_to_ras(spacing_mm(logic.image.mpp))
        opt_m = yx_to_ras(logic.optical.level0_spacing)
        for yx in ((1, 1), (4, 2), (2, 6)):
            r, a, _1 = msi_m @ [*yx, 1]
            logic.optical.msi_points.AddControlPoint(r, a, 0)
            r, a, _1 = opt_m @ [10 * yx[0], 10 * yx[1], 1]
            logic.optical.optical_points.AddControlPoint(r, a, 0)
        landmarks, result = logic.optical.fit("affine")
        self.assertEqual(len(landmarks.landmarks), 3)
        np.testing.assert_allclose(result.transform.matrix, np.diag([0.1, 0.1, 1.0]), atol=1e-6)
        logic.optical.update_transform(result.transform)
        # the registered optical pixel (20, 30) lands on MSI pixel (2, 3)
        m = slicer.util.arrayFromTransformMatrix(logic.optical.transform_node)
        opt_ras = np.array([*(opt_m @ [20, 30, 1])[:2], 0, 1])
        msi_ras = m @ opt_ras
        self.assertEqual(logic.ras_to_pixel(msi_ras[:3]), (2, 3))

        logic.image.save_transform(result.transform)
        from ImzDeskLib.registration import load_landmarks, save_landmarks

        save_landmarks(logic.image, landmarks)
        logic.optical.clear()
        logic.optical.load(data, downsample)  # landmarks come back
        self.assertEqual(logic.optical.msi_points.GetNumberOfControlPoints(), 3)
        self.assertEqual(load_landmarks(logic.image).kind, "affine")
        self.assertIsInstance(logic.image.transform, AffineTransform)

        # landmarks are removed one by one from the table (its right-click menu)
        from ImzDeskWidgets.optical import OpticalPage

        class Controller:  # the workbench, reduced to its logic
            def __init__(self, logic):
                self.logic = logic

            def __getattr__(self, _name):
                return lambda *args, **kwargs: None

        page = OpticalPage(Controller(logic))
        page.refresh_table()
        self.assertEqual(page.table.rowCount, 3)
        page.remove_pairs({0, 2})  # the last first, so the indices hold
        kept = logic.optical.landmark_set("affine").landmarks
        self.assertEqual(len(kept), 1)
        self.assertEqual((kept[0].msi, kept[0].optical), ((4.0, 2.0), (40.0, 20.0)))
        page._save_timer.stop()
        logic.optical.clear()
        logic.optical.load(data, downsample)  # the stored three again

        # a second optical image starts unregistered, without landmarks; switching
        # back brings the first one's registration and landmarks back
        second = path.with_name("s0_ihc.png")
        PILImage.fromarray(pixels[::2, ::2].copy()).save(second)
        logic.image.link_optical(second)
        logic.optical.clear()
        logic.optical.load(*logic.optical.read())
        self.assertIsNone(logic.image.transform)
        self.assertEqual(logic.optical.msi_points.GetNumberOfControlPoints(), 0)
        logic.image.select_optical(optical_path)
        logic.optical.clear()
        logic.optical.load(*logic.optical.read())
        self.assertEqual(logic.optical.msi_points.GetNumberOfControlPoints(), 3)
        np.testing.assert_allclose(logic.image.transform.matrix, result.transform.matrix)
        self.assertEqual(
            [o.path.name for o in logic.image.opticals], ["s0_optical.png", "s0_ihc.png"]
        )
        logic.close_image()

    def test_modeling(self):
        from ImzDeskLib.modeling import Experiment, ExperimentSpec, runs_dir

        from imzdesk import Image

        logic, paths = self._workspace(2)
        labels = np.full((6, 8), 255, np.uint8)
        labels[:, :3] = 1
        labels[:, 5:] = 2
        for p in paths:
            Image(p).save_labels(labels)
        entries = logic.workspace.scan()
        spec = ExperimentSpec(images=[e.id for e in entries], classes=[1, 2], k=2)
        lookup = {e.id: (e.path, e.ibd_path) for e in entries}
        result = Experiment(spec, lookup, runs_dir(self.root)).run()
        self.assertGreater(result.report.pixel_accuracy, 0.99)
        logic.load(entries[0])
        logic.show_prediction(result.prediction(entries[0].id), "prediction")
        arr = slicer.util.arrayFromVolume(logic.prediction_node)
        self.assertEqual(arr.shape, (1, 6, 8))
        self.assertTrue((arr[0, :, :4] == 1).all())
        logic.remove_prediction()
        self.assertIsNone(logic.prediction_node)
        logic.close_image()

    def _wait(self, widget, condition=None, timeout: float = 60.0) -> None:
        """Let background jobs finish (and ``condition()`` become true)."""
        import time

        end = time.monotonic() + timeout
        while time.monotonic() < end:
            slicer.app.processEvents()
            time.sleep(0.01)
            if not widget.monitor.jobs and (condition is None or condition()):
                return
        self.fail("timed out waiting for background jobs")

    @staticmethod
    def _stroke(widget, pixels, shift=False, ctrl=False) -> None:
        """Drag the probe brush over ``pixels`` ``(y, x)``: through the MSI view's
        events when there is one, else in pixel coordinates."""
        from ImzDeskLib.geometry import spacing_mm, yx_to_ras

        brush = widget.probe_brush
        lm = slicer.app.layoutManager()
        red = lm.sliceWidget("Red") if lm is not None else None
        if red is None:
            mode = "grow" if ctrl else "add" if shift else "replace"
            brush.begin(pixels[0], mode)
            for yx in pixels[1:]:
                brush.extend(yx)
            brush.end()
            slicer.app.processEvents()
            return
        to_xy = vtk.vtkMatrix4x4()
        to_xy.DeepCopy(red.mrmlSliceNode().GetXYToRAS())
        to_xy.Invert()
        spacing = spacing_mm(widget.logic.image.mpp)

        class Interactor:
            position = (0, 0)

            def GetEventPosition(self):
                return self.position

            def GetShiftKey(self):
                return shift

            def GetControlKey(self):
                return ctrl

        iren = Interactor()
        for i, (y, x) in enumerate(pixels):
            r, a, _1 = yx_to_ras(spacing) @ [y, x, 1]
            px, py = to_xy.MultiplyPoint((r, a, 0, 1))[:2]
            iren.position = (round(px), round(py))
            event = "LeftButtonPressEvent" if i == 0 else "MouseMoveEvent"
            brush._on_event(red, iren, event)
        brush._on_event(red, iren, "LeftButtonReleaseEvent")
        slicer.app.processEvents()

    def test_widget(self):
        """Build the workbench, open a workspace and images, and use the main controls."""
        from imzdesk import Image, LabelClass

        _logic, paths = self._workspace(2)
        parent = slicer.qMRMLWidget()
        parent.setLayout(qt.QVBoxLayout())
        parent.setMRMLScene(slicer.mrmlScene)
        widget = ImzDeskWidget(parent)
        widget.setup()
        if widget.logic is None:  # dependencies missing: nothing more to test
            return
        widget.open_workspace(str(self.root))
        self.assertEqual(len(widget.entries), 2)
        self.assertEqual(len(widget.browser.items), 2)
        widget.open_entry(widget.entries[0])
        self._wait(widget, lambda: widget.logic.image is not None)
        self.assertEqual(widget.browser.current_id, widget.entries[0].id)

        # display: ion image, false RGB, contrast, spectra
        widget.display_page.ion_mz.value = 200.0
        widget.show_ion()
        self._wait(widget)
        ion = slicer.util.arrayFromVolume(widget.logic.volume_node)[0]
        self.assertEqual(ion[4, 3], 1 + 10 * 4 + 3)
        widget.set_clip(5.0, 95.0)
        self.assertEqual(widget.logic.clip, (5.0, 95.0))
        rgb = widget.display_page.rgb
        self.assertEqual(rgb.params().features, "bins")
        rgb.set_params(rgb.params().model_copy(update={"features": "ostanes"}))
        self.assertEqual(rgb.params().features, "ostanes")
        self.assertTrue(rgb.bins_box.isHidden())
        import ImzDeskWidgets.foundation as foundation_widgets

        ensure = foundation_widgets.ensure_foundation
        foundation_widgets.ensure_foundation = lambda: False  # e.g. PyTorch declined
        try:
            self.assertFalse(widget.compute_rgb(rgb.params()))
        finally:
            foundation_widgets.ensure_foundation = ensure
        rgb.set_params(rgb.params().model_copy(update={"features": "bins"}))
        self.assertFalse(rgb.bins_box.isHidden())
        # only the fields of the chosen stages are shown
        self.assertTrue(rgb.tsne_box.isHidden() and rgb.umap_box.isHidden())
        self.assertFalse(rgb.clip_box.isHidden())
        self.assertTrue(rgb.clusters_box.isHidden() and rgb.min_size_box.isHidden())
        update = {"method": "tsne", "n_components": 2, "clustering": "hdbscan"}
        rgb.set_params(rgb.params().model_copy(update=update))
        self.assertEqual(rgb.dims_spin.maximum, 3)
        self.assertFalse(rgb.tsne_box.isHidden())
        self.assertFalse(rgb.min_size_box.isHidden())
        self.assertTrue(rgb.clip_box.isHidden() and rgb.clusters_box.isHidden())
        self.assertEqual((rgb.params().n_components, rgb.params().clustering), (2, "hdbscan"))
        # PCA to four dimensions, two k-means clusters: two colours
        update = {"method": "pca", "n_components": 4, "clustering": "kmeans", "n_clusters": 2}
        rgb.set_params(rgb.params().model_copy(update=update))
        self.assertEqual(rgb.params().n_components, 4)
        self.assertFalse(rgb.clusters_box.isHidden())
        widget.compute_rgb(rgb.params())
        self._wait(widget, lambda: widget.logic.rgb_node is not None)
        shown = slicer.util.arrayFromVolume(widget.logic.rgb_node)[0]
        mask = widget.logic.image.mask
        self.assertEqual(len({tuple(c) for c in shown[mask]}), 2)
        rgb.set_params(rgb.params().model_copy(update={"n_components": 3, "clustering": "none"}))
        widget.compute_rgb(rgb.params())
        self._wait(widget, lambda: widget.logic.rgb_node is not None)
        widget.set_display("aggregate")
        self.assertEqual(widget.display_page.method(), "tic")
        self.assertFalse(widget.display_page.scalar_box.isHidden())
        widget.set_spectrum_visible(True)
        widget.show_mean_spectrum()
        self._wait(widget, lambda: widget.logic.spectrum.mean is not None)
        from ImzDeskLib.geometry import spacing_mm, yx_to_ras

        r, a, _1 = yx_to_ras(spacing_mm(widget.logic.image.mpp)) @ [2, 3, 1]
        widget._on_click("Red", (r, a, 0.0), False)  # navigate: clicks do not probe
        self.assertEqual(widget.logic.spectrum.probes, [])
        widget.set_tool("probe")
        self.assertEqual(widget.inspector.current, "probing")
        self.assertTrue(widget.probe_brush.active)
        self._stroke(widget, [(2, 3)])
        self._stroke(widget, [(4, 5)], shift=True)
        spectrum = widget.logic.spectrum
        self.assertEqual([(p.y, p.x) for p in spectrum.probes], [(2, 3), (4, 5)])
        self.assertTrue(widget.probing_page.mean_button.checked)
        self.assertEqual(widget.probing_page.list.count, 2)
        # a plain stroke replaces the probes; Ctrl grows the selected one
        self._stroke(widget, [(1, 0), (1, 2)])
        self._stroke(widget, [(2, 0)], ctrl=True)
        self.assertEqual(len(spectrum.probes), 1)
        region = spectrum.probes[0]
        self.assertEqual(np.argwhere(region.mask).tolist(), [[1, 0], [1, 1], [1, 2], [2, 0]])
        intensity = slicer.util.arrayFromTableColumn(region.spectrum.table, "Intensity")
        np.testing.assert_allclose(intensity, [50, (11 + 12 + 13 + 21) / 4, 0])
        seg = spectrum.segmentation.GetSegmentation()
        self.assertIsNotNone(seg.GetSegment(region.segment_id))
        self.assertIsNone(seg.GetSegment(spectrum.PREVIEW))
        # compare the left half with the right half
        left = np.zeros((6, 8), bool)
        left[:, :4] = True
        widget.add_probe_region(left, "replace")
        widget.add_probe_region(~left, "add")
        page = widget.probing_page
        self.assertEqual(page.a_combo.count, 2)
        page.width_spin.value = 1.0
        widget.compare_probes()
        self._wait(widget, lambda: page.result is not None)
        volcano = page.result[0]
        hits = volcano.significant(0.05, 1.0)
        self.assertEqual(volcano.mz[hits & (volcano.log2_fc > 0)].round().tolist(), [100.0])
        self.assertEqual(volcano.mz[hits & (volcano.log2_fc < 0)].round().tolist(), [300.0])
        self.assertEqual(page.table.rowCount, 2)
        page._on_table_click(0, 0)  # a peak's ion image
        self._wait(widget)
        self.assertEqual(widget.display_page.method(), "ion")
        widget.set_display("aggregate")
        page.list.setCurrentRow(0)
        removed = spectrum.probes[0]
        self.assertIs(spectrum.selected, removed)
        widget.delete_selection()  # the Probing page is shown: Delete removes the probe
        self.assertEqual(len(spectrum.probes), 1)
        self.assertIsNone(seg.GetSegment(removed.segment_id))
        self.assertIsNotNone(seg.GetSegment(spectrum.probes[0].segment_id))
        self.assertIn("compare again", page.status.text)
        widget.clear_probes()
        self.assertEqual(spectrum.probes, [])
        self.assertEqual(seg.GetNumberOfSegments(), 0)
        self._stroke(widget, [(2, 3)])
        self._stroke(widget, [(4, 5)], shift=True)
        self.assertEqual([(p.y, p.x) for p in spectrum.probes], [(2, 3), (4, 5)])
        # the eye hides the probes on the image; painting shows them again
        page.visible_button.click()
        self.assertFalse(spectrum.regions_visible)
        self.assertFalse(spectrum.segmentation.GetDisplayNode().GetVisibility())
        self.assertFalse(any(p.marker.GetDisplayNode().GetVisibility() for p in spectrum.probes))
        self.assertFalse(page.visible_button.checked)
        self._stroke(widget, [(0, 0)], shift=True)
        self.assertTrue(spectrum.regions_visible and page.visible_button.checked)
        self.assertTrue(spectrum.segmentation.GetDisplayNode().GetVisibility())
        self.assertTrue(all(p.marker.GetDisplayNode().GetVisibility() for p in spectrum.probes))
        widget.remove_probe(spectrum.probes[-1])
        # normalised spectra: each divided by its own total
        widget.set_spectrum_normalization("tic")
        series = widget.logic.spectrum.probes[0].spectrum
        self.assertAlmostEqual(float(series.intensity.sum()), 1.0, places=4)
        widget.set_spectrum_normalization(None)
        self.assertGreater(float(series.intensity.sum()), 1.0)
        # a click on the plot shows the ion image at that m/z
        widget.show_ion_at(200.0)
        self._wait(widget)
        self.assertEqual(widget.display_page.mode.value, "select")
        self.assertEqual(widget.display_page.method(), "ion")
        self.assertEqual(widget.logic.spectrum.marker_mz, 200.0)
        widget.set_display("aggregate")
        self.assertIsNone(widget.logic.spectrum.marker_mz)
        widget.set_mean_visible(False)
        self.assertFalse(widget.probing_page.mean_button.checked)
        widget.set_tool("navigate")
        self.assertEqual(widget.logic.pixel_value(2, 3), f"TIC {1 + 10 * 2 + 3 + 50:.4g}")

        # the tools may paint anywhere; class locks are enforced after each edit
        page = widget.labels_page
        page.ensure_editor_node()
        editor_node = page.editor.mrmlSegmentEditorNode()
        everywhere = slicer.vtkMRMLSegmentationNode.EditAllowedEverywhere
        self.assertEqual(editor_node.GetMaskMode(), everywhere)
        self.assertEqual(
            editor_node.GetOverwriteMode(), slicer.vtkMRMLSegmentEditorNode.OverwriteAllSegments
        )

        # labeling a mask (the slide's background) goes through the wand's apply
        seg_node = widget.logic.segmentation_node
        segmentation = seg_node.GetSegmentation()
        first = segmentation.GetNthSegmentID(0)
        second = segmentation.AddEmptySegment("", "Second", (0.0, 0.5, 1.0))
        page.editor.setCurrentSegmentID(first)
        self.assertEqual(page.current_class(), segmentation.GetSegment(first).GetName())
        rows = np.zeros((6, 8), bool)
        rows[2:4] = True
        self.assertTrue(page.label_selected(rows))

        def labelled(sid):
            vol = widget.logic.volume_node
            return slicer.util.arrayFromSegmentBinaryLabelmap(seg_node, sid, vol)[0] > 0

        self.assertTrue(labelled(first)[2:4].all())
        # a locked class keeps its pixels: painting another class over it, or
        # removing pixels from it, leaves them alone
        page.set_locked(first, True)
        self.assertTrue(page.is_locked(first) and not page.is_locked(second))
        view = page._table_view
        column = page.table.model().statusColumn
        locks = [view.indexWidget(view.model().index(r, column)) for r in range(2)]
        self.assertEqual([lock.checked for lock in locks], [True, False])
        page.editor.setCurrentSegmentID(second)
        more = np.zeros((6, 8), bool)
        more[3:5] = True
        page.label_selected(more)
        self.assertTrue(labelled(first)[3].all() and labelled(second)[4].all())
        self.assertFalse(labelled(second)[3].any())
        page.editor.setCurrentSegmentID(first)
        page.label_selected(rows, remove=True)
        self.assertTrue(labelled(first)[2:4].all())
        page.editor.setCurrentSegmentID(second)
        locks[0].click()  # the row's lock button unlocks it
        self.assertFalse(page.is_locked(first))
        page.label_selected(more)
        self.assertTrue(labelled(second)[3].all() and not labelled(first)[3].any())
        # undo takes back what was done, even from a class locked since
        page.set_locked(second, True)
        page.undo()
        self.assertTrue(labelled(first)[3].all() and not labelled(second)[3].any())
        page.set_locked(second, False)
        segmentation.RemoveSegment(second)
        page.editor.setCurrentSegmentID(first)

        # marquee and lasso: one effect, the shape picked per tool (driven here without a view)
        widget.set_tool_variant("marquee", "ellipse")
        self.assertEqual(widget.tool, "marquee")
        self.assertEqual(page.editor.activeEffect().parameter("Shape"), "ellipse")
        widget.cycle_tool_variant("marquee")
        self.assertEqual(widget.tool_variants["marquee"], "rectangle")
        self.assertEqual(page.editor.activeEffect().parameter("Shape"), "rectangle")
        effect = page._selection()
        effect.active, effect.start, effect.current = "rectangle", (1.2, 0.8), (1.0, 3.4)
        self.assertTrue(page.finish_shape())
        self.assertTrue(labelled(first)[1, 1:4].all())
        self.assertFalse(labelled(first)[1, 0] or labelled(first)[1, 4])
        widget.set_tool_variant("lasso", "polygon")
        effect = page._selection()
        effect.active = "polygon"
        effect.points = [(4.5, 4.5), (4.5, 7.5), (5.5, 7.5), (5.5, 4.5), (5.0, 4.0)]
        widget.delete_selection()  # Delete removes the last corner
        self.assertEqual(len(effect.points), 4)
        widget.confirm()  # Enter closes the outline
        self.assertFalse(effect.drawing())
        self.assertTrue(labelled(first)[5, 5:8].all() and not labelled(first)[5, 4])
        effect.active, effect.points = "polygon", [(0.5, 0.5), (0.5, 7.5), (5.5, 7.5)]
        widget.escape()  # Esc drops the shape, the tool stays
        self.assertFalse(effect.drawing())
        self.assertEqual(widget.tool, "lasso")
        self.assertFalse(labelled(first)[1, 6])
        widget.set_tool("navigate")

        # Background keeps its name and cannot be removed
        segmentation.GetSegment(BACKGROUND_SEGMENT).SetName("Glass")
        self.assertEqual(segmentation.GetSegment(BACKGROUND_SEGMENT).GetName(), "Background")
        confirm, error = slicer.util.confirmOkCancelDisplay, slicer.util.errorDisplay
        slicer.util.confirmOkCancelDisplay = lambda *a, **k: True
        slicer.util.errorDisplay = lambda *a, **k: None
        try:
            page.editor.setCurrentSegmentID(BACKGROUND_SEGMENT)
            page._on_remove()
        finally:
            slicer.util.confirmOkCancelDisplay, slicer.util.errorDisplay = confirm, error
        self.assertIsNotNone(segmentation.GetSegment(BACKGROUND_SEGMENT))

        # labels and metadata are saved automatically
        node = widget.logic.segmentation_node
        sid = node.GetSegmentation().GetNthSegmentID(0)
        mask = np.zeros((1, 6, 8), np.uint8)
        mask[0, 0, :] = 1
        slicer.util.updateSegmentBinaryLabelmapFromArray(mask, node, sid, widget.logic.volume_node)
        self.assertTrue(widget._label_timer.isActive())
        widget.metadata_page.subject_edit.text = "P9"
        widget.metadata_page._changed()
        widget.flush_saves()
        saved = Image(paths[0])
        self.assertTrue((saved.labels[0] == 0).all())  # the first class is Background
        self.assertEqual(saved.metadata.subject_id, "P9")
        self.assertIsNotNone(widget.logic.class_at(0, 0))

        # tools, modes and image navigation
        widget.set_tool("crop")
        self.assertIsNotNone(widget.logic.crop_roi)
        widget.escape()
        self.assertEqual(widget.tool, "navigate")
        self.assertIsNone(widget.logic.image.crop)
        ws = widget.logic.workspace  # a new workspace has Background only: add a class
        settings = ws.settings
        tumour = LabelClass(id=settings.next_class_id(), name="Tumour")
        settings.classes = [*settings.classes, tumour]
        stroma = LabelClass(id=settings.next_class_id(), name="Stroma")
        settings.classes = [*settings.classes, stroma]
        ws.save_settings(settings)
        widget.set_mode("modeling")
        self.assertEqual(widget.inspector.current, "experiment")
        self.assertEqual(widget.setup_page.images.rowCount, 1)
        page = widget.setup_page
        spec = page.spec()
        self.assertEqual((spec.method, spec.probe.model), ("pca-lda", "ostanes"))
        boxes = page.method_boxes
        self.assertTrue(boxes["probe"].isHidden() and not boxes["pca-lda"].isHidden())
        self.assertFalse(spec.standardize_bins or page.standardize_check.checked)
        page.standardize_check.checked = True
        self.assertTrue(page.spec().standardize_bins)
        page.set_spec(spec)
        self.assertFalse(page.standardize_check.checked)
        page.set_spec(
            spec.model_copy(
                update={
                    "method": "probe",
                    "probe": spec.probe.model_copy(update={"model": "dreams", "C": 0.5}),
                }
            )
        )
        spec = page.spec()
        self.assertEqual((spec.method, spec.probe.model, spec.probe.C), ("probe", "dreams", 0.5))
        self.assertTrue(boxes["pca-lda"].isHidden() and not boxes["probe"].isHidden())
        # few-shot with repeated draws, Background left out of training
        self.assertIsNone(spec.shots)
        self.assertFalse(page.shots_spin.enabled or page.repeats_spin.enabled)
        self.assertFalse(page.spread_check.enabled)
        self.assertTrue(page.spread_check.checked and spec.spread_subjects)
        page.shots_check.checked = True
        page.shots_spin.value = 25
        page.repeats_spin.value = 4
        self.assertTrue(page.spread_check.enabled)
        page.spread_check.checked = False
        page.classes.item(0, 1).setCheckState(qt.Qt.Unchecked)
        spec = page.spec()
        self.assertEqual((spec.shots, spec.repeats, spec.unseen), (25, 4, [settings.classes[0].id]))
        self.assertFalse(spec.spread_subjects)
        self.assertEqual(len(spec.classes), 3)
        page.shots_check.checked = False  # back to every pixel
        self.assertEqual((page.spec().shots, page.spec().repeats), (None, 1))
        self.assertFalse(page.repeats_spin.enabled)
        page.set_spec(spec)
        self.assertTrue(page.shots_check.checked and page.repeats_spin.enabled)
        self.assertEqual(page.spec(), spec)
        widget.set_mode("images")
        self.assertEqual(widget.probing_page.list.count, 2)
        widget.next_image()
        self._wait(widget, lambda: widget.logic.entry.id == widget.entries[1].id)
        # probes belong to the image they were made on
        self.assertEqual(widget.logic.spectrum.probes, [])
        self.assertEqual(widget.probing_page.list.count, 0)
        widget.close_image()
        self.assertIsNone(widget.logic.image)
        widget.cleanup()
