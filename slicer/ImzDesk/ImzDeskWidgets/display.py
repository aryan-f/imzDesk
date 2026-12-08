"""Inspector page "Display": image facts, rendering (aggregative, selective,
false RGB), spectrum and crop."""

from __future__ import annotations

import ctk
import qt
from slicer.i18n import tr as _

from .common import colormap_lut, double_spin
from .inspector import Page
from .rgb import RgbPanel
from .style import Segmented, button, colormap_icon, flat_button, form, hint, muted, section

COLORMAPS = ["Inferno", "Viridis", "Magma", "Plasma", "Cividis", "Grey", "Iron", "Rainbow"]

# rendering modes and their methods; the first method of each is the default
SCALAR_METHODS = {
    "aggregate": [("tic", _("TIC (total ion current)"), _("The sum of every intensity"))],
    "select": [("ion", _("Ion image"), _("The intensities within m/z ± a tolerance"))],
}


class DisplayPage(Page):
    """How the open image is shown."""

    def __init__(self, controller) -> None:
        Page.__init__(
            self, "display", _("Display"), "palette", _("Display (image, rendering, spectrum)")
        )
        self.c = controller
        b = self.body

        # image facts ----------------------------------------------------------------------
        b.addWidget(section(_("Image")))
        self.name_label = qt.QLabel(_("No image open"))
        self.name_label.wordWrap = True
        f = qt.QFont(self.name_label.font)
        f.setBold(True)
        self.name_label.setFont(f)
        b.addWidget(self.name_label)
        self.path_label = muted("")
        self.path_label.textInteractionFlags = qt.Qt.TextSelectableByMouse
        b.addWidget(self.path_label)
        grid = qt.QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(2)
        self.facts: dict[str, qt.QLabel] = {}
        for row, (key, label) in enumerate(
            (
                ("size", _("Size")),
                ("mpp", _("Pixel size")),
                ("spectra", _("Spectra")),
                ("kind", _("Data")),
                ("mz", _("m/z range")),
            )
        ):
            k = muted(label, wrap=False)
            v = qt.QLabel("—")
            v.textInteractionFlags = qt.Qt.TextSelectableByMouse
            grid.addWidget(k, row, 0)
            grid.addWidget(v, row, 1)
            self.facts[key] = v
        grid.setColumnStretch(1, 1)
        b.addLayout(grid)

        # rendering ------------------------------------------------------------------------
        b.addWidget(section(_("Rendering")))
        self.mode = Segmented(
            [
                (
                    "aggregate",
                    _("Aggregative"),
                    None,
                    _("One value per pixel, summarising its whole spectrum"),
                ),
                (
                    "select",
                    _("Selective"),
                    None,
                    _("One value per pixel, from a chosen part of its spectrum"),
                ),
                ("rgb", _("False RGB"), None, _("Spectra reduced to colours")),
            ],
            self.c.set_display,
        )
        self.mode.set_value("aggregate")
        b.addWidget(self.mode)
        fl = form()
        self.method_combo = qt.QComboBox()
        self.method_label = qt.QLabel(_("Method"))
        fl.addRow(self.method_label, self.method_combo)
        self.cmap_combo = qt.QComboBox()
        self.cmap_combo.iconSize = qt.QSize(48, 10)
        for name in COLORMAPS:
            self.cmap_combo.addItem(name, name)
        self.cmap_label = qt.QLabel(_("Colormap"))
        fl.addRow(self.cmap_label, self.cmap_combo)
        self.contrast = ctk.ctkRangeWidget()
        self.contrast.minimum, self.contrast.maximum = 0.0, 100.0
        self.contrast.singleStep = 0.5
        self.contrast.decimals = 1
        self.contrast.setValues(1.0, 99.0)
        self.contrast.toolTip = _(
            "Percentiles of the pixel values (inside the crop) mapped to the ends of the colormap"
        )
        self.contrast_label = qt.QLabel(_("Contrast"))
        fl.addRow(self.contrast_label, self.contrast)
        self.scalar_box = qt.QWidget()  # hidden as a whole: hidden form rows leave gaps
        self.scalar_box.setLayout(fl)
        b.addWidget(self.scalar_box)

        self.ion_box = qt.QWidget()
        il = form()
        self.ion_box.setLayout(il)
        ion_row = qt.QHBoxLayout()
        self.ion_mz = double_spin(0, 1e6, 500, 0.1, 4)
        self.ion_mz.keyboardTracking = False
        self.ion_tol = double_spin(0.0001, 100, 0.5, 0.05, 4)
        self.ion_tol.prefix = "± "
        self.ion_tol.keyboardTracking = False
        ion_row.addWidget(self.ion_mz, 3)
        ion_row.addWidget(self.ion_tol, 2)
        il.addRow(_("m/z"), ion_row)
        b.addWidget(self.ion_box)

        self.rgb_box = qt.QWidget()
        rl = form()
        self.rgb_box.setLayout(rl)
        self.rgb = RgbPanel(rl, self.c.compute_rgb)
        b.addWidget(self.rgb_box)

        # spectrum -------------------------------------------------------------------------
        self.clear_probes_button = flat_button("x", _("Remove the picked pixels"))
        b.addWidget(section(_("Spectrum"), self.clear_probes_button))
        row = qt.QHBoxLayout()
        self.spectrum_button = button(_("Show plot"), "chart-line", _("Show the spectrum plot (S)"))
        self.spectrum_button.checkable = True
        self.mean_button = button(_("Mean spectrum"), "sigma", _("Plot the mean of every spectrum"))
        self.mean_button.checkable = True
        row.addWidget(self.spectrum_button)
        row.addWidget(self.mean_button)
        b.addLayout(row)
        b.addWidget(
            hint(
                _(
                    "With the Probe tool (P), click a pixel to plot its spectrum; "
                    "Shift-click to compare up to eight. Click the plot for an ion image."
                )
            )
        )

        # crop -----------------------------------------------------------------------------
        b.addWidget(section(_("Crop")))
        self.crop_label = muted("")
        b.addWidget(self.crop_label)
        crow = qt.QHBoxLayout()
        self.crop_button = button(
            _("Edit crop"), "crop", _("Drag the box in the view, then press Enter (C)")
        )
        self.crop_reset = button(_("Reset"), "rotate-ccw", _("Use the whole image"))
        crow.addWidget(self.crop_button)
        crow.addWidget(self.crop_reset)
        b.addLayout(crow)
        self.finish()

        self.cmap_combo.connect("currentIndexChanged(int)", self._on_cmap)
        self.contrast.connect("valuesChanged(double,double)", self._on_contrast)
        self.ion_mz.connect("valueChanged(double)", self._on_ion_changed)
        self.ion_tol.connect("valueChanged(double)", self._on_ion_changed)
        self.spectrum_button.connect("toggled(bool)", self.c.set_spectrum_visible)
        self.mean_button.connect("toggled(bool)", self.c.set_mean_visible)
        self.clear_probes_button.connect("clicked()", self.c.clear_probes)
        self.crop_button.connect("clicked()", lambda: self.c.set_tool("crop"))
        self.crop_reset.connect("clicked()", self.c.reset_crop)
        self._contrast_timer = qt.QTimer()
        self._contrast_timer.setSingleShot(True)
        self._contrast_timer.setInterval(120)
        self._contrast_timer.connect("timeout()", self._apply_contrast)
        self.method_combo.connect("activated(int)", self._on_method)
        self.set_mode("aggregate")

    def fill_colormaps(self) -> None:
        """Draw the colormap gradients (needs the scene's colour nodes)."""
        for i, name in enumerate(COLORMAPS):
            lut = colormap_lut(name)
            if lut is not None:
                self.cmap_combo.setItemIcon(i, colormap_icon(lut))

    # -- state -------------------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        """Show the controls of display ``mode`` (without changing the view)."""
        self.mode.set_value(mode)
        scalar = mode in SCALAR_METHODS
        if scalar and self.method_combo.property("mode") != mode:
            self.method_combo.clear()
            for key, label, tooltip in SCALAR_METHODS[mode]:
                self.method_combo.addItem(label, key)
                self.method_combo.setItemData(
                    self.method_combo.count - 1, tooltip, qt.Qt.ToolTipRole
                )
            self.method_combo.setProperty("mode", mode)
        self.scalar_box.visible = scalar
        self.ion_box.visible = self.method() == "ion"
        self.rgb_box.visible = mode == "rgb"

    def method(self) -> str | None:
        """Method of the aggregative or selective mode shown (e.g. ``"tic"``), else ``None``."""
        if self.mode.value not in SCALAR_METHODS:
            return None
        return self.method_combo.currentData

    def set_colormap(self, name: str) -> None:
        idx = self.cmap_combo.findData(name)
        if idx >= 0:
            self.cmap_combo.blockSignals(True)
            self.cmap_combo.setCurrentIndex(idx)
            self.cmap_combo.blockSignals(False)

    def update_image(self, image, entry) -> None:
        """Show the facts of ``image`` (or nothing)."""
        has = image is not None
        for w in (
            self.mode,
            self.cmap_combo,
            self.contrast,
            self.ion_box,
            self.rgb_box,
            self.spectrum_button,
            self.mean_button,
            self.crop_button,
            self.crop_reset,
            self.clear_probes_button,
        ):
            w.enabled = has
        if not has:
            self.name_label.text = _("No image open")
            self.path_label.text = ""
            for v in self.facts.values():
                v.text = "—"
            self.crop_label.text = ""
            return
        self.name_label.text = image.name
        self.path_label.text = entry.folder or "."
        h, w = image.shape
        self.facts["size"].text = f"{w} × {h} px"
        self.facts["mpp"].text = (
            f"{image.mpp[1]:g} × {image.mpp[0]:g} µm"
            if image.mpp
            else _("unknown (shown as 100 µm)")
        )
        self.facts["spectra"].text = f"{image.n_spectra:,}"
        self.facts["kind"].text = f"{image.mode}, {image.spectrum_type}"
        lo, hi = image.mz_range
        self.facts["mz"].text = f"{lo:.2f} – {hi:.2f}"
        self.ion_mz.blockSignals(True)
        self.ion_mz.setRange(0, hi + 100)
        if not lo <= self.ion_mz.value <= hi:
            self.ion_mz.value = round((lo + hi) / 2, 2)
        self.ion_mz.blockSignals(False)
        self.update_crop(image)

    def update_crop(self, image) -> None:
        c = image.crop if image is not None else None
        if c is None:
            self.crop_label.text = _("Whole image")
        else:
            self.crop_label.text = _("{w} × {h} px from ({x0}, {y0})").format(
                w=c.x1 - c.x0, h=c.y1 - c.y0, x0=c.x0, y0=c.y0
            )
        self.crop_reset.enabled = c is not None

    # -- events ------------------------------------------------------------------------------
    def _on_ion_changed(self, value: float) -> None:
        # only re-render while the ion image is shown; editing never switches the display
        if self.method() == "ion":
            self.c.show_ion()

    def _on_method(self, index: int) -> None:
        self.c.set_display(self.mode.value)

    def _on_cmap(self, index: int) -> None:
        self.c.set_colormap(self.cmap_combo.itemData(index))

    def _on_contrast(self, lo: float, hi: float) -> None:
        self._contrast_timer.start()

    def _apply_contrast(self) -> None:
        self.c.set_clip(self.contrast.minimumValue, self.contrast.maximumValue)
