"""False RGB: parameters, presets (per user) and computation."""

from __future__ import annotations

import qt
from slicer.i18n import tr as _

import slicer

from .common import ask_text, double_spin, int_spin, json_setting, set_json_setting

PRESETS_KEY = "RgbPresets"
LAST_KEY = "RgbParams"
DEFAULT_PRESET = "PCA (default)"
METHOD_LABELS = {"pca": "PCA", "tsne": "t-SNE", "umap": "UMAP"}
NORM_LABELS = {"tic": "TIC", "rms": "RMS", "max": "Max", "none": "None"}


def load_presets() -> dict:
    """Saved presets, ``name → RgbParams``, with the built-in default first."""
    from ImzDeskLib.processing import RgbParams

    out = {DEFAULT_PRESET: RgbParams()}
    for name, data in json_setting(PRESETS_KEY, {}).items():
        try:
            out[name] = RgbParams.model_validate(data)
        except Exception:
            continue
    return out


def save_presets(presets: dict) -> None:
    """Persist presets (the built-in default is never stored)."""
    set_json_setting(
        PRESETS_KEY,
        {n: p.model_dump(mode="json") for n, p in presets.items() if n != DEFAULT_PRESET},
    )


def ensure_umap() -> bool:
    """Offer to install ``umap-learn`` if it is missing; return whether it is available."""
    from ImzDeskLib.processing import umap_available

    if umap_available():
        return True
    if not slicer.util.confirmOkCancelDisplay(
        _(
            "UMAP needs the umap-learn package, which is not installed in Slicer yet. "
            "Download and install it from PyPI now?"
        ),
        windowTitle=_("Install umap-learn"),
    ):
        return False
    with slicer.util.tryWithErrorDisplay(_("Installing umap-learn failed."), waitCursor=True):
        slicer.util.pip_install("umap-learn")
    return umap_available()


class RgbPanel:
    """Form for false-RGB parameters with a preset selector."""

    def __init__(self, layout, on_compute) -> None:
        self.on_compute = on_compute
        form = qt.QFormLayout()
        layout.addRow(form)

        row = qt.QHBoxLayout()
        self.preset_combo = qt.QComboBox()
        self.preset_combo.toolTip = _("Presets are stored in your Slicer settings")
        self.save_preset_button = qt.QPushButton(_("Save as…"))
        self.delete_preset_button = qt.QPushButton(_("Delete"))
        row.addWidget(self.preset_combo, 1)
        row.addWidget(self.save_preset_button)
        row.addWidget(self.delete_preset_button)
        form.addRow(_("Preset:"), row)

        self.method_combo = qt.QComboBox()
        for key, label in METHOD_LABELS.items():
            self.method_combo.addItem(label, key)
        form.addRow(_("Method:"), self.method_combo)
        self.bin_spin = double_spin(0.001, 100, 1.0, 0.1, 3)
        self.bin_spin.suffix = " Da"
        form.addRow(_("Bin width:"), self.bin_spin)
        mz_row = qt.QHBoxLayout()
        self.mz_lo = double_spin(0, 1e6, 0, 10, 2)
        self.mz_hi = double_spin(0, 1e6, 0, 10, 2)
        self.mz_lo.specialValueText = _("auto")
        self.mz_hi.specialValueText = _("auto")
        mz_row.addWidget(self.mz_lo)
        mz_row.addWidget(qt.QLabel("–"))
        mz_row.addWidget(self.mz_hi)
        form.addRow(_("m/z range:"), mz_row)
        self.norm_combo = qt.QComboBox()
        for key, label in NORM_LABELS.items():
            self.norm_combo.addItem(label, key)
        form.addRow(_("Normalisation:"), self.norm_combo)
        self.log_check = qt.QCheckBox(_("log(1 + x) after normalising"))
        form.addRow("", self.log_check)

        self.advanced = qt.QGroupBox(_("Advanced"))
        self.advanced.checkable = True
        self.advanced.checked = False
        adv = qt.QFormLayout(self.advanced)
        self.sample_spin = int_spin(100, 10_000_000, 20_000, 1000)
        self.sample_spin.toolTip = _("At most this many pixels are used to fit the embedding")
        adv.addRow(_("Fit on pixels:"), self.sample_spin)
        self.perplexity_spin = double_spin(1, 500, 30, 1, 1)
        adv.addRow(_("Perplexity (t-SNE):"), self.perplexity_spin)
        self.neighbors_spin = int_spin(2, 500, 15)
        adv.addRow(_("Neighbours (UMAP):"), self.neighbors_spin)
        self.min_dist_spin = double_spin(0, 1, 0.1, 0.05, 2)
        adv.addRow(_("Min. distance (UMAP):"), self.min_dist_spin)
        clip_row = qt.QHBoxLayout()
        self.clip_lo = double_spin(0, 100, 1, 0.5, 1)
        self.clip_hi = double_spin(0, 100, 99, 0.5, 1)
        clip_row.addWidget(self.clip_lo)
        clip_row.addWidget(qt.QLabel("–"))
        clip_row.addWidget(self.clip_hi)
        adv.addRow(_("Clip percentiles:"), clip_row)
        self.seed_spin = int_spin(0, 2**31 - 1, 0)
        adv.addRow(_("Seed:"), self.seed_spin)
        form.addRow(self.advanced)
        self._toggle_advanced(False)

        self.compute_button = qt.QPushButton(_("Compute false RGB"))
        form.addRow(self.compute_button)

        self.presets = load_presets()
        self._fill_presets()
        last = json_setting(LAST_KEY, None)
        if last:
            from ImzDeskLib.processing import RgbParams

            try:
                self.set_params(RgbParams.model_validate(last))
            except Exception:
                self.set_params(self.presets[DEFAULT_PRESET])
        else:
            self.set_params(self.presets[DEFAULT_PRESET])

        self.preset_combo.connect("activated(int)", self._on_preset)
        self.save_preset_button.connect("clicked()", self._on_save_preset)
        self.delete_preset_button.connect("clicked()", self._on_delete_preset)
        self.advanced.connect("toggled(bool)", self._toggle_advanced)
        self.compute_button.connect("clicked()", self._on_compute)

    # -- parameters ------------------------------------------------------------------------
    def params(self):
        """The parameters in the form, validated."""
        from ImzDeskLib.processing import RgbParams

        lo, hi = self.mz_lo.value, self.mz_hi.value
        return RgbParams(
            method=self.method_combo.currentData,
            bin_width=self.bin_spin.value,
            mz_range=(lo, hi) if lo > 0 and hi > 0 else None,
            normalization=self.norm_combo.currentData,
            log=self.log_check.checked,
            n_sample=self.sample_spin.value,
            perplexity=self.perplexity_spin.value,
            n_neighbors=self.neighbors_spin.value,
            min_dist=self.min_dist_spin.value,
            clip=(self.clip_lo.value, self.clip_hi.value),
            seed=self.seed_spin.value,
        )

    def set_params(self, p) -> None:
        """Show ``p`` in the form."""
        self.method_combo.setCurrentIndex(self.method_combo.findData(p.method))
        self.bin_spin.value = p.bin_width
        self.mz_lo.value, self.mz_hi.value = p.mz_range or (0.0, 0.0)
        self.norm_combo.setCurrentIndex(self.norm_combo.findData(p.normalization))
        self.log_check.checked = p.log
        self.sample_spin.value = p.n_sample
        self.perplexity_spin.value = p.perplexity
        self.neighbors_spin.value = p.n_neighbors
        self.min_dist_spin.value = p.min_dist
        self.clip_lo.value, self.clip_hi.value = p.clip
        self.seed_spin.value = p.seed
        name = next((n for n, q in self.presets.items() if q == p), None)
        self.preset_combo.setCurrentIndex(self.preset_combo.findText(name) if name else -1)

    def _toggle_advanced(self, on: bool) -> None:
        for child in self.advanced.children():
            if isinstance(child, qt.QWidget):
                child.visible = on

    # -- presets ---------------------------------------------------------------------------
    def _fill_presets(self) -> None:
        self.preset_combo.clear()
        self.preset_combo.addItems(list(self.presets))

    def _on_preset(self, index: int) -> None:
        name = self.preset_combo.itemText(index)
        if name in self.presets:
            self.set_params(self.presets[name])

    def _on_save_preset(self) -> None:
        try:
            params = self.params()
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))
            return
        current = self.preset_combo.currentText
        name = ask_text(
            _("Save preset"), _("Preset name:"), "" if current == DEFAULT_PRESET else current
        )
        name = (name or "").strip()
        if not name:
            return
        if name == DEFAULT_PRESET:
            slicer.util.errorDisplay(_("The default preset cannot be changed."))
            return
        self.presets[name] = params
        save_presets(self.presets)
        self._fill_presets()
        self.set_params(params)

    def _on_delete_preset(self) -> None:
        name = self.preset_combo.currentText
        if name not in self.presets or name == DEFAULT_PRESET:
            return
        if not slicer.util.confirmYesNoDisplay(_("Delete the preset {name}?").format(name=name)):
            return
        del self.presets[name]
        save_presets(self.presets)
        self._fill_presets()
        self.set_params(self.params())

    # -- compute ---------------------------------------------------------------------------
    def _on_compute(self) -> None:
        try:
            params = self.params()
        except Exception as exc:
            slicer.util.errorDisplay(_("Invalid parameters: {error}").format(error=exc))
            return
        if params.method == "umap" and not ensure_umap():
            return
        set_json_setting(LAST_KEY, params.model_dump(mode="json"))
        self.on_compute(params)
