"""False RGB: parameters in three stages (input, dimension reduction, clustering),
presets (per user) and computation."""

from __future__ import annotations

import ctk
import qt
from slicer.i18n import tr as _

import slicer

from .common import ask_text, double_spin, int_spin, json_setting, set_json_setting
from .style import align_labels, flat_button, primary_button
from .style import form as plain_form


def stage(text: str) -> qt.QLabel:
    """Bold label of the row that picks a stage of the rendering."""
    label = qt.QLabel(text)
    f = qt.QFont(label.font)
    f.setBold(True)
    label.setFont(f)
    return label


def box(parent_form) -> tuple[qt.QWidget, qt.QFormLayout]:  # form or box layout
    """Rows that are shown or hidden together (a hidden form row would leave a gap)."""
    w = qt.QWidget()
    f = plain_form()
    w.setLayout(f)
    if isinstance(parent_form, qt.QFormLayout):
        parent_form.addRow(w)
    else:
        parent_form.addWidget(w)
    return w, f


PRESETS_KEY = "RgbPresets"
LAST_KEY = "RgbParams"
DEFAULT_PRESET = "PCA (default)"
METHOD_LABELS = {"pca": "PCA", "tsne": "t-SNE", "umap": "UMAP"}
CLUSTERING_LABELS = (
    ("none", _("None"), _("Show the first three dimensions as red, green and blue")),
    ("kmeans", _("k-means"), _("A set number of round clusters; fast")),
    ("gmm", _("Gaussian mixture"), _("A set number of elliptical clusters")),
    ("hdbscan", "HDBSCAN", _("Finds the number of clusters itself; leaves outliers grey")),
)
MAX_DIMENSIONS = 50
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
        # groups of rows stacked in a box layout, which skips hidden groups where a
        # form layout would leave gaps; each stage's first row names the stage
        panel = qt.QWidget()
        stack = qt.QVBoxLayout(panel)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(2)
        layout.addRow(panel)

        _preset_box, preset_form = box(stack)
        row = qt.QHBoxLayout()
        self.preset_combo = qt.QComboBox()
        self.preset_combo.toolTip = _("Presets are stored in your Slicer settings")
        self.save_preset_button = flat_button("save", _("Save these parameters as a preset…"))
        self.delete_preset_button = flat_button("trash-2", _("Delete this preset"))
        row.addWidget(self.preset_combo, 1)
        row.addWidget(self.save_preset_button)
        row.addWidget(self.delete_preset_button)
        preset_form.addRow(_("Preset"), row)

        # 1 · input: what every pixel is described by -----------------------------------------
        from ImzDeskLib.foundation import MODELS

        _input_box, input_form = box(stack)
        self.features_combo = qt.QComboBox()
        self.features_combo.addItem(_("Binned spectra"), "bins")
        for card in MODELS.values():
            self.features_combo.addItem(_("{model} embeddings").format(model=card.title), card.name)
            self.features_combo.setItemData(
                self.features_combo.count - 1, card.description, qt.Qt.ToolTipRole
            )
        self.features_combo.toolTip = _(
            "Reduce binned spectra, or the embeddings of a pretrained foundation model "
            "(computed once per image, then cached)"
        )
        input_form.addRow(stage(_("Input")), self.features_combo)
        self.bins_box, bins_form = box(stack)
        add = bins_form.addRow
        self.bin_spin = double_spin(0.001, 100, 1.0, 0.1, 3)
        self.bin_spin.suffix = " Da"
        add(_("Bin width"), self.bin_spin)
        mz_row = qt.QHBoxLayout()
        self.mz_lo = double_spin(0, 1e6, 0, 10, 2)
        self.mz_hi = double_spin(0, 1e6, 0, 10, 2)
        self.mz_lo.specialValueText = _("auto")
        self.mz_hi.specialValueText = _("auto")
        mz_row.addWidget(self.mz_lo)
        mz_row.addWidget(qt.QLabel("–"))
        mz_row.addWidget(self.mz_hi)
        add(_("m/z range"), mz_row)
        self.norm_combo = qt.QComboBox()
        for key, label in NORM_LABELS.items():
            self.norm_combo.addItem(label, key)
        add(_("Normalisation"), self.norm_combo)
        self.log_check = qt.QCheckBox(_("log(1 + x) after normalising"))
        add("", self.log_check)

        # 2 · dimension reduction ---------------------------------------------------------------
        _reduction_box, reduction_form = box(stack)
        self.method_combo = qt.QComboBox()
        for key, label in METHOD_LABELS.items():
            self.method_combo.addItem(label, key)
        self.method_combo.toolTip = _("Dimension reduction")
        reduction_form.addRow(stage(_("Reduction")), self.method_combo)
        self.dims_spin = int_spin(2, MAX_DIMENSIONS, 3)
        self.dims_spin.toolTip = _(
            "Dimensions to reduce to. Clustering uses all of them; without clustering the "
            "first three are shown as red, green and blue. t-SNE gives at most three."
        )
        reduction_form.addRow(_("Dimensions"), self.dims_spin)

        # 3 · clustering (optional) -------------------------------------------------------------
        _cluster_box, cluster_form = box(stack)
        self.cluster_combo = qt.QComboBox()
        for key, label, tooltip in CLUSTERING_LABELS:
            self.cluster_combo.addItem(label, key)
            self.cluster_combo.setItemData(self.cluster_combo.count - 1, tooltip, qt.Qt.ToolTipRole)
        self.cluster_combo.toolTip = _(
            "Optionally group the reduced pixels into clusters, each shown in its own colour"
        )
        cluster_form.addRow(stage(_("Clustering")), self.cluster_combo)
        self.clusters_box, clusters_form = box(stack)
        self.clusters_spin = int_spin(2, 100, 8)
        clusters_form.addRow(_("Clusters"), self.clusters_spin)
        self.min_size_box, min_size_form = box(stack)
        self.min_size_spin = int_spin(2, 1_000_000, 50, 10)
        self.min_size_spin.toolTip = _(
            "Smallest group of fitted pixels that counts as a cluster; "
            "HDBSCAN finds the number of clusters itself"
        )
        min_size_form.addRow(_("Min. cluster size"), self.min_size_spin)

        # advanced: only the fields of the chosen methods ---------------------------------------
        self.advanced = ctk.ctkCollapsibleGroupBox()
        self.advanced.title = _("Advanced")
        self.advanced.collapsed = True
        # a box layout skips hidden rows, where a form layout would leave gaps
        adv = qt.QVBoxLayout(self.advanced)
        adv.setContentsMargins(9, 6, 9, 6)
        adv.setSpacing(0)
        _sample_box, sample_form = box(adv)
        self.sample_spin = int_spin(100, 10_000_000, 20_000, 1000)
        self.sample_spin.toolTip = _("At most this many pixels are used to fit the embedding")
        sample_form.addRow(_("Fit on pixels"), self.sample_spin)
        self.tsne_box, tsne_form = box(adv)
        self.perplexity_spin = double_spin(1, 500, 30, 1, 1)
        tsne_form.addRow(_("Perplexity"), self.perplexity_spin)
        self.umap_box, umap_form = box(adv)
        self.neighbors_spin = int_spin(2, 500, 15)
        umap_form.addRow(_("Neighbours"), self.neighbors_spin)
        self.min_dist_spin = double_spin(0, 1, 0.1, 0.05, 2)
        umap_form.addRow(_("Min. distance"), self.min_dist_spin)
        self.clip_box, clip_form = box(adv)
        clip_row = qt.QHBoxLayout()
        self.clip_lo = double_spin(0, 100, 1, 0.5, 1)
        self.clip_hi = double_spin(0, 100, 99, 0.5, 1)
        clip_row.addWidget(self.clip_lo)
        clip_row.addWidget(qt.QLabel("–"))
        clip_row.addWidget(self.clip_hi)
        clip_form.addRow(_("Clip percentiles"), clip_row)
        _seed_box, seed_form = box(adv)
        self.seed_spin = int_spin(0, 2**31 - 1, 0)
        seed_form.addRow(_("Seed"), self.seed_spin)
        stack.addSpacing(4)
        stack.addWidget(self.advanced)
        align_labels(
            preset_form,
            input_form,
            bins_form,
            reduction_form,
            cluster_form,
            clusters_form,
            min_size_form,
        )
        align_labels(sample_form, tsne_form, umap_form, clip_form, seed_form)

        self.compute_button = primary_button(_("Compute false RGB"), "sparkles")
        stack.addSpacing(6)
        stack.addWidget(self.compute_button)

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

        for combo in (self.features_combo, self.method_combo, self.cluster_combo):
            combo.connect("currentIndexChanged(int)", self._update_stages)
        self._update_stages()
        self.preset_combo.connect("activated(int)", self._on_preset)
        self.save_preset_button.connect("clicked()", self._on_save_preset)
        self.delete_preset_button.connect("clicked()", self._on_delete_preset)
        self.compute_button.connect("clicked()", self._on_compute)

    # -- parameters ------------------------------------------------------------------------
    def params(self):
        """The parameters in the form, validated."""
        from ImzDeskLib.processing import RgbParams

        lo, hi = self.mz_lo.value, self.mz_hi.value
        return RgbParams(
            method=self.method_combo.currentData,
            n_components=self.dims_spin.value,
            clustering=self.cluster_combo.currentData,
            n_clusters=self.clusters_spin.value,
            min_cluster_size=self.min_size_spin.value,
            features=self.features_combo.currentData,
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
        self._update_stages()  # the dimensions' maximum depends on the method
        self.dims_spin.value = p.n_components
        self.cluster_combo.setCurrentIndex(self.cluster_combo.findData(p.clustering))
        self.clusters_spin.value = p.n_clusters
        self.min_size_spin.value = p.min_cluster_size
        self.features_combo.setCurrentIndex(self.features_combo.findData(p.features))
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
        self._update_stages()

    def _update_stages(self, *_args) -> None:
        """Show only the fields of the chosen features, method and clustering."""
        from ImzDeskLib.processing import TSNE_MAX_COMPONENTS

        method = self.method_combo.currentData
        clustering = self.cluster_combo.currentData
        self.bins_box.visible = self.features_combo.currentData == "bins"
        self.dims_spin.maximum = TSNE_MAX_COMPONENTS if method == "tsne" else MAX_DIMENSIONS
        self.tsne_box.visible = method == "tsne"
        self.umap_box.visible = method == "umap"
        self.clusters_box.visible = clustering in ("kmeans", "gmm")
        self.min_size_box.visible = clustering == "hdbscan"
        self.clip_box.visible = clustering == "none"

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
        set_json_setting(LAST_KEY, params.model_dump(mode="json"))
        self.on_compute(params)
