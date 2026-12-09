"""Modeling: experiments over the workspace's labeled images.

Two methods: PCA-LDA on binned spectra, and a linear probe (logistic
regression) on the embeddings of a pretrained foundation model.

The experiment is set up in an inspector page; runs and their results fill a
dashboard in the view area, next to the red view where predictions are shown.
"""

from __future__ import annotations

import datetime
import html
import logging

import numpy as np
import qt
from slicer.i18n import tr as _

import slicer

from .common import ask_text, double_spin, int_spin, reveal_path
from .icons import icon
from .inspector import Page
from .style import (
    ACCENT,
    WARNING,
    Segmented,
    align_labels,
    card,
    flat_button,
    form,
    hint,
    muted,
    primary_button,
    scroll,
    section,
    swatch,
)

log = logging.getLogger(__name__)

USE, TEST, NAME, SUBJECT = range(4)
TRAIN = 1  # column of the classes table: Use, Train, Class


def _pct(v) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{100 * v:.1f}%"


def _num(v) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.3f}"


def _finite(v) -> bool:
    return v is not None and bool(np.isfinite(v))


def _pm(mean, sd, percent: bool = True) -> str:
    """``mean ± sd`` as text; the deviation only when it is defined."""
    text = _pct(mean) if percent else _num(mean)
    if _finite(mean) and _finite(sd):
        text += f" ± {100 * sd:.1f}" if percent else f" ± {sd:.3f}"
    return text


def _pm_html(mean, sd, percent: bool = True) -> str:
    """:func:`_pm` for a metric card, with a smaller deviation."""
    text = _pct(mean) if percent else _num(mean)
    if _finite(mean) and _finite(sd):
        dev = f"± {100 * sd:.1f}" if percent else f"± {sd:.3f}"
        text += f'<span style="font-size: 13px; font-weight: 400;"> {dev}</span>'
    return text


def _table(columns, stretch: int = 0) -> qt.QTableWidget:
    t = qt.QTableWidget(0, len(columns))
    t.setHorizontalHeaderLabels(columns)
    hh = t.horizontalHeader()
    hh.setSectionResizeMode(qt.QHeaderView.ResizeToContents)
    hh.setSectionResizeMode(stretch, qt.QHeaderView.Stretch)
    t.verticalHeader().hide()
    t.editTriggers = qt.QAbstractItemView.NoEditTriggers
    t.selectionBehavior = qt.QAbstractItemView.SelectRows
    t.selectionMode = qt.QAbstractItemView.SingleSelection
    t.showGrid = False
    t.alternatingRowColors = True
    t.verticalScrollBarPolicy = qt.Qt.ScrollBarAlwaysOff
    t.frameShape = qt.QFrame.NoFrame
    return t


def _fit_height(t: qt.QTableWidget) -> None:
    """Make a table exactly as tall as its rows (it scrolls with the page)."""
    h = t.horizontalHeader().height + 4
    for r in range(t.rowCount):
        h += t.rowHeight(r)
    t.setFixedHeight(h)


class _Bar(qt.QWidget):
    """A value in [0, 1] drawn as a thin bar with its percentage.

    With a standard deviation, a whisker spans ``value ± sd`` and the text shows it.
    """

    def __init__(self, value: float, color: str = ACCENT, sd: float | None = None) -> None:
        qt.QWidget.__init__(self)
        self.value = value
        self.sd = sd if _finite(sd) and _finite(value) else None
        self.color = color
        self.text_w = 48 if self.sd is None else 92
        self.setMinimumWidth(48 + self.text_w)
        self.setMinimumHeight(18)

    def paintEvent(self, event):
        p = qt.QPainter(self)
        p.setRenderHint(qt.QPainter.Antialiasing)
        w, h = self.width, self.height
        bar_w = max(w - self.text_w - 4, 10)
        y = h / 2 - 3
        p.setPen(qt.Qt.NoPen)
        p.setBrush(qt.QBrush(qt.QColor(128, 128, 128, 50)))
        p.drawRoundedRect(qt.QRectF(0, y, bar_w, 6), 3, 3)
        if np.isfinite(self.value):
            p.setBrush(qt.QBrush(qt.QColor(self.color)))
            p.drawRoundedRect(qt.QRectF(0, y, bar_w * max(0.0, min(1.0, self.value)), 6), 3, 3)
        text = self.palette.color(qt.QPalette.Text)
        if self.sd is not None:
            lo, hi = (
                bar_w * max(0.0, min(1.0, v)) for v in (self.value - self.sd, self.value + self.sd)
            )
            pen = qt.QPen(text)
            pen.setWidthF(1.2)
            p.setPen(pen)
            mid = h / 2
            p.drawLine(qt.QPointF(lo, mid), qt.QPointF(hi, mid))
            for x in (lo, hi):
                p.drawLine(qt.QPointF(x, mid - 4), qt.QPointF(x, mid + 4))
        p.setPen(text)
        p.drawText(
            qt.QRectF(bar_w + 6, 0, self.text_w, h),
            qt.Qt.AlignVCenter | qt.Qt.AlignLeft,
            _pm(self.value, self.sd),
        )
        p.end()


class _Cards(qt.QWidget):
    """Key figures in a grid that wraps on narrow screens."""

    def __init__(self) -> None:
        qt.QWidget.__init__(self)
        self.grid = qt.QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(10)
        self.frames = []
        self.hidden = set()  # isHidden() is also true of cards not shown yet
        self.columns = 0

    def add(self, frame) -> None:
        self.frames.append(frame)
        self.columns = 0
        self._layout(len(self.shown))

    @property
    def shown(self) -> list:
        return [f for i, f in enumerate(self.frames) if i not in self.hidden]

    def set_shown(self, frame, on: bool) -> None:
        """Show or hide a card; the others close up."""
        i = self.frames.index(frame)
        if (i in self.hidden) == on:
            self.hidden.symmetric_difference_update({i})
            frame.setVisible(on)
            self.columns = 0
            self.resizeEvent(None)

    def _layout(self, columns: int) -> None:
        if columns == self.columns:
            return
        self.columns = columns
        for f in self.frames:
            self.grid.removeWidget(f)
        for i, f in enumerate(self.shown):
            self.grid.addWidget(f, i // columns, i % columns)
        for c in range(len(self.frames)):
            self.grid.setColumnStretch(c, 1 if c < columns else 0)

    def resizeEvent(self, event):
        n = len(self.shown)
        if n:
            self._layout(n if self.width >= 120 * n else (n + 1) // 2)


class ModelingSetupPage(Page):
    """Inspector page "Experiment": images, classes, validation and model settings."""

    def __init__(self, controller) -> None:
        Page.__init__(
            self, "experiment", _("New experiment"), "flask-conical", _("Experiment setup")
        )
        self.c = controller
        self.entries = []
        self.job = None
        b = self.body

        all_button = flat_button("check", _("Use every image"))
        none_button = flat_button("x", _("Use no image"))
        b.addWidget(section(_("Images"), all_button, none_button))
        self.images = _table([_("Use"), _("Test"), _("Image"), _("Subject")], NAME)
        self.images.verticalScrollBarPolicy = qt.Qt.ScrollBarAsNeeded
        self.images.setMinimumHeight(150)
        self.images.selectionMode = qt.QAbstractItemView.NoSelection
        b.addWidget(self.images)
        self.images_hint = hint(
            _("Labeled images of the workspace. Test marks the hold-out images.")
        )
        b.addWidget(self.images_hint)

        b.addWidget(section(_("Classes")))
        self.classes = _table([_("Use"), _("Train"), _("Class")], 2)
        self.classes.verticalScrollBarPolicy = qt.Qt.ScrollBarAsNeeded
        self.classes.selectionMode = qt.QAbstractItemView.NoSelection
        self.classes.horizontalHeaderItem(TRAIN).setToolTip(
            _("Untick to leave a class out of training: its pixels are still evaluated")
        )
        b.addWidget(self.classes)
        b.addWidget(
            hint(
                _(
                    "Untick Train to keep a class from the model and see whether it can tell "
                    "that class is unknown."
                )
            )
        )

        b.addWidget(section(_("Validation")))
        self.validation = Segmented(
            [
                ("kfold", _("K-fold"), None, _("Subject-disjoint k-fold cross-validation")),
                (
                    "holdout",
                    _("Hold-out"),
                    None,
                    _("Train on the other images, test on those ticked Test"),
                ),
            ],
            self._on_validation,
        )
        self.validation.set_value("kfold")
        b.addWidget(self.validation)
        vf = form()
        self.k_spin = int_spin(2, 100, 5)
        self.k_label = qt.QLabel(_("Folds"))
        vf.addRow(self.k_label, self.k_spin)
        b.addLayout(vf)

        b.addWidget(section(_("Features and model")))
        self.method = Segmented(
            [
                ("pca-lda", _("PCA-LDA"), None, _("PCA then LDA on binned spectra")),
                (
                    "probe",
                    _("Foundation model"),
                    None,
                    _("Logistic regression on the embeddings of a pretrained spectrum encoder"),
                ),
            ],
            self._on_method,
        )
        self.method.set_value("pca-lda")
        b.addWidget(self.method)
        self.method_boxes = {}
        forms = {}
        for key in ("probe", "pca-lda"):
            box = qt.QWidget()
            forms[key] = form()
            box.setLayout(forms[key])
            b.addWidget(box)
            self.method_boxes[key] = box

        def add(method, label, field):
            forms[method].addRow(label, field)

        from ImzDeskLib.foundation import DEFAULT_MODEL, MODELS

        self.model_combo = qt.QComboBox()
        for m in MODELS.values():
            self.model_combo.addItem(f"{m.title} ({m.dim}-d)", m.name)
            self.model_combo.setItemData(
                self.model_combo.count - 1, m.description, qt.Qt.ToolTipRole
            )
        self.model_combo.setCurrentIndex(self.model_combo.findData(DEFAULT_MODEL))
        add("probe", _("Encoder"), self.model_combo)
        self.c_spin = double_spin(1e-4, 1e4, 1.0, 0.1, 4)
        self.c_spin.toolTip = _(
            "Inverse regularisation strength of the logistic regression (smaller is stronger)"
        )
        add("probe", _("C"), self.c_spin)
        self.bin_spin = double_spin(0.001, 100, 1.0, 0.1, 3)
        self.bin_spin.suffix = " Da"
        add("pca-lda", _("Bin width"), self.bin_spin)
        self.norm_combo = qt.QComboBox()
        for key, label in (("tic", "TIC"), ("rms", "RMS"), ("max", "Max"), ("none", _("None"))):
            self.norm_combo.addItem(label, key)
        add("pca-lda", _("Normalisation"), self.norm_combo)
        self.variance_spin = double_spin(0.01, 1.0, 0.95, 0.01, 2)
        self.variance_spin.toolTip = _("Fraction of variance kept by PCA (1 keeps everything)")
        add("pca-lda", _("PCA variance"), self.variance_spin)
        self.standardize_check = qt.QCheckBox(_("Standardise bins"))
        self.standardize_check.toolTip = _(
            "Scale every bin to unit variance over the training pixels before PCA. "
            "Helps with many training pixels, hurts with a few."
        )
        add("pca-lda", "", self.standardize_check)
        mf = form()
        shots_row = qt.QHBoxLayout()
        shots_row.setContentsMargins(0, 0, 0, 0)
        self.shots_check = qt.QCheckBox()
        self.shots_check.toolTip = _("Train on a few random pixels of every class")
        self.shots_spin = int_spin(1, 10_000_000, 10, 10)
        self.shots_spin.suffix = _(" px per class")
        self.shots_spin.toolTip = _(
            "Few-shot training: at most this many training pixels per class, "
            "drawn from all training images together"
        )
        shots_row.addWidget(self.shots_check)
        shots_row.addWidget(self.shots_spin, 1)
        mf.addRow(_("Few-shot"), shots_row)
        self.balance_check = qt.QCheckBox(_("Balance classes"))
        self.balance_check.toolTip = _("Subsample every class to the size of the rarest")
        mf.addRow("", self.balance_check)
        self.spread_check = qt.QCheckBox(_("Spread over subjects"))
        self.spread_check.checked = True
        self.spread_check.toolTip = _(
            "Draw the training pixels of every class from each training subject in turn, "
            "so a few pixels come from as many subjects as possible. "
            "Unchecked, they are drawn at random from all subjects together."
        )
        mf.addRow("", self.spread_check)
        self.repeats_spin = int_spin(1, 1000, 1)
        self.repeats_spin.suffix = _(" draws")
        self.repeats_spin.toolTip = _(
            "Random draws of the training pixels per fold, each training and evaluating "
            "its own model: 10 draws over 5 folds make 50 models. "
            "Needs few-shot or balanced training."
        )
        mf.addRow(_("Repeats"), self.repeats_spin)
        self.seed_spin = int_spin(0, 2**31 - 1, 0)
        mf.addRow(_("Seed"), self.seed_spin)
        b.addLayout(mf)
        align_labels(mf, *forms.values())

        b.addSpacing(8)
        self.run_button = primary_button(_("Run experiment"), "play")
        b.addWidget(self.run_button)
        prow = qt.QHBoxLayout()
        self.progress = qt.QProgressBar()
        self.progress.textVisible = False
        self.progress.setMaximumHeight(6)
        self.cancel_button = flat_button("square-stop", _("Cancel the experiment"))
        prow.addWidget(self.progress, 1)
        prow.addWidget(self.cancel_button)
        self.progress_label = muted("")
        b.addLayout(prow)
        b.addWidget(self.progress_label)
        self._set_running(False)
        self.finish()

        all_button.connect("clicked()", lambda: self._check_all(True))
        none_button.connect("clicked()", lambda: self._check_all(False))
        self.run_button.connect("clicked()", self._on_run)
        self.cancel_button.connect("clicked()", self._on_cancel)
        self.shots_check.connect("toggled(bool)", lambda on: self._on_sampling())
        self.balance_check.connect("toggled(bool)", lambda on: self._on_sampling())
        self._on_validation("kfold")
        self._on_method("pca-lda")
        self._on_sampling()

    @property
    def logic(self):
        return self.c.logic

    # -- inputs ------------------------------------------------------------------------------
    def refresh(self) -> None:
        """Reload images and classes from the workspace."""
        ws = self.logic.workspace if self.logic else None
        checked = {e.id for e, use in self._rows() if use}
        tested = {e.id for e, t in self._tests() if t}
        old = {cid: (use, train) for cid, use, train in self._class_rows()}
        self.images.setRowCount(0)
        self.classes.setRowCount(0)
        self.entries = []
        if ws is None:
            return
        from imzdesk import ImageMetadata
        from imzdesk.sidecar import SidecarPaths, load_yaml

        entries = [e for e in self.c.entries if e.has_sidecar("labels.npy")]
        self.entries = entries
        for e in entries:
            meta = load_yaml(ImageMetadata, SidecarPaths(e.path).metadata)
            r = self.images.rowCount
            self.images.insertRow(r)
            for col, state in ((USE, not checked or e.id in checked), (TEST, e.id in tested)):
                item = qt.QTableWidgetItem()
                item.setFlags(qt.Qt.ItemIsUserCheckable | qt.Qt.ItemIsEnabled)
                item.setCheckState(qt.Qt.Checked if state else qt.Qt.Unchecked)
                self.images.setItem(r, col, item)
            name = qt.QTableWidgetItem(e.id)
            name.setFlags(qt.Qt.ItemIsEnabled)
            name.setToolTip(e.id)
            self.images.setItem(r, NAME, name)
            subject = qt.QTableWidgetItem(meta.subject_id or "—")
            subject.setFlags(qt.Qt.ItemIsEnabled)
            subject.setToolTip(_("Images without a Subject ID count as their own subject"))
            self.images.setItem(r, SUBJECT, subject)
        self.images_hint.text = (
            _("{n} labeled images. Test marks the hold-out images.").format(n=len(entries))
            if entries
            else _("No labeled images yet: paint some labels first.")
        )
        for r, c in enumerate(ws.settings.classes):
            self.classes.insertRow(r)
            for col, state in zip((USE, TRAIN), old.get(c.id, (True, True)), strict=True):
                item = qt.QTableWidgetItem()
                item.setFlags(qt.Qt.ItemIsUserCheckable | qt.Qt.ItemIsEnabled)
                item.setCheckState(qt.Qt.Checked if state else qt.Qt.Unchecked)
                self.classes.setItem(r, col, item)
            name = qt.QTableWidgetItem(swatch(c.color), c.name)
            name.setFlags(qt.Qt.ItemIsEnabled)
            name.setData(qt.Qt.UserRole, c.id)
            self.classes.setItem(r, 2, name)
        rows = max(1, min(8, self.classes.rowCount))
        row = self.classes.rowHeight(0) if self.classes.rowCount else 22
        self.classes.setFixedHeight(self.classes.horizontalHeader().height + row * rows + 4)
        self.run_button.enabled = bool(entries) and self.job is None

    def _rows(self):
        for r, e in enumerate(self.entries):
            item = self.images.item(r, USE)
            if item is not None:
                yield e, item.checkState() == qt.Qt.Checked

    def _tests(self):
        for r, e in enumerate(self.entries):
            item = self.images.item(r, TEST)
            if item is not None:
                yield e, item.checkState() == qt.Qt.Checked

    def _class_rows(self):
        """(class id, used, trained) of every row of the classes table."""
        for r in range(self.classes.rowCount):
            name, use, train = (self.classes.item(r, col) for col in (2, USE, TRAIN))
            if name is not None:
                checked = [i.checkState() == qt.Qt.Checked for i in (use, train)]
                yield int(name.data(qt.Qt.UserRole)), *checked

    def _on_sampling(self) -> None:
        self.shots_spin.enabled = self.shots_check.checked
        self.repeats_spin.enabled = self.shots_check.checked or self.balance_check.checked
        self.spread_check.enabled = self.repeats_spin.enabled

    def _check_all(self, on: bool) -> None:
        for r in range(self.images.rowCount):
            self.images.item(r, USE).setCheckState(qt.Qt.Checked if on else qt.Qt.Unchecked)

    def _on_validation(self, key: str) -> None:
        kfold = key == "kfold"
        self.k_spin.visible = kfold
        self.k_label.visible = kfold
        self.images.setColumnHidden(TEST, kfold)

    def _on_method(self, key: str) -> None:
        for method, box in self.method_boxes.items():
            box.visible = method == key

    def spec(self):
        """The experiment described by the form."""
        from ImzDeskLib.modeling import ExperimentSpec, ProbeSpec

        images, test = [], []
        for r, e in enumerate(self.entries):
            if self.images.item(r, USE).checkState() == qt.Qt.Checked:
                images.append(e.id)
                if self.images.item(r, TEST).checkState() == qt.Qt.Checked:
                    test.append(e.id)
        rows = list(self._class_rows())
        classes = [cid for cid, use, _train in rows if use]
        unseen = [cid for cid, use, train in rows if use and not train]
        sampled = self.shots_check.checked or self.balance_check.checked
        holdout = self.validation.value == "holdout"
        return ExperimentSpec(
            method=self.method.value,
            probe=ProbeSpec(model=self.model_combo.currentData, C=self.c_spin.value),
            images=images,
            validation="holdout" if holdout else "kfold",
            k=self.k_spin.value,
            test_images=test if holdout else [],
            classes=classes,
            unseen=unseen,
            bin_width=self.bin_spin.value,
            normalization=self.norm_combo.currentData,
            pca_variance=self.variance_spin.value,
            standardize_bins=self.standardize_check.checked,
            shots=self.shots_spin.value if self.shots_check.checked else None,
            balance=self.balance_check.checked,
            spread_subjects=self.spread_check.checked,
            repeats=self.repeats_spin.value if sampled else 1,
            seed=self.seed_spin.value,
        )

    def set_spec(self, spec) -> None:
        """Fill the form from a stored run's spec."""
        for r, e in enumerate(self.entries):
            use = e.id in spec.images
            self.images.item(r, USE).setCheckState(qt.Qt.Checked if use else qt.Qt.Unchecked)
            test = e.id in spec.test_images
            self.images.item(r, TEST).setCheckState(qt.Qt.Checked if test else qt.Qt.Unchecked)
        for r in range(self.classes.rowCount):
            cid = int(self.classes.item(r, 2).data(qt.Qt.UserRole))
            use, train = cid in spec.classes, cid not in spec.unseen
            for col, on in ((USE, use), (TRAIN, train)):
                self.classes.item(r, col).setCheckState(qt.Qt.Checked if on else qt.Qt.Unchecked)
        self.validation.set_value(spec.validation)
        self._on_validation(spec.validation)
        self.k_spin.value = spec.k
        self.method.set_value(spec.method)
        self._on_method(spec.method)
        self.model_combo.setCurrentIndex(self.model_combo.findData(spec.probe.model))
        self.c_spin.value = spec.probe.C
        self.bin_spin.value = spec.bin_width
        self.norm_combo.setCurrentIndex(self.norm_combo.findData(spec.normalization))
        self.variance_spin.value = spec.pca_variance
        self.standardize_check.checked = spec.standardize_bins
        self.shots_check.checked = spec.shots is not None
        if spec.shots is not None:
            self.shots_spin.value = spec.shots
        self.balance_check.checked = spec.balance
        self.spread_check.checked = spec.spread_subjects
        self.repeats_spin.value = spec.repeats
        self.seed_spin.value = spec.seed
        self._on_sampling()

    # -- running -----------------------------------------------------------------------------
    def _set_running(self, on: bool) -> None:
        self.run_button.enabled = not on and bool(self.entries)
        self.progress.visible = on
        self.cancel_button.visible = on
        self.progress_label.visible = on

    def _on_run(self) -> None:
        from ImzDeskLib.modeling import Experiment, runs_dir

        try:
            spec = self.spec()
        except Exception as exc:
            slicer.util.errorDisplay(_("Invalid experiment: {error}").format(error=exc))
            return
        token = None
        if spec.method == "probe":
            from .foundation import ensure_foundation, hf_token

            if not ensure_foundation():
                return
            token = hf_token()
        self.c.flush_saves()
        paths = {e.id: (e.path, e.ibd_path) for e in self.entries}
        experiment = Experiment(spec, paths, runs_dir(self.logic.workspace.root), token=token)

        def work(job):
            return experiment.run(lambda f, m: job.report(f, m))

        self._set_running(True)
        self.progress.value = 0
        self.progress_label.text = _("Starting…")
        self.job = self.c.monitor.submit(
            _("Experiment"), work, on_done=self._on_done, on_progress=self._on_progress
        )

    def _on_progress(self, job) -> None:
        self.progress.value = int(job.fraction * 100)
        self.progress_label.text = f"{job.message} · {int(job.fraction * 100)}%"

    def _on_cancel(self) -> None:
        if self.job is not None:
            self.job.cancel()

    def _on_done(self, job) -> None:
        from ImzDeskLib.jobs import Cancelled

        self.job = None
        self._set_running(False)
        try:
            result = job.result()
        except Cancelled:
            slicer.util.showStatusMessage(_("Experiment cancelled."), 3000)
            return
        except Exception as exc:
            log.exception("experiment failed")
            slicer.util.errorDisplay(_("The experiment failed: {error}").format(error=exc))
            return
        if not result.name:
            from ImzDeskLib.modeling import list_runs, runs_dir

            n = len(list_runs(runs_dir(self.logic.workspace.root)))
            result.annotate(name=_("Experiment {n}").format(n=n))
        self.c.dashboard.refresh(select=result.id)


class Dashboard(qt.QWidget):
    """Stored runs and the results of the selected one."""

    def __init__(self, controller) -> None:
        qt.QWidget.__init__(self)
        self.objectName = "Dashboard"
        self.setAttribute(qt.Qt.WA_StyledBackground, True)
        self.c = controller
        self.runs = []
        self.run = None
        self.shown_image: str | None = None

        lay = qt.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        left = qt.QWidget()
        left.setFixedWidth(200)
        lv = qt.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        head = qt.QWidget()
        hl = qt.QHBoxLayout(head)
        hl.setContentsMargins(12, 10, 8, 8)
        t = qt.QLabel(_("Runs"))
        t.objectName = "SectionTitle"
        f = qt.QFont(t.font)
        f.setBold(True)
        t.setFont(f)
        hl.addWidget(t, 1)
        self.count_label = muted("", wrap=False)
        hl.addWidget(self.count_label)
        lv.addWidget(head)
        self.list = qt.QListWidget()
        self.list.objectName = "RunList"
        self.list.setFocusPolicy(qt.Qt.StrongFocus)
        self.list.setSelectionMode(qt.QAbstractItemView.ExtendedSelection)
        self.list.setContextMenuPolicy(qt.Qt.CustomContextMenu)
        self.list.toolTip = ""
        lv.addWidget(self.list, 1)
        lay.addWidget(left)

        self.stack = qt.QStackedWidget()
        self.empty = qt.QWidget()
        ev = qt.QVBoxLayout(self.empty)
        ev.addStretch(1)
        big = qt.QLabel()
        big.setPixmap(icon("chart-scatter").pixmap(48, 48))
        big.alignment = qt.Qt.AlignCenter
        ev.addWidget(big)
        msg = qt.QLabel(_("No runs yet"))
        msg.objectName = "DashTitle"
        msg.alignment = qt.Qt.AlignCenter
        ev.addWidget(msg)
        sub = muted(_("Set up an experiment in the panel on the right and press Run."))
        sub.alignment = qt.Qt.AlignCenter
        ev.addWidget(sub)
        ev.addStretch(2)
        self.stack.addWidget(self.empty)

        content = qt.QWidget()
        self.body = qt.QVBoxLayout(content)
        self.body.setContentsMargins(20, 14, 20, 20)
        self.body.setSpacing(10)
        title_row = qt.QHBoxLayout()
        self.title = qt.QLabel()
        self.title.objectName = "DashTitle"
        title_row.addWidget(self.title, 1)
        self.rename_button = flat_button("pencil", _("Rename"))
        self.notes_button = flat_button("notebook-pen", _("Notes"))
        self.reuse_button = flat_button("copy", _("Use these settings for a new experiment"))
        self.delete_button = flat_button("trash-2", _("Delete this run"))
        for w in (self.rename_button, self.notes_button, self.reuse_button, self.delete_button):
            title_row.addWidget(w)
        self.body.addLayout(title_row)
        self.subtitle = muted("")
        self.body.addWidget(self.subtitle)
        self.notes = qt.QLabel()
        self.notes.wordWrap = True
        self.body.addWidget(self.notes)
        self.warnings = qt.QLabel()
        self.warnings.wordWrap = True
        self.warnings.styleSheet = f"color: {WARNING};"
        self.body.addWidget(self.warnings)

        self.card_grid = _Cards()
        self.cards, self.card_frames, self.card_tips = {}, {}, {}
        for key, label, tip in (
            ("mean_iou", _("Mean IoU"), _("Intersection over union, averaged over classes")),
            ("balanced_accuracy", _("Balanced accuracy"), _("Recall averaged over classes")),
            ("pixel_accuracy", _("Pixel accuracy"), _("Fraction of pixels classified correctly")),
            ("mean_dice", _("Mean Dice"), _("Dice coefficient averaged over classes")),
            ("kappa", _("Cohen's κ"), _("Agreement beyond chance")),
            (
                "auroc",
                _("Untrained AUROC"),
                _(
                    "How well the model's doubt tells the pixels of the classes left out of "
                    "training from the others: 1 is perfect, 0.5 is chance"
                ),
            ),
        ):
            frame, value = card(label, "—", tip)
            value.textFormat = qt.Qt.RichText
            self.card_grid.add(frame)
            self.cards[key], self.card_frames[key], self.card_tips[key] = value, frame, tip
        self.body.addWidget(self.card_grid)
        self.spread_note = muted("")
        self.body.addWidget(self.spread_note)

        self.body.addWidget(section(_("Classes")))
        self.class_table = _table(
            [_("Class"), _("Pixels"), "IoU", "Dice", _("Precision"), _("Recall")]
        )
        self.body.addWidget(self.class_table)

        cm_row = qt.QHBoxLayout()
        cm_title = section(_("Confusion matrix"))
        cm_row.addWidget(cm_title, 1)
        self.cm_mode = Segmented(
            [("rows", _("% of truth"), None), ("counts", _("Pixels"), None)],
            lambda k: self._fill_confusion(),
        )
        self.cm_mode.set_value("rows")
        self.cm_mode.setMaximumWidth(200)
        cm_row.addWidget(self.cm_mode, 0, qt.Qt.AlignBottom)
        self.body.addLayout(cm_row)
        self.cm_note = muted(_("Rows: labeled class; columns: predicted class."))
        self.body.addWidget(self.cm_note)
        self.confusion = qt.QTableWidget()
        self.confusion.editTriggers = qt.QAbstractItemView.NoEditTriggers
        self.confusion.selectionMode = qt.QAbstractItemView.NoSelection
        self.confusion.frameShape = qt.QFrame.NoFrame
        self.confusion.showGrid = False
        self.confusion.verticalScrollBarPolicy = qt.Qt.ScrollBarAlwaysOff
        self.body.addWidget(self.confusion)

        img_row = qt.QHBoxLayout()
        img_row.addWidget(section(_("Images")), 1)
        self.overlay_mode = Segmented(
            [
                ("prediction", _("Prediction"), None),
                ("labels", _("Labels"), None),
                ("none", _("Image"), None),
            ],
            lambda k: self._show_selected_image(),
        )
        self.overlay_mode.set_value("prediction")
        self.overlay_mode.setMaximumWidth(260)
        img_row.addWidget(self.overlay_mode, 0, qt.Qt.AlignBottom)
        self.body.addLayout(img_row)
        self.body.addWidget(muted(_("Select an image to see it in the view on the right.")))
        self.image_table = _table([_("Image"), _("Fold"), "IoU", _("Accuracy")])
        self.body.addWidget(self.image_table)

        self.body.addWidget(section(_("Folds")))
        self.fold_table = _table(
            [_("Fold"), _("Tested on"), _("Training pixels"), _("Components"), "IoU", "AUROC"],
            1,
        )
        self.body.addWidget(self.fold_table)
        self.body.addStretch(1)
        self.stack.addWidget(scroll(content))
        lay.addWidget(self.stack, 1)

        self.list.connect("currentRowChanged(int)", self._on_select)
        self.list.connect("customContextMenuRequested(QPoint)", self._on_context_menu)
        self.rename_button.connect("clicked()", self._on_rename)
        self.notes_button.connect("clicked()", self._on_notes)
        self.reuse_button.connect("clicked()", self._on_reuse)
        self.delete_button.connect("clicked()", self._on_delete)
        self.image_table.connect("itemSelectionChanged()", self._show_selected_image)

    @property
    def logic(self):
        return self.c.logic

    # -- runs --------------------------------------------------------------------------------
    def refresh(self, select: str | None = None) -> None:
        from ImzDeskLib.modeling import list_runs, runs_dir

        ws = self.logic.workspace if self.logic else None
        current = select or (self.run.id if self.run else None)
        self.runs = list_runs(runs_dir(ws.root)) if ws else []
        self.list.blockSignals(True)
        self.list.clear()
        row = 0
        for i, run in enumerate(self.runs):
            created = datetime.datetime.fromtimestamp(run.created).strftime("%b %d, %H:%M")
            stats = run.spread()
            text = (
                f"{run.title}\n{created} · mIoU {_pm(stats.mean['mean_iou'], stats.sd['mean_iou'])}"
            )
            item = qt.QListWidgetItem(text)
            item.setToolTip(run.notes or run.title)
            self.list.addItem(item)
            if run.id == current:
                row = i
        self.list.blockSignals(False)
        self.count_label.text = str(len(self.runs)) if self.runs else ""
        if self.runs:
            self.list.setCurrentRow(row)
            self._on_select(row)
        else:
            self.run = None
            self.stack.setCurrentIndex(0)

    def _on_select(self, row: int) -> None:
        if not 0 <= row < len(self.runs):
            return
        self.run = self.runs[row]
        self.stack.setCurrentIndex(1)
        self._fill()

    def _names(self) -> dict[int, tuple[str, str]]:
        ws = self.logic.workspace
        return {c.id: (c.name, c.color) for c in ws.settings.classes} if ws else {}

    def _fill(self) -> None:
        run = self.run
        spec, rep = run.spec, run.report
        names = self._names()
        self.title.text = run.title
        created = datetime.datetime.fromtimestamp(run.created).strftime("%Y-%m-%d %H:%M")
        validation = (
            _("{k}-fold subject-disjoint CV").format(k=len({f.index for f in run.folds}))
            if spec.validation == "kfold"
            else _("hold-out")
        )
        if spec.method == "probe":
            from ImzDeskLib.foundation import MODELS

            m = MODELS.get(spec.probe.model)
            parts = [
                _("Linear probe"),
                _("{model} embeddings").format(model=m.title if m else spec.probe.model),
                f"C={spec.probe.C:g}",
                validation,
            ]
        else:
            norm = spec.normalization.upper() if spec.normalization != "none" else _("no")
            parts = [
                "PCA-LDA",
                _("{w:g} Da bins").format(w=spec.bin_width),
                _("{n} normalisation").format(n=norm),
                _("{v:g}% variance").format(v=spec.pca_variance * 100),
                validation,
            ]
            if spec.standardize_bins:
                parts.insert(3, _("standardised bins"))
        if spec.shots:
            parts.append(_("{n} pixels per class").format(n=spec.shots))
        if spec.balance:
            parts.append(_("balanced"))
        if (spec.shots or spec.balance) and spec.spread_subjects:
            parts.append(_("spread over subjects"))
        if spec.repeats > 1:
            parts.append(_("{n} draws").format(n=spec.repeats))
        if spec.unseen:
            left_out = ", ".join(names.get(c, (str(c), ""))[0] for c in spec.unseen)
            parts.append(_("{classes} not trained").format(classes=left_out))
        self.subtitle.text = " · ".join(parts) + f"   —   {created}"
        self.notes.text = f"<i>{html.escape(run.notes)}</i>" if run.notes else ""
        self.notes.visible = bool(run.notes)
        self.warnings.text = "<br>".join("⚠ " + html.escape(w) for w in run.warnings)
        self.warnings.visible = bool(run.warnings)
        # one model per fold and draw: their mean ± deviation, or the pooled
        # figures of a single model
        trained = run.trained(rep)
        stats = run.spread()
        several = stats.n > 1
        for key, value in self.cards.items():
            if key == "auroc":
                continue
            percent = key != "kappa"
            pooled = getattr(trained, key)
            if several:
                value.text = _pm_html(stats.mean[key], stats.sd[key], percent)
                fmt = _pct(pooled) if percent else _num(pooled)
                pooled_tip = _("Pooled over every test pixel: {v}").format(v=fmt)
                self.card_frames[key].toolTip = f"{self.card_tips[key]}\n{pooled_tip}"
            else:
                value.text = _pct(pooled) if percent else _num(pooled)
                self.card_frames[key].toolTip = self.card_tips[key]
        auroc, auroc_sd = run.auroc()
        self.cards["auroc"].text = _pm_html(auroc, auroc_sd, percent=False)
        self.card_grid.set_shown(self.card_frames["auroc"], bool(spec.unseen))
        folds = len({f.index for f in run.folds})
        if several:
            models = (
                _("{k} folds × {n} draws").format(k=folds, n=spec.repeats)
                if spec.repeats > 1
                else _("{k} folds").format(k=folds)
            )
            note = _("Mean ± standard deviation over {models}.").format(models=models)
        else:
            note = ""
        if spec.unseen:
            note += " " + _(
                "Accuracy figures are over the trained classes; the AUROC tells "
                "the untrained classes from them."
            )
        self.spread_note.text = note.strip()
        self.spread_note.visible = bool(note.strip())

        t = self.class_table
        t.setRowCount(0)
        precision, recall = trained.precision, trained.recall
        for i, cid in enumerate(rep.classes):
            name, color = names.get(cid, (str(cid), "#808080"))
            t.insertRow(i)
            if cid in spec.unseen:
                item = qt.QTableWidgetItem(
                    swatch(color), _("{name} (not trained)").format(name=name)
                )
                item.setToolTip(_("Left out of training: the model never predicts it"))
                t.setItem(i, 0, item)
                t.setItem(i, 1, qt.QTableWidgetItem(f"{int(rep.support[i]) // spec.repeats:,}"))
                for col in range(2, 6):
                    t.setItem(i, col, qt.QTableWidgetItem("—"))
                t.setRowHeight(i, 26)
                continue
            j = trained.classes.index(cid)
            t.setItem(i, 0, qt.QTableWidgetItem(swatch(color), name))
            t.setItem(i, 1, qt.QTableWidgetItem(f"{int(rep.support[i]) // spec.repeats:,}"))
            if several:
                m, sd = stats.class_mean, stats.class_sd
                t.setCellWidget(i, 2, _Bar(m["iou"][j], color, sd["iou"][j]))
                t.setCellWidget(i, 3, _Bar(m["dice"][j], color, sd["dice"][j]))
                t.setItem(i, 4, qt.QTableWidgetItem(_pm(m["precision"][j], sd["precision"][j])))
                t.setItem(i, 5, qt.QTableWidgetItem(_pm(m["recall"][j], sd["recall"][j])))
            else:
                t.setCellWidget(i, 2, _Bar(trained.iou[j], color))
                t.setCellWidget(i, 3, _Bar(trained.dice[j], color))
                t.setItem(i, 4, qt.QTableWidgetItem(_pct(precision[j])))
                t.setItem(i, 5, qt.QTableWidgetItem(_pct(recall[j])))
            t.setRowHeight(i, 26)
        _fit_height(t)
        self._fill_confusion()

        fold_of = {img: f.index + 1 for f in run.folds for img in f.test}
        t = self.image_table
        t.blockSignals(True)
        t.setRowCount(0)
        for i, (image_id, r) in enumerate(run.per_image.items()):
            t.insertRow(i)
            name = qt.QTableWidgetItem(icon("image"), image_id)
            name.setData(qt.Qt.UserRole, image_id)
            t.setItem(i, 0, name)
            t.setItem(i, 1, qt.QTableWidgetItem(str(fold_of.get(image_id, ""))))
            r = run.trained(r)
            t.setCellWidget(i, 2, _Bar(r.mean_iou))
            t.setItem(i, 3, qt.QTableWidgetItem(_pct(r.pixel_accuracy)))
            t.setRowHeight(i, 26)
        t.blockSignals(False)
        _fit_height(t)

        # a row per fold, over its draws
        from ImzDeskLib.metrics import mean_sd

        t = self.fold_table
        t.setRowCount(0)
        t.setColumnHidden(5, not spec.unseen)
        by_fold: dict[int, list] = {}
        for f in run.folds:
            by_fold.setdefault(f.index, []).append(f)
        for i, (index, draws) in enumerate(sorted(by_fold.items())):
            f = draws[0]
            t.insertRow(i)
            t.setItem(i, 0, qt.QTableWidgetItem(str(index + 1)))
            tested = qt.QTableWidgetItem(", ".join(f.test))
            tested.setToolTip("\n".join(f.test))
            t.setItem(i, 1, tested)

            def span(values) -> str:
                lo, hi = min(values), max(values)
                return f"{lo:,}" if lo == hi else f"{lo:,}–{hi:,}"

            t.setItem(i, 2, qt.QTableWidgetItem(span([d.n_train for d in draws])))
            t.setItem(i, 3, qt.QTableWidgetItem(span([d.n_components for d in draws])))
            m, sd = mean_sd(np.array([run.trained(d.report).mean_iou for d in draws]))
            t.setCellWidget(i, 4, _Bar(float(m), ACCENT, float(sd)))
            aurocs = [d.auroc for d in draws if d.auroc is not None]
            m, sd = mean_sd(np.array(aurocs or [np.nan]))
            t.setItem(i, 5, qt.QTableWidgetItem(_pm(float(m), float(sd), percent=False)))
            t.setRowHeight(i, 26)
        _fit_height(t)
        # show the first image straight away
        if self.image_table.rowCount:
            row = 0
            for r in range(self.image_table.rowCount):
                if self.image_table.item(r, 0).data(qt.Qt.UserRole) == self.shown_image:
                    row = r
            self.image_table.selectRow(row)

    def _fill_confusion(self) -> None:
        run = self.run
        if run is None:
            return
        rep = run.report
        names = self._names()
        # rows: every class; columns: those the model can predict
        cols = [i for i, c in enumerate(rep.classes) if c not in run.spec.unseen]
        # every test pixel is predicted once per draw: counts are per draw
        cm = np.asarray(rep.confusion, dtype=np.float64)[:, cols] / run.spec.repeats
        self.cm_note.text = _("Rows: labeled class; columns: predicted class.") + (
            " " + _("Pixels are averaged over the draws.") if run.spec.repeats > 1 else ""
        )
        k = len(rep.classes)
        t = self.confusion
        t.clear()
        t.setRowCount(k)
        t.setColumnCount(len(cols))
        labels = [names.get(c, (str(c), ""))[0] for c in rep.classes]
        t.setHorizontalHeaderLabels([labels[j] for j in cols])
        t.setVerticalHeaderLabels(
            [
                _("{name} (not trained)").format(name=n) if c in run.spec.unseen else n
                for n, c in zip(labels, rep.classes, strict=True)
            ]
        )
        rows = self.cm_mode.value == "rows"
        sums = cm.sum(axis=1, keepdims=True)
        frac = np.divide(cm, sums, out=np.zeros_like(cm), where=sums > 0)
        accent = qt.QColor(ACCENT)
        dark_text = qt.QColor("#ffffff")
        for i in range(k):
            for jj, j in enumerate(cols):
                v = frac[i, jj]
                item = qt.QTableWidgetItem(f"{100 * v:.1f}%" if rows else f"{round(cm[i, jj]):,}")
                item.setTextAlignment(qt.Qt.AlignCenter)
                c = qt.QColor(accent)
                c.setAlphaF(0.08 + 0.85 * v)
                item.setBackground(qt.QBrush(c))
                if v > 0.5:
                    item.setForeground(qt.QBrush(dark_text))
                f = item.font()
                f.setBold(i == j)
                item.setFont(f)
                item.setToolTip(
                    _("{n:,} pixels labeled {truth} predicted as {pred}").format(
                        n=round(cm[i, jj]), truth=labels[i], pred=labels[j]
                    )
                )
                t.setItem(i, jj, item)
        t.horizontalHeader().setSectionResizeMode(qt.QHeaderView.Stretch)
        t.verticalHeader().setSectionResizeMode(qt.QHeaderView.Fixed)
        t.verticalHeader().setDefaultSectionSize(34)
        t.setFixedHeight(t.horizontalHeader().height + 34 * k + 4)

    # -- prediction view ---------------------------------------------------------------------
    def _selected_image(self) -> str | None:
        rows = {i.row() for i in self.image_table.selectedIndexes()}
        if len(rows) != 1:
            return None
        item = self.image_table.item(rows.pop(), 0)
        return item.data(qt.Qt.UserRole) if item is not None else None

    def _show_selected_image(self) -> None:
        image_id = self._selected_image()
        if image_id is None or self.run is None:
            return
        self.shown_image = image_id
        self.c.show_run_image(self.run, image_id, self.overlay_mode.value or "prediction")

    # -- actions -----------------------------------------------------------------------------
    def _on_rename(self) -> None:
        if self.run is None:
            return
        name = ask_text(_("Rename run"), _("Name:"), self.run.name)
        if name is None:
            return
        self.run.annotate(name=name)
        self.refresh(select=self.run.id)

    def _on_notes(self) -> None:
        if self.run is None:
            return
        text = ask_text(_("Run notes"), _("Notes:"), self.run.notes, multiline=True)
        if text is None:
            return
        self.run.annotate(notes=text)
        self.refresh(select=self.run.id)

    def selected_runs(self) -> list:
        """The runs selected in the list (at least the current one)."""
        rows = sorted({self.list.row(i) for i in self.list.selectedItems()})
        runs = [self.runs[r] for r in rows if 0 <= r < len(self.runs)]
        if not runs and self.run is not None:
            runs = [self.run]
        return runs

    def _on_context_menu(self, pos) -> None:
        item = self.list.itemAt(pos)
        if item is None:
            return
        if not item.isSelected():
            self.list.setCurrentItem(item)
        runs = self.selected_runs()
        menu = qt.QMenu(self.list)
        if len(runs) == 1:
            menu.addAction(icon("pencil"), _("Rename…"), self._on_rename)
            menu.addAction(icon("notebook-pen"), _("Notes…"), self._on_notes)
            menu.addAction(icon("copy"), _("Use these settings"), self._on_reuse)
            if runs[0].directory is not None:
                menu.addAction(
                    icon("folder-open"),
                    _("Show in folder"),
                    lambda: reveal_path(runs[0].directory),
                )
            menu.addSeparator()
            text = _("Delete")
        else:
            text = _("Delete {n} runs").format(n=len(runs))
        menu.addAction(icon("trash-2", color="#C92A2A"), text, self._on_delete)
        menu.exec_(self.list.viewport().mapToGlobal(pos))

    def delete_selected(self) -> None:
        """Delete key: delete the selected runs when the list has the focus."""
        if self.list.hasFocus():
            self._on_delete()

    def _on_delete(self) -> None:
        runs = self.selected_runs()
        if not runs:
            return
        question = (
            _("Delete the run {name} and its predictions?").format(name=runs[0].title)
            if len(runs) == 1
            else _("Delete {n} runs and their predictions?").format(n=len(runs))
        )
        if not slicer.util.confirmOkCancelDisplay(question):
            return
        for run in runs:
            run.delete()
        self.run = None
        self.refresh()

    def _on_reuse(self) -> None:
        if self.run is not None:
            self.c.setup_page.set_spec(self.run.spec)
            slicer.util.showStatusMessage(_("Settings copied to the experiment form."), 3000)
