"""The Modeling section: PCA-LDA experiments over the workspace's labeled images."""

from __future__ import annotations

import datetime
import html
import logging

import numpy as np
import qt
from slicer.i18n import tr as _

import slicer

from .common import ask_text, double_spin, int_spin

log = logging.getLogger(__name__)

USE, TEST, NAME, SUBJECT = range(4)


def _pct(v) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{100 * v:.1f}%"


def _num(v) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.3f}"


class ModelingPanel:
    """Pick images, classes and validation; run; browse stored runs."""

    def __init__(self, layout, widget) -> None:
        self.widget = widget
        self.entries = []
        self.runs = []
        self.job = None

        lay = qt.QFormLayout()
        layout.addRow(lay)
        self.images = qt.QTableWidget(0, 4)
        self.images.setHorizontalHeaderLabels([_("Use"), _("Test"), _("Image"), _("Subject")])
        header = self.images.horizontalHeader()
        header.setSectionResizeMode(qt.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(NAME, qt.QHeaderView.Stretch)
        self.images.verticalHeader().hide()
        self.images.setMinimumHeight(160)
        self.images.toolTip = _(
            "Labeled images of the workspace. 'Test' marks the hold-out images."
        )
        lay.addRow(_("Images:"), self.images)
        sel_row = qt.QHBoxLayout()
        all_button = qt.QPushButton(_("All"))
        none_button = qt.QPushButton(_("None"))
        refresh = qt.QPushButton(_("Refresh"))
        for b in (all_button, none_button, refresh):
            sel_row.addWidget(b)
        sel_row.addStretch(1)
        lay.addRow("", sel_row)

        self.classes = qt.QListWidget()
        self.classes.setMaximumHeight(90)
        lay.addRow(_("Classes:"), self.classes)

        val_row = qt.QHBoxLayout()
        self.kfold_radio = qt.QRadioButton(_("K-fold, subject-disjoint"))
        self.holdout_radio = qt.QRadioButton(_("Hold-out (Test column)"))
        self.kfold_radio.checked = True
        self.k_spin = int_spin(2, 100, 5)
        self.k_spin.prefix = "k = "
        val_row.addWidget(self.kfold_radio)
        val_row.addWidget(self.k_spin)
        val_row.addWidget(self.holdout_radio)
        lay.addRow(_("Validation:"), val_row)

        self.bin_spin = double_spin(0.001, 100, 1.0, 0.1, 3)
        self.bin_spin.suffix = " Da"
        lay.addRow(_("Bin width:"), self.bin_spin)
        self.norm_combo = qt.QComboBox()
        for key, label in (("tic", "TIC"), ("rms", "RMS"), ("max", "Max"), ("none", "None")):
            self.norm_combo.addItem(label, key)
        lay.addRow(_("Normalisation:"), self.norm_combo)
        self.variance_spin = double_spin(0.01, 1.0, 0.95, 0.01, 2)
        self.variance_spin.toolTip = _("Fraction of variance kept by PCA (1 keeps everything)")
        lay.addRow(_("PCA variance:"), self.variance_spin)
        self.shots_spin = int_spin(0, 10_000_000, 0, 10)
        self.shots_spin.specialValueText = _("all pixels")
        self.shots_spin.toolTip = _("Few-shot training: at most this many pixels per class")
        lay.addRow(_("Pixels per class:"), self.shots_spin)
        self.balance_check = qt.QCheckBox(_("Balance classes (subsample to the rarest)"))
        lay.addRow("", self.balance_check)
        self.seed_spin = int_spin(0, 2**31 - 1, 0)
        lay.addRow(_("Seed:"), self.seed_spin)

        run_row = qt.QHBoxLayout()
        self.run_button = qt.QPushButton(_("Run experiment"))
        self.cancel_button = qt.QPushButton(_("Cancel"))
        self.cancel_button.enabled = False
        run_row.addWidget(self.run_button, 1)
        run_row.addWidget(self.cancel_button)
        lay.addRow(run_row)
        self.progress = qt.QProgressBar()
        self.progress.visible = False
        lay.addRow(self.progress)

        runs_box = qt.QGroupBox(_("Runs"))
        runs_lay = qt.QVBoxLayout(runs_box)
        self.runs_table = qt.QTableWidget(0, 5)
        self.runs_table.setHorizontalHeaderLabels(
            [_("Run"), _("Created"), _("mIoU"), _("Bal. acc."), _("κ")]
        )
        rh = self.runs_table.horizontalHeader()
        rh.setSectionResizeMode(qt.QHeaderView.ResizeToContents)
        rh.setSectionResizeMode(0, qt.QHeaderView.Stretch)
        self.runs_table.verticalHeader().hide()
        self.runs_table.selectionBehavior = qt.QAbstractItemView.SelectRows
        self.runs_table.selectionMode = qt.QAbstractItemView.SingleSelection
        self.runs_table.editTriggers = qt.QAbstractItemView.NoEditTriggers
        self.runs_table.setMinimumHeight(120)
        runs_lay.addWidget(self.runs_table)
        run_buttons = qt.QHBoxLayout()
        self.rename_button = qt.QPushButton(_("Rename…"))
        self.notes_button = qt.QPushButton(_("Notes…"))
        self.delete_button = qt.QPushButton(_("Delete"))
        self.load_spec_button = qt.QPushButton(_("Reuse settings"))
        self.load_spec_button.toolTip = _("Fill the form with this run's settings")
        for b in (self.rename_button, self.notes_button, self.load_spec_button, self.delete_button):
            run_buttons.addWidget(b)
        runs_lay.addLayout(run_buttons)
        pred_row = qt.QHBoxLayout()
        self.prediction_combo = qt.QComboBox()
        self.prediction_combo.toolTip = _("Evaluated images of the selected run")
        self.show_prediction_button = qt.QPushButton(_("Show prediction"))
        self.hide_prediction_button = qt.QPushButton(_("Hide"))
        pred_row.addWidget(self.prediction_combo, 1)
        pred_row.addWidget(self.show_prediction_button)
        pred_row.addWidget(self.hide_prediction_button)
        runs_lay.addLayout(pred_row)
        self.details = qt.QTextBrowser()
        self.details.setMinimumHeight(220)
        runs_lay.addWidget(self.details)
        lay.addRow(runs_box)

        all_button.connect("clicked()", lambda: self._check_all(True))
        none_button.connect("clicked()", lambda: self._check_all(False))
        refresh.connect("clicked()", self.refresh)
        self.run_button.connect("clicked()", self._on_run)
        self.cancel_button.connect("clicked()", self._on_cancel)
        self.runs_table.connect("itemSelectionChanged()", self._on_run_selected)
        self.rename_button.connect("clicked()", self._on_rename)
        self.notes_button.connect("clicked()", self._on_notes)
        self.delete_button.connect("clicked()", self._on_delete)
        self.load_spec_button.connect("clicked()", self._on_reuse)
        self.show_prediction_button.connect("clicked()", self._on_show_prediction)
        self.hide_prediction_button.connect("clicked()", self._on_hide_prediction)
        self._on_run_selected()

    @property
    def logic(self):
        return self.widget.logic

    # -- inputs ----------------------------------------------------------------------------
    def refresh(self) -> None:
        """Reload images, classes and runs from the workspace."""
        ws = self.logic.workspace if self.logic else None
        checked = {e.id for e, use in self._rows() if use}
        self.images.setRowCount(0)
        self.classes.clear()
        self.entries = []
        if ws is None:
            self._fill_runs()
            return
        from imzdesk import ImageMetadata
        from imzdesk.sidecar import SidecarPaths, load_yaml

        entries = [e for e in self.widget.entries if e.has_sidecar("labels.npy")]
        self.entries = entries
        for e in entries:
            meta = load_yaml(ImageMetadata, SidecarPaths(e.path).metadata)
            r = self.images.rowCount
            self.images.insertRow(r)
            for col, state in ((USE, not checked or e.id in checked), (TEST, False)):
                item = qt.QTableWidgetItem()
                item.setFlags(qt.Qt.ItemIsUserCheckable | qt.Qt.ItemIsEnabled)
                item.setCheckState(qt.Qt.Checked if state else qt.Qt.Unchecked)
                self.images.setItem(r, col, item)
            name = qt.QTableWidgetItem(e.id)
            name.setFlags(qt.Qt.ItemIsEnabled)
            self.images.setItem(r, NAME, name)
            subject = qt.QTableWidgetItem(meta.subject_id or "—")
            subject.setFlags(qt.Qt.ItemIsEnabled)
            subject.setToolTip(_("Images without a Subject ID count as their own subject"))
            self.images.setItem(r, SUBJECT, subject)
        for c in ws.settings.classes:
            item = qt.QListWidgetItem(f"{c.name} ({c.id})")
            item.setData(qt.Qt.UserRole, c.id)
            item.setFlags(qt.Qt.ItemIsUserCheckable | qt.Qt.ItemIsEnabled)
            item.setCheckState(qt.Qt.Checked)
            pixmap = qt.QPixmap(12, 12)
            pixmap.fill(qt.QColor(c.color))
            item.setIcon(qt.QIcon(pixmap))
            self.classes.addItem(item)
        self._fill_runs()

    def _rows(self):
        for r, e in enumerate(self.entries):
            item = self.images.item(r, USE)
            if item is not None:
                yield e, item.checkState() == qt.Qt.Checked

    def _check_all(self, on: bool) -> None:
        for r in range(self.images.rowCount):
            self.images.item(r, USE).setCheckState(qt.Qt.Checked if on else qt.Qt.Unchecked)

    def spec(self):
        """The experiment described by the form."""
        from ImzDeskLib.modeling import ExperimentSpec

        images, test = [], []
        for r, e in enumerate(self.entries):
            if self.images.item(r, USE).checkState() == qt.Qt.Checked:
                images.append(e.id)
                if self.images.item(r, TEST).checkState() == qt.Qt.Checked:
                    test.append(e.id)
        classes = [
            int(self.classes.item(i).data(qt.Qt.UserRole))
            for i in range(self.classes.count)
            if self.classes.item(i).checkState() == qt.Qt.Checked
        ]
        return ExperimentSpec(
            images=images,
            validation="kfold" if self.kfold_radio.checked else "holdout",
            k=self.k_spin.value,
            test_images=test if self.holdout_radio.checked else [],
            classes=classes,
            bin_width=self.bin_spin.value,
            normalization=self.norm_combo.currentData,
            pca_variance=self.variance_spin.value,
            shots=self.shots_spin.value or None,
            balance=self.balance_check.checked,
            seed=self.seed_spin.value,
        )

    def set_spec(self, spec) -> None:
        """Fill the form from a stored run's spec."""
        for r, e in enumerate(self.entries):
            use = e.id in spec.images
            self.images.item(r, USE).setCheckState(qt.Qt.Checked if use else qt.Qt.Unchecked)
            test = e.id in spec.test_images
            self.images.item(r, TEST).setCheckState(qt.Qt.Checked if test else qt.Qt.Unchecked)
        for i in range(self.classes.count):
            item = self.classes.item(i)
            on = int(item.data(qt.Qt.UserRole)) in spec.classes
            item.setCheckState(qt.Qt.Checked if on else qt.Qt.Unchecked)
        self.kfold_radio.checked = spec.validation == "kfold"
        self.holdout_radio.checked = spec.validation == "holdout"
        self.k_spin.value = spec.k
        self.bin_spin.value = spec.bin_width
        self.norm_combo.setCurrentIndex(self.norm_combo.findData(spec.normalization))
        self.variance_spin.value = spec.pca_variance
        self.shots_spin.value = spec.shots or 0
        self.balance_check.checked = spec.balance
        self.seed_spin.value = spec.seed

    # -- running ---------------------------------------------------------------------------
    def _on_run(self) -> None:
        from ImzDeskLib.modeling import Experiment, runs_dir

        try:
            spec = self.spec()
        except Exception as exc:
            slicer.util.errorDisplay(_("Invalid experiment: {error}").format(error=exc))
            return
        if self.widget.logic.has_unsaved_labels() and slicer.util.confirmYesNoDisplay(
            _("The open image has unsaved labels. Save them before running?")
        ):
            self.widget.on_save_labels()
        paths = {e.id: (e.path, e.ibd_path) for e in self.entries}
        experiment = Experiment(spec, paths, runs_dir(self.logic.workspace.root))

        def work(job):
            return experiment.run(lambda f, m: job.report(f, m))

        self.run_button.enabled = False
        self.cancel_button.enabled = True
        self.progress.visible = True
        self.progress.value = 0
        self.job = self.widget.monitor.submit(
            _("Experiment"), work, on_done=self._on_done, on_progress=self._on_progress
        )

    def _on_progress(self, job) -> None:
        self.progress.value = int(job.fraction * 100)
        self.progress.format = f"{job.message} (%p%)"

    def _on_cancel(self) -> None:
        if self.job is not None:
            self.job.cancel()

    def _on_done(self, job) -> None:
        from ImzDeskLib.jobs import Cancelled

        self.job = None
        self.run_button.enabled = True
        self.cancel_button.enabled = False
        self.progress.visible = False
        try:
            result = job.result()
        except Cancelled:
            slicer.util.showStatusMessage(_("Experiment cancelled."), 3000)
            return
        except Exception as exc:
            log.exception("experiment failed")
            slicer.util.errorDisplay(_("The experiment failed: {error}").format(error=exc))
            return
        self._fill_runs(select=result.id)

    # -- runs ------------------------------------------------------------------------------
    def _fill_runs(self, select: str | None = None) -> None:
        from ImzDeskLib.modeling import list_runs, runs_dir

        ws = self.logic.workspace if self.logic else None
        self.runs = list_runs(runs_dir(ws.root)) if ws else []
        current = select or (self._selected().id if self._selected() else None)
        self.runs_table.setRowCount(0)
        for run in self.runs:
            r = self.runs_table.rowCount
            self.runs_table.insertRow(r)
            created = datetime.datetime.fromtimestamp(run.created).strftime("%Y-%m-%d %H:%M")
            rep = run.report
            cells = (
                run.title,
                created,
                _pct(rep.mean_iou),
                _pct(rep.balanced_accuracy),
                _num(rep.kappa),
            )
            for c, text in enumerate(cells):
                item = qt.QTableWidgetItem(text)
                if c == 0 and run.notes:
                    item.setToolTip(run.notes)
                self.runs_table.setItem(r, c, item)
            if run.id == current:
                self.runs_table.selectRow(r)
        self._on_run_selected()

    def _selected(self):
        rows = {i.row() for i in self.runs_table.selectedIndexes()}
        if len(rows) != 1:
            return None
        r = rows.pop()
        return self.runs[r] if r < len(self.runs) else None

    def _on_run_selected(self) -> None:
        run = self._selected()
        for b in (self.rename_button, self.notes_button, self.delete_button, self.load_spec_button):
            b.enabled = run is not None
        self.prediction_combo.clear()
        if run is None:
            self.details.setHtml("")
            self.show_prediction_button.enabled = False
            return
        for image_id in [i for f in run.folds for i in f.test]:
            self.prediction_combo.addItem(image_id)
        current = self.logic.entry.id if self.logic.entry else None
        idx = self.prediction_combo.findText(current) if current else -1
        if idx >= 0:
            self.prediction_combo.setCurrentIndex(idx)
        self.show_prediction_button.enabled = self.prediction_combo.count > 0
        self.details.setHtml(self._report_html(run))

    def _class_names(self) -> dict[int, str]:
        ws = self.logic.workspace
        return {c.id: c.name for c in ws.settings.classes} if ws else {}

    def _report_html(self, run) -> str:
        names = self._class_names()
        spec = run.spec
        rep = run.report
        esc = html.escape
        out = [f"<h3>{esc(run.title)}</h3>"]
        if run.notes:
            out.append(f"<p><i>{esc(run.notes)}</i></p>")
        for w in run.warnings:
            out.append(f"<p style='color:#b35900'>⚠ {esc(w)}</p>")
        validation = (
            _("{k}-fold, subject-disjoint").format(k=len(run.folds))
            if spec.validation == "kfold"
            else _("hold-out")
        )
        out.append(
            "<p>"
            + _(
                "PCA-LDA on {width:g} Da bins, {norm} normalisation, {var:g} PCA variance; {val}."
            ).format(
                width=spec.bin_width,
                norm=spec.normalization.upper() if spec.normalization != "none" else _("no"),
                var=spec.pca_variance,
                val=validation,
            )
            + (f" {spec.shots} " + _("pixels per class.") if spec.shots else "")
            + "</p>"
        )
        out.append(
            "<p>"
            + _(
                "Pixel accuracy {acc}, balanced accuracy {bal}, mIoU {miou}, mean Dice {dice}, κ {kappa}."
            ).format(
                acc=_pct(rep.pixel_accuracy),
                bal=_pct(rep.balanced_accuracy),
                miou=_pct(rep.mean_iou),
                dice=_pct(rep.mean_dice),
                kappa=_num(rep.kappa),
            )
            + "</p>"
        )
        out.append(
            "<table border='1' cellspacing='0' cellpadding='3'><tr><th>"
            + "</th><th>".join([_("Class"), _("Pixels"), "IoU", "Dice"])
            + "</th></tr>"
        )
        for i, cid in enumerate(rep.classes):
            out.append(
                f"<tr><td>{esc(names.get(cid, str(cid)))}</td><td>{int(rep.support[i]):,}</td>"
                f"<td>{_pct(rep.iou[i])}</td><td>{_pct(rep.dice[i])}</td></tr>"
            )
        out.append("</table>")
        out.append("<p><b>" + _("Confusion matrix") + "</b> (" + _("rows: truth") + ")</p>")
        out.append("<table border='1' cellspacing='0' cellpadding='3'><tr><th></th>")
        out += [f"<th>{esc(names.get(c, str(c)))}</th>" for c in rep.classes]
        out.append("</tr>")
        for i, cid in enumerate(rep.classes):
            row = "".join(f"<td align='right'>{int(v):,}</td>" for v in rep.confusion[i])
            out.append(f"<tr><th>{esc(names.get(cid, str(cid)))}</th>{row}</tr>")
        out.append("</table>")
        if len(run.folds) > 1:
            out.append("<p><b>" + _("Folds") + "</b></p><ul>")
            for f in run.folds:
                out.append(
                    "<li>"
                    + _(
                        "Fold {n}: mIoU {miou}, {comp} components, {train:,} training pixels; tested on {test}"
                    ).format(
                        n=f.index + 1,
                        miou=_pct(f.report.mean_iou),
                        comp=f.n_components,
                        train=f.n_train,
                        test=esc(", ".join(f.test)),
                    )
                    + "</li>"
                )
            out.append("</ul>")
        if run.per_image:
            out.append("<p><b>" + _("Per image") + "</b></p><ul>")
            for image_id, r in run.per_image.items():
                out.append(
                    f"<li>{esc(image_id)}: mIoU {_pct(r.mean_iou)}, "
                    + _("accuracy")
                    + f" {_pct(r.pixel_accuracy)}</li>"
                )
            out.append("</ul>")
        return "".join(out)

    def _on_rename(self) -> None:
        run = self._selected()
        if run is None:
            return
        name = ask_text(_("Rename run"), _("Name:"), run.name)
        if name is None:
            return
        run.annotate(name=name)
        self._fill_runs(select=run.id)

    def _on_notes(self) -> None:
        run = self._selected()
        if run is None:
            return
        text = ask_text(_("Run notes"), _("Notes:"), run.notes, multiline=True)
        if text is None:
            return
        run.annotate(notes=text)
        self._fill_runs(select=run.id)

    def _on_delete(self) -> None:
        run = self._selected()
        if run is None:
            return
        if not slicer.util.confirmOkCancelDisplay(
            _("Delete the run {name} and its predictions?").format(name=run.title)
        ):
            return
        run.delete()
        self._fill_runs()

    def _on_reuse(self) -> None:
        run = self._selected()
        if run is not None:
            self.set_spec(run.spec)

    def _on_show_prediction(self) -> None:
        run = self._selected()
        image_id = self.prediction_combo.currentText
        if run is None or not image_id:
            return
        entry = next((e for e in self.widget.entries if e.id == image_id), None)
        if entry is None:
            slicer.util.errorDisplay(_("{id} is no longer in the workspace.").format(id=image_id))
            return
        if self.logic.entry is None or self.logic.entry.id != image_id:
            if not self.widget.confirm_discard():
                return
            self.widget.open_entry(entry)
        try:
            raster = run.prediction(image_id)
        except OSError as exc:
            slicer.util.errorDisplay(_("Cannot read the prediction: {error}").format(error=exc))
            return
        self.logic.show_prediction(raster, f"{run.title} prediction")

    def _on_hide_prediction(self) -> None:
        self.logic.remove_prediction()
