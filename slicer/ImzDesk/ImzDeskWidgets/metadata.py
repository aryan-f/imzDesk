"""Inspector page "Metadata": Subject ID and free-form fields, saved as you type."""

from __future__ import annotations

import qt
from slicer.i18n import tr as _

from .inspector import Page
from .style import button, flat_button, hint, section


class MetadataPage(Page):
    """Key–value metadata of the open image."""

    def __init__(self, controller) -> None:
        Page.__init__(self, "metadata", _("Metadata"), "info", _("Metadata"))
        self.c = controller
        b = self.body
        b.addWidget(section(_("Subject")))
        self.subject_edit = qt.QLineEdit()
        self.subject_edit.placeholderText = _("e.g. patient or animal ID")
        b.addWidget(self.subject_edit)
        b.addWidget(
            hint(
                _(
                    "Modeling keeps a subject's images out of both training and "
                    "evaluation. Images without one count as their own subject."
                )
            )
        )
        b.addWidget(section(_("Fields")))
        self.grid = qt.QGridLayout()
        self.grid.setHorizontalSpacing(6)
        self.grid.setVerticalSpacing(4)
        self.grid.setColumnStretch(1, 1)
        b.addLayout(self.grid)
        self.add_button = button(_("Add field"), "plus")
        row = qt.QHBoxLayout()
        row.addWidget(self.add_button)
        row.addStretch(1)
        b.addLayout(row)
        self.finish()
        self.rows: list[tuple[qt.QLineEdit, qt.QLineEdit, qt.QToolButton]] = []
        self._loading = False
        self.timer = qt.QTimer()
        self.timer.setSingleShot(True)
        self.timer.setInterval(600)
        self.timer.connect("timeout()", self.save)
        self.subject_edit.connect("textEdited(QString)", lambda t: self._changed())
        self.add_button.connect("clicked()", lambda: self._add_row("", "", focus=True))

    def load(self, image, workspace_fields) -> None:
        """Show the metadata of ``image`` (or clear the page)."""
        self.flush()
        self._loading = True
        for k, v, rm in self.rows:
            for w in (k, v, rm):
                self.grid.removeWidget(w)
                w.deleteLater()
        self.rows = []
        has = image is not None
        self.subject_edit.enabled = has
        self.add_button.enabled = has
        if has:
            meta = image.metadata
            self.subject_edit.text = meta.subject_id
            fields = dict.fromkeys(workspace_fields, "") | meta.fields
            for key, value in fields.items():
                self._add_row(key, value)
        else:
            self.subject_edit.text = ""
        self._loading = False

    def _add_row(self, key: str, value: str, focus: bool = False) -> None:
        k = qt.QLineEdit(key)
        k.placeholderText = _("Field")
        k.setMaximumWidth(120)
        v = qt.QLineEdit(value)
        v.placeholderText = _("Value")
        rm = flat_button("x", _("Remove this field"))
        r = len(self.rows)
        self.grid.addWidget(k, r, 0)
        self.grid.addWidget(v, r, 1)
        self.grid.addWidget(rm, r, 2)
        row = (k, v, rm)
        self.rows.append(row)
        k.connect("textEdited(QString)", lambda t: self._changed())
        v.connect("textEdited(QString)", lambda t: self._changed())
        rm.connect("clicked()", lambda row=row: self._remove(row))
        if focus:
            k.setFocus()

    def _remove(self, row) -> None:
        for w in row:
            w.visible = False
        self.rows = [r for r in self.rows if r is not row]
        self._changed()

    def _changed(self) -> None:
        if self._loading:
            return
        self.c.set_save_state("pending")
        self.timer.start()

    def flush(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.save()

    def save(self) -> None:
        if self.c.logic is None or self.c.logic.image is None:
            return
        fields = {}
        for k, v, _rm in self.rows:
            key = k.text.strip()
            if key:
                fields[key] = v.text
        try:
            self.c.logic.save_metadata(self.subject_edit.text.strip(), fields)
        except Exception as exc:
            self.c.set_save_state("error", str(exc))
            return
        self.c.set_save_state("saved")
        self.c.metadata_changed()
