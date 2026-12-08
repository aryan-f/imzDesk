"""Workspaces: a directory tree of imzML images plus settings shared by all of them."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, field_validator

from imzdesk import BACKGROUND, UNLABELED, LabelClass
from imzdesk.sidecar import SIDECAR_DIR, LabelSet, load_yaml, save_yaml
from imzdesk.sidecar.models import drop_background_conflicts

log = logging.getLogger(__name__)

OPTICAL_SUFFIXES = (
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp",
    ".ndpi", ".svs", ".mrxs", ".scn", ".vms", ".bif", ".svslide",
)  # fmt: skip

DEFAULT_CLASSES = [LabelClass.background()]


def _rename_duplicates(items):
    """Give classes that repeat an earlier class's name (older files) their id as a suffix."""
    if not isinstance(items, list):
        return items
    seen, out = set(), []
    for item in items:
        if isinstance(item, dict) and "name" in item:
            key = str(item["name"]).strip().casefold()
            if key in seen:
                item = {**item, "name": f"{item['name']} ({item.get('id')})"}
                log.warning("renamed a repeated class name to %r", item["name"])
            seen.add(str(item["name"]).strip().casefold())
        out.append(item)
    return out


class WorkspaceSettings(BaseModel):
    """Settings shared by every image in a workspace (``.imzDesk/workspace.yaml``).

    The workspace owns the classes: their ids are the values in every image's
    label raster. *Background* (id ``0``) always comes first. Unknown keys
    written by other versions are kept when the file is saved again.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    classes: list[LabelClass] = Field(
        default_factory=lambda: list(DEFAULT_CLASSES), validate_default=True
    )
    metadata_fields: list[str] = Field(default_factory=list)

    @field_validator("classes", mode="before")
    @classmethod
    def _legacy(cls, v):
        return _rename_duplicates(drop_background_conflicts(v))

    @field_validator("classes")
    @classmethod
    def _unique_ids(cls, v: list[LabelClass]) -> list[LabelClass]:
        ids = [c.id for c in v]
        if len(ids) != len(set(ids)):
            raise ValueError("class ids must be unique")
        names = [c.name.strip().casefold() for c in v]
        if len(names) != len(set(names)):
            raise ValueError("class names must be unique")
        background = next((c for c in v if c.id == BACKGROUND), LabelClass.background())
        return [background, *(c for c in v if c.id != BACKGROUND)]

    def class_by_id(self, cid: int) -> LabelClass | None:
        """The workspace's class with id ``cid``, or ``None``."""
        return next((c for c in self.classes if c.id == cid), None)

    def next_class_id(self, taken: set[int] = frozenset()) -> int:
        """Return a class id that is neither in the workspace nor in ``taken``."""
        used = {c.id for c in self.classes} | set(taken)
        for i in range(BACKGROUND + 1, UNLABELED):
            if i not in used:
                return i
        raise ValueError("no class ids left")


@dataclass(frozen=True)
class ImageEntry:
    """An image found in the workspace.

    Attributes
    ----------
    id : str
        Workspace-relative POSIX path of the ``.imzML`` file.
    path : Path
        Absolute path of the ``.imzML`` file.
    ibd_path : Path
        Absolute path of the matching ``.ibd`` file.
    """

    id: str
    path: Path
    ibd_path: Path

    @property
    def name(self) -> str:
        """File stem."""
        return self.path.stem

    @property
    def folder(self) -> str:
        """Workspace-relative folder (``""`` at the root)."""
        parent = str(PurePosixPath(self.id).parent)
        return "" if parent == "." else parent

    def has_sidecar(self, suffix: str) -> bool:
        """Whether ``.imzDesk/<stem>.<suffix>`` exists."""
        return (self.path.parent / SIDECAR_DIR / f"{self.path.stem}.{suffix}").exists()

    def optical_candidates(self) -> list[Path]:
        """Files next to the image that could be its optical image, best guesses first.

        Files whose name starts with the image's stem come first.
        """
        stem = self.path.stem.lower()
        found = []
        try:
            children = list(self.path.parent.iterdir())
        except OSError:
            return []
        for p in children:
            name = p.name.lower()
            if name.startswith(".") or not name.endswith(OPTICAL_SUFFIXES) or not p.is_file():
                continue
            found.append(p)
        return sorted(found, key=lambda p: (not p.name.lower().startswith(stem), p.name.lower()))


class Workspace:
    """A directory tree containing mass spectrometry images.

    Images stay where they are; imzDesk only adds hidden ``.imzDesk``
    directories. Workspace settings live in ``<root>/.imzDesk/workspace.yaml``.

    Parameters
    ----------
    root : path-like
        Workspace directory.
    """

    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(os.path.abspath(root))
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)

    @property
    def settings_path(self) -> Path:
        """``<root>/.imzDesk/workspace.yaml``."""
        return self.root / SIDECAR_DIR / "workspace.yaml"

    @property
    def settings(self) -> WorkspaceSettings:
        """Workspace settings (defaults when the file does not exist yet)."""
        return load_yaml(WorkspaceSettings, self.settings_path)

    def save_settings(self, settings: WorkspaceSettings) -> None:
        """Persist workspace settings."""
        save_yaml(settings, self.settings_path)

    def scan(self) -> list[ImageEntry]:
        """Find every image under the root, recursively, sorted by id.

        Hidden directories are skipped and symlinked directories are followed
        with loop protection. Images without a matching ``.ibd`` are skipped.
        """
        entries = []
        for dirpath, filenames in _walk(self.root):
            ibds = {fn[:-4]: fn for fn in filenames if fn.lower().endswith(".ibd")}
            for fn in filenames:
                if not fn.lower().endswith(".imzml"):
                    continue
                ibd = ibds.get(fn[:-6])
                if ibd is None:
                    log.warning("skipping %s: no matching .ibd file", dirpath / fn)
                    continue
                rel = (dirpath / fn).relative_to(self.root).as_posix()
                entries.append(ImageEntry(rel, dirpath / fn, dirpath / ibd))
        return sorted(entries, key=lambda e: e.id.lower())

    def update_image_classes(self, classes: list[LabelClass], skip: Path | None = None) -> int:
        """Write new names or colours of ``classes`` into every image's label file that
        lists them (except ``skip``'s), so files read without the workbench agree.

        Returns the number of files rewritten.
        """
        by_id = {c.id: c for c in classes}
        n = 0
        for entry in self.scan():
            if skip is not None and entry.path == skip:
                continue
            path = entry.path.parent / SIDECAR_DIR / f"{entry.path.stem}.labels.yaml"
            if not path.exists():
                continue
            try:
                current = load_yaml(LabelSet, path).classes
            except Exception as exc:  # an unreadable file is left alone
                log.warning("not updating %s: %s", path, exc)
                continue
            updated = [by_id.get(c.id, c) for c in current]
            if updated != current:
                save_yaml(LabelSet(classes=updated), path)
                n += 1
        return n


def _walk(root: Path) -> Iterator[tuple[Path, list[str]]]:
    seen: set[tuple[int, int]] = set()
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            st = directory.stat()
        except OSError:
            continue
        key = (st.st_dev, st.st_ino)
        if key in seen:
            continue
        seen.add(key)
        files, dirs = [], []
        try:
            with os.scandir(directory) as it:
                for entry in it:
                    if entry.name.startswith("."):
                        continue
                    try:
                        if entry.is_dir():
                            dirs.append(Path(entry.path))
                        elif entry.is_file():
                            files.append(entry.name)
                    except OSError:
                        continue
        except OSError as exc:
            log.warning("cannot read %s: %s", directory, exc)
            continue
        yield directory, files
        stack.extend(sorted(dirs, reverse=True))


def merge_classes(
    image_classes: list[LabelClass], workspace_classes: list[LabelClass], used_ids: set[int]
) -> list[LabelClass]:
    """Classes to show for one image: the workspace's, in its order.

    The workspace defines what each id means, so its names and colours win.
    Classes only the image's label file knows come next (e.g. an image moved
    in from another workspace), then placeholders for ids used in the raster
    but known to neither. *Background* is always first.
    """
    out = list(workspace_classes)
    have = {c.id for c in out}
    names = {c.name.strip().casefold() for c in out}
    for c in image_classes:
        if c.id not in have:
            # an image-only class whose name the workspace already uses for another id
            name = c.name if c.name.strip().casefold() not in names else f"{c.name} ({c.id})"
            out.append(c.model_copy(update={"name": name}))
            have.add(c.id)
            names.add(name.strip().casefold())
    for i in sorted(set(used_ids) - have - {UNLABELED}):
        out.append(LabelClass(id=i, name=f"Class {i}"))
    if BACKGROUND not in {c.id for c in out}:
        out.insert(0, LabelClass.background())
    background = next(c for c in out if c.id == BACKGROUND)
    return [background, *(c for c in out if c.id != BACKGROUND)]


def reorder_classes(classes: list[LabelClass], order: list[int]) -> list[LabelClass]:
    """``classes`` with the ids in ``order`` first, in that order; the rest follow
    in their current order. Ids in ``order`` that are not in ``classes`` are skipped.
    *Background* stays first."""
    by_id = {c.id: c for c in classes}
    first = [by_id[i] for i in dict.fromkeys(order) if i in by_id]
    taken = {c.id for c in first}
    out = first + [c for c in classes if c.id not in taken]
    return sorted(out, key=lambda c: c.id != BACKGROUND)
