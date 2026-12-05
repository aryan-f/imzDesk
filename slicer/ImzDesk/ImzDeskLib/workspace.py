"""Workspaces: a directory tree of imzML images plus settings shared by all of them."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, field_validator

from imzdesk import LabelClass
from imzdesk.sidecar import SIDECAR_DIR, load_yaml, save_yaml

log = logging.getLogger(__name__)

OPTICAL_SUFFIXES = (
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp",
    ".ndpi", ".svs", ".mrxs", ".scn", ".vms", ".bif", ".svslide",
)  # fmt: skip

DEFAULT_CLASSES = [
    LabelClass(id=1, name="Background", color="#999999"),
    LabelClass(id=2, name="Positive", color="#D62728"),
    LabelClass(id=3, name="Negative", color="#2CA02C"),
]


class WorkspaceSettings(BaseModel):
    """Settings shared by every image in a workspace (``.imzDesk/workspace.yaml``).

    Unknown keys written by other versions are kept when the file is saved again.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    classes: list[LabelClass] = Field(default_factory=lambda: list(DEFAULT_CLASSES))
    metadata_fields: list[str] = Field(default_factory=list)

    @field_validator("classes")
    @classmethod
    def _unique_ids(cls, v: list[LabelClass]) -> list[LabelClass]:
        ids = [c.id for c in v]
        if len(ids) != len(set(ids)):
            raise ValueError("class ids must be unique")
        return v

    def next_class_id(self, taken: set[int] = frozenset()) -> int:
        """Return a class id that is neither in the workspace nor in ``taken``."""
        used = {c.id for c in self.classes} | set(taken)
        for i in range(1, 256):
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
    """Classes to show for one image, in the workspace's order.

    The image's own definitions (name, colour) win, since they describe its
    label file. Workspace classes come in the workspace's order, then classes
    only the image knows, then placeholders for ids used in the raster but
    known to neither.
    """
    mine = {c.id: c for c in image_classes}
    out = [mine.get(c.id, c) for c in workspace_classes]
    have = {c.id for c in out}
    for c in image_classes:
        if c.id not in have:
            out.append(c)
            have.add(c.id)
    for i in sorted(set(used_ids) - have - {0}):
        out.append(LabelClass(id=i, name=f"Class {i}"))
    return out


def reorder_classes(classes: list[LabelClass], order: list[int]) -> list[LabelClass]:
    """``classes`` with the ids in ``order`` first, in that order; the rest follow
    in their current order. Ids in ``order`` that are not in ``classes`` are skipped."""
    by_id = {c.id: c for c in classes}
    first = [by_id[i] for i in dict.fromkeys(order) if i in by_id]
    taken = {c.id for c in first}
    return first + [c for c in classes if c.id not in taken]
