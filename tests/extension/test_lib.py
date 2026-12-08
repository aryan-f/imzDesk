import os

import numpy as np
import pytest
from ImzDeskLib.cache import ImageCache, open_image, tic_values
from ImzDeskLib.workspace import (
    DEFAULT_CLASSES,
    Workspace,
    WorkspaceSettings,
    merge_classes,
    reorder_classes,
)

from imzdesk import LabelClass

from ..conftest import write_imzml


def test_scan_finds_images_recursively(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    write_imzml(tmp_path / "a" / "b" / "x.imzML")
    write_imzml(tmp_path / "y.imzML")
    (tmp_path / "lonely.imzML").write_text("")  # no .ibd: skipped
    hidden = tmp_path / ".imzDesk"
    hidden.mkdir()
    write_imzml(hidden / "z.imzML")  # hidden folders are skipped
    os.symlink(tmp_path / "a", tmp_path / "a" / "b" / "loop")  # loops are not followed twice
    entries = Workspace(tmp_path).scan()
    assert [e.id for e in entries] == ["a/b/x.imzML", "y.imzML"]
    assert entries[0].folder == "a/b" and entries[1].folder == "" and entries[0].name == "x"
    assert not entries[0].has_sidecar("labels.npy")


def test_settings_roundtrip_keeps_unknown_keys(tmp_path):
    ws = Workspace(tmp_path)
    assert ws.settings.classes == DEFAULT_CLASSES
    ws.settings_path.parent.mkdir()
    ws.settings_path.write_text(
        "classes:\n- {id: 4, name: Healthy, color: '#009E73'}\nthumbnail: {mode: tic}\n"
    )
    s = ws.settings
    assert [c.id for c in s.classes] == [0, 4] and s.next_class_id({1}) == 2  # Background added
    s.metadata_fields = ["Organ"]
    ws.save_settings(s)
    text = ws.settings_path.read_text()
    assert "thumbnail" in text and "Organ" in text


def test_settings_background_and_unique_names():
    assert DEFAULT_CLASSES == [LabelClass.background()]
    s = WorkspaceSettings(
        classes=[LabelClass(id=3, name="Tumour"), LabelClass.background("#000000")]
    )
    assert [c.id for c in s.classes] == [0, 3]  # Background first
    assert s.classes[0].color == "#000000" and s.class_by_id(3).name == "Tumour"
    assert s.class_by_id(9) is None
    legacy = WorkspaceSettings.model_validate(
        {
            "classes": [
                {"id": 2, "name": "Background"},  # Background is 0 now: skipped
                {"id": 4, "name": "Healthy"},
                {"id": 5, "name": "healthy"},  # a repeated name gets its id
            ]
        }
    )
    assert [(c.id, c.name) for c in legacy.classes] == [
        (0, "Background"),
        (4, "Healthy"),
        (5, "healthy (5)"),
    ]
    with pytest.raises(ValueError, match="names must be unique"):
        WorkspaceSettings(
            classes=[LabelClass(id=1, name="Tumour"), LabelClass(id=2, name="tumour ")]
        )


def test_merge_classes_prefers_the_workspace():
    image = [LabelClass(id=9, name="Necrosis"), LabelClass(id=2, name="Tumour")]
    image += [LabelClass(id=5, name="Stroma")]
    workspace = [LabelClass.background(), LabelClass(id=2, name="Positive")]
    workspace += [LabelClass(id=4, name="Stroma")]
    merged = merge_classes(image, workspace, {0, 2, 7, 255})
    assert [(c.id, c.name) for c in merged] == [
        (0, "Background"),
        (2, "Positive"),  # the workspace says what 2 means
        (4, "Stroma"),
        (9, "Necrosis"),  # only the image knows 9
        (5, "Stroma (5)"),  # same name as a workspace class, other id
        (7, "Class 7"),  # known to neither; 255 is unlabeled, not a class
    ]
    assert merge_classes([], [], set())[0] == LabelClass.background()


def test_reorder_classes():
    classes = [LabelClass.background()] + [LabelClass(id=i, name=str(i)) for i in (1, 2, 3, 4)]
    assert [c.id for c in reorder_classes(classes, [3, 1, 3, 8, 0])] == [0, 3, 1, 2, 4]
    assert reorder_classes(classes, []) == classes


def test_settings_full():
    s = WorkspaceSettings(classes=[LabelClass(id=i, name=str(i)) for i in range(1, 255)])
    with pytest.raises(ValueError, match="no class ids"):
        s.next_class_id()


def test_update_image_classes(tmp_path):
    from imzdesk import Image

    a = Image(write_imzml(tmp_path / "a.imzML").path)
    b = Image(write_imzml(tmp_path / "b.imzML").path)
    write_imzml(tmp_path / "c.imzML")  # no labels: left alone
    a.save_label_classes([LabelClass(id=2, name="Tumour"), LabelClass(id=3, name="Stroma")])
    b.save_label_classes([LabelClass(id=2, name="Tumour")])
    ws = Workspace(tmp_path)
    renamed = [LabelClass(id=2, name="Carcinoma", color="#FF0000")]
    assert ws.update_image_classes(renamed, skip=b.path) == 1
    assert [c.name for c in a.label_classes] == ["Background", "Carcinoma", "Stroma"]
    assert b.label_classes[1].name == "Tumour"
    assert ws.update_image_classes(renamed) == 1  # a is up to date already
    a.sidecar.label_classes.write_text("classes: [{id: 300}]")
    assert ws.update_image_classes(renamed) == 0  # unreadable: skipped


def test_index_and_tic_cache(tmp_path, processed):
    ibd = processed.path.with_suffix(".ibd")
    img, cache = open_image(processed.path, ibd)
    assert cache.path("index", "npz").exists()
    again, _ = open_image(processed.path, ibd)  # read back from the cache
    np.testing.assert_array_equal(again.coords, img.coords)
    object.__setattr__(img.index, "tic", None)
    vals = tic_values(img, cache)
    assert cache.path("tic", "npy").exists()
    np.testing.assert_array_equal(tic_values(img, cache), vals)
    cache.path("tic", "npy").write_bytes(b"junk")  # corrupt entries are recomputed
    np.testing.assert_array_equal(tic_values(img, cache), vals)
    cache.path("index", "npz").write_bytes(b"junk")
    assert open_image(processed.path, ibd)[0].n_spectra == img.n_spectra
    # entries are named by what they hold, nothing about the files
    assert cache.path("tic", "npy") == processed.path.parent / ".imzDesk" / (
        f"{processed.path.stem}.cache/tic.npy"
    )
    # the same files through a symlinked folder (another workspace, mount point) share it
    link = processed.path.parent.parent / "linked"
    link.symlink_to(processed.path.parent, target_is_directory=True)
    linked, _ = open_image(link / processed.path.name, link / ibd.name)
    assert linked.n_spectra == img.n_spectra
    np.testing.assert_array_equal(tic_values(img, ImageCache(link / processed.path.name)), vals)
    # touching the files does not drop it
    os.utime(processed.path)
    assert (ImageCache(processed.path).directory / "tic.npy").exists()
