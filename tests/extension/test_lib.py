import os

import numpy as np
import pytest
from ImzDeskLib.cache import ImageCache, fingerprint, open_image, tic_values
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
    assert [c.id for c in s.classes] == [4] and s.next_class_id({1}) == 2
    s.metadata_fields = ["Organ"]
    ws.save_settings(s)
    text = ws.settings_path.read_text()
    assert "thumbnail" in text and "Organ" in text


def test_merge_classes_prefers_the_image():
    image = [LabelClass(id=9, name="Necrosis"), LabelClass(id=2, name="Tumour")]
    workspace = [LabelClass(id=1, name="Background"), LabelClass(id=2, name="Positive")]
    merged = merge_classes(image, workspace, {0, 2, 7})
    assert [(c.id, c.name) for c in merged] == [
        (1, "Background"),
        (2, "Tumour"),
        (9, "Necrosis"),
        (7, "Class 7"),
    ]


def test_reorder_classes():
    classes = [LabelClass(id=i, name=str(i)) for i in (1, 2, 3, 4)]
    assert [c.id for c in reorder_classes(classes, [3, 1, 3, 8])] == [3, 1, 2, 4]
    assert reorder_classes(classes, []) == classes


def test_settings_full():
    s = WorkspaceSettings(classes=[LabelClass(id=i, name=str(i)) for i in range(1, 256)])
    with pytest.raises(ValueError, match="no class ids"):
        s.next_class_id()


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
    before = fingerprint(processed.path, ibd)
    processed.path.write_text(processed.path.read_text() + " ")
    assert fingerprint(processed.path, ibd) != before
    assert ImageCache(processed.path, ibd).key != cache.key
