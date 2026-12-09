import os

import pytest
from pydantic import ValidationError

from imzdesk.sidecar import (
    SIDECAR_DIR,
    SIDECAR_FORMAT,
    UNLABELED,
    Crop,
    ImageMetadata,
    LabelClass,
    LabelSet,
    OpticalLink,
    OpticalLinks,
    SidecarFormatError,
    SidecarPaths,
    atomic_write,
    load_yaml,
    save_yaml,
)


def test_atomic_write_cleans_up(tmp_path):
    def boom(tmp):
        tmp.write_text("partial")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        atomic_write(tmp_path / "x.txt", boom)
    assert list(tmp_path.iterdir()) == []
    atomic_write(tmp_path / "x.txt", lambda t: t.write_text("ok"))
    assert (tmp_path / "x.txt").read_text() == "ok"
    assert (tmp_path / "x.txt").stat().st_mode & 0o777 != 0o600


def test_yaml_roundtrip_unicode(tmp_path):
    m = ImageMetadata(subject_id="P-01", fields={"organ": "kidney", "note": "µm-scale"})
    save_yaml(m, tmp_path / "m.yaml")
    text = (tmp_path / "m.yaml").read_text(encoding="utf-8")
    assert text.startswith(f"format: {SIDECAR_FORMAT}\nsubject_id:") and "µm" in text
    assert load_yaml(ImageMetadata, tmp_path / "m.yaml") == m
    assert load_yaml(ImageMetadata, tmp_path / "missing.yaml") == ImageMetadata()
    (tmp_path / "empty.yaml").write_text("")
    assert load_yaml(ImageMetadata, tmp_path / "empty.yaml") == ImageMetadata()


def test_sidecar_format(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text("subject_id: a\n")  # written before the field existed
    assert load_yaml(ImageMetadata, path).subject_id == "a"
    path.write_text(f"format: {SIDECAR_FORMAT}\nsubject_id: a\n")
    assert load_yaml(ImageMetadata, path).subject_id == "a"
    path.write_text(f"format: {SIDECAR_FORMAT + 1}\nsubject_id: a\n")
    with pytest.raises(SidecarFormatError, match="newer imzDesk"):
        load_yaml(ImageMetadata, path)
    for bad in ("0", "one", "true"):
        path.write_text(f"format: {bad}\nsubject_id: a\n")
        with pytest.raises(SidecarFormatError, match="invalid"):
            load_yaml(ImageMetadata, path)


def test_unknown_keys_are_ignored(tmp_path):
    (tmp_path / "m.yaml").write_text("subject_id: a\nfuture: 1\n")
    assert load_yaml(ImageMetadata, tmp_path / "m.yaml").subject_id == "a"


def test_crop():
    c = Crop(y0=1, x0=2, y1=4, x1=8)
    assert c.shape == (3, 6) and c.slices == (slice(1, 4), slice(2, 8))
    with pytest.raises(ValidationError):
        Crop(y0=3, x0=0, y1=3, x1=1)
    with pytest.raises(ValidationError):
        Crop(y0=-1, x0=0, y1=3, x1=1)


def test_label_classes():
    s = LabelSet(classes=[LabelClass(id=1, name="a"), LabelClass(id=7, name="b", color="#ff00AA")])
    # Background (0) is always there, first when it was missing
    assert s.names() == {0: "Background", 1: "a", 7: "b"} and s.classes[1].color == "#808080"
    assert LabelSet().classes == [LabelClass.background()]
    kept = LabelSet(classes=[LabelClass(id=3, name="c"), LabelClass.background("#123456")])
    assert [c.id for c in kept.classes] == [3, 0] and kept.classes[1].color == "#123456"
    with pytest.raises(ValidationError):
        LabelSet(classes=[LabelClass(id=1, name="a")] * 2)
    # files written before the Background rule: conflicting entries are skipped
    old = LabelSet.model_validate(
        {
            "classes": [
                {"id": 2, "name": "Background"},
                {"id": 0, "name": "x"},
                {"id": 1, "name": "a"},
            ]
        }
    )
    assert old.names() == {0: "Background", 1: "a"}
    assert LabelSet.model_validate({"classes": [{"id": 0, "name": "background"}]}).names() == {
        0: "Background"
    }
    for bad in (
        {"id": -1, "name": "a"},
        {"id": UNLABELED, "name": "a"},  # 255 marks unlabeled pixels
        {"id": 0, "name": "a"},  # 0 is Background
        {"id": 4, "name": " background"},  # and nothing else is
        {"id": 1, "name": "a", "color": "red"},
    ):
        with pytest.raises(ValidationError):
            LabelClass(**bad)


def test_optical_link():
    assert OpticalLink(path="he.png").mpp is None
    assert OpticalLink(path="he.png", mpp=[0.5, 0.25]).mpp == (0.5, 0.25)
    assert OpticalLink(path="he.png").sidecar_prefix == ""
    assert OpticalLink(path="he.png", id="he").sidecar_prefix == "he."
    with pytest.raises(ValidationError):
        OpticalLink(path="he.png", id="a/b")


def test_optical_links():
    single = OpticalLinks.model_validate({"path": "he.png", "mpp": [1.0, 1.0]})
    assert len(single.links) == 1 and single.links[0].id is None
    many = OpticalLinks(links=[OpticalLink(path="a.png", id="a"), OpticalLink(path="b.png")])
    assert [link.path for link in many.links] == ["a.png", "b.png"]
    with pytest.raises(ValidationError):
        OpticalLinks(links=[OpticalLink(path="a.png", id="a"), OpticalLink(path="b.png", id="a")])


def test_sidecar_paths(tmp_path):
    p = SidecarPaths(tmp_path / "dir" / "slide.imzML")
    assert p.directory == tmp_path / "dir" / SIDECAR_DIR == tmp_path / "dir" / ".imzDesk"
    assert p.stem == "slide" and p.image == tmp_path / "dir" / "slide.imzML"
    names = {
        p.metadata: "slide.metadata.yaml",
        p.crop: "slide.crop.yaml",
        p.optical: "slide.optical.yaml",
        p.registration(OpticalLink(path="he.png")): "slide.registration.npy",
        p.registration(OpticalLink(path="he.png", id="he")): "slide.he.registration.npy",
        p.labels: "slide.labels.npy",
        p.label_classes: "slide.labels.yaml",
        p.file("landmarks.yaml"): "slide.landmarks.yaml",
    }
    for path, name in names.items():
        assert path.name == name and path.parent == p.directory


def test_sidecar_paths_keep_symlinks(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "a.imzML").write_text("")
    link_dir = tmp_path / "links"
    link_dir.mkdir()
    os.symlink(real / "a.imzML", link_dir / "a.imzML")
    assert SidecarPaths(link_dir / "a.imzML").directory == link_dir / ".imzDesk"
