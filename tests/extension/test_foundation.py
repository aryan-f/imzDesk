from types import SimpleNamespace

import numpy as np
import pytest
from ImzDeskLib import foundation as fm
from ImzDeskLib.cache import open_image
from ImzDeskLib.modeling import (
    Experiment,
    ExperimentResult,
    ExperimentSpec,
    make_linear_probe,
    runs_dir,
)

from imzdesk import Image, ImageMetadata

from ..conftest import write_imzml, write_two_class


class FakeEncoder:
    """Embeds a spectrum as a few summary statistics (no torch needed)."""

    def __init__(self, dim):
        self.dim = dim
        self.calls = 0

    def embed(self, image, out, progress=None, batch_size=None):
        self.calls += 1
        reader = image.reader
        for i in range(image.n_spectra):
            mz, inten = reader.mz(i), reader.intensities(i)
            total = float(inten.sum()) or 1.0
            centre = float((mz * inten).sum()) / total
            out[i] = np.resize([centre / 1000, np.log1p(total), inten.size / 100], self.dim)
        if progress is not None:
            progress(1.0)
        return out


def test_cards_and_helpers(tmp_path):
    assert fm.DEFAULT_MODEL == next(iter(fm.MODELS)) == "ostanes"
    assert {c.dim for c in fm.MODELS.values()} == {512, 1024}
    assert set(fm.missing_dependencies()) <= {
        "torch",
        "transformers",
        "huggingface-hub",
        "safetensors",
    }
    profile = Image(write_imzml(tmp_path / "p.imzML", mode="continuous").path)
    centroid = Image(write_imzml(tmp_path / "c.imzML", spec_type="centroid").path)
    assert not fm.is_centroided(profile) and fm.is_centroided(centroid)
    # files that declare neither: processed mode means centroided
    assert fm.is_centroided(SimpleNamespace(spectrum_type="unknown", mode="processed"))
    assert not fm.is_centroided(SimpleNamespace(spectrum_type="unknown", mode="continuous"))


def test_embeddings_are_cached(tmp_path):
    syn = write_imzml(tmp_path / "a.imzML")
    img, cache = open_image(syn.path, syn.path.with_suffix(".ibd"))
    enc = FakeEncoder(fm.MODELS["ostanes"].dim)
    seen = []
    assert not fm.has_embeddings(cache, "ostanes")
    stages = []
    E = fm.embeddings(
        img, cache, "ostanes", encoder=lambda: enc, progress=seen.append, status=stages.append
    )
    assert [m.split()[0] for m in stages] == ["Loading", "Embedding"]
    assert E.shape == (img.n_spectra, 512) and E.dtype == np.float32 and seen[-1] == 1.0
    assert fm.has_embeddings(cache, "ostanes") and not fm.has_embeddings(cache, "dreams")
    again = fm.embeddings(img, cache, "ostanes", encoder=lambda: enc)
    assert enc.calls == 1 and np.array_equal(E, again)
    cache.path(fm.cache_name(fm.MODELS["ostanes"]), "npy").write_bytes(b"garbage")
    assert fm.embeddings(img, cache, "ostanes", encoder=lambda: enc).shape == E.shape
    assert enc.calls == 2


def test_false_rgb_from_embeddings(tmp_path):
    from ImzDeskLib.features import false_rgb
    from ImzDeskLib.processing import RgbParams

    syn = write_imzml(tmp_path / "a.imzML")
    img, cache = open_image(syn.path, syn.path.with_suffix(".ibd"))
    enc = FakeEncoder(fm.MODELS["dreams"].dim)
    params = RgbParams(features="dreams")
    rgb = false_rgb(img, cache, params, encoder=lambda: enc)
    assert rgb.shape == (*img.shape, 3) and rgb.dtype == np.uint8 and rgb.any()
    assert enc.calls == 1 and fm.has_embeddings(cache, "dreams")
    # binning settings do not apply to embeddings: same cached rendering
    rgb2 = false_rgb(img, cache, params.model_copy(update={"bin_width": 0.1}), encoder=None)
    assert np.array_equal(rgb, rgb2)
    # a new rendering of the cached embeddings needs no encoder either
    false_rgb(img, cache, params.model_copy(update={"seed": 1}), encoder=None)
    assert enc.calls == 1
    assert not np.array_equal(rgb, false_rgb(img, cache, RgbParams()))


def test_embeddings_read_only_cache(tmp_path, monkeypatch):
    syn = write_imzml(tmp_path / "a.imzML")
    img, cache = open_image(syn.path, syn.path.with_suffix(".ibd"))

    def fail(*a, **k):
        raise OSError("read-only")

    monkeypatch.setattr(fm, "atomic_write", fail)
    E = fm.embeddings(img, cache, "dreams", encoder=lambda: FakeEncoder(1024))
    assert E.shape == (img.n_spectra, 1024) and not fm.has_embeddings(cache, "dreams")


@pytest.fixture
def workspace(tmp_path):
    paths = {}
    for n, subject in enumerate(["A", "B", "C"]):
        rel = f"s{n}/img{n}.imzML"
        path = tmp_path / rel
        path.parent.mkdir()
        write_two_class(path, seed=n)
        Image(path).save_metadata(ImageMetadata(subject_id=subject))
        paths[rel] = (path, path.with_suffix(".ibd"))
    return tmp_path, paths


def test_probe_experiment(workspace):
    root, paths = workspace
    enc = FakeEncoder(512)
    spec = ExperimentSpec(images=list(paths), classes=[1, 2], k=3, method="probe", balance=True)
    messages = []
    result = Experiment(spec, paths, runs_dir(root), encoder=lambda: enc).run(
        lambda f, m: messages.append(m)
    )
    assert any("Embedding" in m and "Ostanes" in m for m in messages)
    assert enc.calls == len(paths)  # each image embedded once, then cached
    assert result.report.pixel_accuracy > 0.9
    assert all(f.n_components == 512 for f in result.folds)
    assert result.provenance["model"] == "ostanes" and "revision" in result.provenance
    loaded = ExperimentResult.load(result.directory)
    assert loaded.spec.method == "probe" and loaded.spec.probe.model == "ostanes"
    assert loaded.provenance == result.provenance
    # a second run reuses the cached embeddings
    Experiment(spec, paths, runs_dir(root), encoder=lambda: enc).run(save=False)
    assert enc.calls == len(paths)


def test_old_web_probe_run_is_readable(workspace):
    _root, paths = workspace
    spec = ExperimentSpec.model_validate(
        {
            "method": "probe",
            "images": list(paths),
            "classes": [1, 2],
            "probe": {"model": "dreams", "C": 0.5, "balance": True},
        }
    )
    assert spec.probe.model == "dreams" and spec.probe.C == 0.5


def test_linear_probe_pipeline():
    model = make_linear_probe(2.0, standardize=False)
    assert list(model.named_steps) == ["logistic"]
    assert model.named_steps["logistic"].estimator.C == 2.0


def test_import_failure_names_the_root_cause():
    try:
        try:
            raise RuntimeError("operator torchvision::nms does not exist")
        except RuntimeError as inner:
            raise ModuleNotFoundError("Could not import module 'AutoProcessor'") from inner
    except ModuleNotFoundError as exc:
        message = fm._import_failure(exc)
    assert "torchvision::nms" in message and "torchvision" in message
    assert "AutoProcessor" not in message
