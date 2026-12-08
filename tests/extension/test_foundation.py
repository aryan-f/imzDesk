import dataclasses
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
    shape = E.shape
    del E, again  # Windows cannot overwrite a memory-mapped file
    cache.path(fm.cache_name(fm.MODELS["ostanes"]), "npy").write_bytes(b"garbage")
    assert fm.embeddings(img, cache, "ostanes", encoder=lambda: enc).shape == shape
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


def test_embed_halves_batches_when_gpu_memory_is_short(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    write_imzml(tmp_path / "a.imzML", shape=(5, 7))
    img = Image(tmp_path / "a.imzML")
    sizes, released = [], []

    class Model:
        def eval(self):
            return self

        def requires_grad_(self, _flag):
            return self

        def to(self, _device):
            return self

        def __call__(self, mz_values, intensity_values, attention_mask):
            sizes.append(mz_values.shape[0])
            if mz_values.shape[0] > 8:  # only small batches fit
                raise torch.OutOfMemoryError("CUDA out of memory")
            return SimpleNamespace(pooler_output=mz_values[:, :2].sum(1, keepdim=True).repeat(1, 3))

    def processor(mz, inten, centroided, return_tensors):
        width = max(len(m) for m in mz)
        pad = [np.pad(np.asarray(m, np.float32), (0, width - len(m))) for m in mz]
        t = torch.tensor(np.stack(pad))
        return {"mz_values": t, "intensity_values": t, "attention_mask": t > 0}

    card = dataclasses.replace(fm.MODELS["ostanes"], batch_size=32, autocast=None)
    enc = fm.SpectrumEncoder(Model(), processor, card)
    monkeypatch.setattr(fm.SpectrumEncoder, "device", staticmethod(lambda: "cpu"))
    monkeypatch.setattr(fm, "_release", lambda torch, device: released.append(device.type))
    out = enc.embed(img, np.zeros((img.n_spectra, 3), np.float32))
    assert sizes[:3] == [32, 16, 8] and max(sizes[3:]) == 8  # halved until it fits
    assert sum(s for s in sizes if s <= 8) == img.n_spectra  # every spectrum once
    expected = [float(np.asarray(img.reader.mz(i))[:2].sum()) for i in range(img.n_spectra)]
    np.testing.assert_allclose(out[:, 0], expected, rtol=1e-5)
    assert len(released) == 3  # after each failed batch and at the end

    class Hopeless(Model):
        def __call__(self, **_kw):
            raise torch.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(torch.OutOfMemoryError):  # not even one spectrum fits
        fm.SpectrumEncoder(Hopeless(), processor, card).embed(img, np.zeros((35, 3)), None, 4)


def test_embed_batches_by_length_when_padding_is_masked(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    mz = [np.sort(rng.uniform(100, 900, n)) for n in rng.integers(1, 40, 30)]
    reader = SimpleNamespace(mz=lambda i: mz[i], intensities=lambda i: np.ones_like(mz[i]))
    image = SimpleNamespace(
        reader=reader, index=SimpleNamespace(int_offset=np.arange(30)[::-1]), n_spectra=30
    )
    monkeypatch.setattr(fm, "is_centroided", lambda _image: True)
    monkeypatch.setattr(fm.SpectrumEncoder, "device", staticmethod(lambda: "cpu"))
    widths = []

    class Model:
        def eval(self):
            return self

        def requires_grad_(self, _flag):
            return self

        def to(self, _device):
            return self

        def __call__(self, mz_values, intensity_values, attention_mask):
            widths.append(mz_values.shape[1])
            pooled = (mz_values * attention_mask).sum(1, keepdim=True)  # padding is masked
            return SimpleNamespace(pooler_output=pooled.repeat(1, 2))

    def processor(mz, inten, centroided, return_tensors):
        width = max(len(m) for m in mz)
        t = torch.tensor(np.stack([np.pad(m, (0, width - len(m))) for m in mz]))
        mask = torch.tensor(np.stack([np.arange(width) < len(m) for m in mz]))
        return {"mz_values": t, "intensity_values": t, "attention_mask": mask}

    def embed(trim):
        widths.clear()
        card = dataclasses.replace(fm.MODELS["ostanes"], batch_size=8, trim_padding=trim)
        enc = fm.SpectrumEncoder(Model(), processor, card)
        return enc.embed(image, np.zeros((30, 2), np.float32)), list(widths)

    trimmed, trimmed_widths = embed(True)
    plain, plain_widths = embed(False)
    np.testing.assert_allclose(trimmed, plain)  # same embeddings, row for row
    np.testing.assert_allclose(trimmed[:, 0], [m.sum() for m in mz])
    lengths = sorted(len(m) for m in mz)
    assert trimmed_widths == [max(lengths[i : i + 8]) for i in range(0, 30, 8)]  # short first
    assert sum(trimmed_widths) < sum(plain_widths)  # less padding


def test_avoid_jit_kernels_without_a_compiler(monkeypatch):
    import os
    import sys
    import types

    monkeypatch.delenv("TORCH_DISABLE_NATIVE_JIT", raising=False)
    monkeypatch.setattr(fm, "can_compile_triton", lambda: True)
    assert not fm.avoid_jit_kernels()  # torch keeps its compiled kernels
    assert "TORCH_DISABLE_NATIVE_JIT" not in os.environ

    monkeypatch.setattr(fm, "can_compile_triton", lambda: False)
    dropped = []
    fake = {"torch": types.ModuleType("torch"), "torch._native": types.ModuleType("torch._native")}
    for name in ("triton_utils", "cutedsl_utils"):  # helion_utils missing: skipped
        module = types.ModuleType(f"torch._native.{name}")
        module.deregister_op_overrides = lambda name=name: dropped.append(name)
        fake[f"torch._native.{name}"] = module
    for key, module in fake.items():
        monkeypatch.setitem(sys.modules, key, module)
    assert fm.avoid_jit_kernels()
    assert os.environ["TORCH_DISABLE_NATIVE_JIT"] == "1"
    assert dropped == ["triton_utils", "cutedsl_utils"]


def test_can_compile_triton_needs_a_compiler_and_python_headers(tmp_path, monkeypatch):
    import shutil
    import sysconfig

    schemes = []

    def get_paths(scheme):
        schemes.append(scheme)
        return {"include": str(tmp_path)}

    monkeypatch.setattr(sysconfig, "get_paths", get_paths)
    monkeypatch.setattr(sysconfig, "get_default_scheme", lambda: "posix_local")
    monkeypatch.setenv("CC", "/usr/bin/cc")
    assert not fm.can_compile_triton()  # no Python.h: Slicer ships only pyconfig.h
    (tmp_path / "Python.h").write_text("")
    assert fm.can_compile_triton()
    assert schemes == ["posix_prefix", "posix_prefix"]  # Debian's scheme, as Triton maps it

    monkeypatch.delenv("CC")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert not fm.can_compile_triton()


def test_cache_follows_the_weights_not_the_code():
    card = fm.MODELS["ostanes"]
    code_only = dataclasses.replace(card, revision="f" * 40)
    assert fm.cache_name(code_only) == fm.cache_name(card)
    assert card.weights_revision[:12] in fm.cache_name(card)
    retrained = dataclasses.replace(card, weights_revision="e" * 40)
    assert fm.cache_name(retrained) != fm.cache_name(card)


@pytest.mark.parametrize("works", [True, False])
def test_load_falls_back_when_fused_kernels_fail(monkeypatch, works):
    import sys
    import types

    loads = []

    class Model:
        def eval(self):
            return self

        def requires_grad_(self, _flag):
            return self

    class AutoModel:
        @staticmethod
        def from_pretrained(repo, **kw):
            loads.append(kw.get("slot_attention_backend"))
            return Model()

    class AutoProcessor:
        @staticmethod
        def from_pretrained(repo, **kw):
            return object()

    transformers = types.ModuleType("transformers")
    transformers.AutoModel, transformers.AutoProcessor = AutoModel, AutoProcessor
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(fm, "avoid_jit_kernels", lambda: False)
    monkeypatch.setattr(fm.SpectrumEncoder, "_cuda_triton", staticmethod(lambda: True))
    monkeypatch.setattr(fm.SpectrumEncoder, "_runs_on_gpu", lambda self: works)
    monkeypatch.setattr(fm.SpectrumEncoder, "_loaded", {})

    encoder = fm.SpectrumEncoder.load("ostanes")
    assert isinstance(encoder.model, Model)
    assert loads == (["triton"] if works else ["triton", None])

    fm.SpectrumEncoder._loaded.clear()
    loads.clear()
    monkeypatch.setattr(fm.SpectrumEncoder, "_cuda_triton", staticmethod(lambda: False))
    fm.SpectrumEncoder.load("ostanes")
    assert loads == [None]  # no CUDA or no compiler: never asked for


def test_runs_on_gpu_reports_a_failing_kernel(monkeypatch):
    pytest.importorskip("torch")
    released = []

    class Model:
        def eval(self):
            return self

        def requires_grad_(self, _flag):
            return self

        def to(self, _device):
            return self

    def processor(mz, inten, centroided, return_tensors):
        assert len(mz) == len(inten) == len(centroided) == 2
        return {"mz_values": 0, "intensity_values": 0, "attention_mask": 0, "extra": 0}

    card = dataclasses.replace(fm.MODELS["ostanes"], autocast=None)
    enc = fm.SpectrumEncoder(Model(), processor, card)
    monkeypatch.setattr(fm, "_release", lambda torch, device: released.append(device.type))
    seen = []
    monkeypatch.setattr(enc, "_forward", lambda batch, device: seen.append(sorted(batch)))
    assert enc._runs_on_gpu()
    assert seen == [["attention_mask", "intensity_values", "mz_values"]]

    def fail(batch, device):
        raise RuntimeError("Failed to find C compiler")

    monkeypatch.setattr(enc, "_forward", fail)
    assert not enc._runs_on_gpu()
    assert released == ["cuda", "cuda"]
