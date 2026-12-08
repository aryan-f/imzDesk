"""Foundation-model embeddings of spectra (Ostanes, DreaMS).

The encoders are pretrained models on the Hugging Face Hub, loaded with
``trust_remote_code`` and only used for inference. Every pixel's spectrum is
embedded once per image and cached in the image's cache folder, keyed by the
commit of the model's weights, so modeling and false-RGB rendering reuse it.

Importing this module is cheap: torch and transformers are only imported when
an embedding is actually computed. In Slicer, torch comes from the PyTorch
extension (see :func:`missing_dependencies`).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from imzdesk import Image
from imzdesk.sidecar import atomic_write

from .cache import ImageCache

log = logging.getLogger(__name__)

Progress = Callable[[float], None]

EMBEDDING_VERSION = 1
"""Bump when the way embeddings are computed changes, to invalidate caches."""

TORCH_REQUIREMENT = ">=2.6"
"""Torch version installed with the PyTorch extension (transformers 5 needs 2.6)."""

REQUIREMENTS = ("transformers>=5", "huggingface-hub>=0.23", "safetensors>=0.4")
"""Packages installed with pip next to torch."""

_IMPORTS = (
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("huggingface_hub", "huggingface-hub"),
    ("safetensors", "safetensors"),
)


@dataclass(frozen=True)
class ModelCard:
    """A pretrained spectrum encoder on the Hugging Face Hub.

    Attributes
    ----------
    name : str
        Short identifier, e.g. ``"ostanes"``.
    title : str
        Display name.
    repo : str
        Hub repository.
    revision : str
        Commit the weights and code are loaded from.
    weights_revision : str
        Commit that last changed the weights or how spectra are processed.
        Caches are keyed by it, so moving ``revision`` to a release that only
        changes code (a faster kernel) keeps them.
    dim : int
        Embedding size.
    autocast : str or None
        Mixed-precision dtype on CUDA, or ``None`` for float32.
    batch_size : int
        Spectra per forward pass.
    description : str
        One line shown in the workbench.
    trim_padding : bool
        Whether padding never changes an embedding (the model masks it), so
        spectra may be batched with others of similar length and padded only to
        the longest of them. Much faster when peak counts vary.
    triton_kwargs : tuple of (str, object) pairs
        ``from_pretrained`` options that switch on the model's fused Triton
        kernels, used when :func:`can_compile_triton` allows (see
        :meth:`SpectrumEncoder.load`). Empty when it has none.
    """

    name: str
    title: str
    repo: str
    revision: str
    weights_revision: str
    dim: int
    autocast: str | None
    batch_size: int
    description: str
    trim_padding: bool = False
    triton_kwargs: tuple[tuple[str, Any], ...] = ()


MODELS: dict[str, ModelCard] = {
    "ostanes": ModelCard(
        name="ostanes",
        title="Ostanes",
        repo="aryan-f/ostanes",
        revision="0e367f96a5be35f25909d59c52ab3a3da13dd592",
        weights_revision="cb2e1a47dca09ed39226e0e5c3059753f6d9959e",
        dim=512,
        autocast="bfloat16",
        batch_size=32,
        description="MS1 encoder pretrained on mass spectrometry images.",
        trim_padding=True,  # its processor pads each batch to its longest spectrum
        triton_kwargs=(("slot_attention_backend", "triton"),),  # about 3x faster
    ),
    "dreams": ModelCard(
        name="dreams",
        title="DreaMS",
        repo="aryan-f/DreaMS",
        revision="fbf732a6bc7fd7c36317d1a3b0d6f0146ad9c178",
        weights_revision="fbf732a6bc7fd7c36317d1a3b0d6f0146ad9c178",
        dim=1024,
        autocast=None,  # its Fourier features of raw m/z need float32
        batch_size=256,
        description="MS2 encoder adapted to MS1: the base peak stands in for the precursor.",
    ),
}
"""Encoders offered by the workbench; the first is the default."""

DEFAULT_MODEL = "ostanes"


def missing_dependencies() -> list[str]:
    """Distributions needed for embeddings that are not installed."""
    importlib.invalidate_caches()  # see packages installed since startup
    return [dist for module, dist in _IMPORTS if importlib.util.find_spec(module) is None]


def is_centroided(image: Image) -> bool:
    """Whether an image's spectra are centroided rather than profile.

    Files that declare neither are taken as profile in continuous mode (a shared
    m/z axis is a sampled profile) and as centroided in processed mode.
    """
    kind = image.spectrum_type
    if kind == "unknown":
        return image.mode != "continuous"
    return kind == "centroid"


def cache_name(card: ModelCard) -> str:
    """Name of an image's cached embeddings for ``card``."""
    return f"emb-{card.name}-{card.weights_revision[:12]}-v{EMBEDDING_VERSION}"


def has_embeddings(cache: ImageCache, name: str) -> bool:
    """Whether the embeddings of model ``name`` are cached."""
    return cache.path(cache_name(MODELS[name]), "npy").exists()


def _import_failure(exc: BaseException) -> str:
    """Explain why transformers could not be imported, with the root cause."""
    from importlib.metadata import PackageNotFoundError, version

    root = exc
    while (root.__cause__ or root.__context__) is not None:
        root = root.__cause__ or root.__context__
    installed = []
    for dist in ("torch", "torchvision", "transformers"):
        try:
            installed.append(f"{dist} {version(dist)}")
        except PackageNotFoundError:
            installed.append(f"{dist} not installed")
    return (
        f"Could not import transformers: {type(root).__name__}: {root} "
        f"({', '.join(installed)}). If torch and torchvision do not match, "
        "reinstall PyTorch from the PyTorch extension (PyTorch Utils module)."
    )


def can_compile_triton() -> bool:
    """Whether Triton can build its kernels here.

    Triton compiles a small Python extension the first time it runs, which needs
    a C compiler and the headers of the running Python. Slicer ships without the
    headers, and most workbench machines have no compiler.
    """
    import os
    import shutil
    import sysconfig
    from pathlib import Path

    if not (os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")):
        return False
    scheme = sysconfig.get_default_scheme()
    if scheme == "posix_local":  # as Triton does, for Debian's system Python
        scheme = "posix_prefix"
    include = sysconfig.get_paths(scheme=scheme).get("include")
    return bool(include) and (Path(include) / "Python.h").is_file()


def avoid_jit_kernels() -> bool:
    """Keep torch on its built-in kernels when Triton cannot compile.

    Since 2.14, torch sends some operations to kernels it compiles on first use
    with Triton (Ostanes' slot attention meets one, a batched outer product,
    whenever a chunk of peaks holds a single peak). Where
    :func:`can_compile_triton` says no, those kernels are switched off: the
    built-in ones give the same results.

    Returns
    -------
    bool
        Whether they were switched off.
    """
    import os
    import sys

    if can_compile_triton():
        return False
    os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"  # read when torch is first imported
    if "torch" in sys.modules:  # already imported: take back what it registered
        for name in ("triton_utils", "cutedsl_utils", "helion_utils"):
            try:
                module = importlib.import_module(f"torch._native.{name}")
                module.deregister_op_overrides()
            except Exception:  # older or newer torch without these
                pass
    return True


class SpectrumEncoder:
    """A frozen pretrained encoder mapping raw spectra to embeddings.

    Wraps a Hub model and its processor, which centroids, normalises, truncates
    and pads spectra the way the model was trained.
    """

    _loaded: dict[tuple[str, str], SpectrumEncoder] = {}  # noqa: RUF012
    _lock = threading.Lock()

    def __init__(self, model: Any, processor: Any, card: ModelCard) -> None:
        self.model = model.eval().requires_grad_(False)
        self.processor = processor
        self.card = card

    @classmethod
    def load(cls, name: str, token: str | None = None) -> SpectrumEncoder:
        """Download (once) and load a model of :data:`MODELS`; one is kept in memory.

        On CUDA, a model's fused Triton kernels (:attr:`ModelCard.triton_kwargs`)
        are used when :func:`can_compile_triton` allows. They are tried once on
        a tiny batch, and the model is loaded again without them if that fails.

        Parameters
        ----------
        name : str
            Model name.
        token : str, optional
            Hugging Face token for private or gated models. By default the
            ``HF_TOKEN`` variable or the stored ``hf auth login`` is used.
        """
        avoid_jit_kernels()
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:  # transformers hides the cause behind a generic message
            raise RuntimeError(_import_failure(exc)) from exc

        card = MODELS[name]
        key = (name, card.revision)
        with cls._lock:
            if key in cls._loaded:
                return cls._loaded[key]
            log.info("loading %s from %s@%s", card.title, card.repo, card.revision[:10])
            kw = {"revision": card.revision, "trust_remote_code": True, "token": token or None}
            fused = dict(card.triton_kwargs) if card.triton_kwargs and cls._cuda_triton() else {}
            try:
                model = AutoModel.from_pretrained(card.repo, **kw, **fused)
                processor = AutoProcessor.from_pretrained(card.repo, **kw)
                encoder = cls(model, processor, card)
                if fused and not encoder._runs_on_gpu():
                    encoder = cls(AutoModel.from_pretrained(card.repo, **kw), processor, card)
            except OSError as exc:  # no connection, or no access to the repository
                raise RuntimeError(
                    f"Could not load {card.title} from the Hugging Face repository "
                    f"{card.repo}: {exc}\nCheck the internet connection; if the repository "
                    "is private or gated, set a Hugging Face token with access to it."
                ) from exc
            cls._loaded.clear()
            cls._loaded[key] = encoder
            return encoder

    @staticmethod
    def _cuda_triton() -> bool:
        """Whether Triton kernels can be compiled and run on a CUDA device here."""
        import torch

        return torch.cuda.is_available() and can_compile_triton()

    def _runs_on_gpu(self) -> bool:
        """Whether the model embeds a tiny batch on the GPU (compiling its kernels)."""
        import torch

        device = torch.device("cuda")
        spectra = [np.array([100.0, 250.0, 700.0]), np.array([150.0])]
        inputs = self.processor(
            spectra, [np.ones(3), np.ones(1)], centroided=[True, True], return_tensors="pt"
        )
        dtype = getattr(torch, self.card.autocast or "bfloat16")
        try:
            self.model.to(device)
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=dtype, enabled=self.card.autocast is not None),
            ):
                self._forward(
                    {k: inputs[k] for k in ("mz_values", "intensity_values", "attention_mask")},
                    device,
                )
            return True
        except Exception as exc:  # a compiler or driver problem: use the portable kernels
            log.warning(
                "%s's fused kernels failed (%s); using the portable ones", self.card.title, exc
            )
            return False
        finally:
            _release(torch, device)

    @staticmethod
    def device() -> str:
        """``"cuda"`` when a CUDA device is usable, else ``"cpu"``.

        Other backends (Apple MPS) lack the float64 support Ostanes needs.
        """
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def embed(
        self,
        image: Image,
        out: np.ndarray,
        progress: Progress | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Embed every spectrum of ``image`` into ``out`` (``(n_spectra, dim)``).

        Spectra are read in on-disk order, :data:`WINDOW` at a time; with
        ``card.trim_padding`` each window is batched by peak count. When a batch
        does not fit in GPU memory (another program holds some of it), it is
        retried with half as many spectra. The GPU memory torch keeps
        for reuse is given back at the end, so an idle workbench does not hold it.
        """
        import torch

        device = torch.device(self.device())
        autocast = self.card.autocast if device.type == "cuda" else None
        reader = image.reader
        # visit spectra in on-disk order, which keeps reads sequential
        order = np.argsort(image.index.int_offset, kind="stable")
        centroided = is_centroided(image)
        step = batch_size or self.card.batch_size
        self.model.to(device)
        try:
            with (
                torch.inference_mode(),
                torch.autocast(
                    device.type,
                    dtype=getattr(torch, autocast or "bfloat16"),
                    enabled=autocast is not None,
                ),
            ):
                s = 0
                while s < order.size:
                    trim = self.card.trim_padding
                    idx = order[s : s + (max(WINDOW, step) if trim else step)]
                    inputs = self._prepare(reader, idx, centroided)
                    lengths = inputs["attention_mask"].sum(1).numpy()
                    # shortest first: each batch is padded only to its own longest spectrum
                    rank = np.argsort(lengths, kind="stable") if trim else np.arange(idx.size)
                    b = 0
                    while b < rank.size:
                        rows = rank[b : b + step]
                        batch = {k: v[torch.as_tensor(rows)] for k, v in inputs.items()}
                        if trim:
                            width = int(lengths[rows].max())
                            batch = {k: v[:, :width] for k, v in batch.items()}
                        try:
                            out[idx[rows]] = self._forward(batch, device)
                        except torch.OutOfMemoryError:
                            if step == 1:
                                raise
                            _release(torch, device)
                            step = max(1, step // 2)
                            log.warning("GPU memory is short: embedding %d spectra at a time", step)
                            continue
                        b += rows.size
                        if progress is not None:
                            progress(min(1.0, (s + b) / order.size))
                    s += idx.size
        finally:
            _release(torch, device)
        return out

    def _prepare(self, reader, idx: np.ndarray, centroided: bool) -> dict:
        """The processor's padded inputs for spectra ``idx``, on the CPU."""
        mz = [np.array(reader.mz(int(i))) for i in idx]
        inten = [np.array(reader.intensities(int(i))) for i in idx]
        batch = self.processor(mz, inten, centroided=[centroided] * len(idx), return_tensors="pt")
        return {k: batch[k] for k in ("mz_values", "intensity_values", "attention_mask")}

    def _forward(self, batch: dict, device) -> np.ndarray:
        inputs = {k: v.to(device) for k, v in batch.items()}
        return self.model(**inputs).pooler_output.float().cpu().numpy()


WINDOW = 512
"""Spectra read and prepared together, then batched by peak count (see
:attr:`ModelCard.trim_padding`)."""


def _release(torch, device) -> None:
    """Give the GPU memory torch keeps for reuse back to the system."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def embeddings(
    image: Image,
    cache: ImageCache,
    name: str,
    encoder: Callable[[], Any] | None = None,
    progress: Progress | None = None,
    token: str | None = None,
    status: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Embeddings of every spectrum of an image, memory-mapped from the cache.

    Parameters
    ----------
    image, cache
        The image and its cache.
    name : str
        Model name (:data:`MODELS`).
    encoder : callable, optional
        Returns the encoder; only called on a cache miss. Defaults to
        :meth:`SpectrumEncoder.load`.
    progress : callable, optional
        Called with the fraction done.
    token : str, optional
        Hugging Face token for the default encoder.
    status : callable, optional
        Called with a message for each stage of a cache miss: loading the
        model (downloaded on first use), then embedding.

    Returns
    -------
    numpy.memmap of float32, shape (n_spectra, dim)
        Read-only; row ``i`` embeds spectrum ``i``.
    """
    card = MODELS[name]
    path = cache.path(cache_name(card), "npy")
    if path.exists():
        try:
            return np.load(path, mmap_mode="r")
        except Exception:
            log.warning("ignoring unreadable cache entry %s", path)
    get = encoder or (lambda: SpectrumEncoder.load(name, token))
    shape = (image.n_spectra, card.dim)

    def fill(out: np.ndarray) -> None:
        if status is not None:
            status(f"Loading {card.title} (downloaded once, on first use)")
        enc = get()
        if status is not None:
            status(f"Embedding {image.name} with {card.title}")
        enc.embed(image, out, progress)

    def write(tmp) -> None:
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
        fill(out)
        out.flush()
        del out

    try:
        atomic_write(path, write)
    except OSError as exc:  # read-only workspace: keep the result in memory
        log.warning("could not cache embeddings of %s: %s", image.name, exc)
        out = np.zeros(shape, np.float32)
        fill(out)
        return out
    return np.load(path, mmap_mode="r")
