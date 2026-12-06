"""Foundation-model embeddings of spectra (Ostanes, DreaMS).

The encoders are pretrained models on the Hugging Face Hub, loaded with
``trust_remote_code`` and only used for inference. Every pixel's spectrum is
embedded once per image and cached in the image's cache folder, keyed by the
model's exact commit, so modeling and false-RGB rendering reuse it.

Importing this module is cheap: torch and transformers are only imported when
an embedding is actually computed. In Slicer, torch comes from the PyTorch
extension (see :func:`missing_dependencies`).
"""

from __future__ import annotations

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
        Commit the weights and code are pinned to; caches are keyed by it.
    dim : int
        Embedding size.
    autocast : str or None
        Mixed-precision dtype on CUDA, or ``None`` for float32.
    batch_size : int
        Spectra per forward pass.
    description : str
        One line shown in the workbench.
    """

    name: str
    title: str
    repo: str
    revision: str
    dim: int
    autocast: str | None
    batch_size: int
    description: str


MODELS: dict[str, ModelCard] = {
    "ostanes": ModelCard(
        name="ostanes",
        title="Ostanes",
        repo="aryan-f/ostanes",
        revision="116d67ffbe5db2ab45416aa6b7da01a04c3abfb0",
        dim=512,
        autocast="bfloat16",
        batch_size=64,
        description="MS1 encoder pretrained on mass spectrometry images.",
    ),
    "dreams": ModelCard(
        name="dreams",
        title="DreaMS",
        repo="aryan-f/DreaMS",
        revision="fbf732a6bc7fd7c36317d1a3b0d6f0146ad9c178",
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
    return f"emb-{card.name}-{card.revision[:12]}-v{EMBEDDING_VERSION}"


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

        Parameters
        ----------
        name : str
            Model name.
        token : str, optional
            Hugging Face token for private or gated models. By default the
            ``HF_TOKEN`` variable or the stored ``hf auth login`` is used.
        """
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
            try:
                model = AutoModel.from_pretrained(card.repo, **kw)
                processor = AutoProcessor.from_pretrained(card.repo, **kw)
            except OSError as exc:  # no connection, or no access to the repository
                raise RuntimeError(
                    f"Could not load {card.title} from the Hugging Face repository "
                    f"{card.repo}: {exc}\nCheck the internet connection; if the repository "
                    "is private or gated, set a Hugging Face token with access to it."
                ) from exc
            encoder = cls(model, processor, card)
            cls._loaded.clear()
            cls._loaded[key] = encoder
            return encoder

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
        """Embed every spectrum of ``image`` into ``out`` (``(n_spectra, dim)``)."""
        import torch

        device = torch.device(self.device())
        autocast = self.card.autocast if device.type == "cuda" else None
        reader = image.reader
        # visit spectra in on-disk order, which keeps reads sequential
        order = np.argsort(image.index.int_offset, kind="stable")
        centroided = is_centroided(image)
        step = batch_size or self.card.batch_size
        self.model.to(device)
        with (
            torch.inference_mode(),
            torch.autocast(
                device.type,
                dtype=getattr(torch, autocast or "bfloat16"),
                enabled=autocast is not None,
            ),
        ):
            for s in range(0, order.size, step):
                idx = order[s : s + step]
                mz = [np.array(reader.mz(int(i))) for i in idx]
                inten = [np.array(reader.intensities(int(i))) for i in idx]
                batch = self.processor(
                    mz, inten, centroided=[centroided] * len(idx), return_tensors="pt"
                )
                inputs = {
                    k: batch[k].to(device)
                    for k in ("mz_values", "intensity_values", "attention_mask")
                }
                result = self.model(**inputs).pooler_output
                out[idx] = result.float().cpu().numpy()
                if progress is not None:
                    progress(min(1.0, (s + idx.size) / order.size))
        return out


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
