"""Segmentation experiments over a workspace.

Two methods: PCA-LDA on binned spectra, and a linear probe (logistic
regression) on foundation-model embeddings (:mod:`ImzDeskLib.foundation`).

Runs are stored in ``<workspace>/.imzDesk/runs/<id>/``: ``spec.yaml`` (what was
run), ``report.yaml`` (metrics), ``meta.yaml`` (name and notes) and
``predictions/<image id>.npy`` (predicted label raster of every evaluated
image, with ``/`` in ids replaced by ``__``).
"""

from __future__ import annotations

import logging
import math
import secrets
import shutil
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field, model_validator

from imzdesk import UNLABELED, Image
from imzdesk.sidecar import SIDECAR_DIR, atomic_write, save_array, save_yaml

from .cache import ImageCache, open_image
from .features import binned
from .metrics import SegmentationReport, segmentation_report
from .processing import normalize

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]


class ProbeSpec(BaseModel):
    """Settings of the foundation model + linear probe method.

    Attributes
    ----------
    model : {"ostanes", "dreams"}
        Encoder (:data:`ImzDeskLib.foundation.MODELS`).
    C : float
        Inverse L2 regularisation strength of the logistic regression.
    max_iter : int
        Iteration limit of the solver.
    standardize : bool
        Standardise embeddings with the training mean and deviation.
    """

    model: Literal["ostanes", "dreams"] = "ostanes"
    C: float = Field(default=1.0, gt=0)
    max_iter: int = Field(default=5000, ge=1)
    standardize: bool = True


class ExperimentSpec(BaseModel):
    """What to train and how to evaluate it.

    Attributes
    ----------
    method : {"pca-lda", "probe"}
        PCA-LDA on binned spectra, or a linear probe on foundation-model
        embeddings.
    images : list of str
        Image ids taking part (training and evaluation).
    validation : {"kfold", "holdout"}
        Subject-disjoint K-fold cross-validation, or a fixed hold-out split.
    k : int
        Number of folds (capped at the number of subjects).
    test_images : list of str
        Hold-out only: images used for evaluation; the rest train.
    classes : list of int
        Class ids to model; pixels of other classes are ignored.
    bin_width : float
        m/z bin width in Da.
    mz_range : tuple of float or None
        Bin range; ``None`` uses the union of the images' ranges.
    normalization : {"tic", "rms", "max", "none"}
        Spectrum normalisation.
    pca_variance : float
        Fraction of variance PCA retains, in ``(0, 1]``.
    probe : ProbeSpec
        Linear-probe settings.
    shots : int or None
        Few-shot training: at most this many pixels per class.
    balance : bool
        Train on as many pixels of every class as the rarest class has.
    seed : int
        Seed for sampling.
    """

    method: Literal["pca-lda", "probe"] = "pca-lda"
    images: list[str]
    validation: Literal["kfold", "holdout"] = "kfold"
    k: int = Field(default=5, ge=2)
    test_images: list[str] = Field(default_factory=list)
    classes: list[int]
    bin_width: float = Field(default=1.0, gt=0)
    mz_range: tuple[float, float] | None = None
    normalization: Literal["tic", "rms", "max", "none"] = "tic"
    pca_variance: float = Field(default=0.95, gt=0, le=1)
    probe: ProbeSpec = Field(default_factory=ProbeSpec)
    shots: int | None = Field(default=None, ge=1)
    balance: bool = False
    seed: int = 0

    @model_validator(mode="after")
    def _check(self) -> ExperimentSpec:
        if len(self.classes) < 2:
            raise ValueError("select at least two classes")
        if len(set(self.images)) != len(self.images):
            raise ValueError("duplicate images")
        if self.validation == "holdout":
            if not self.test_images:
                raise ValueError("hold-out needs test images")
            if not set(self.test_images) <= set(self.images):
                raise ValueError("test images must be among the images")
            if set(self.test_images) == set(self.images):
                raise ValueError("hold-out needs at least one training image")
        return self


class _Normalizer:
    """Stateless row normalisation as a scikit-learn pipeline step."""

    def __init__(self, method: str = "tic") -> None:
        self.method = method

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return normalize(X, self.method)

    def fit_transform(self, X, y=None):
        return self.transform(X)

    def get_params(self, deep: bool = True) -> dict:
        return {"method": self.method}

    def set_params(self, **params):
        self.method = params.get("method", self.method)
        return self


def make_pca_lda(normalization: str = "tic", pca_variance: float = 0.95):
    """``normalise → standardise → PCA → LDA`` as a scikit-learn pipeline."""
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    n_components = None if pca_variance >= 1 else pca_variance
    return Pipeline(
        [
            ("normalize", _Normalizer(normalization)),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=n_components, svd_solver="full")),
            ("lda", LinearDiscriminantAnalysis()),
        ]
    )


def make_linear_probe(C: float = 1.0, *, standardize: bool = True, max_iter: int = 5000):
    """``[standardise →] one-vs-rest logistic regression`` as a scikit-learn pipeline."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [("scale", StandardScaler())] if standardize else []
    logistic = LogisticRegression(solver="liblinear", C=C, max_iter=max_iter)
    steps.append(("logistic", OneVsRestClassifier(logistic)))
    return Pipeline(steps)


def sample_shots(y: np.typing.ArrayLike, shots: int, seed: int = 0) -> np.ndarray:
    """Sorted indices of at most ``shots`` random samples of every class."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    picks = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        picks.append(rng.choice(idx, size=min(shots, idx.size), replace=False))
    return np.sort(np.concatenate(picks)) if picks else np.empty(0, np.int64)


def balance_classes(y: np.typing.ArrayLike, seed: int = 0) -> np.ndarray:
    """Sorted indices of as many random samples of every class as the rarest has."""
    y = np.asarray(y)
    if not y.size:
        return np.empty(0, np.int64)
    return sample_shots(y, int(np.unique(y, return_counts=True)[1].min()), seed)


def _file_id(image_id: str) -> str:
    return image_id.replace("/", "__")


@dataclass
class FoldResult:
    """One train/evaluate round."""

    index: int
    train: list[str]
    test: list[str]
    report: SegmentationReport
    n_components: int
    n_train: int


@dataclass
class ExperimentResult:
    """Everything an experiment produced."""

    id: str
    spec: ExperimentSpec
    folds: list[FoldResult]
    report: SegmentationReport
    per_image: dict[str, SegmentationReport]
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, str] = field(default_factory=dict)
    name: str = ""
    notes: str = ""
    created: float = field(default_factory=time.time)
    directory: Path | None = None

    @property
    def title(self) -> str:
        """Display name, or the id."""
        return self.name or self.id

    def prediction_path(self, image_id: str) -> Path:
        """Stored prediction raster of an image."""
        if self.directory is None:
            raise RuntimeError("result has not been saved")
        path = self.directory / "predictions" / f"{_file_id(image_id)}.npy"
        legacy = self.directory / "predictions" / f"{image_id}.npy"  # runs from earlier versions
        return legacy if not path.exists() and legacy.is_file() else path

    def has_prediction(self, image_id: str) -> bool:
        """Whether a prediction raster is stored for an image."""
        return self.directory is not None and self.prediction_path(image_id).is_file()

    def prediction(self, image_id: str) -> np.ndarray:
        """Predicted ``(h, w)`` uint8 label raster (``255`` where nothing was predicted)."""
        return np.load(self.prediction_path(image_id), allow_pickle=False)

    def summary(self) -> dict:
        """YAML-friendly summary (no prediction rasters)."""
        return {
            "id": self.id,
            "created": self.created,
            "warnings": self.warnings,
            "provenance": self.provenance,
            "report": self.report.to_dict(),
            "per_image": {k: v.to_dict() for k, v in self.per_image.items()},
            "folds": [
                {
                    "index": f.index,
                    "train": f.train,
                    "test": f.test,
                    "n_components": f.n_components,
                    "n_train": f.n_train,
                    "report": f.report.to_dict(),
                }
                for f in self.folds
            ],
        }

    def save(self, runs_dir: str | Path) -> Path:
        """Write ``spec.yaml``, ``report.yaml`` (and ``meta.yaml``) under ``runs_dir/<id>/``."""
        d = Path(runs_dir) / self.id
        save_yaml(self.spec, d / "spec.yaml")
        text = yaml.safe_dump(self.summary(), sort_keys=False, allow_unicode=True)
        atomic_write(d / "report.yaml", lambda tmp: tmp.write_text(text, encoding="utf-8"))
        self.directory = d
        if self.name or self.notes:
            self.annotate()
        return d

    def annotate(self, *, name: str | None = None, notes: str | None = None) -> None:
        """Change the name or notes and store them in ``meta.yaml``."""
        if self.directory is None:
            raise RuntimeError("result has not been saved")
        if name is not None:
            self.name = name.strip()
        if notes is not None:
            self.notes = notes.strip()
        text = yaml.safe_dump({"name": self.name, "notes": self.notes}, allow_unicode=True)
        atomic_write(self.directory / "meta.yaml", lambda tmp: tmp.write_text(text, "utf-8"))

    def delete(self) -> None:
        """Remove the stored run."""
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)
            self.directory = None

    @classmethod
    def load(cls, directory: str | Path) -> ExperimentResult:
        """Read a run written by :meth:`save`."""
        d = Path(directory)
        spec = ExperimentSpec.model_validate(yaml.safe_load((d / "spec.yaml").read_text("utf-8")))
        data = yaml.safe_load((d / "report.yaml").read_text("utf-8"))
        meta_path = d / "meta.yaml"
        meta = yaml.safe_load(meta_path.read_text("utf-8")) if meta_path.exists() else None
        meta = meta if isinstance(meta, dict) else {}
        folds = [
            FoldResult(
                index=f["index"],
                train=f["train"],
                test=f["test"],
                report=SegmentationReport.from_dict(f["report"]),
                n_components=f["n_components"],
                n_train=f["n_train"],
            )
            for f in data["folds"]
        ]
        return cls(
            id=data["id"],
            spec=spec,
            folds=folds,
            report=SegmentationReport.from_dict(data["report"]),
            per_image={k: SegmentationReport.from_dict(v) for k, v in data["per_image"].items()},
            warnings=data.get("warnings") or [],
            provenance={str(k): str(v) for k, v in (data.get("provenance") or {}).items()},
            name=str(meta.get("name") or ""),
            notes=str(meta.get("notes") or ""),
            created=data.get("created", 0.0),
            directory=d,
        )


def runs_dir(workspace_root: str | Path) -> Path:
    """``<workspace>/.imzDesk/runs``."""
    return Path(workspace_root) / SIDECAR_DIR / "runs"


def list_runs(directory: str | Path) -> list[ExperimentResult]:
    """Every stored run, newest first; unreadable ones are skipped."""
    d = Path(directory)
    out = []
    if d.is_dir():
        for sub in sorted(d.iterdir(), reverse=True):
            if (sub / "report.yaml").exists():
                try:
                    out.append(ExperimentResult.load(sub))
                except Exception as exc:
                    log.warning("skipping run %s: %s", sub.name, exc)
    return out


class Experiment:
    """Train pixel classifiers on labeled images and evaluate them.

    Ground truth is each image's label raster (inside its crop); subjects come
    from the ``Subject ID`` metadata (an image without one is its own subject).
    K-fold splits are subject-disjoint. Every evaluated image also gets a full
    prediction raster.

    Parameters
    ----------
    spec : ExperimentSpec
        What to run.
    paths : dict of str to (Path, Path)
        ``.imzML`` and ``.ibd`` path of every image id in the spec.
    runs : Path
        Where runs are stored (:func:`runs_dir`).
    encoder : callable, optional
        Probe runs: returns the encoder, called only when an image's
        embeddings are not cached yet. Defaults to
        :meth:`ImzDeskLib.foundation.SpectrumEncoder.load`.
    token : str, optional
        Hugging Face token for the default encoder.
    """

    def __init__(
        self,
        spec: ExperimentSpec,
        paths: dict[str, tuple[Path, Path]],
        runs: Path,
        *,
        encoder: Callable | None = None,
        token: str | None = None,
    ):
        missing = [i for i in spec.images if i not in paths]
        if missing:
            raise KeyError(f"unknown images: {', '.join(missing)}")
        self.spec = spec
        self.paths = paths
        self.runs = Path(runs)
        self.encoder = encoder
        self.token = token

    def folds(
        self, subjects: dict[str, str]
    ) -> tuple[list[tuple[list[str], list[str]]], list[str]]:
        """Train/test splits and warnings, given each image's subject."""
        spec = self.spec
        notes: list[str] = []
        if spec.validation == "holdout":
            test = list(spec.test_images)
            train = [i for i in spec.images if i not in set(test)]
            shared = sorted({subjects[i] for i in train} & {subjects[i] for i in test})
            if shared:
                notes.append(
                    "Subjects in both training and test sets: "
                    + ", ".join(shared)
                    + ". Metrics may be optimistic."
                )
            return [(train, test)], notes
        from sklearn.model_selection import GroupKFold

        groups = [subjects[i] for i in spec.images]
        n_groups = len(set(groups))
        if n_groups < 2:
            raise ValueError("K-fold needs images of at least two subjects")
        k = min(spec.k, n_groups)
        if k < spec.k:
            notes.append(f"Only {n_groups} subjects; using {k} folds instead of {spec.k}.")
        ids = np.array(spec.images, dtype=object)
        splits = [
            (ids[tr].tolist(), ids[te].tolist())
            for tr, te in GroupKFold(n_splits=k).split(ids, groups=groups)
        ]
        return splits, notes

    def run(self, progress: Progress | None = None, *, save: bool = True) -> ExperimentResult:
        """Run the experiment.

        Raises
        ------
        ValueError
            If a training set has no labeled pixels or only one class.
        """
        spec = self.spec

        def report(f: float, msg: str) -> None:
            if progress is not None:
                progress(min(1.0, f), msg)

        opened: dict[str, tuple[Image, ImageCache]] = {
            i: open_image(*self.paths[i]) for i in spec.images
        }
        try:
            return self._run(opened, report, save)
        finally:
            for img, _ in opened.values():
                img.close()

    def _run(self, opened, report: Progress, save: bool) -> ExperimentResult:
        spec = self.spec
        images = {i: img for i, (img, _) in opened.items()}
        subjects = {i: (img.metadata.subject_id or "").strip() or i for i, img in images.items()}
        splits, notes = self.folds(subjects)

        features = (
            self._embeddings(opened, report)
            if spec.method == "probe"
            else self._binned(opened, report)
        )

        labeled = {}
        for i, img in images.items():
            sel, y = img.labeled_pixels()
            keep = np.isin(y, spec.classes)
            labeled[i] = (sel.indices[keep], y[keep])

        run_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
        run_path = self.runs / run_id
        folds: list[FoldResult] = []
        per_image: dict[str, SegmentationReport] = {}
        span = 0.6 / len(splits)
        for fi, (train, test) in enumerate(splits):
            base = 0.4 + span * fi
            tag = f"Fold {fi + 1}/{len(splits)}"
            report(base, f"{tag}: training")
            X_parts, y_parts = [], []
            for i in train:
                idx, y = labeled[i]
                if idx.size:
                    X_parts.append(np.asarray(features[i][np.sort(idx)]))
                    y_parts.append(y[np.argsort(idx)])
            if not y_parts:
                raise ValueError(f"fold {fi + 1}: no labeled training pixels")
            X_train, y_train = np.concatenate(X_parts), np.concatenate(y_parts)
            if spec.shots is not None:
                keep = sample_shots(y_train, spec.shots, spec.seed + fi)
                X_train, y_train = X_train[keep], y_train[keep]
            if spec.balance:
                keep = balance_classes(y_train, spec.seed + fi)
                X_train, y_train = X_train[keep], y_train[keep]
            if np.unique(y_train).size < 2:
                raise ValueError(f"fold {fi + 1}: training pixels cover fewer than two classes")
            if spec.method == "probe":
                p = spec.probe
                model = make_linear_probe(p.C, standardize=p.standardize, max_iter=p.max_iter)
            else:
                model = make_pca_lda(spec.normalization, spec.pca_variance)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, y_train)

            fold_true, fold_pred = [], []
            for j, i in enumerate(test):
                img = images[i]
                report(base + span * (0.5 + 0.5 * j / len(test)), f"{tag}: predicting {img.name}")
                pred = self._predict(model, features[i])
                if save:
                    raster = img.raster(pred, fill=UNLABELED).astype(np.uint8)
                    raster[~img.crop_mask] = UNLABELED
                    save_array(raster, run_path / "predictions" / f"{_file_id(i)}.npy")
                idx, y = labeled[i]
                if idx.size:
                    per_image[i] = segmentation_report(y, pred[idx], spec.classes)
                    fold_true.append(y)
                    fold_pred.append(pred[idx])
            t = np.concatenate(fold_true) if fold_true else np.empty(0, np.uint8)
            p = np.concatenate(fold_pred) if fold_pred else np.empty(0, np.uint8)
            folds.append(
                FoldResult(
                    index=fi,
                    train=train,
                    test=test,
                    report=segmentation_report(t, p, spec.classes),
                    n_components=(
                        int(model.named_steps["pca"].n_components_)
                        if "pca" in model.named_steps
                        else int(X_train.shape[1])
                    ),
                    n_train=int(y_train.size),
                )
            )
        pooled = folds[0].report
        for f in folds[1:]:
            pooled = pooled + f.report
        result = ExperimentResult(
            id=run_id,
            spec=spec,
            folds=folds,
            report=pooled,
            per_image=per_image,
            warnings=notes,
            provenance=self._provenance(),
        )
        if save:
            result.save(self.runs)
        report(1.0, "Done")
        return result

    def _binned(self, opened, report: Progress) -> dict[str, np.ndarray]:
        spec = self.spec
        if spec.mz_range is not None:
            mz_range = spec.mz_range
        else:
            lo = min(img.mz_range[0] for img, _ in opened.values())
            hi = max(img.mz_range[1] for img, _ in opened.values())
            w = spec.bin_width
            mz_range = (
                math.floor(lo / w) * w,
                max(math.ceil(hi / w) * w, math.floor(lo / w) * w + w),
            )
        features = {}
        for n, (i, (img, cache)) in enumerate(opened.items()):
            report(0.4 * n / len(opened), f"Binning {img.name}")
            features[i] = binned(
                img,
                cache,
                spec.bin_width,
                mz_range,
                lambda f, n=n, name=img.name: report(
                    0.4 * (n + f) / len(opened), f"Binning {name}"
                ),
            )
        return features

    def _embeddings(self, opened, report: Progress) -> dict[str, np.ndarray]:
        from .foundation import MODELS, embeddings

        title = MODELS[self.spec.probe.model].title
        features = {}
        for n, (i, (img, cache)) in enumerate(opened.items()):
            report(0.4 * n / len(opened), f"Embedding {img.name} with {title}")
            features[i] = embeddings(
                img,
                cache,
                self.spec.probe.model,
                encoder=self.encoder,
                progress=lambda f, n=n, name=img.name: report(
                    0.4 * (n + f) / len(opened), f"Embedding {name} with {title}"
                ),
                token=self.token,
                status=lambda m, n=n: report(0.4 * n / len(opened), m),
            )
        return features

    def _provenance(self) -> dict[str, str]:
        from importlib.metadata import PackageNotFoundError, version

        out = {}
        if self.spec.method == "probe":
            from .foundation import MODELS

            card = MODELS[self.spec.probe.model]
            out.update(model=card.name, repo=card.repo, revision=card.revision)
        for dist in ("imzdesk", "scikit-learn", "torch", "transformers"):
            if self.spec.method != "probe" and dist in ("torch", "transformers"):
                continue
            try:
                out[dist] = version(dist)
            except PackageNotFoundError:
                pass
        return out

    @staticmethod
    def _predict(model, X: np.ndarray, step: int = 50_000) -> np.ndarray:
        out = np.empty(X.shape[0], np.uint8)
        for s in range(0, X.shape[0], step):
            out[s : s + step] = model.predict(np.asarray(X[s : s + step]))
        return out
