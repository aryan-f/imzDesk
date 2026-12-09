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
from imzdesk.sidecar import SIDECAR_DIR, atomic_write, check_format, save_array, save_yaml

from .cache import ImageCache, open_image
from .features import binned
from .metrics import (
    SegmentationReport,
    Spread,
    mean_sd,
    segmentation_report,
    spread,
    unseen_auroc,
)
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
    unseen : list of int
        Classes among ``classes`` left out of training. Their pixels are still
        evaluated: the model cannot predict them, but how unsure it is of them
        shows whether it can tell they are unknown (:attr:`FoldResult.auroc`).
    bin_width : float
        m/z bin width in Da.
    mz_range : tuple of float or None
        Bin range; ``None`` uses the union of the images' ranges.
    normalization : {"tic", "rms", "max", "none"}
        Spectrum normalisation.
    pca_variance : float
        Fraction of variance PCA retains, in ``(0, 1]``.
    standardize_bins : bool
        PCA-LDA: scale every bin to zero mean and unit variance over the
        training pixels before PCA. Off by default: with few training pixels it
        amplifies noise in near-empty bins. Runs stored before this option
        existed were standardised and load with it on.
    probe : ProbeSpec
        Linear-probe settings.
    shots : int or None
        Few-shot training: at most this many training pixels per class
        (over all training images together); ``None`` trains on all of them.
    balance : bool
        Train on as many pixels of every class as the rarest class has.
    spread_subjects : bool
        Draw few-shot and balanced training pixels round-robin over the
        training subjects (see :func:`sample_shots`) rather than at random from
        all of them. Runs stored before this option existed drew at random and
        load with it off.
    repeats : int
        Random draws of the training pixels per fold, each training and
        evaluating a model; needs ``shots`` or ``balance``.
    seed : int
        Seed for sampling.
    """

    method: Literal["pca-lda", "probe"] = "pca-lda"
    images: list[str]
    validation: Literal["kfold", "holdout"] = "kfold"
    k: int = Field(default=5, ge=2)
    test_images: list[str] = Field(default_factory=list)
    classes: list[int]
    unseen: list[int] = Field(default_factory=list)
    bin_width: float = Field(default=1.0, gt=0)
    mz_range: tuple[float, float] | None = None
    normalization: Literal["tic", "rms", "max", "none"] = "tic"
    pca_variance: float = Field(default=0.95, gt=0, le=1)
    standardize_bins: bool = False
    probe: ProbeSpec = Field(default_factory=ProbeSpec)
    shots: int | None = Field(default=None, ge=1)
    balance: bool = False
    spread_subjects: bool = True
    repeats: int = Field(default=1, ge=1)
    seed: int = 0

    @property
    def trained_classes(self) -> list[int]:
        """The classes the model learns: :attr:`classes` but :attr:`unseen`."""
        return [c for c in self.classes if c not in self.unseen]

    @model_validator(mode="after")
    def _check(self) -> ExperimentSpec:
        if len(self.classes) < 2:
            raise ValueError("select at least two classes")
        if len(set(self.images)) != len(self.images):
            raise ValueError("duplicate images")
        if not set(self.unseen) <= set(self.classes):
            raise ValueError("classes left out of training must be among the classes")
        if len(set(self.trained_classes)) < 2:
            raise ValueError("train on at least two classes")
        if self.repeats > 1 and self.shots is None and not self.balance:
            raise ValueError("repeated draws need few-shot or balanced training")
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


def make_pca_lda(
    normalization: str = "tic", pca_variance: float = 0.95, *, standardize: bool = False
):
    """``normalise → [standardise →] PCA → LDA`` as a scikit-learn pipeline.

    Standardisation is off by default: with a few training spectra, dividing
    by per-bin deviations amplifies noise in near-empty bins.
    """
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    n_components = None if pca_variance >= 1 else pca_variance
    steps = [("normalize", _Normalizer(normalization))]
    if standardize:
        steps.append(("scale", StandardScaler()))
    steps += [
        ("pca", PCA(n_components=n_components, svd_solver="full")),
        ("lda", LinearDiscriminantAnalysis()),
    ]
    return Pipeline(steps)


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


def sample_shots(
    y: np.typing.ArrayLike,
    shots: int,
    seed: int = 0,
    groups: np.typing.ArrayLike | None = None,
) -> np.ndarray:
    """Sorted indices of at most ``shots`` random samples of every class.

    Parameters
    ----------
    y : array-like of shape (n,)
        Class of every sample.
    shots : int
        Samples drawn per class (all of a class when it has fewer).
    seed : int
        Seed of the draw.
    groups : array-like of shape (n,), optional
        Subject of every sample. When given, every class is drawn round-robin
        over its subjects in random order (one sample from each in turn, the
        order reshuffled after every pass), so a few shots come from as many
        subjects as possible however unequal their pixel counts. Otherwise
        samples are drawn at random from the whole class.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    picks = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        n = min(shots, idx.size)
        if groups is None:
            picks.append(rng.choice(idx, size=n, replace=False))
            continue
        g = np.asarray(groups)[idx]
        pools = {s: list(rng.permutation(idx[g == s])) for s in np.unique(g)}
        order = list(rng.permutation(sorted(pools)))
        chosen: list[int] = []
        while len(chosen) < n:
            for s in order:
                if pools[s]:
                    chosen.append(int(pools[s].pop()))
                    if len(chosen) == n:
                        break
            order = list(rng.permutation(order))
        picks.append(np.asarray(chosen, np.int64))
    return np.sort(np.concatenate(picks)) if picks else np.empty(0, np.int64)


def balance_classes(
    y: np.typing.ArrayLike, seed: int = 0, groups: np.typing.ArrayLike | None = None
) -> np.ndarray:
    """Sorted indices of as many samples of every class as the rarest has.

    ``groups`` spreads the draw over subjects as in :func:`sample_shots`.
    """
    y = np.asarray(y)
    if not y.size:
        return np.empty(0, np.int64)
    return sample_shots(y, int(np.unique(y, return_counts=True)[1].min()), seed, groups)


def _finite(v: float) -> float | None:
    return float(v) if np.isfinite(v) else None


def _file_id(image_id: str) -> str:
    return image_id.replace("/", "__")


@dataclass
class FoldResult:
    """One train/evaluate round: a fold, and one draw of its training pixels.

    Attributes
    ----------
    index : int
        Fold.
    train, test : list of str
        Image ids.
    report : SegmentationReport
        Over every class of the spec, the untrained ones included.
    n_components : int
        PCA components, or embedding dimensions.
    n_train : int
        Training pixels.
    repeat : int
        Draw of the training pixels.
    auroc : float or None
        With untrained classes: how well the model's doubt tells their pixels
        from those of the trained classes (:func:`ImzDeskLib.metrics.unseen_auroc`).
    """

    index: int
    train: list[str]
    test: list[str]
    report: SegmentationReport
    n_components: int
    n_train: int
    repeat: int = 0
    auroc: float | None = None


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

    def trained(self, report: SegmentationReport) -> SegmentationReport:
        """``report`` over the trained classes only (pixels of untrained classes dropped)."""
        return report.restricted(self.spec.trained_classes) if self.spec.unseen else report

    def spread(self) -> Spread:
        """Mean ± standard deviation over the folds and draws, of the trained classes."""
        return spread([self.trained(f.report) for f in self.folds])

    def auroc(self) -> tuple[float, float]:
        """Mean and standard deviation of :attr:`FoldResult.auroc` (``nan`` if undefined)."""
        values = [f.auroc for f in self.folds if f.auroc is not None]
        mean, sd = mean_sd(np.array(values if values else [np.nan]))
        return float(mean), float(sd)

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
                    "repeat": f.repeat,
                    **({"auroc": _finite(f.auroc)} if f.auroc is not None else {}),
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
        raw = yaml.safe_load((d / "spec.yaml").read_text("utf-8"))
        check_format(raw.pop("format", 1), d / "spec.yaml")
        raw.setdefault("standardize_bins", True)  # runs from before the option were standardised
        raw.setdefault("spread_subjects", False)  # ... and drew pixels at random
        spec = ExperimentSpec.model_validate(raw)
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
                repeat=f.get("repeat", 0),
                auroc=(
                    None
                    if "auroc" not in f
                    else float("nan")
                    if f["auroc"] is None
                    else float(f["auroc"])
                ),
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
            idx, y = sel.indices[keep], y[keep]
            order = np.argsort(idx)
            labeled[i] = (idx[order], y[order])
        trained = spec.trained_classes

        run_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
        run_path = self.runs / run_id
        folds: list[FoldResult] = []
        image_reports: dict[str, list[SegmentationReport]] = {}
        draws = spec.repeats
        span = 0.6 / (len(splits) * draws)
        for fi, (train, test) in enumerate(splits):
            X_parts, y_parts, g_parts = [], [], []
            for i in train:
                idx, y = labeled[i]
                use = np.isin(y, trained)
                if use.any():
                    X_parts.append(np.asarray(features[i][idx[use]]))
                    y_parts.append(y[use])
                    g_parts.append(np.full(int(use.sum()), subjects[i], dtype=object))
            if not y_parts:
                raise ValueError(f"fold {fi + 1}: no labeled training pixels")
            X_fold, y_fold = np.concatenate(X_parts), np.concatenate(y_parts)
            g_fold = np.concatenate(g_parts) if spec.spread_subjects else None
            for r in range(draws):
                base = 0.4 + span * (fi * draws + r)
                tag = f"Fold {fi + 1}/{len(splits)}"
                if draws > 1:
                    tag += f", draw {r + 1}/{draws}"
                report(base, f"{tag}: training")
                seed = spec.seed + fi + r * len(splits)
                X_train, y_train, g_train = X_fold, y_fold, g_fold
                if spec.shots is not None:
                    keep = sample_shots(y_train, spec.shots, seed, g_train)
                    X_train, y_train = X_train[keep], y_train[keep]
                    g_train = None if g_train is None else g_train[keep]
                if spec.balance:
                    keep = balance_classes(y_train, seed, g_train)
                    X_train, y_train = X_train[keep], y_train[keep]
                if np.unique(y_train).size < 2:
                    raise ValueError(f"fold {fi + 1}: training pixels cover fewer than two classes")
                model = self._model()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_train, y_train)

                fold_true, fold_pred, fold_doubt = [], [], []
                for j, i in enumerate(test):
                    img = images[i]
                    report(
                        base + span * (0.5 + 0.5 * j / len(test)),
                        f"{tag}: predicting {img.name}",
                    )
                    idx, y = labeled[i]
                    if save and r == 0:  # the first draw's predictions are stored
                        pred = self._predict(model, features[i])
                        raster = img.raster(pred, fill=UNLABELED).astype(np.uint8)
                        raster[~img.crop_mask] = UNLABELED
                        save_array(raster, run_path / "predictions" / f"{_file_id(i)}.npy")
                        pred = pred[idx]
                    elif idx.size:
                        pred = self._predict(model, features[i][idx])
                    if not idx.size:
                        continue
                    image_reports.setdefault(i, []).append(
                        segmentation_report(y, pred, spec.classes)
                    )
                    fold_true.append(y)
                    fold_pred.append(pred)
                    if spec.unseen:
                        fold_doubt.append(self._doubt(model, features[i][idx]))
                t = np.concatenate(fold_true) if fold_true else np.empty(0, np.uint8)
                p = np.concatenate(fold_pred) if fold_pred else np.empty(0, np.uint8)
                auroc = None
                if spec.unseen:
                    doubt = np.concatenate(fold_doubt) if fold_doubt else np.empty(0)
                    auroc = unseen_auroc(np.isin(t, spec.unseen), doubt)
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
                        repeat=r,
                        auroc=auroc,
                    )
                )
        per_image = {i: sum(reps[1:], reps[0]) for i, reps in image_reports.items()}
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

    def _model(self):
        spec = self.spec
        if spec.method == "probe":
            p = spec.probe
            return make_linear_probe(p.C, standardize=p.standardize, max_iter=p.max_iter)
        return make_pca_lda(
            spec.normalization, spec.pca_variance, standardize=spec.standardize_bins
        )

    @staticmethod
    def _predict(model, X: np.ndarray, step: int = 50_000) -> np.ndarray:
        out = np.empty(X.shape[0], np.uint8)
        for s in range(0, X.shape[0], step):
            out[s : s + step] = model.predict(np.asarray(X[s : s + step]))
        return out

    def _doubt(self, model, X: np.ndarray, step: int = 50_000) -> np.ndarray:
        """How unsure the model is of each prediction.

        The log odds of the other classes against the predicted one, from the
        model's class probabilities: LDA posteriors, or the one-vs-rest
        logistic probabilities. Computed from the decision function so that
        confident predictions do not all round to a probability of 1.
        """
        from scipy.special import log_expit, logsumexp

        out = np.empty(X.shape[0])
        for s in range(0, X.shape[0], step):
            d = np.asarray(model.decision_function(np.asarray(X[s : s + step])), np.float64)
            if d.ndim == 1:  # two classes: d is the log odds of the second
                out[s : s + step] = -np.abs(d)
                continue
            if self.spec.method == "probe":
                d = log_expit(d)  # one-vs-rest probabilities, before normalisation
            d = np.sort(d, axis=1)
            out[s : s + step] = logsumexp(d[:, :-1] - d[:, -1:], axis=1)
        return out
