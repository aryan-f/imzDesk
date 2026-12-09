"""Semantic segmentation metrics."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SegmentationReport:
    """Pixel-level evaluation of a segmentation.

    Attributes
    ----------
    classes : list of int
        Class ids, in the order of all per-class arrays.
    confusion : ndarray of int64, shape (k, k)
        Rows are true classes, columns predicted classes.
    pixel_accuracy : float
        Fraction of pixels classified correctly.
    balanced_accuracy : float
        Mean recall over classes present in the ground truth.
    iou, dice : ndarray of float, shape (k,)
        Per class; ``nan`` if the class is in neither truth nor prediction.
    mean_iou, mean_dice : float
        Means over defined classes.
    kappa : float
        Cohen's κ.
    support : ndarray of int64, shape (k,)
        True pixels per class.
    """

    classes: list[int]
    confusion: np.ndarray
    pixel_accuracy: float
    balanced_accuracy: float
    iou: np.ndarray
    dice: np.ndarray
    mean_iou: float
    mean_dice: float
    kappa: float
    support: np.ndarray

    @classmethod
    def from_confusion(
        cls, confusion: np.typing.ArrayLike, classes: list[int]
    ) -> SegmentationReport:
        """Compute every metric from a confusion matrix (rows true, columns predicted)."""
        cm = np.asarray(confusion, dtype=np.int64)
        total = cm.sum()
        tp = np.diag(cm).astype(float)
        support = cm.sum(axis=1)
        predicted = cm.sum(axis=0)
        union = support + predicted - tp
        with np.errstate(invalid="ignore", divide="ignore"):
            iou = np.where(union > 0, tp / union, np.nan)
            dice = np.where(support + predicted > 0, 2 * tp / (support + predicted), np.nan)
            recall = np.where(support > 0, tp / support, np.nan)
        acc = float(tp.sum() / total) if total else float("nan")
        if total:
            expected = float((support * predicted).sum()) / total**2
            kappa = (acc - expected) / (1 - expected) if expected < 1 else float("nan")
        else:
            kappa = float("nan")

        def nanmean(a: np.ndarray) -> float:
            return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")

        return cls(
            classes=list(classes),
            confusion=cm,
            pixel_accuracy=acc,
            balanced_accuracy=nanmean(recall),
            iou=iou,
            dice=dice,
            mean_iou=nanmean(iou),
            mean_dice=nanmean(dice),
            kappa=float(kappa),
            support=support,
        )

    def to_dict(self) -> dict[str, Any]:
        """YAML-friendly representation; ``nan`` becomes ``None``."""

        def clean(v: Any) -> Any:
            if isinstance(v, np.ndarray):
                return [clean(x) for x in v.tolist()]
            if isinstance(v, list):
                return [clean(x) for x in v]
            if isinstance(v, float) and not np.isfinite(v):
                return None
            return v

        return {f.name: clean(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SegmentationReport:
        """Inverse of :meth:`to_dict`."""
        return cls.from_confusion(np.asarray(data["confusion"]), list(data["classes"]))

    @property
    def precision(self) -> np.ndarray:
        """Per class; ``nan`` if the class is never predicted."""
        tp, predicted = np.diag(self.confusion), self.confusion.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(predicted > 0, tp / predicted, np.nan)

    @property
    def recall(self) -> np.ndarray:
        """Per class; ``nan`` if the class has no true pixels."""
        tp = np.diag(self.confusion)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.support > 0, tp / self.support, np.nan)

    def restricted(self, classes: list[int]) -> SegmentationReport:
        """The report over ``classes`` only: other classes' rows and columns are dropped."""
        pos = [self.classes.index(c) for c in classes]
        return SegmentationReport.from_confusion(self.confusion[np.ix_(pos, pos)], classes)

    def __add__(self, other: SegmentationReport) -> SegmentationReport:
        if self.classes != other.classes:
            raise ValueError("cannot pool reports over different classes")
        return SegmentationReport.from_confusion(self.confusion + other.confusion, self.classes)


def segmentation_report(
    y_true: np.typing.ArrayLike, y_pred: np.typing.ArrayLike, classes: list[int]
) -> SegmentationReport:
    """Evaluate predicted class ids against ground truth.

    Pixels whose true or predicted class is not in ``classes`` are ignored,
    as in :func:`sklearn.metrics.confusion_matrix` with ``labels=classes``.
    """
    t = np.asarray(y_true).ravel().astype(np.int64)
    p = np.asarray(y_pred).ravel().astype(np.int64)
    k = len(classes)
    pos = np.full(max([*classes, int(t.max(initial=0)), int(p.max(initial=0))]) + 1, -1)
    pos[list(classes)] = np.arange(k)
    ti, pi = pos[t], pos[p]
    keep = (ti >= 0) & (pi >= 0)
    cm = np.bincount(ti[keep] * k + pi[keep], minlength=k * k).reshape(k, k)
    return SegmentationReport.from_confusion(cm, classes)


SCALARS = ("mean_iou", "balanced_accuracy", "pixel_accuracy", "mean_dice", "kappa")
"""Summary metrics of a :class:`SegmentationReport`."""
PER_CLASS = ("iou", "dice", "precision", "recall")
"""Per-class metrics of a :class:`SegmentationReport`."""


@dataclass(frozen=True)
class Spread:
    """Mean and sample standard deviation of metrics over several evaluations.

    Undefined values (``nan``) are left out; a deviation needs two values.

    Attributes
    ----------
    n : int
        Evaluations.
    mean, sd : dict of str to float
        Of every name in :data:`SCALARS`.
    class_mean, class_sd : dict of str to ndarray
        Of every name in :data:`PER_CLASS`, per class.
    """

    n: int
    mean: dict[str, float]
    sd: dict[str, float]
    class_mean: dict[str, np.ndarray]
    class_sd: dict[str, np.ndarray]


def mean_sd(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sample deviation along axis 0, ignoring ``nan``."""
    values = np.asarray(values, np.float64)
    n = np.isfinite(values).sum(axis=0)
    total = np.where(np.isfinite(values), values, 0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, total / n, np.nan)
        dev = np.where(np.isfinite(values), values - mean, 0)
        sd = np.where(n > 1, np.sqrt((dev**2).sum(axis=0) / (n - 1)), np.nan)
    return mean, sd


def spread(reports: list[SegmentationReport]) -> Spread:
    """Mean ± standard deviation of the metrics of ``reports`` (e.g. of folds).

    Raises
    ------
    ValueError
        If ``reports`` is empty or covers different classes.
    """
    if not reports:
        raise ValueError("no reports")
    if any(r.classes != reports[0].classes for r in reports):
        raise ValueError("reports cover different classes")
    mean, sd = {}, {}
    for name in SCALARS:
        m, s = mean_sd(np.array([getattr(r, name) for r in reports]))
        mean[name], sd[name] = float(m), float(s)
    class_mean, class_sd = {}, {}
    for name in PER_CLASS:
        class_mean[name], class_sd[name] = mean_sd(np.stack([getattr(r, name) for r in reports]))
    return Spread(len(reports), mean, sd, class_mean, class_sd)


def unseen_auroc(unseen: np.typing.ArrayLike, score: np.typing.ArrayLike) -> float:
    """How well ``score`` tells pixels of untrained classes from the others.

    Area under the ROC curve of ``score`` (higher: more likely untrained)
    against the ``unseen`` flags: 1 separates them perfectly, 0.5 is chance.
    ``nan`` without pixels of both kinds.
    """
    from sklearn.metrics import roc_auc_score

    unseen = np.asarray(unseen, bool).ravel()
    if unseen.all() or not unseen.any():
        return float("nan")
    return float(roc_auc_score(unseen, np.asarray(score, np.float64).ravel()))
