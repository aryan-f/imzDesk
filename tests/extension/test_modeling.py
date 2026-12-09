import numpy as np
import pytest
from ImzDeskLib.modeling import (
    Experiment,
    ExperimentResult,
    ExperimentSpec,
    balance_classes,
    list_runs,
    make_pca_lda,
    runs_dir,
    sample_shots,
)
from pydantic import ValidationError

from imzdesk import UNLABELED, Image, ImageMetadata

from ..conftest import write_two_class


@pytest.fixture
def workspace(tmp_path):
    paths = {}
    for n, subject in enumerate(["A", "A", "B", "C"]):
        rel = f"s{n}/img{n}.imzML"
        path = tmp_path / rel
        path.parent.mkdir()
        write_two_class(path, seed=n)
        Image(path).save_metadata(ImageMetadata(subject_id=subject))
        paths[rel] = (path, path.with_suffix(".ibd"))
    return tmp_path, paths


def test_spec_validation():
    with pytest.raises(ValidationError):
        ExperimentSpec(images=["a"], classes=[1])
    with pytest.raises(ValidationError):
        ExperimentSpec(images=["a", "a"], classes=[1, 2])
    with pytest.raises(ValidationError):
        ExperimentSpec(images=["a", "b"], classes=[1, 2], validation="holdout")
    with pytest.raises(ValidationError):
        ExperimentSpec(images=["a"], classes=[1, 2], validation="holdout", test_images=["b"])
    with pytest.raises(ValidationError):
        ExperimentSpec(images=["a"], classes=[1, 2], validation="holdout", test_images=["a"])
    with pytest.raises(ValidationError, match="among the classes"):
        ExperimentSpec(images=["a"], classes=[1, 2], unseen=[3])
    with pytest.raises(ValidationError, match="at least two"):
        ExperimentSpec(images=["a"], classes=[1, 2, 3], unseen=[3, 2])
    with pytest.raises(ValidationError, match="few-shot or balanced"):
        ExperimentSpec(images=["a"], classes=[1, 2], repeats=3)
    spec = ExperimentSpec(images=["a"], classes=[1, 2, 3], unseen=[2], shots=5, repeats=3)
    assert spec.trained_classes == [1, 3]


def test_sampling():
    y = np.array([1, 1, 1, 2, 2, 3])
    assert np.bincount(y[sample_shots(y, 2)]).tolist() == [0, 2, 2, 1]
    assert np.bincount(y[balance_classes(y)]).tolist() == [0, 1, 1, 1]
    assert balance_classes([]).size == 0 and sample_shots([], 3).size == 0


def test_sampling_spreads_over_subjects():
    # class 1: subject "a" has 90 pixels, "b" to "e" 1 to 4 each; class 2: 5 pixels of "a"
    groups = np.array(["a"] * 90 + ["b"] + ["c"] * 2 + ["d"] * 3 + ["e"] * 4 + ["a"] * 5)
    y = np.array([1] * 100 + [2] * 5)
    for seed in range(20):
        keep = sample_shots(y, 5, seed, groups)
        assert np.bincount(y[keep]).tolist() == [0, 5, 5]
        assert sorted(groups[keep][y[keep] == 1]) == ["a", "b", "c", "d", "e"]
        assert keep.tolist() == np.sort(keep).tolist()
    # more shots than subjects: every subject gives one per pass until it runs out
    keep = sample_shots(y, 8, 0, groups)
    counts = {s: int(np.sum(groups[keep][y[keep] == 1] == s)) for s in "abcde"}
    assert counts["b"] == 1 and sorted(counts.values()) == [1, 1, 2, 2, 2]
    assert sample_shots(y, 500, 0, groups).size == y.size  # small classes are taken whole
    assert np.bincount(y[balance_classes(y, 0, groups)]).tolist() == [0, 5, 5]
    assert sample_shots(y, 3, 1, groups).tolist() == sample_shots(y, 3, 1, groups).tolist()


def test_pipeline_params():
    model = make_pca_lda("max", 1.0)
    norm = model.named_steps["normalize"]
    assert norm.get_params() == {"method": "max"}
    assert norm.set_params(method="rms").method == "rms"
    assert model.named_steps["pca"].n_components is None
    assert list(model.named_steps) == ["normalize", "pca", "lda"]
    scaled = make_pca_lda(standardize=True)
    assert list(scaled.named_steps) == ["normalize", "scale", "pca", "lda"]


def test_kfold_experiment(workspace):
    root, paths = workspace
    spec = ExperimentSpec(images=list(paths), classes=[1, 2], k=5, shots=50, balance=True)
    seen = []
    result = Experiment(spec, paths, runs_dir(root)).run(lambda f, m: seen.append((f, m)))
    assert seen[-1] == (1.0, "Done")
    assert len(result.folds) == 3 and "Only 3 subjects" in result.warnings[0]
    for fold in result.folds:  # subject-disjoint
        subj = lambda ids: {Image(paths[i][0]).metadata.subject_id for i in ids}  # noqa: E731
        assert not subj(fold.train) & subj(fold.test)
    assert result.report.pixel_accuracy > 0.9
    assert set(result.per_image) == set(paths)
    pred = result.prediction("s0/img0.imzML")
    assert pred.shape == (8, 10) and set(np.unique(pred)) <= {1, 2}

    result.annotate(name=" first ", notes="n")
    (runs := list_runs(runs_dir(root)))
    loaded = runs[0]
    assert loaded.title == "first" and loaded.notes == "n" and loaded.spec == spec
    assert loaded.report.confusion.tolist() == result.report.confusion.tolist()
    loaded.delete()
    assert list_runs(runs_dir(root)) == [] and loaded.directory is None


def test_holdout_with_crop_and_leak_warning(workspace):
    root, paths = workspace
    ids = list(paths)
    Image(paths[ids[1]][0]).save_crop((0, 0, 4, 10))
    spec = ExperimentSpec(
        images=ids[:2], classes=[1, 2], validation="holdout", test_images=[ids[1]],
        mz_range=(100, 400), normalization="max",
    )  # fmt: skip
    result = Experiment(spec, paths, runs_dir(root)).run()
    assert "Subjects in both" in result.warnings[0]
    pred = result.prediction(ids[1])
    assert (pred[4:] == UNLABELED).all() and (pred[:4] != UNLABELED).all()
    assert result.has_prediction(ids[1]) and not result.has_prediction(ids[0])
    # runs from earlier versions stored predictions under nested folders
    flat = result.prediction_path(ids[1])
    legacy = result.directory / "predictions" / f"{ids[1]}.npy"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    flat.rename(legacy)
    assert result.prediction_path(ids[1]) == legacy
    assert (result.prediction(ids[1]) == pred).all()
    unsaved = Experiment(spec, paths, runs_dir(root)).run(save=False)
    with pytest.raises(RuntimeError):
        unsaved.prediction(ids[1])
    with pytest.raises(RuntimeError):
        unsaved.annotate(name="x")
    unsaved.delete()  # nothing stored: no-op
    named = ExperimentResult(**{**unsaved.__dict__, "id": "named", "name": "N"})
    named.save(runs_dir(root))
    assert (runs_dir(root) / "named" / "meta.yaml").exists()


def test_experiment_errors(workspace, tmp_path):
    root, paths = workspace
    ids = list(paths)
    with pytest.raises(KeyError):
        Experiment(ExperimentSpec(images=["nope", ids[0]], classes=[1, 2]), paths, root)
    same = ExperimentSpec(images=ids[:2], classes=[1, 2])
    with pytest.raises(ValueError, match="two subjects"):
        Experiment(same, paths, root).run()
    for i in ids[2:]:
        Image(paths[i][0]).save_labels(np.full((8, 10), UNLABELED, np.uint8))
    spec = ExperimentSpec(images=ids[1:], classes=[1, 2], k=2)
    with pytest.raises(ValueError, match="no labeled training pixels"):
        Experiment(spec, paths, root).run()
    one = np.full((8, 10), UNLABELED, np.uint8)
    one[:, :2] = 1
    for i in ids[2:]:
        Image(paths[i][0]).save_labels(one)
    with pytest.raises(ValueError, match="fewer than two classes"):
        Experiment(spec, paths, root).run()


def test_repeated_draws(workspace):
    root, paths = workspace
    spec = ExperimentSpec(images=list(paths), classes=[1, 2], k=3, shots=4, repeats=4)
    seen = []
    result = Experiment(spec, paths, runs_dir(root)).run(lambda f, m: seen.append(m))
    assert any("Fold 3/3, draw 4/4" in m for m in seen)
    assert len(result.folds) == 12 and all(f.n_train == 8 for f in result.folds)
    assert sorted((f.index, f.repeat) for f in result.folds) == [
        (i, r) for i in range(3) for r in range(4)
    ]
    # the pooled report counts every test pixel once per draw
    total = sum(f.report.confusion.sum() for f in result.folds)
    assert result.report.confusion.sum() == total
    assert sum(r.confusion.sum() for r in result.per_image.values()) == total
    s = result.spread()
    assert s.n == 12 and 0 <= s.sd["mean_iou"] < 1 and np.isfinite(s.mean["kappa"])
    assert np.isnan(result.auroc()[0])  # no untrained classes
    # the first draw's predictions are stored
    assert result.has_prediction("s0/img0.imzML")
    loaded = list_runs(runs_dir(root))[0]
    assert [(f.index, f.repeat, f.auroc) for f in loaded.folds] == [
        (f.index, f.repeat, None) for f in result.folds
    ]
    # the first draw is that of a run without repeats
    one = spec.model_copy(update={"repeats": 1})
    single = Experiment(one, paths, runs_dir(root)).run(save=False)
    first = [f for f in result.folds if f.repeat == 0]
    assert [f.report.confusion.tolist() for f in single.folds] == [
        f.report.confusion.tolist() for f in first
    ]


def test_untrained_classes_are_evaluated(workspace):
    root, paths = workspace
    for path, _ in paths.values():  # the unlabeled middle columns become class 3
        img = Image(path)
        labels = img.labels.copy()
        labels[:, 3:7] = 3
        img.save_labels(labels)
    for method in ("pca-lda", "probe"):
        spec = ExperimentSpec(images=list(paths), classes=[1, 2, 3], unseen=[3], method=method)
        exp = Experiment(spec, paths, runs_dir(root), encoder=lambda: None)
        if method == "probe":  # stand-in embeddings: the binned spectra
            exp._embeddings = exp._binned
        result = exp.run()
        cm = result.report.confusion
        assert cm[2].sum() == 4 * 8 * 4 and cm[:, 2].sum() == 0  # class 3 never predicted
        trained = result.trained(result.report)
        assert trained.classes == [1, 2] and trained.pixel_accuracy > 0.9
        assert result.spread().class_mean["iou"].size == 2
        for f in result.folds:
            assert 0 <= f.auroc <= 1
        mean, sd = result.auroc()
        assert 0 <= mean <= 1 and np.isfinite(sd)
        loaded = ExperimentResult.load(result.directory)
        assert [f.auroc for f in loaded.folds] == pytest.approx([f.auroc for f in result.folds])


def test_doubt_is_the_log_odds_of_the_other_classes():
    from ImzDeskLib.modeling import make_linear_probe

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    for k in (2, 3):
        y = rng.integers(1, k + 1, 60)
        X[:, 0] += y
        for method, model in (("pca-lda", make_pca_lda("none")), ("probe", make_linear_probe())):
            spec = ExperimentSpec(images=["a"], classes=list(range(1, k + 1)), method=method)
            model.fit(np.abs(X), y)
            proba = model.predict_proba(np.abs(X)).max(axis=1)
            doubt = Experiment(spec, {"a": (None, None)}, "")._doubt(model, np.abs(X), step=7)
            # PCA-LDA runs in float32, so the two routes differ by float32 rounding,
            # which varies with the platform's BLAS
            np.testing.assert_allclose(doubt, np.log((1 - proba) / proba), rtol=1e-5, atol=1e-5)


def test_runs_with_an_undefined_auroc_load(workspace):
    root, paths = workspace
    spec = ExperimentSpec(images=list(paths), classes=[1, 2, 3], unseen=[3])
    result = Experiment(spec, paths, runs_dir(root)).run()  # no pixels of class 3
    assert all(np.isnan(f.auroc) for f in result.folds)
    loaded = ExperimentResult.load(result.directory)
    assert all(np.isnan(f.auroc) for f in loaded.folds) and np.isnan(loaded.auroc()[0])


def test_standardised_bins(workspace):
    root, paths = workspace
    spec = ExperimentSpec(images=list(paths), classes=[1, 2], standardize_bins=True)
    assert not ExperimentSpec(images=list(paths), classes=[1, 2]).standardize_bins
    result = Experiment(spec, paths, runs_dir(root)).run()
    assert result.report.pixel_accuracy > 0.9
    assert ExperimentResult.load(result.directory).spec.standardize_bins


def test_runs_from_before_the_options_load_as_they_ran(workspace):
    root, paths = workspace
    spec = ExperimentSpec(images=list(paths), classes=[1, 2])
    result = Experiment(spec, paths, runs_dir(root)).run()
    stored = result.directory / "spec.yaml"
    text = stored.read_text("utf-8")
    assert "standardize_bins: false" in text
    assert "spread_subjects: true" in text
    text = text.replace("standardize_bins: false\n", "").replace("spread_subjects: true\n", "")
    stored.write_text(text, "utf-8")
    loaded = ExperimentResult.load(result.directory).spec
    assert loaded.standardize_bins and not loaded.spread_subjects


def test_list_runs_skips_broken(tmp_path):
    assert list_runs(tmp_path / "none") == []
    bad = tmp_path / "r1"
    bad.mkdir()
    (bad / "report.yaml").write_text("{")
    assert list_runs(tmp_path) == []
