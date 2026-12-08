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


def test_sampling():
    y = np.array([1, 1, 1, 2, 2, 3])
    assert np.bincount(y[sample_shots(y, 2)]).tolist() == [0, 2, 2, 1]
    assert np.bincount(y[balance_classes(y)]).tolist() == [0, 1, 1, 1]
    assert balance_classes([]).size == 0 and sample_shots([], 3).size == 0


def test_pipeline_params():
    model = make_pca_lda("max", 1.0)
    norm = model.named_steps["normalize"]
    assert norm.get_params() == {"method": "max"}
    assert norm.set_params(method="rms").method == "rms"
    assert model.named_steps["pca"].n_components is None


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


def test_list_runs_skips_broken(tmp_path):
    assert list_runs(tmp_path / "none") == []
    bad = tmp_path / "r1"
    bad.mkdir()
    (bad / "report.yaml").write_text("{")
    assert list_runs(tmp_path) == []
