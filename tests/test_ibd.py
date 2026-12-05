import numpy as np

from imzdesk.imzml import IbdReader, parse_imzml


def reader(syn):
    return IbdReader(syn.path.with_suffix(".ibd"), parse_imzml(syn.path))


def test_continuous_matrix(continuous):
    r = reader(continuous)
    m = r.intensity_matrix()
    assert m is not None and m.shape == (len(continuous.ints), continuous.ints[0].size)
    np.testing.assert_array_equal(m, np.stack(continuous.ints))
    np.testing.assert_array_equal(r.shared_mz, continuous.mzs[0])


def test_processed_has_no_matrix(processed):
    r = reader(processed)
    assert r.intensity_matrix() is None and r.shared_mz is None
    assert len(r) == len(processed.ints)


def test_iter_chunks_cover_everything(processed):
    r = reader(processed)
    seen = []
    for chunk in r.iter_chunks(max_bytes=500):
        assert chunk.mz.shape == chunk.intensity.shape
        assert chunk.rows.max() == chunk.indices.size - 1
        for j, i in enumerate(chunk.indices):
            a = chunk.starts[j]
            b = chunk.starts[j + 1] if j + 1 < chunk.indices.size else chunk.mz.size
            np.testing.assert_array_equal(chunk.mz[a:b], processed.mzs[i])
            np.testing.assert_array_equal(chunk.intensity[a:b], processed.ints[i])
        seen.extend(chunk.indices.tolist())
    assert sorted(seen) == list(range(len(processed.ints)))


def test_iter_chunks_subset_and_continuous(continuous):
    r = reader(continuous)
    chunks = list(r.iter_chunks([3, 1]))
    assert sorted(np.concatenate([c.indices for c in chunks]).tolist()) == [1, 3]
    assert chunks[0].mz.size == chunks[0].intensity.size


def test_irregular_continuous_layout_falls_back(continuous):
    r = reader(continuous)
    ix = r.index
    object.__setattr__(ix, "int_offset", ix.int_offset.copy())
    ix.int_offset[-1] += 4
    assert r.intensity_matrix() is None


def test_close(processed):
    r = reader(processed)
    r.close()
    assert r._mm.size == 0


def test_single_spectrum_continuous(tmp_path):
    from .conftest import write_imzml

    syn = write_imzml(
        tmp_path / "one.imzML", shape=(1, 1), missing=(), mode="continuous", mz_dtype=np.float32
    )
    m = reader(syn).intensity_matrix()
    assert m.shape == (1, syn.ints[0].size)


def test_unequal_continuous_lengths(continuous):
    r = reader(continuous)
    object.__setattr__(r.index, "int_length", r.index.int_length.copy())
    r.index.int_length[-1] -= 1
    assert r.intensity_matrix() is None
