import re

import numpy as np
import pytest
from pyimzml.ImzMLParser import ImzMLParser

from imzdesk.imzml import IbdReader, ImzMLError, ImzMLIndex, parse_imzml

from .conftest import write_imzml


@pytest.mark.parametrize("mode", ["processed", "continuous"])
@pytest.mark.parametrize(("mzt", "it"), [(np.float64, np.float32), (np.float32, np.float64)])
def test_matches_pyimzml(tmp_path, mode, mzt, it):
    syn = write_imzml(tmp_path / "a.imzML", mode=mode, mz_dtype=mzt, int_dtype=it)
    ix = parse_imzml(syn.path)
    ref = ImzMLParser(str(syn.path))
    assert ix.mode == mode
    assert ix.n_spectra == len(ref.coordinates)
    assert ix.shape == syn.shape
    assert ix.mpp == (25.0, 50.0)
    assert ix.spectrum_type == "profile"
    assert np.dtype(ix.mz_dtype) == np.dtype(mzt) and np.dtype(ix.int_dtype) == np.dtype(it)
    reader = IbdReader(syn.path.with_suffix(".ibd"), ix)
    for i, (x, y, _) in enumerate(ref.coordinates):
        assert tuple(ix.coords[i]) == (y - 1, x - 1)
        mz, inten = ref.getspectrum(i)
        np.testing.assert_array_equal(reader.mz(i), mz)
        np.testing.assert_array_equal(reader.intensities(i), inten)


def test_uuid_and_optional_columns(processed):
    ix = parse_imzml(processed.path)
    assert len(ix.uuid) == 36 and ix.uuid == ix.uuid.lower()
    assert ix.tic is not None and ix.tic.shape == (ix.n_spectra,)
    assert ix.mz_min is not None and ix.mz_max is not None


def test_save_load_roundtrip(tmp_path, processed):
    ix = parse_imzml(processed.path)
    ix.save(tmp_path / "ix.npz")
    back = ImzMLIndex.load(tmp_path / "ix.npz")
    assert back.shape == ix.shape and back.mpp == ix.mpp and back.mode == ix.mode
    np.testing.assert_array_equal(back.coords, ix.coords)
    np.testing.assert_array_equal(back.tic, ix.tic)


def test_no_pixel_size_and_square_fallback(tmp_path):
    syn = write_imzml(tmp_path / "a.imzML", pixel_size=None)
    assert parse_imzml(syn.path).mpp is None
    text = syn.path.read_text().replace(
        "</scanSettings>",
        '<cvParam cvRef="IMS" accession="IMS:1000046" name="pixel size (x)" value="20"/>'
        "</scanSettings>",
        1,
    )
    syn.path.write_text(text)
    assert parse_imzml(syn.path).mpp == (20.0, 20.0)


def test_centroid(tmp_path):
    syn = write_imzml(tmp_path / "a.imzML", spec_type="centroid")
    assert parse_imzml(syn.path).spectrum_type == "centroid"


def test_errors(tmp_path, processed):
    bad = tmp_path / "bad.imzML"
    bad.write_text("<mzML><run")
    with pytest.raises(ImzMLError, match="invalid XML"):
        parse_imzml(bad)
    empty = tmp_path / "empty.imzML"
    empty.write_text("<mzML/>")
    with pytest.raises(ImzMLError, match="no spectra"):
        parse_imzml(empty)
    text = processed.path.read_text()
    nomode = tmp_path / "nomode.imzML"
    nomode.write_text(text.replace("IMS:1000031", "IMS:9999999"))
    with pytest.raises(ImzMLError, match="neither continuous"):
        parse_imzml(nomode)
    nopos = tmp_path / "nopos.imzML"
    nopos.write_text(text.replace('accession="IMS:1000050"', 'accession="IMS:0"', 1))
    with pytest.raises(ImzMLError, match="no position"):
        parse_imzml(nopos)
    comp = tmp_path / "comp.imzML"
    comp.write_text(text.replace("MS:1000576", "MS:1000574"))
    with pytest.raises(ImzMLError, match="compressed"):
        parse_imzml(comp)
    count = tmp_path / "count.imzML"
    count.write_text(text.replace('<spectrumList count="', '<spectrumList count="9', 1))
    with pytest.warns(UserWarning, match="declares"):
        parse_imzml(count)


def test_reader_rejects_short_file(tmp_path, processed):
    ix = parse_imzml(processed.path)
    ibd = processed.path.with_suffix(".ibd")
    ibd.write_bytes(ibd.read_bytes()[:100])
    with pytest.raises(ImzMLError, match="shorter"):
        IbdReader(ibd, ix)


def _mutate(tmp_path, processed, name, old, new, count=-1):
    p = tmp_path / name
    p.write_text(processed.path.read_text().replace(old, new, count))
    return p


def test_more_errors(tmp_path, processed):
    # the m/z array loses its "m/z array" marker
    p = _mutate(tmp_path, processed, "noarr.imzML", "MS:1000514", "MS:0000000")
    with pytest.raises(ImzMLError, match="lacks an m/z"):
        parse_imzml(p)
    p = _mutate(
        tmp_path, processed, "nooff.imzML", 'accession="IMS:1000102"', 'accession="IMS:0"', 1
    )
    with pytest.raises(ImzMLError, match="external array"):
        parse_imzml(p)
    p = _mutate(tmp_path, processed, "notype.imzML", "MS:1000523", "MS:0000001")
    with pytest.raises(ImzMLError, match="data type"):
        parse_imzml(p)
    p = _mutate(
        tmp_path,
        processed,
        "zero.imzML",
        'name="position x" value="1"',
        'name="position x" value="0"',
    )
    with pytest.raises(ImzMLError, match="one-based"):
        parse_imzml(p)


def test_dtype_change_between_spectra(tmp_path, processed):
    text = processed.path.read_text()
    group = re.search(
        r'<referenceableParamGroup id="mzArray">.*?</referenceableParamGroup>', text, re.S
    )
    f32 = (
        group.group(0).replace('id="mzArray"', 'id="mzArray32"').replace("MS:1000523", "MS:1000521")
    )
    text = text.replace(group.group(0), group.group(0) + f32)
    second = text.index("<spectrum ", text.index("<spectrum ") + 1)
    text = text[:second] + text[second:].replace('ref="mzArray"', 'ref="mzArray32"', 1)
    p = tmp_path / "mixed.imzML"
    p.write_text(text)
    with pytest.raises(ImzMLError, match="changes between spectra"):
        parse_imzml(p)


def test_unknown_spectrum_type(tmp_path, processed):
    text = processed.path.read_text().replace("MS:1000128", "MS:0000002")
    p = tmp_path / "unk.imzML"
    p.write_text(text)
    assert parse_imzml(p).spectrum_type == "unknown"
