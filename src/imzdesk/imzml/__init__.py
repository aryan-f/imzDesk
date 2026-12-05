"""Low-level imzML reading: a streaming XML parser and a memory-mapped ``.ibd`` reader.

Most users want :class:`imzdesk.Image`, which combines both. These pieces are
public for code that needs direct access to the raw spectra, e.g. custom
single-pass computations over :meth:`IbdReader.iter_chunks`.
"""

from imzdesk.imzml.ibd import IbdReader, SpectrumChunk
from imzdesk.imzml.parser import ImzMLError, ImzMLIndex, parse_imzml

__all__ = ["IbdReader", "ImzMLError", "ImzMLIndex", "SpectrumChunk", "parse_imzml"]
