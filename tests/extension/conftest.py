import sys
from pathlib import Path

# ImzDeskLib is a plain package inside the Slicer module folder
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "slicer" / "ImzDesk"))
