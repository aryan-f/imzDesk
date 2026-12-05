"""Run the imzDesk module tests inside Slicer and exit with their status.

    Slicer --no-splash --no-main-window \
        --additional-module-paths slicer/ImzDesk --python-script slicer/scripts/run_tests.py
"""

import sys
import traceback

import slicer

status = 0
try:
    import ImzDesk

    test = ImzDesk.ImzDeskTest()
    test.runTest()
    print("IMZDESK TESTS PASSED")
except Exception:
    traceback.print_exc()
    print("IMZDESK TESTS FAILED")
    status = 1
sys.stdout.flush()
slicer.app.exit(status)
