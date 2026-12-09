#-----------------------------------------------------------------------------
set(MODULE_NAME ImzDesk)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  ImzDeskLib/__init__.py
  ImzDeskLib/cache.py
  ImzDeskLib/deepzoom.py
  ImzDeskLib/features.py
  ImzDeskLib/foundation.py
  ImzDeskLib/geometry.py
  ImzDeskLib/jobs.py
  ImzDeskLib/locks.py
  ImzDeskLib/metrics.py
  ImzDeskLib/modeling.py
  ImzDeskLib/probing.py
  ImzDeskLib/processing.py
  ImzDeskLib/registration.py
  ImzDeskLib/selection.py
  ImzDeskLib/tissue.py
  ImzDeskLib/wand.py
  ImzDeskLib/workspace.py
  ImzDeskWidgets/__init__.py
  ImzDeskWidgets/browser.py
  ImzDeskWidgets/common.py
  ImzDeskWidgets/display.py
  ImzDeskWidgets/effects.py
  ImzDeskWidgets/foundation.py
  ImzDeskWidgets/icons.py
  ImzDeskWidgets/inspector.py
  ImzDeskWidgets/labels.py
  ImzDeskWidgets/metadata.py
  ImzDeskWidgets/modeling.py
  ImzDeskWidgets/optical.py
  ImzDeskWidgets/probing.py
  ImzDeskWidgets/rgb.py
  ImzDeskWidgets/shell.py
  ImzDeskWidgets/spectrum.py
  ImzDeskWidgets/style.py
  ImzDeskWidgets/viewer.py
  ImzDeskWidgets/views.py
  ImzDeskWidgets/zoom.py
  ImzDeskEffects/MagicWand.py
  ImzDeskEffects/Selection.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  Resources/requirements.txt
  Resources/Icons/lucide.json
  Resources/Icons/LICENSE-lucide.txt
  ImzDeskEffects/MagicWand.png
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )

#-----------------------------------------------------------------------------
if(BUILD_TESTING)
  slicer_add_python_unittest(SCRIPT ${MODULE_NAME}.py)
endif()
