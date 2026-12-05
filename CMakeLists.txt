cmake_minimum_required(VERSION 3.28.0...3.28.0 FATAL_ERROR)

project(imzDesk)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/aryan-f/imzDeskNew")
set(EXTENSION_CONTRIBUTORS "Aryan Farahmand (Med-i Lab, Queen's University)")
set(EXTENSION_DESCRIPTION "Inspect, register, annotate and model mass spectrometry images (imzML).")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/aryan-f/imzDeskNew/main/slicer/ImzDesk/Resources/Icons/ImzDesk.png")
set(EXTENSION_SCREENSHOTURLS "")
set(EXTENSION_DEPENDS "NA")

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(slicer/ImzDesk)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
