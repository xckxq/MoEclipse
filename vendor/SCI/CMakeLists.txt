cmake_minimum_required(VERSION 3.13)
project(sci_swiglu_microbench LANGUAGES C CXX)

# Build only the official SCI libraries needed by MathFunctions::sigmoid and
# secure pointwise multiplication. In particular, do not configure SCI-HE.
set(SCI_ROOT "${CMAKE_CURRENT_LIST_DIR}")
set(SCI_SRC "${SCI_ROOT}/src")
find_path(EIGEN_INCLUDE Eigen/Dense PATH_SUFFIXES eigen3)
if(NOT EIGEN_INCLUDE)
  message(FATAL_ERROR "Set EIGEN_INCLUDE to the directory containing Eigen/Dense")
endif()

add_library(Eigen3::Eigen INTERFACE IMPORTED)
set_target_properties(Eigen3::Eigen PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${EIGEN_INCLUDE}")
include_directories("${SCI_SRC}")

add_subdirectory("${SCI_SRC}/utils" "${CMAKE_BINARY_DIR}/sci_utils")
add_library(SCI-OT INTERFACE) # Official SCI-GC link name; no full SCI-OT/HE.
add_subdirectory("${SCI_SRC}/OT" "${CMAKE_BINARY_DIR}/sci_ot")
add_subdirectory("${SCI_SRC}/GC" "${CMAKE_BINARY_DIR}/sci_gc")
add_subdirectory("${SCI_SRC}/Millionaire" "${CMAKE_BINARY_DIR}/sci_millionaire")
add_subdirectory("${SCI_SRC}/BuildingBlocks" "${CMAKE_BINARY_DIR}/sci_buildingblocks")
add_subdirectory("${SCI_SRC}/LinearOT" "${CMAKE_BINARY_DIR}/sci_linearot")
add_subdirectory("${SCI_SRC}/Math" "${CMAKE_BINARY_DIR}/sci_math")

