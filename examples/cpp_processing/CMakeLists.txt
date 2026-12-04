# =============================================================================
# CMakeLists.txt
# Build and test the local C++ callback demo with ONNX Runtime CPU.
# Usage: cmake -S examples/cpp_processing -B build/demo -DONNXRUNTIME_ROOT=/path/to/sdk
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(atc_cpp_processing_demo LANGUAGES CXX)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs)

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS "${ONNXRUNTIME_ROOT}" PATH_SUFFIXES include
)
find_library(ONNXRUNTIME_LIBRARY onnxruntime
  HINTS "${ONNXRUNTIME_ROOT}" PATH_SUFFIXES lib lib64
)
# Require the SDK headers and shared library supplied by the user
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR
    "[atc_cpp_processing_demo] Install the ONNX Runtime CPU C/C++ SDK and set "
    "ONNXRUNTIME_ROOT to its installation directory. See README.md."
  )
endif()

# Make the provided sample image available independently of the working directory
configure_file(cat.jpg cat.jpg COPYONLY)
# Use the local model downloaded before running the demo
set(ATC_DEMO_MODEL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/work/yolo26n.onnx")
set(ATC_TOOLS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
add_executable(atc_cpp_processing_demo
  main.cc
  algorithm.cc
  "${ATC_TOOLS_ROOT}/src/atc_tools/submission_tensor.cc"
)
target_compile_features(atc_cpp_processing_demo PRIVATE cxx_std_17)
set_target_properties(atc_cpp_processing_demo PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(atc_cpp_processing_demo PRIVATE
  ATC_DEMO_IMAGE_PATH="${CMAKE_CURRENT_BINARY_DIR}/cat.jpg"
  ATC_DEMO_MODEL_PATH="${ATC_DEMO_MODEL_PATH}"
)
target_include_directories(atc_cpp_processing_demo PRIVATE "${ATC_TOOLS_ROOT}/include")
target_include_directories(atc_cpp_processing_demo SYSTEM PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(atc_cpp_processing_demo PRIVATE
  opencv_core opencv_imgproc opencv_imgcodecs "${ONNXRUNTIME_LIBRARY}"
)

# Copy the SDK DLL next to the executable for the Windows loader
if(WIN32)
  get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
  find_file(ONNXRUNTIME_DLL onnxruntime.dll
    HINTS "${ONNXRUNTIME_LIBRARY_DIR}" "${ONNXRUNTIME_LIBRARY_DIR}/../bin"
    NO_DEFAULT_PATH
  )
  if(NOT ONNXRUNTIME_DLL)
    message(FATAL_ERROR
      "[atc_cpp_processing_demo] The ONNX Runtime SDK must supply onnxruntime.dll "
      "in the import library directory or the adjacent bin directory."
    )
  endif()
  add_custom_command(TARGET atc_cpp_processing_demo POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "${ONNXRUNTIME_DLL}" "$<TARGET_FILE_DIR:atc_cpp_processing_demo>"
    VERBATIM
  )
endif()

include(CTest)
if(BUILD_TESTING AND EXISTS "${ATC_DEMO_MODEL_PATH}")
  add_test(NAME detect_cat COMMAND atc_cpp_processing_demo)
  set_tests_properties(detect_cat PROPERTIES PASS_REGULAR_EXPRESSION "class_id=15 score=")
endif()
