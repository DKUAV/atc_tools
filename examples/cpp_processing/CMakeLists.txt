# =============================================================================
# CMakeLists.txt
# Build the Linux submission demo from the unpacked SDK and source
# Usage: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
# =============================================================================
cmake_minimum_required(VERSION 3.20)
project(atc_cpp_processing_demo LANGUAGES CXX)

# Match the OpenCV used to build the Ubuntu 24.04 submission SDK
find_package(OpenCV 4.6.0 EXACT CONFIG REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(nlohmann_json CONFIG REQUIRED)

# Locate both SDKs relative to the extracted demo project
set(aip_sdk "${CMAKE_CURRENT_SOURCE_DIR}/sdk/aip")
set(onnx_sdk "${CMAKE_CURRENT_SOURCE_DIR}/sdk/onnxruntime")
find_library(aip_vision NAMES aip_vision PATHS "${aip_sdk}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(onnxruntime NAMES onnxruntime PATHS "${onnx_sdk}/lib" NO_DEFAULT_PATH REQUIRED)

add_executable(atc_cpp_processing_demo src/main.cc src/process.cc)
target_compile_features(atc_cpp_processing_demo PRIVATE cxx_std_17)
target_include_directories(atc_cpp_processing_demo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sdk/include")
target_include_directories(atc_cpp_processing_demo SYSTEM PRIVATE
  "${aip_sdk}/include"
  "${onnx_sdk}/include"
)
target_link_libraries(atc_cpp_processing_demo PRIVATE
  "${aip_vision}"
  "${onnxruntime}"
  nlohmann_json::nlohmann_json
  opencv_core
  opencv_imgproc
  opencv_imgcodecs
)

# Keep the installed demo runnable after relocating the release directory
set_target_properties(atc_cpp_processing_demo PROPERTIES
  CXX_EXTENSIONS OFF
  INSTALL_RPATH "$ORIGIN/../sdk/aip/lib;$ORIGIN/../sdk/onnxruntime/lib"
)
install(TARGETS atc_cpp_processing_demo RUNTIME DESTINATION bin)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME detect_cat COMMAND atc_cpp_processing_demo
    "${CMAKE_CURRENT_SOURCE_DIR}/data/validation/000001/sample.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/model.onnx"
    "${CMAKE_CURRENT_BINARY_DIR}/result.jpg"
  )
  set_tests_properties(detect_cat PROPERTIES PASS_REGULAR_EXPRESSION "class_id=15 score=")
endif()
