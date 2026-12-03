cmake_minimum_required(VERSION 3.16)
project(atc_cpp_processing_demo LANGUAGES CXX)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs)

set(ATC_TOOLS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
add_executable(atc_cpp_processing_demo
    main.cpp
    algorithm.cpp
    "${ATC_TOOLS_ROOT}/src/atc_tools/submission_tensor.cpp"
)
target_compile_features(atc_cpp_processing_demo PRIVATE cxx_std_17)
set_target_properties(atc_cpp_processing_demo PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(atc_cpp_processing_demo PRIVATE "${ATC_TOOLS_ROOT}/include")
target_link_libraries(atc_cpp_processing_demo PRIVATE opencv_core opencv_imgproc opencv_imgcodecs)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME classify_red_image COMMAND atc_cpp_processing_demo)
    set_tests_properties(classify_red_image PROPERTIES PASS_REGULAR_EXPRESSION "class_id=0")
endif()
