# C++ preprocessing and postprocessing demo

`algorithm.cpp` implements the workbench callbacks and can be uploaded on its own. The local executable uses the same source. It resizes and normalizes an RGB image into a float32 NCHW tensor, computes three demo scores from the mean RGB channel values, and returns the index of the highest score.

## Build and run

Use a C++17 compiler, CMake 3.16 or newer, and OpenCV 4 with C++ development files for core, imgproc, and imgcodecs. From the repository root, run

```sh
cmake -S examples/cpp_processing -B build/cpp-processing -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp-processing --config Release
cmake -E chdir build/cpp-processing ctest -C Release --output-on-failure
```

This directory is its own CMake project. It builds against the V1 header and tensor implementation in the checkout and runs with OpenCV. If CMake cannot locate OpenCV, pass `-DOpenCV_DIR=/path/to/cmake/opencv4` with the directory containing `OpenCVConfig.cmake`.

Run with the generated red image or pass the path to an image.

```sh
./build/cpp-processing/atc_cpp_processing_demo
./build/cpp-processing/atc_cpp_processing_demo path/to/image.png
```

With a multi-configuration Windows generator, the executable is `build/cpp-processing/Release/atc_cpp_processing_demo.exe`.

The default run prints

```text
Prepared images [1, 3, 8, 8] float32
scores=[1, 0, 0]
class_id=0 (red)
```

## Use the callbacks with a model

Upload `algorithm.cpp` as the C++ source in either workbench. The example expects one float32 model input of shape `[1, 3, H, W]` and one float32 output named `scores` of shape `[1, C]`. The platform supplies the input name and dimensions to `Preprocess`. Adapt the tensor layout, normalization, and output decoding to your model. [C++ callback interface](../../docs/design/submission-workbench-requirements.md#c-submission-interface)
