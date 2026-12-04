# YOLO26n C++ preprocessing and postprocessing demo

[简体中文](README_zh.md)

`algorithm.cc` implements the workbench callbacks and can be uploaded on its own. The local executable calls the same `Preprocess` and `Postprocess` around YOLO26n inference with ONNX Runtime CPU.

## Sample model and image

Download Ultralytics' YOLO26n ONNX release to `examples/cpp_processing/work/yolo26n.onnx` before configuring the demo. The local `work` directory is git-ignored. The sample image is included as `cat.jpg`. [Official YOLO26n ONNX](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.onnx) · [Model license](https://www.ultralytics.com/license) · [Sample photo by Asabae2752, CC0](https://commons.wikimedia.org/wiki/File:A_photo_of_a_cat_sitting_down.jpg)

## Build and run

Install a C++17 compiler, CMake 3.16 or newer, OpenCV 4 with C++ development files for `core`, `imgproc`, and `imgcodecs`, and the ONNX Runtime CPU C/C++ package for your platform. Set `ONNXRUNTIME_ROOT` to the extracted package directory. For a custom OpenCV install, set `OpenCV_DIR` to the directory containing `OpenCVConfig.cmake`. [ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases) · [OpenCV releases](https://opencv.org/releases/)

On Ubuntu or Debian (including WSL), install the build tools, OpenCV, and curl with `sudo apt install build-essential cmake libopencv-dev curl`. From the repository root, run

```sh
mkdir -p examples/cpp_processing/work
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.onnx -o examples/cpp_processing/work/yolo26n.onnx
cmake -S examples/cpp_processing -B build/cpp-processing -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build/cpp-processing --config Release
cmake -E chdir build/cpp-processing ctest -C Release --output-on-failure
```

Run with the sample cat image, a supplied image, or a supplied image and model.

```sh
./build/cpp-processing/atc_cpp_processing_demo
./build/cpp-processing/atc_cpp_processing_demo path/to/image.png
./build/cpp-processing/atc_cpp_processing_demo path/to/image.png path/to/model.onnx
```

On Windows, use MSVC and the corresponding Visual Studio generator with `-A x64` for x64 packages. CMake copies `onnxruntime.dll` next to the executable. Add the directory containing the OpenCV Release DLLs to `Path` before running CTest or the demo. The Chinese README includes the PowerShell commands. [Chinese README](README_zh.md)

The default run detects a cat (COCO class ID 15) with a score of about 0.85. CTest checks for that class when the sample model is present at configure time.

```text
detections=1
class_id=15 score=0.851349 box_xyxy=[154.704, 244.314, 609.717, 534.998]
```

## Use the callbacks with a model

The sample letterboxes the RGB image with padding value 114 and scales pixels to `[0, 1]` in NCHW order. Use a static, batch-one FP32 detection export with `nms=False`, which produces `output0` with shape `[1, N, 6]`. The callback keeps detections scoring at least 0.25 and reports XYXY boxes in model-input pixel coordinates. Use the same `algorithm.cc` in either workbench. [YOLO26 ONNX export](https://docs.ultralytics.com/integrations/onnx) · [C++ callback interface](../../docs/design/submission-workbench-requirements.md#c-submission-interface)
