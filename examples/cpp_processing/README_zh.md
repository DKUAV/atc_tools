# YOLO26n C++ 预处理和后处理示例

[English](README.md)

这个示例可以在本地独立编译运行。程序依次调用 `Preprocess`、ONNX Runtime CPU 推理和 `Postprocess`，输出 YOLO26n 检测框、类别和置信度。

## 模型和样图

按下方命令下载 Ultralytics 发布的 YOLO26n ONNX 模型，保存到 `examples/cpp_processing/work/yolo26n.onnx`。本地 `work` 目录已被 Git 忽略。示例自带 `cat.jpg`。 [官方 YOLO26n ONNX](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.onnx) · [模型许可](https://www.ultralytics.com/license) · [样图来源 Asabae2752，CC0](https://commons.wikimedia.org/wiki/File:A_photo_of_a_cat_sitting_down.jpg)

构建需要支持 C++17 的编译器、CMake 3.16 或更高版本、带 `core`、`imgproc`、`imgcodecs` 模块的 OpenCV 4 C++ 开发包，以及对应平台和架构的 ONNX Runtime CPU C/C++ 预编译包。请预先安装依赖。配置时将 `ONNXRUNTIME_ROOT` 指向预编译包的解压目录。以下编译命令都从仓库根目录执行。 [ONNX Runtime 官方发布包](https://github.com/microsoft/onnxruntime/releases)

## Windows（x64）

1. 安装 Visual Studio 或 Build Tools，选择「使用 C++ 的桌面开发」工作负载。下方命令以 Visual Studio 2022 和 CMake 3.21+ 为例。使用 Visual Studio 2026 时，安装 CMake 4.2+ 并将生成器替换为 `Visual Studio 18 2026`。 [安装 MSVC](https://learn.microsoft.com/zh-cn/cpp/overview/acquire-msvc) · [CMake 生成器文档](https://cmake.org/cmake/help/v4.2/generator/Visual%20Studio%2018%202026.html)
2. 下载并解压 OpenCV 4 的 Windows x64 预编译包。把下面 `OpenCV_DIR` 的示例路径改为包含 `OpenCVConfig.cmake` 的目录，把 `Path` 中的路径改为包含 OpenCV Release DLL 的目录。 [OpenCV 官方发布包](https://opencv.org/releases/) · [OpenCV Windows 安装文档](https://docs.opencv.org/4.x/d3/d52/tutorial_windows_install.html)
3. 解压 ONNX Runtime 的 Windows x64 CPU 包，然后在 PowerShell 中配置、编译、测试和运行。构建会将 `onnxruntime.dll` 复制到可执行文件旁边。

```powershell
New-Item -ItemType Directory -Force examples/cpp_processing/work | Out-Null
curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.onnx -o examples/cpp_processing/work/yolo26n.onnx
cmake -S examples/cpp_processing -B build/cpp-processing-win -G "Visual Studio 17 2022" -A x64 "-DOpenCV_DIR=C:/deps/opencv/build" "-DONNXRUNTIME_ROOT=C:/deps/onnxruntime"
cmake --build build/cpp-processing-win --config Release
$env:Path = "C:\deps\opencv\build\x64\vc16\bin;$env:Path"
cmake -E chdir build/cpp-processing-win ctest -C Release --output-on-failure
.\build\cpp-processing-win\Release\atc_cpp_processing_demo.exe
.\build\cpp-processing-win\Release\atc_cpp_processing_demo.exe "C:\path\to\image.png"
.\build\cpp-processing-win\Release\atc_cpp_processing_demo.exe "C:\path\to\image.png" "C:\path\to\model.onnx"
```

## Linux / WSL（Ubuntu、Debian）

先安装编译工具、OpenCV 开发包和 curl。 [Ubuntu 的 libopencv-dev 包](https://packages.ubuntu.com/noble/amd64/libdevel/libopencv-dev)

```bash
sudo apt update
sudo apt install build-essential cmake libopencv-dev curl
```

解压 ONNX Runtime 的 Linux CPU 包，再配置、编译、测试和运行。

```bash
mkdir -p examples/cpp_processing/work
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.onnx -o examples/cpp_processing/work/yolo26n.onnx
cmake -S examples/cpp_processing -B build/cpp-processing-linux -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build/cpp-processing-linux --config Release
cmake -E chdir build/cpp-processing-linux ctest -C Release --output-on-failure
./build/cpp-processing-linux/atc_cpp_processing_demo
./build/cpp-processing-linux/atc_cpp_processing_demo /path/to/image.png
./build/cpp-processing-linux/atc_cpp_processing_demo /path/to/image.png /path/to/model.onnx
```

如果使用自行安装的 OpenCV，在第一条 CMake 命令中添加 `-DOpenCV_DIR=/path/to/cmake/opencv4`，指向 `OpenCVConfig.cmake` 所在目录。

## 检查结果

直接运行程序时，会使用 `cat.jpg` 和下载好的 YOLO26n，检测到一只猫（COCO 类别 ID 15），置信度约为 0.85。配置 CMake 时模型已就位，CTest 就会检查这一结果。

```text
detections=1
class_id=15 score=0.851349 box_xyxy=[154.704, 244.314, 609.717, 534.998]
```

前处理将 RGB 图像等比例缩放，用 114 居中补边，归一化为 `[0, 1]` 的 NCHW 张量。自带模型使用静态 batch 1 的 FP32 输入。自行导出 YOLO26n 时选择 `nms=False`，输出为 `[1, N, 6]`。后处理保留置信度至少为 0.25 的检测框，坐标以模型输入图像的像素为单位。调试完成后可将同一份 `algorithm.cc` 上传到工作台。 [YOLO26 ONNX 导出](https://docs.ultralytics.com/integrations/onnx) · [C++ 接口定义](../../docs/design/submission-workbench-requirements.md#c-submission-interface)
