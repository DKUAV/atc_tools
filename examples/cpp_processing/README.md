# C++ 提交示例

Linux x86-64 发布包内有 YOLO26n ONNX 模型、猫图和 `src/process.cc` 里的两个回调。先跑通样例，再换成自己的模型，改两个回调和 `data/` 里的样本。示例程序接收单图像输入的模型，并显示检测结果。

## 跑通样例

解压后进入目录。在 Linux 使用 Docker，在 Windows 使用 Linux 容器模式的 Docker Desktop。

发布包自带 AIP 和 ONNX Runtime CPU SDK。Dockerfile 从 Ubuntu 软件源安装 OpenCV。

```sh
docker build --platform linux/amd64 -t atc-submission-demo .
docker run --rm -it --platform linux/amd64 -v "${PWD}:/demo" atc-submission-demo bash
```

进入容器后执行以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/atc_cpp_processing_demo
```

程序会打印猫的类别 ID `15`、置信度、图像像素坐标和参考结果。打开 `result.jpg` 可以看到检测框。在原生 Ubuntu 或 WSL2 的 Ubuntu 24.04 x86-64 上，也可以安装 `build-essential cmake libopencv-dev nlohmann-json3-dev` 后直接运行同样的 CMake 命令。

## 准备提交

1. C++ 只改 `src/process.cc`。`Preprocess` 接收带名称的 BGR 图像和模型输入描述。用返回的上下文向量把同一样本后处理需要的数值传给 `Postprocess`。
2. 换掉 `model.onnx`，在 `data/` 准备校准和验证样本。`sample.json` 的输入名要和 ONNX 一致。数据集版本 2 的参考框和掩膜使用输入图像坐标。参考结果从算法原有的推理流程导出。
3. 执行 `cmake --build build --parallel`。如果要换一条样本，运行 `./build/atc_cpp_processing_demo data/validation/000002/sample.json model.onnx result.jpg`。
4. 执行 `bash pack_data.sh`，在提交工作台上传 `src/process.cc`、`model.onnx`、`calibration.zip` 和 `validation.zip`。

猫图用于跑通流程。正式提交请使用各自有代表性的校准集和验证集。模型来自 Ultralytics YOLO26n。猫图由 Asabae2752 提供，采用 CC0。[模型发布页](https://github.com/ultralytics/assets/releases/tag/v8.4.0) · [模型许可](https://www.ultralytics.com/license) · [猫图来源](https://commons.wikimedia.org/wiki/File:A_photo_of_a_cat_sitting_down.jpg)
