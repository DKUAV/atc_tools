/** @file
 * @brief Run the workbench callbacks around local ONNX Runtime CPU inference.
 */
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <variant>
#include <vector>

#include "atc_submission_v1.h"

namespace {

using atc::submission::v1::ConstTensorPtr;
using atc::submission::v1::Detection;
using atc::submission::v1::DType;
using atc::submission::v1::Postprocess;
using atc::submission::v1::Preprocess;
using atc::submission::v1::Tensor;
using atc::submission::v1::TensorSpec;

/** @brief Translate ONNX Runtime element types to the callback tensor types. */
DType ToDType(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      return DType::kUInt8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      return DType::kInt8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      return DType::kUInt16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
      return DType::kInt16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
      return DType::kUInt32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      return DType::kInt32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
      return DType::kUInt64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      return DType::kInt64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      return DType::kFloat16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return DType::kFloat32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
      return DType::kFloat64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      return DType::kBool;
    default:
      throw std::invalid_argument("Unsupported ONNX tensor element type.");
  }
}

/** @brief Wrap the prepared input and copy the named outputs into callback
 * tensors. */
std::vector<ConstTensorPtr> RunModel(Ort::Session& session, Tensor& input,
                                     ONNXTensorElementDataType input_type) {
  const auto memory =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto value = Ort::Value::CreateTensor(
      memory, input.data.data(), input.data.size(), input.spec.shape.data(),
      input.spec.shape.size(), input_type);
  const char* input_name = input.spec.name.c_str();

  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<Ort::AllocatedStringPtr> names;
  std::vector<const char*> output_names;
  const auto count = session.GetOutputCount();
  for (std::size_t i = 0; i < count; ++i) {
    names.push_back(session.GetOutputNameAllocated(i, allocator));
    output_names.push_back(names.back().get());
  }
  const auto values = session.Run(Ort::RunOptions{nullptr}, &input_name, &value,
                                  1, output_names.data(), count);

  std::vector<ConstTensorPtr> outputs;
  for (std::size_t i = 0; i < count; ++i) {
    const auto info = values[i].GetTensorTypeAndShapeInfo();
    auto tensor = std::make_shared<Tensor>();
    tensor->spec = {output_names[i], info.GetShape(),
                    ToDType(info.GetElementType())};
    tensor->data.resize(Tensor::ByteSize(tensor->spec));
    if (!tensor->data.empty()) {
      std::memcpy(tensor->data.data(), values[i].GetTensorRawData(),
                  tensor->data.size());
    }
    outputs.push_back(tensor);
  }
  return outputs;
}

}  // namespace

/**
 * @brief Run YOLO26n with the sample or supplied image and ONNX model.
 * @param[in] argc Number of command-line arguments.
 * @param[in] argv Program name followed by optional image and ONNX model paths.
 * @return Zero on success or nonzero on a usage, decoding, or callback error.
 */
int main(int argc, char** argv) {
  if (argc > 3) {
    std::cerr << "Usage: " << argv[0] << " [image.png [model.onnx]]\n";
    return 2;
  }

  try {
    const char* image_path = argc >= 2 ? argv[1] : ATC_DEMO_IMAGE_PATH;
    const std::filesystem::path model_path =
        argc >= 3 ? argv[2] : ATC_DEMO_MODEL_PATH;
    if (!std::filesystem::is_regular_file(model_path)) {
      throw std::invalid_argument(
          "Could not find ONNX model at " + model_path.string() +
          ". See the demo README for the YOLO26n download.");
    }
    const cv::Mat bgr = cv::imread(
        image_path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (bgr.empty()) {
      throw std::invalid_argument("Could not read the input image.");
    }
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    const Ort::Env environment(ORT_LOGGING_LEVEL_WARNING,
                               "cpp_processing_demo");
    Ort::Session session(environment, model_path.c_str(),
                         Ort::SessionOptions{});
    if (session.GetInputCount() != 1) {
      throw std::invalid_argument(
          "The image demo requires an ONNX model with one input.");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    const auto name = session.GetInputNameAllocated(0, allocator);
    const auto type = session.GetInputTypeInfo(0);
    const auto info = type.GetTensorTypeAndShapeInfo();
    const auto element_type = info.GetElementType();
    const TensorSpec input_spec{name.get(), info.GetShape(),
                                ToDType(element_type)};
    if (std::any_of(input_spec.shape.begin(), input_spec.shape.end(),
                    [](auto dimension) { return dimension <= 0; })) {
      throw std::invalid_argument(
          "The image demo requires static positive input dimensions.");
    }
    const auto image = std::make_shared<Tensor>(Tensor::FromMat(
        rgb, {input_spec.name, {rgb.rows, rgb.cols, 3}, DType::kUInt8}));
    const auto inputs = Preprocess({image}, {input_spec});
    if (inputs.size() != 1 || !inputs.front() ||
        inputs.front()->spec.name != input_spec.name ||
        inputs.front()->spec.shape != input_spec.shape ||
        inputs.front()->spec.dtype != input_spec.dtype ||
        inputs.front()->data.size() != Tensor::ByteSize(input_spec)) {
      throw std::invalid_argument(
          "Preprocess did not return the required model input tensor.");
    }

    const auto outputs = RunModel(session, *inputs.front(), element_type);
    const auto detections =
        std::get<std::vector<Detection>>(Postprocess(outputs));
    std::cout << "detections=" << detections.size() << '\n';
    for (const auto& detection : detections) {
      const auto& box = detection.box_xyxy;
      std::cout << "class_id=" << detection.class_id
                << " score=" << detection.score << " box_xyxy=[" << box[0]
                << ", " << box[1] << ", " << box[2] << ", " << box[3] << "]\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
