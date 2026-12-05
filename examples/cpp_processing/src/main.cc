/** @file main.cc
 * @brief Run the same callbacks as the workbench around ONNX Runtime CPU.
 */
#include "atc_submission_v2.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

namespace fs = std::filesystem;
using namespace atc::submission::v2;

/** @brief Describe an ONNX Runtime tensor using the callback SDK. */
template <typename Info>
aip::TensorInfo Describe(const Info& ort) {
  const auto type = ort.GetElementType();
  const char* dtype = nullptr;
  std::size_t bytes = 0;
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: dtype = "uint8"; bytes = 1; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: dtype = "int8"; bytes = 1; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: dtype = "uint16"; bytes = 2; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: dtype = "int16"; bytes = 2; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: dtype = "uint32"; bytes = 4; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: dtype = "int32"; bytes = 4; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: dtype = "uint64"; bytes = 8; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: dtype = "int64"; bytes = 8; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: dtype = "float16"; bytes = 2; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: dtype = "float32"; bytes = 4; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: dtype = "float64"; bytes = 8; break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: dtype = "bool"; bytes = 1; break;
    default: throw std::invalid_argument("Unsupported ONNX tensor element type.");
  }
  const auto shape = ort.GetShape();
  if (std::any_of(shape.begin(), shape.end(), [](auto dimension) { return dimension < 0; })) {
    throw std::invalid_argument("The demo requires a concrete tensor shape.");
  }
  return {shape, dtype, ort.GetElementCount() * bytes};
}

/** @brief Run the model and pass borrowed, named output tensors to Postprocess. */
Prediction Predict(Ort::Session& session, const nlohmann::json& sample,
                   const fs::path& directory, cv::Mat& image) {
  if (session.GetInputCount() != 1) {
    throw std::invalid_argument("The detection demo expects one image input.");
  }
  Ort::AllocatorWithDefaultOptions allocator;
  const auto name = session.GetInputNameAllocated(0, allocator);
  const auto input_type = session.GetInputTypeInfo(0);
  const auto ort_input = input_type.GetTensorTypeAndShapeInfo();
  const InputSpec spec{name.get(), Describe(ort_input)};
  const auto image_path = directory / sample.at("inputs").at(spec.name).get<std::string>();
  image = cv::imread(image_path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
  if (image.empty()) throw std::invalid_argument("Could not read " + image_path.string());

  auto prepared = Preprocess(
      {{spec.name, {{{image.rows, image.cols, 3}, "uint8",
                     image.total() * image.elemSize()}, image.data}}},
      {spec});
  if (prepared.tensors.size() != 1 || prepared.tensors[0].name != spec.name ||
      prepared.tensors[0].tensor.Shape() != spec.info.shape ||
      prepared.tensors[0].tensor.Dtype() != spec.info.dtype ||
      prepared.tensors[0].tensor.Size() != spec.info.size) {
    throw std::invalid_argument("Preprocess returned the wrong name, shape or dtype for " + spec.name);
  }
  auto& tensor = prepared.tensors[0].tensor;
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const auto input = Ort::Value::CreateTensor(
      memory, tensor.Data(), tensor.Size(), tensor.Shape().data(), tensor.Shape().size(),
      ort_input.GetElementType());

  std::vector<Ort::AllocatedStringPtr> names;
  std::vector<const char*> ports;
  for (std::size_t i = 0; i < session.GetOutputCount(); ++i) {
    names.push_back(session.GetOutputNameAllocated(i, allocator));
    ports.push_back(names.back().get());
  }
  const char* input_name = name.get();
  const auto values = session.Run(Ort::RunOptions{nullptr}, &input_name, &input,
                                  1, ports.data(), ports.size());
  std::vector<NamedView> outputs;
  for (std::size_t i = 0; i < values.size(); ++i) {
    outputs.push_back({ports[i], {Describe(values[i].GetTensorTypeAndShapeInfo()),
                                  values[i].GetTensorRawData()}});
  }
  return Postprocess(outputs, prepared.context);
}

}  // namespace

/** @brief Run a sample manifest, print its results and write an annotated image. */
int main(int argc, char** argv) {
  if (argc > 4) {
    std::cerr << "Usage: " << argv[0] << " [sample.json [model.onnx [result.jpg]]]\n";
    return 2;
  }
  try {
    const fs::path manifest = argc >= 2 ? argv[1] : "data/validation/000001/sample.json";
    const fs::path model = argc >= 3 ? argv[2] : "model.onnx";
    const auto output = argc >= 4 ? argv[3] : "result.jpg";
    std::ifstream stream(manifest);
    if (!stream) throw std::invalid_argument("Could not read " + manifest.string());
    const auto sample = nlohmann::json::parse(stream);
    const Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "atc_demo");
    const Ort::SessionOptions options;
    Ort::Session session(environment, model.c_str(), options);
    cv::Mat image;
    const auto detections = std::get<std::vector<Detection>>(
        Predict(session, sample, manifest.parent_path(), image));
    for (const auto& detection : detections) {
      const auto& b = detection.box_xyxy;
      std::cout << "class_id=" << detection.class_id << " score=" << detection.score
                << " box_xyxy=[" << b[0] << ',' << b[1] << ',' << b[2] << ',' << b[3] << "]\n";
      cv::rectangle(image, {cvRound(b[0]), cvRound(b[1])},
                    {cvRound(b[2]), cvRound(b[3])}, {0, 255, 0}, 2);
      cv::putText(image, std::to_string(detection.class_id), {cvRound(b[0]), cvRound(b[1])},
                  cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 0}, 2);
    }
    if (sample.contains("expected")) {
      std::cout << "expected=" << sample.at("expected").dump() << '\n';
    }
    if (!cv::imwrite(output, image)) throw std::runtime_error("Could not save result image.");
    std::cout << "image=" << output << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
