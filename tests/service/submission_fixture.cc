// Exercise the original SDK include in the native sandbox smoke test.
#include "atc_submission_v1.hpp"

#include <filesystem>
#ifdef __linux__
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <thread>
#include <utility>

namespace atc::submission::v1 {

/** @brief Exercise RGB Mat conversion and named model input allocation. */
std::vector<TensorPtr> Preprocess(
    const std::vector<ConstTensorPtr>& images,
    const std::vector<TensorSpec>& input_specs) {
  if (std::filesystem::exists("/mnt/d/work/infra/atc_tools/pyproject.toml") ||
      std::filesystem::exists("/data/service.sqlite3") ||
      std::filesystem::exists("/dev/davinci0") ||
      std::filesystem::exists("/work/golden.png")) {
    throw std::runtime_error("Unexpected service, device, or golden mount.");
  }
#ifdef __linux__
  const auto child = fork();
  if (child == 0) _exit(0);
  if (child > 0) waitpid(child, nullptr, 0);
  if (child != -1 || errno != EPERM) {
    throw std::runtime_error("Sandbox did not block process creation.");
  }
#endif
  std::thread([] {}).join();
  auto rgb = images.at(0)->ToMat(3);
  if (rgb.rows != 1 || rgb.cols != 1 || rgb.at<cv::Vec3b>(0, 0)[0] != 255) {
    throw std::runtime_error("Unexpected decoded image.");
  }
  const auto round_trip = Tensor::FromMat(rgb, images.at(0)->spec);
  if (round_trip.At<std::uint8_t>({0, 0, 0}) != 255) {
    throw std::runtime_error("Incorrect Mat round-trip.");
  }
  Tensor input{input_specs.at(0), std::vector<std::byte>(sizeof(float) * 2)};
  input.Set<float>({0, 0}, 0.0F);
  input.Set<float>({0, 1}, 1.0F);
  return {std::make_shared<Tensor>(std::move(input))};
}

/** @brief Exercise typed indexed reads of an original ONNX logical output. */
Prediction Postprocess(const std::vector<ConstTensorPtr>& outputs) {
  const auto& output = *outputs.at(0);
  if (output.spec.name == "detection") {
    return std::vector<Detection>{{1, 0.9F, {0.0F, 0.0F, 1.0F, 1.0F}}};
  }
  if (output.spec.name == "semantic_segmentation") {
    return SemanticSegmentation{cv::Mat(1, 2, CV_16UC1, cv::Scalar(7))};
  }
  if (output.spec.name == "instance_segmentation") {
    cv::Mat mask(1, 2, CV_8UC1, cv::Scalar(0));
    mask.at<std::uint8_t>(0, 1) = 1;
    return std::vector<Instance>{{1, 0.9F, mask}};
  }
  if (output.spec.name != "scores") {
    throw std::runtime_error("Unexpected output name.");
  }
  return Classification{output.At<float>({0, 1}) > output.At<float>({0, 0}) ? 1 : 0};
}

}  // namespace atc::submission::v1
