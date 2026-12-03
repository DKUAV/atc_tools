#include <array>
#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <variant>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "atc_submission_v1.hpp"

namespace {

using atc::submission::v1::Classification;
using atc::submission::v1::DType;
using atc::submission::v1::Postprocess;
using atc::submission::v1::Preprocess;
using atc::submission::v1::Tensor;
using atc::submission::v1::TensorSpec;

/**
 * @brief Compute three demo scores from the average RGB channel values.
 * @param[in] input Prepared float32 image with shape [1, 3, H, W].
 * @return Float32 output named scores with shape [1, 3].
 */
Tensor RunDemoModel(const Tensor& input) {
  cv::Mat blob = input.ToMat();
  cv::Mat scores(1, 3, CV_32F);
  for (int channel = 0; channel < 3; ++channel) {
    const cv::Mat plane(blob.size[2], blob.size[3], CV_32F,
                        blob.ptr<float>(0, channel));
    scores.at<float>(0, channel) = static_cast<float>(cv::mean(plane)[0]);
  }
  return Tensor::FromMat(scores, {"scores", {1, 3}, DType::kFloat32});
}

}  // namespace

/**
 * @brief Run both callbacks with a generated image or a supplied image file.
 * @param[in] argc Number of command-line arguments.
 * @param[in] argv Program name followed by an optional image path.
 * @return Zero on success or nonzero on a usage, decoding, or callback error.
 */
int main(int argc, char** argv) {
  if (argc > 2) {
    std::cerr << "Usage: " << argv[0] << " [image.png]\n";
    return 2;
  }

  try {
    cv::Mat rgb(4, 6, CV_8UC3, cv::Scalar(255, 0, 0));
    if (argc == 2) {
      const cv::Mat bgr = cv::imread(
          argv[1], cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
      if (bgr.empty()) {
        throw std::invalid_argument("Could not read the input image.");
      }
      cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    }

    const TensorSpec input_spec{"images", {1, 3, 8, 8}, DType::kFloat32};
    const auto image = std::make_shared<Tensor>(Tensor::FromMat(
        rgb, {"images", {rgb.rows, rgb.cols, 3}, DType::kUInt8}));
    const auto inputs = Preprocess({image}, {input_spec});

    const auto scores = std::make_shared<Tensor>(RunDemoModel(*inputs.front()));
    const auto prediction = std::get<Classification>(Postprocess({scores}));
    const std::array<const char*, 3> labels{"red", "green", "blue"};

    std::cout << "Prepared " << input_spec.name << " [1, 3, "
              << input_spec.shape[2] << ", " << input_spec.shape[3]
              << "] float32\n"
              << "scores=[" << scores->At<float>({0, 0}) << ", "
              << scores->At<float>({0, 1}) << ", " << scores->At<float>({0, 2})
              << "]\n"
              << "class_id=" << prediction.class_id << " ("
              << labels.at(static_cast<std::size_t>(prediction.class_id)) << ")\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
