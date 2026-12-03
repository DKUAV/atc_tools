#include "atc_submission_v1.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace atc::submission::v1 {

/**
 * @brief Resize one RGB image and convert it to normalized NCHW float32.
 * @param[in] images One decoded RGB uint8 image, named for its model input.
 * @param[in] input_specs One batch-one RGB NCHW float32 input specification.
 * @return One tensor with the required name and shape, with values in [0, 1].
 * @throws std::invalid_argument If the image or input specification is invalid.
 */
std::vector<TensorPtr> Preprocess(
    const std::vector<ConstTensorPtr>& images,
    const std::vector<TensorSpec>& input_specs) {
  if (images.size() != 1 || !images.front() || input_specs.size() != 1) {
    throw std::invalid_argument(
        "Expected one image and one input specification.");
  }
  const auto& image = *images.front();
  const auto& spec = input_specs.front();
  if (image.spec.name != spec.name || image.spec.dtype != DType::kUInt8 ||
      image.data.empty()) {
    throw std::invalid_argument(
        "Expected a nonempty RGB uint8 image matching the input name.");
  }
  const auto& shape = spec.shape;
  if (spec.dtype != DType::kFloat32 || shape.size() != 4 || shape[0] != 1 ||
      shape[1] != 3 || shape[2] < 1 || shape[3] < 1 ||
      shape[2] > std::numeric_limits<int>::max() ||
      shape[3] > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        "Expected a float32 model input of shape [1, 3, H, W].");
  }

  const int height = static_cast<int>(shape[2]);
  const int width = static_cast<int>(shape[3]);
  cv::Mat resized;
  cv::resize(image.ToMat(3), resized, cv::Size(width, height));
  cv::Mat normalized;
  resized.convertTo(normalized, CV_32F, 1.0 / 255.0);

  const int dimensions[] = {1, 3, height, width};
  cv::Mat blob(4, dimensions, CV_32F);
  for (int channel = 0; channel < 3; ++channel) {
    cv::Mat plane(height, width, CV_32F, blob.ptr<float>(0, channel));
    cv::extractChannel(normalized, plane, channel);
  }
  return {std::make_shared<Tensor>(Tensor::FromMat(blob, spec))};
}

/**
 * @brief Select the class with the highest score.
 * @param[in] outputs A single float32 output named scores with shape [1, C].
 * @return The zero-based class index, using the first index when scores tie.
 * @throws std::invalid_argument If the required output is missing or invalid.
 */
Prediction Postprocess(const std::vector<ConstTensorPtr>& outputs) {
  if (outputs.size() != 1 || !outputs.front()) {
    throw std::invalid_argument("Expected one score tensor.");
  }
  const auto& scores = *outputs.front();
  const auto& spec = scores.spec;
  if (spec.name != "scores" || spec.dtype != DType::kFloat32 ||
      spec.shape.size() != 2 || spec.shape[0] != 1 || spec.shape[1] < 1) {
    throw std::invalid_argument(
        "Expected a float32 output named scores of shape [1, C].");
  }
  cv::Point highest;
  cv::minMaxLoc(scores.ToMat(), nullptr, nullptr, nullptr, &highest);
  return Classification{highest.x};
}

}  // namespace atc::submission::v1
