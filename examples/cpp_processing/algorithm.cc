/** @file
 * @brief Preprocess RGB images and decode YOLO26n end-to-end detections.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

#include "atc_submission_v1.h"

namespace atc::submission::v1 {

/**
 * @brief Letterbox one RGB image and convert it to normalized NCHW float32.
 * @param[in] images One decoded RGB uint8 image, named for its model input.
 * @param[in] input_specs One batch-one RGB NCHW float32 input specification.
 * @return One tensor with the required name and shape, with values in [0, 1].
 * @throws std::invalid_argument If the image or input specification is invalid.
 */
std::vector<TensorPtr> Preprocess(const std::vector<ConstTensorPtr>& images,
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
  const cv::Mat rgb = image.ToMat(3);
  const double scale = std::min(static_cast<double>(width) / rgb.cols,
                                static_cast<double>(height) / rgb.rows);
  const int resized_width = std::clamp(cvRound(rgb.cols * scale), 1, width);
  const int resized_height = std::clamp(cvRound(rgb.rows * scale), 1, height);
  cv::Mat resized;
  cv::resize(rgb, resized, cv::Size(resized_width, resized_height));
  const int pad_x = width - resized_width;
  const int pad_y = height - resized_height;
  cv::Mat padded;
  cv::copyMakeBorder(resized, padded, pad_y / 2, pad_y - pad_y / 2, pad_x / 2,
                     pad_x - pad_x / 2, cv::BORDER_CONSTANT,
                     cv::Scalar(114, 114, 114));
  cv::Mat normalized;
  padded.convertTo(normalized, CV_32F, 1.0 / 255.0);

  const int dimensions[] = {1, 3, height, width};
  cv::Mat blob(4, dimensions, CV_32F);
  for (int channel = 0; channel < 3; ++channel) {
    cv::Mat plane(height, width, CV_32F, blob.ptr<float>(0, channel));
    cv::extractChannel(normalized, plane, channel);
  }
  return {std::make_shared<Tensor>(Tensor::FromMat(blob, spec))};
}

/**
 * @brief Decode YOLO26n end-to-end output with a confidence threshold of 0.25.
 * @param[in] outputs One float32 output0 tensor of shape [1, N, 6].
 * @return Detections with COCO class IDs and model-input XYXY coordinates.
 * @throws std::invalid_argument If the required output is missing or invalid.
 */
Prediction Postprocess(const std::vector<ConstTensorPtr>& outputs) {
  if (outputs.size() != 1 || !outputs.front()) {
    throw std::invalid_argument(
        "Expected one YOLO26n detection output tensor.");
  }
  const auto& output = *outputs.front();
  const auto& spec = output.spec;
  if (spec.name != "output0" || spec.dtype != DType::kFloat32 ||
      spec.shape.size() != 3 || spec.shape[0] != 1 || spec.shape[2] != 6 ||
      output.data.size() != Tensor::ByteSize(spec)) {
    throw std::invalid_argument(
        "Expected YOLO26n output0 with shape [1, N, 6]. Export with "
        "nms=False.");
  }
  std::vector<Detection> detections;
  for (std::int64_t i = 0; i < spec.shape[1]; ++i) {
    const float score = output.At<float>({0, i, 4});
    if (!(score >= 0.25F && score <= 1.0F)) {
      continue;
    }
    const float class_id = output.At<float>({0, i, 5});
    if (!(class_id >= 0.0F && class_id < 80.0F &&
          std::floor(class_id) == class_id)) {
      throw std::invalid_argument("Invalid COCO class ID in YOLO26n output.");
    }
    std::array<float, 4> box{
        output.At<float>({0, i, 0}), output.At<float>({0, i, 1}),
        output.At<float>({0, i, 2}), output.At<float>({0, i, 3})};
    if (!std::all_of(box.begin(), box.end(),
                     [](float x) { return std::isfinite(x); })) {
      throw std::invalid_argument("Non-finite YOLO26n box coordinates.");
    }
    box[0] = std::max(box[0], 0.0F);
    box[1] = std::max(box[1], 0.0F);
    if (box[0] < box[2] && box[1] < box[3]) {
      detections.push_back({static_cast<std::int64_t>(class_id), score, box});
    }
  }
  return detections;
}

}  // namespace atc::submission::v1
