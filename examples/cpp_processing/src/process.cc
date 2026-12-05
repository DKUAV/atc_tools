/** @file process.cc
 * @brief Prepare image inputs and decode YOLO26n detections.
 */
#include "atc_submission_v2.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include <ascend_inference_process/vision.h>

namespace atc::submission::v2 {

/**
 * @brief Letterbox a BGR image and produce a batch-one RGB float32 tensor.
 * @param images One decoded image.
 * @param specs One model input of shape [1,3,H,W].
 * @return The normalized tensor and the original and canvas dimensions.
 */
PreparedInputs Preprocess(const std::vector<NamedView>& images,
                          const std::vector<InputSpec>& specs) {
  if (images.size() != 1 || specs.size() != 1 ||
      images.front().name != specs.front().name) {
    throw std::invalid_argument("Expected one image named for the model input.");
  }
  const auto& image = images.front().tensor;
  const auto& spec = specs.front();
  const auto& shape = spec.info.shape;
  if (spec.info.dtype != "float32" || shape.size() != 4 ||
      shape[0] != 1 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0) {
    throw std::invalid_argument(spec.name + " must be float32 [1,3,H,W].");
  }

  const int height = static_cast<int>(shape[2]);
  const int width = static_cast<int>(shape[3]);
  const cv::Mat bgr(static_cast<int>(image.info.shape.at(0)),
                    static_cast<int>(image.info.shape.at(1)), CV_8UC3,
                    const_cast<void*>(image.data));
  const auto rgb = aip::SwapRedBlue(aip::Letterbox(bgr, height, width));
  auto tensor = aip::NormalizeToChwTensor(rgb, 1.0F / 255.0F, {0, 0, 0},
                                         {1, 1, 1}).Reshape(shape);
  return {{{spec.name, std::move(tensor)}},
          {double(bgr.cols), double(bgr.rows), double(width), double(height)}};
}

/**
 * @brief Decode [x1,y1,x2,y2,score,class_id] rows and restore XYXY to the image.
 * @param outputs The named YOLO26n output0 tensor of shape [1,N,6].
 * @param context Original width, original height, canvas width, canvas height.
 * @return Detected objects in input image pixels.
 */
Prediction Postprocess(const std::vector<NamedView>& outputs,
                       const std::vector<double>& context) {
  if (outputs.size() != 1 || outputs.front().name != "output0" ||
      context.size() != 4) {
    throw std::invalid_argument("Expected YOLO26n output0 and letterbox dimensions.");
  }
  const auto& output = outputs.front().tensor;
  const auto& shape = output.info.shape;
  if (output.info.dtype != "float32" || shape.size() != 3 || shape[0] != 1 ||
      shape[1] < 0 || shape[2] != 6 ||
      output.info.size / (6 * sizeof(float)) != static_cast<std::size_t>(shape[1]) ||
      output.info.size % (6 * sizeof(float)) != 0) {
    throw std::invalid_argument("Expected output0 of type float32 and shape [1,N,6].");
  }
  const auto* rows = static_cast<const float*>(output.data);
  std::vector<Detection> detections;
  std::vector<float> boxes;
  for (std::int64_t i = 0; i < shape[1]; ++i) {
    const auto* row = rows + i * 6;
    if (!(row[4] >= 0.25F && row[4] <= 1.0F)) continue;
    if (!(row[5] >= 0.0F && row[5] < 80.0F && std::floor(row[5]) == row[5])) {
      throw std::invalid_argument("Invalid COCO class ID in output0.");
    }
    if (row[0] >= row[2] || row[1] >= row[3]) continue;
    boxes.insert(boxes.end(), row, row + 4);
    detections.push_back({static_cast<std::int64_t>(row[5]), row[4], {}});
  }
  if (detections.empty()) return detections;

  aip::Tensor canvas_boxes({{static_cast<std::int64_t>(detections.size()), 4},
                            "float32", boxes.size() * sizeof(float)});
  std::memcpy(canvas_boxes.Data(), boxes.data(), canvas_boxes.Size());
  const auto restored = aip::RestoreBoxesXyxy(
      canvas_boxes,
      {static_cast<int>(context[0]), static_cast<int>(context[1])},
      static_cast<int>(context[3]), static_cast<int>(context[2])).ToVector<float>();
  for (std::size_t i = 0; i < detections.size(); ++i) {
    std::copy_n(restored.data() + i * 4, 4, detections[i].box_xyxy.begin());
  }
  const auto end = std::remove_if(detections.begin(), detections.end(),
      [](const Detection& result) {
        const auto& b = result.box_xyxy;
        return b[0] >= b[2] || b[1] >= b[3];
      });
  detections.erase(end, detections.end());
  return detections;
}

}  // namespace atc::submission::v2
