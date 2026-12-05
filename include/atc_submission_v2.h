#ifndef ATC_SUBMISSION_V2_H_
#define ATC_SUBMISSION_V2_H_

/** @file atc_submission_v2.h
 * @brief Define the two callbacks implemented in a submitted process.cc.
 */

#include <string>
#include <vector>

#include <ascend_inference_process/tensor.h>

#include "atc_submission_v1.h"

namespace atc::submission::v2 {

using v1::Classification;
using v1::Detection;
using v1::Instance;
using v1::Prediction;
using v1::SemanticSegmentation;

/** @brief Describe a concrete model port using its original ONNX name. */
struct InputSpec {
  std::string name;       ///< Name in the original ONNX.
  aip::TensorInfo info;   ///< Concrete shape, type, and byte count.
};

/** @brief Borrow a named dense tensor during a callback. */
struct NamedView {
  std::string name;        ///< Name in the original ONNX.
  aip::TensorView tensor;  ///< Read-only bytes valid until the callback returns.
};

/** @brief Own a named model input. */
struct NamedTensor {
  std::string name;    ///< Name in the original ONNX.
  aip::Tensor tensor;  ///< Dense host bytes in model order.
};

/** @brief Hold the prepared inputs and per-sample postprocessing parameters. */
struct PreparedInputs {
  std::vector<NamedTensor> tensors;  ///< One owning tensor per input port.
  std::vector<double> context;       ///< Up to 64 finite numbers, copied unchanged.
};

/**
 * @brief Prepare inputs from decoded images.
 * @param images Named packed BGR uint8 images in HWC order.
 * @param specs Required model input ports, shapes, and types.
 * @return Named inputs and optional per-sample geometry for Postprocess.
 * @note Callbacks may run in separate processes. Store sample state in context.
 */
PreparedInputs Preprocess(const std::vector<NamedView>& images,
                          const std::vector<InputSpec>& specs);

/**
 * @brief Decode one model invocation into a task-specific result.
 * @param outputs Named dense CPU tensors valid during this call.
 * @param context Per-sample values returned by Preprocess.
 * @return A prediction in the coordinates of the image supplied to Preprocess.
 * @note Detection boxes are continuous XYXY pixels. Masks have the input image
 *       dimensions. A caller that tiles the image owns offsets and tile merging.
 */
Prediction Postprocess(const std::vector<NamedView>& outputs,
                       const std::vector<double>& context);

}  // namespace atc::submission::v2

#endif  // ATC_SUBMISSION_V2_H_
