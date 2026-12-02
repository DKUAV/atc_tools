#ifndef ATC_SUBMISSION_V1_HPP_
#define ATC_SUBMISSION_V1_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include <opencv2/core.hpp>

namespace atc::submission::v1 {

/** @brief Scalar types supported by the V1 runner. */
enum class DType {
  kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kUInt64, kInt64,
  kFloat16, kFloat32, kFloat64, kBool,
};

/** @brief Describe one named tensor in logical dimension order. */
struct TensorSpec {
  std::string name;
  std::vector<std::int64_t> shape;
  DType dtype;
};

/** @brief Own a dense tensor stored in row-major order. */
struct Tensor {
  TensorSpec spec;
  std::vector<std::byte> data;

  /** @brief Copy the logical elements of a Mat into the specified tensor shape. */
  static Tensor FromMat(const cv::Mat& mat, const TensorSpec& spec);

  /** @brief Copy to a single-channel Mat or an interleaved HWC image. */
  cv::Mat ToMat(int channels = 1) const;

  /** @brief Read a value at zero-based multidimensional indices. */
  template <typename T>
  T At(std::initializer_list<std::int64_t> indices) const {
    const auto offset = ByteOffset(indices, TypeOf<T>());
    if constexpr (std::is_same_v<T, bool>) {
      return data[offset] != std::byte{0};
    } else {
      T value;
      std::memcpy(&value, data.data() + offset, sizeof(value));
      return value;
    }
  }

  /** @brief Write a value at zero-based multidimensional indices. */
  template <typename T>
  void Set(std::initializer_list<std::int64_t> indices, T value) {
    const auto offset = ByteOffset(indices, TypeOf<T>());
    if constexpr (std::is_same_v<T, bool>) {
      data[offset] = std::byte{static_cast<unsigned char>(value)};
    } else {
      std::memcpy(data.data() + offset, &value, sizeof(value));
    }
  }

  /** @brief Calculate the exact byte size and reject invalid dimensions. */
  static std::size_t ByteSize(const TensorSpec& spec);

 private:
  /** @brief Map a C++ value type to its corresponding tensor type. */
  template <typename T>
  static constexpr DType TypeOf() {
    if constexpr (std::is_same_v<T, std::uint8_t>) return DType::kUInt8;
    else if constexpr (std::is_same_v<T, std::int8_t>) return DType::kInt8;
    else if constexpr (std::is_same_v<T, std::uint16_t>) return DType::kUInt16;
    else if constexpr (std::is_same_v<T, std::int16_t>) return DType::kInt16;
    else if constexpr (std::is_same_v<T, std::uint32_t>) return DType::kUInt32;
    else if constexpr (std::is_same_v<T, std::int32_t>) return DType::kInt32;
    else if constexpr (std::is_same_v<T, std::uint64_t>) return DType::kUInt64;
    else if constexpr (std::is_same_v<T, std::int64_t>) return DType::kInt64;
    else if constexpr (std::is_same_v<T, cv::float16_t>) return DType::kFloat16;
    else if constexpr (std::is_same_v<T, float>) return DType::kFloat32;
    else if constexpr (std::is_same_v<T, double>) return DType::kFloat64;
    else if constexpr (std::is_same_v<T, bool>) return DType::kBool;
    else static_assert(!std::is_same_v<T, T>, "Unsupported tensor value type");
  }

  /** @brief Validate coordinates and find the byte offset. */
  std::size_t ByteOffset(std::initializer_list<std::int64_t> indices,
                         DType dtype) const;
};

using TensorPtr = std::shared_ptr<Tensor>;
using ConstTensorPtr = std::shared_ptr<const Tensor>;

/** @brief Single-label classification result. */
struct Classification {
  std::int64_t class_id;
};

/** @brief A detected object in model-input pixel coordinates. */
struct Detection {
  std::int64_t class_id;
  float score;
  std::array<float, 4> box_xyxy;
};

/** @brief Class IDs in an input-sized CV_16UC1 matrix. */
struct SemanticSegmentation {
  cv::Mat class_ids;
};

/** @brief One instance with an input-sized CV_8UC1 mask of zeros and ones. */
struct Instance {
  std::int64_t class_id;
  float score;
  cv::Mat mask;
};

using Prediction = std::variant<Classification, std::vector<Detection>,
                                SemanticSegmentation, std::vector<Instance>>;

/** @brief Convert decoded and named RGB images to the required model inputs. */
std::vector<TensorPtr> Preprocess(
    const std::vector<ConstTensorPtr>& images,
    const std::vector<TensorSpec>& input_specs);

/** @brief Convert the tensors of one model invocation to a task prediction. */
Prediction Postprocess(const std::vector<ConstTensorPtr>& outputs);

}  // namespace atc::submission::v1

#endif  // ATC_SUBMISSION_V1_HPP_
