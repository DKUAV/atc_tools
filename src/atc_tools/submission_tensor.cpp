#include "atc_submission_v1.hpp"

#include <algorithm>
#include <climits>

namespace atc::submission::v1 {
namespace {

/** @brief Find the byte width of one tensor element. */
std::size_t Width(DType dtype) {
  switch (dtype) {
    case DType::kBool:
    case DType::kUInt8:
    case DType::kInt8: return 1;
    case DType::kUInt16:
    case DType::kInt16:
    case DType::kFloat16: return 2;
    case DType::kUInt32:
    case DType::kInt32:
    case DType::kFloat32: return 4;
    case DType::kUInt64:
    case DType::kInt64:
    case DType::kFloat64: return 8;
  }
  throw std::invalid_argument("Unknown tensor dtype.");
}

/** @brief Resolve an OpenCV depth without implicit type conversion. */
int Depth(DType dtype) {
  switch (dtype) {
    case DType::kUInt8: return CV_8U;
    case DType::kInt8: return CV_8S;
    case DType::kUInt16: return CV_16U;
    case DType::kInt16: return CV_16S;
    case DType::kInt32: return CV_32S;
    case DType::kFloat16: return CV_16F;
    case DType::kFloat32: return CV_32F;
    case DType::kFloat64: return CV_64F;
    default: throw std::invalid_argument("Tensor dtype has no OpenCV depth.");
  }
}

}  // namespace

std::size_t Tensor::ByteSize(const TensorSpec& spec) {
  std::size_t bytes = Width(spec.dtype);
  if (std::any_of(spec.shape.begin(), spec.shape.end(),
                  [](auto dimension) { return dimension < 0; })) {
    throw std::invalid_argument("Tensor dimensions must be nonnegative.");
  }
  if (std::find(spec.shape.begin(), spec.shape.end(), 0) != spec.shape.end()) {
    return 0;
  }
  for (const auto size : spec.shape) {
    if (static_cast<std::uint64_t>(size) >
                         std::numeric_limits<std::size_t>::max() / bytes) {
      throw std::invalid_argument("Invalid tensor shape or byte size.");
    }
    bytes *= static_cast<std::size_t>(size);
  }
  return bytes;
}

std::size_t Tensor::ByteOffset(std::initializer_list<std::int64_t> indices,
                               DType dtype) const {
  if (dtype != spec.dtype || data.size() != ByteSize(spec)) {
    throw std::invalid_argument("Tensor buffer or requested dtype is invalid.");
  }
  if (indices.size() != spec.shape.size()) {
    throw std::out_of_range("Tensor index rank differs from its shape.");
  }
  std::size_t offset = 0;
  std::size_t axis = 0;
  for (const auto index : indices) {
    const auto extent = spec.shape[axis++];
    if (index < 0 || index >= extent) {
      throw std::out_of_range("Tensor index is out of range.");
    }
    offset = offset * static_cast<std::size_t>(extent) +
             static_cast<std::size_t>(index);
  }
  return offset * Width(dtype);
}

Tensor Tensor::FromMat(const cv::Mat& mat, const TensorSpec& spec) {
  const auto bytes = ByteSize(spec);
  const auto width = mat.elemSize();
  if (!width || mat.depth() != Depth(spec.dtype) ||
      mat.total() != bytes / width || bytes % width != 0) {
    throw std::invalid_argument("Mat dtype or element count differs from the tensor.");
  }
  if (!bytes) return {spec, {}};
  const auto contiguous = mat.isContinuous() ? mat : mat.clone();
  const auto* first = reinterpret_cast<const std::byte*>(contiguous.data);
  return {spec, std::vector<std::byte>(first, first + bytes)};
}

cv::Mat Tensor::ToMat(int channels) const {
  if (data.size() != ByteSize(spec) || spec.shape.size() > 32 ||
      channels < 1 || channels > CV_CN_MAX ||
      (channels > 1 && (spec.shape.size() != 3 || spec.shape.back() != channels))) {
    throw std::invalid_argument("Tensor cannot be represented with the requested Mat layout.");
  }
  const auto rank = spec.shape.size() - (channels > 1 ? 1 : 0);
  std::vector<int> dimensions;
  for (std::size_t axis = 0; axis < rank; ++axis) {
    if (spec.shape[axis] > INT_MAX) {
      throw std::invalid_argument("Tensor dimension exceeds OpenCV's range.");
    }
    dimensions.push_back(static_cast<int>(spec.shape[axis]));
  }
  dimensions.resize(std::max<std::size_t>(2, rank), 1);
  cv::Mat result(static_cast<int>(dimensions.size()), dimensions.data(),
                 CV_MAKETYPE(Depth(spec.dtype), channels));
  if (!data.empty()) std::memcpy(result.data, data.data(), data.size());
  return result;
}

}  // namespace atc::submission::v1
