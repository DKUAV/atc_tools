/** @file submission_runner.cc
 * @brief Invoke the selected version of the callback protocol.
 */
#include "atc_submission_v1.h"

#ifdef ATC_PROCESS_V2
#include "atc_submission_v2.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string_view>
#include <utility>

#include <opencv2/imgcodecs.hpp>

namespace atc::submission::v1 {
namespace {

constexpr std::size_t kTensorLimit = 128 * 1024 * 1024;

#ifdef ATC_PROCESS_V2
constexpr std::array<std::string_view, 12> kDTypes = {
    "uint8", "int8", "uint16", "int16", "uint32", "int32",
    "uint64", "int64", "float16", "float32", "float64", "bool"};
constexpr std::size_t kContextLimit = 64;

/** @brief Describe the existing wire tensor using AIP's dense tensor type. */
aip::TensorInfo Describe(const TensorSpec& spec) {
  return {spec.shape, std::string(kDTypes.at(static_cast<std::size_t>(spec.dtype))),
          Tensor::ByteSize(spec)};
}

/** @brief Borrow the runner's storage for a V2 callback. */
std::vector<v2::NamedView> Borrow(const std::vector<ConstTensorPtr>& tensors) {
  std::vector<v2::NamedView> result;
  for (const auto& tensor : tensors) {
    result.push_back({tensor->spec.name, {Describe(tensor->spec), tensor->data.data()}});
  }
  return result;
}

/** @brief Check the bounded, numeric context shared between callbacks. */
void CheckContext(const std::vector<double>& context) {
  if (context.size() > kContextLimit ||
      !std::all_of(context.begin(), context.end(), [](double value) { return std::isfinite(value); })) {
    throw std::runtime_error("Invalid preprocessing context.");
  }
}
#endif

/** @brief Read a fixed-width scalar from the private runner protocol. */
template <typename T>
T Read(std::istream& input) {
  T value{};
  if (!input.read(reinterpret_cast<char*>(&value), sizeof(value))) {
    throw std::runtime_error("Incomplete runner request.");
  }
  return value;
}

/** @brief Write a fixed-width scalar to the private runner protocol. */
template <typename T>
void Write(std::ostream& output, T value) {
  output.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

/** @brief Read the metadata for one dense tensor. */
TensorSpec ReadSpec(std::istream& input) {
  const auto length = Read<std::uint32_t>(input);
  if (!length || length > 4096) throw std::runtime_error("Invalid tensor name.");
  std::string name(length, '\0');
  if (!input.read(name.data(), length)) throw std::runtime_error("Incomplete tensor name.");
  const auto rank = Read<std::uint32_t>(input);
  if (rank > 32) throw std::runtime_error("Invalid tensor rank.");
  std::vector<std::int64_t> shape(rank);
  for (auto& dimension : shape) dimension = Read<std::int64_t>(input);
  return {std::move(name), std::move(shape), static_cast<DType>(Read<std::uint32_t>(input))};
}

/** @brief Write the metadata and bytes for one dense tensor. */
void WriteTensor(std::ostream& output, const TensorSpec& spec,
                 const std::byte* data, std::size_t size) {
  if (spec.name.empty() || spec.name.size() > 4096 || spec.shape.size() > 32 ||
      size != Tensor::ByteSize(spec) || size > kTensorLimit || (size && !data)) {
    throw std::runtime_error("Invalid preprocessing tensor.");
  }
  Write(output, static_cast<std::uint32_t>(spec.name.size()));
  output.write(spec.name.data(), spec.name.size());
  Write(output, static_cast<std::uint32_t>(spec.shape.size()));
  for (auto dimension : spec.shape) Write(output, dimension);
  Write(output, static_cast<std::uint32_t>(spec.dtype));
  if (size) {
    output.write(reinterpret_cast<const char*>(data), size);
  }
}

/** @brief Read the bounded input tensor vector. */
std::vector<ConstTensorPtr> ReadTensors(std::istream& input) {
  const auto count = Read<std::uint32_t>(input);
  if (!count || count > 512) throw std::runtime_error("Invalid tensor count.");
  std::vector<ConstTensorPtr> tensors;
  for (std::uint32_t index = 0; index < count; ++index) {
    auto spec = ReadSpec(input);
    const auto bytes = Tensor::ByteSize(spec);
    if (bytes > kTensorLimit) throw std::runtime_error("Runner tensor is too large.");
    std::vector<std::byte> data(bytes);
    if (bytes && !input.read(reinterpret_cast<char*>(data.data()), bytes)) {
      throw std::runtime_error("Incomplete tensor data.");
    }
    tensors.push_back(std::make_shared<Tensor>(Tensor{std::move(spec), std::move(data)}));
  }
  return tensors;
}

/** @brief Encode a canonical mask into the runner response. */
void WriteMask(std::ostream& output, const cv::Mat& mask, int type) {
  std::vector<unsigned char> png;
  if (mask.type() != type || mask.dims != 2 || mask.total() > 16777216 ||
      !cv::imencode(".png", mask, png) || png.size() > kTensorLimit) {
    throw std::runtime_error("Prediction mask type or dimensions are invalid.");
  }
  Write(output, static_cast<std::uint32_t>(png.size()));
  output.write(reinterpret_cast<const char*>(png.data()), png.size());
}

/** @brief Serialize one of the four task-specific prediction alternatives. */
void WritePrediction(std::ostream& output, const Prediction& prediction) {
  Write(output, static_cast<std::uint32_t>(prediction.index()));
  std::visit([&output](const auto& value) {
    using Result = std::decay_t<decltype(value)>;
    if constexpr (std::is_same_v<Result, Classification>) {
      Write(output, value.class_id);
    } else if constexpr (std::is_same_v<Result, SemanticSegmentation>) {
      WriteMask(output, value.class_ids, CV_16UC1);
    } else {
      if (value.size() > 512) throw std::runtime_error("Too many predicted objects.");
      Write(output, static_cast<std::uint32_t>(value.size()));
      for (const auto& object : value) {
        Write(output, object.class_id);
        Write(output, object.score);
        if constexpr (std::is_same_v<Result, std::vector<Detection>>) {
          for (const float coordinate : object.box_xyxy) Write(output, coordinate);
        } else {
          WriteMask(output, object.mask, CV_8UC1);
        }
      }
    }
  }, prediction);
}

}  // namespace
}  // namespace atc::submission::v1

/** @brief Invoke one algorithm callback using files supplied by the sandbox driver. */
int main(int argc, char** argv) {
  using namespace atc::submission::v1;
  if (argc != 4) return 2;
  try {
    cv::setNumThreads(1);
    std::ifstream input(argv[2], std::ios::binary);
    std::ofstream output(argv[3], std::ios::binary | std::ios::trunc);
    auto tensors = ReadTensors(input);
    const std::string_view mode = argv[1];
    if (mode == "preprocess") {
      const auto count = Read<std::uint32_t>(input);
      if (!count || count > 16) throw std::runtime_error("Invalid input spec count.");
      std::vector<TensorSpec> specs;
      for (std::uint32_t index = 0; index < count; ++index) specs.push_back(ReadSpec(input));
      if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Unexpected runner request data.");
      }
#ifdef ATC_PROCESS_V2
      std::vector<atc::submission::v2::InputSpec> named_specs;
      for (const auto& spec : specs) named_specs.push_back({spec.name, Describe(spec)});
      const auto result = atc::submission::v2::Preprocess(Borrow(tensors), named_specs);
      if (result.tensors.size() != specs.size()) throw std::runtime_error("Wrong input tensor count.");
      CheckContext(result.context);
      Write(output, static_cast<std::uint32_t>(result.context.size()));
      for (const auto value : result.context) Write(output, value);
      Write(output, static_cast<std::uint32_t>(result.tensors.size()));
      for (const auto& [name, tensor] : result.tensors) {
        const auto dtype = std::find(kDTypes.begin(), kDTypes.end(), tensor.Dtype());
        if (dtype == kDTypes.end()) throw std::runtime_error("Invalid preprocessing dtype.");
        WriteTensor(output, {name, tensor.Shape(), static_cast<DType>(dtype - kDTypes.begin())},
                    tensor.Data(), tensor.Size());
      }
#else
      const auto result = Preprocess(tensors, specs);
      if (result.size() != specs.size()) throw std::runtime_error("Wrong input tensor count.");
      Write(output, static_cast<std::uint32_t>(result.size()));
      for (const auto& tensor : result) {
        if (!tensor) throw std::runtime_error("Null preprocessing tensor.");
        WriteTensor(output, tensor->spec, tensor->data.data(), tensor->data.size());
      }
#endif
    } else if (mode == "postprocess") {
#ifdef ATC_PROCESS_V2
      const auto count = Read<std::uint32_t>(input);
      if (count > kContextLimit) throw std::runtime_error("Invalid preprocessing context.");
      std::vector<double> context(count);
      for (auto& value : context) value = Read<double>(input);
      CheckContext(context);
#endif
      if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Unexpected runner request data.");
      }
#ifdef ATC_PROCESS_V2
      WritePrediction(output, atc::submission::v2::Postprocess(Borrow(tensors), context));
#else
      WritePrediction(output, Postprocess(tensors));
#endif
    } else {
      throw std::runtime_error("Invalid runner operation.");
    }
    output.close();
    if (!output) throw std::runtime_error("Cannot write runner result.");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
