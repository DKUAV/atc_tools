#include "atc_submission_v1.hpp"

#include <fstream>
#include <iostream>
#include <string_view>
#include <utility>

#include <opencv2/imgcodecs.hpp>

namespace atc::submission::v1 {
namespace {

constexpr std::size_t kTensorLimit = 128 * 1024 * 1024;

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
void WriteTensor(std::ostream& output, const Tensor& tensor) {
  const auto& spec = tensor.spec;
  if (spec.name.empty() || spec.name.size() > 4096 || spec.shape.size() > 32 ||
      tensor.data.size() != Tensor::ByteSize(spec) || tensor.data.size() > kTensorLimit) {
    throw std::runtime_error("Invalid preprocessing tensor.");
  }
  Write(output, static_cast<std::uint32_t>(spec.name.size()));
  output.write(spec.name.data(), spec.name.size());
  Write(output, static_cast<std::uint32_t>(spec.shape.size()));
  for (auto dimension : spec.shape) Write(output, dimension);
  Write(output, static_cast<std::uint32_t>(spec.dtype));
  if (!tensor.data.empty()) {
    output.write(reinterpret_cast<const char*>(tensor.data.data()), tensor.data.size());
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
      const auto result = Preprocess(tensors, specs);
      if (result.size() != specs.size()) throw std::runtime_error("Wrong input tensor count.");
      Write(output, static_cast<std::uint32_t>(result.size()));
      for (const auto& tensor : result) {
        if (!tensor) throw std::runtime_error("Null preprocessing tensor.");
        WriteTensor(output, *tensor);
      }
    } else if (mode == "postprocess" && input.peek() == std::char_traits<char>::eof()) {
      WritePrediction(output, Postprocess(tensors));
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
