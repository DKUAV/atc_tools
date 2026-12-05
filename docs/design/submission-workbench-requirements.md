# ATC Tools Submission Workbench Requirements

The submission workbench collects algorithm deliverables and verifies that the uploaded model and its C++ pre- and post-processing reproduce the algorithm team's reference results on Ascend 910B2. A passing submission produces a downloadable archive with the original inputs, deployment models for 910B2 and 310B4, and the verification evidence.

## Workbenches and users

After sign-in, users can open the **Debug Workbench** or the **Submission Workbench**. The Debug Workbench provides the existing conversion presets, optional checks, and independent operations. The Submission Workbench runs a server-defined workflow and shows its stages before the user starts it. Each submission has an ID and a detail page with stage status, elapsed time when available, and actionable errors. [Debug Workbench requirements](web-ui-requirements.md)

The log panel refreshes while the selected submission is running and remains available from its history entry. It opens on the full log and provides tabs for stages with captured output. Failed stages with logs have a red indicator. Users can resize the panel vertically and copy or download the selected log.

Algorithm submitters upload the required files and provide the algorithm name, version, group, contact person, and contact details. Collection operators configure the FP16 acceptance policy for each task type and retrieve completed deliveries. The service records the applied policy with the submission so the result remains understandable after policy changes.

## Required inputs

- One self-contained ONNX model with embedded weights. Show the model input names, shapes, and data types after inspection.
- One `process.cc` source file implementing the [V2 callbacks](#c-submission-interface). Existing V1 `.cpp` and `.cc` submissions use the legacy callback and dataset contracts.
- Separate ZIP uploads for the calibration set and the validation set.
- The contact and identification fields, including a required algorithm version in the workbench. Store the version and contact details as text so values such as `1.2.0-rc1` or a phone number with leading zeros survive export. The service also assigns a revision number in each submission series.

Validate the inputs before starting the workflow. Report the affected field, sample, or file when it can be identified. The submission captures a fixed set of uploaded files and the acceptance policy used for that run.

Replacing the ONNX keeps the metadata, the other selected files, and any concrete dimensions that still fit an input with the same name. After a submission is accepted, keep the draft available for another run. An accepted start creates a new submission record, while a retry of a failed stage resumes the selected record with its saved inputs.

## Fixed workflow

| Stage | Required outcome |
| --- | --- |
| Intake | Inspect the ONNX model, validate the dataset and input mappings, and compile the C++ source in the sandbox. |
| ONNX execution | Run the validation set with ONNX Runtime on CPU in the 910B2 execution environment. Collect post-processed outputs. |
| FP16 compilation | Build FP16 OM files for 910B2 and 310B4. |
| FP16 OM execution | Run the 910B2 FP16 OM on the validation set and collect post-processed outputs. |
| INT8 quantization | Prepare the calibration set with the uploaded preprocessing function and quantize the ONNX model with AMCT. |
| INT8 compilation | Build INT8 OM files for 910B2 and 310B4. |
| INT8 OM execution | Run the 910B2 INT8 OM on the validation set and collect post-processed outputs. |
| Result comparison | Compare each of the three execution results directly with the uploaded golden outputs. Apply the FP16 acceptance policy. |
| Profiling | Collect `msprof` data on 910B2 after the comparison stage. |
| Archive | Publish the complete delivery package after all required stages succeed and the FP16 result meets the acceptance policy. |

Use the same prepared validation tensors for ONNX, FP16, and INT8. Apply the uploaded post-processing function to each run. The platform labels both 310B4 artifacts as compile-only. A production delivery requires real 910B2 execution and profiling.

Distinguish a failed execution or profiling step from a completed comparison that misses the FP16 threshold. A low INT8 agreement score is informational. A failed INT8 quantization, compile, or inference stage blocks delivery. On a recoverable failure, allow retry of the failed stage with the same submission inputs and policy. Changes to uploaded files create a new submission revision. Keep a passing verification result available if archive publication fails, and allow publication to be retried.

## Dataset and golden output

The calibration ZIP contains the `calibration/` directory. The validation ZIP contains the `validation/` directory and a top-level `dataset.json`. Each set groups inputs by numeric sample ID and contains 1 to 128 samples. In `dataset.json`, set `version` to `2` for `process.cc` or `1` for legacy callbacks. Set `task` to `classification`, `detection`, `semantic_segmentation`, or `instance_segmentation`, and optionally supply a `classes` object keyed by numeric class IDs.

```text
calibration.zip
└── calibration/
    └── 000001/
        ├── image.jpg
        └── sample.json

validation.zip
├── dataset.json
└── validation/
    └── 000101/
        ├── image.jpg
        ├── sample.json
        └── golden.png
```

Each `sample.json` maps ONNX input names to files in the sample directory. Include every required input for multi-input models. Calibration samples supply input data for quantization. Validation samples also supply golden outputs, either inline or through file references. The example uses a file reference for semantic segmentation.

```json
{
  "inputs": {
    "images": "image.jpg"
  },
  "expected": {
    "mask_file": "golden.png"
  }
}
```

| Task type | Golden output |
| --- | --- |
| Classification | The final class ID for single-label classification. |
| Object detection | An `objects` array with a `class_id` and `box_xyxy` for each object in the comparison coordinate space. |
| Semantic segmentation | A referenced single-channel class-ID mask at the comparison resolution. |
| Instance segmentation | An `annotations_file` reference to a JSON file with an `objects` array, or an inline `objects` array. Each instance has a `class_id` and `mask_file` referencing a binary PNG at the comparison resolution. Instance masks may overlap. |

The algorithm team supplies the golden outputs from its original inference pipeline, such as a Torch model with its original preprocessing and post-processing. The platform measures agreement with those final outputs. The comparison primarily verifies the submitted pre- and post-processing as part of the converted inference pipeline. The platform computes agreement under its own evaluation policy. It displays the ONNX and INT8 results for diagnosis and uses only the 910B2 FP16 result for the agreement gate. A valid golden may describe an image with zero detections or instances. Spatial comparisons require golden outputs and predictions in the same coordinate space and at the same resolution for masks.

Reject incomplete input mappings, missing or invalid golden data, and references outside the sample directory. Enforce the expanded-size and file-count limits across both ZIPs, plus the limit on each file. Existing revisions with a combined `dataset.zip` keep their original files and can still be retried.

## C++ submission interface

### V2 process.cc

Implement the two functions in [`atc_submission_v2.h`](../../include/atc_submission_v2.h). The platform compiles `process.cc` as C++17 against AIP and OpenCV. The [Linux demo](../../examples/cpp_processing/README.md) runs the same source around ONNX Runtime CPU inference.

- `Preprocess` receives packed BGR uint8 images in HWC order and model input specifications, keyed by their original ONNX names. Return owning AIP tensors with one entry per model input. The platform checks the name, dtype, shape, and byte size.
- `Postprocess` receives named, read-only AIP tensor views and the per-sample values returned by `Preprocess`. The context can hold up to 64 finite numbers. The platform saves validation context in the intake checkpoint and reuses it with the same input tensors for ONNX, FP16, and INT8.
- Return coordinates relative to the image passed to `Preprocess`, including for a tiled caller. Detection boxes use continuous XYXY pixels, and segmentation masks use that image's dimensions. Prepare golden boxes and masks in the same coordinate system.

A V2 revision saves its source as `input/process.cc`. Delivery archives carry `process.cc` and record the processing interface version, AIP revision and installed SDK archive digest in the toolchain report.

### V1 callbacks

The public V1 header is `include/atc_submission_v1.h` in the `atc_tools` repository. The original `atc_submission_v1.hpp` include forwards to this header for existing callbacks. The uploaded source and the sandbox runner compile against the same header with C++17 and the OpenCV core, imgproc, and imgcodecs modules. Submitters may use the platform-provided `vision_process_compiler` library (AIP). The public interface uses standard C++ and OpenCV types.

The [CMake demo](../../examples/cpp_processing/README.md) runs an uploadable pair of YOLO26n callbacks with a sample image and local ONNX Runtime CPU inference.

```cpp
namespace atc::submission::v1 {

/** @brief Describe a named tensor and its logical dimensions. */
struct TensorSpec {
  std::string name;  ///< Name used to match the tensor to a model input or output.
  std::vector<std::int64_t> shape;  ///< Extent of each axis in logical order.
  DType dtype;  ///< Scalar element type.
};

/** @brief Own a dense tensor stored in row-major order. */
struct Tensor {
  TensorSpec spec;  ///< Name, logical dimensions, and element type.
  std::vector<std::byte> data;  ///< Packed element bytes in row-major order.

  /**
   * @brief Copy the logical elements of an OpenCV matrix into a tensor.
   * @param[in] mat Source matrix with elements already arranged in tensor order.
   *                 The matrix may be non-contiguous.
   * @param[in] spec Destination tensor name, shape, and scalar element type.
   * @return An owning tensor with the supplied specification and copied data.
   * @throws std::invalid_argument If the specification is invalid, its element
   *         type has no OpenCV depth, or the matrix depth or scalar count differs
   *         from the specification.
   */
  static Tensor FromMat(const cv::Mat& mat, const TensorSpec& spec);

  /**
   * @brief Copy the tensor into an OpenCV matrix.
   * @param[in] channels Number of channels per matrix element. The default of
   *                     one keeps every tensor axis as a matrix dimension.
   *                     A larger value requires shape `[H, W, channels]`.
   * @return A matrix with its own copy of the data. A multi-channel result is
   *         a two-dimensional `H` by `W` matrix with interleaved channels.
   * @throws std::invalid_argument If the tensor specification or buffer is
   *         invalid, or the dtype, dimensions, or channel count cannot be
   *         represented in the requested OpenCV layout.
   */
  cv::Mat ToMat(int channels = 1) const;

  /**
   * @brief Read one tensor element by value.
   * @tparam T Supported C++ scalar type corresponding to `spec.dtype`.
   * @param[in] indices Zero-based coordinates, one per axis in `spec.shape` order.
   * @return The element at the specified coordinates.
   * @throws std::invalid_argument If `T` differs from the tensor dtype or the
   *         tensor specification or buffer is invalid.
   * @throws std::out_of_range If the index count differs from the tensor rank
   *         or any coordinate is outside its axis bounds.
   */
  template <typename T>
  T At(std::initializer_list<std::int64_t> indices) const;

  /**
   * @brief Replace one element in the tensor's byte buffer.
   * @tparam T Supported C++ scalar type corresponding to `spec.dtype`.
   * @param[in] indices Zero-based coordinates, one per axis in `spec.shape` order.
   * @param[in] value New value to store at the specified coordinates.
   * @throws std::invalid_argument If `T` differs from the tensor dtype or the
   *         tensor specification or buffer is invalid.
   * @throws std::out_of_range If the index count differs from the tensor rank
   *         or any coordinate is outside its axis bounds.
   */
  template <typename T>
  void Set(std::initializer_list<std::int64_t> indices, T value);
};

/** @brief Shared pointer to a mutable tensor. */
using TensorPtr = std::shared_ptr<Tensor>;

/** @brief Shared pointer to a read-only tensor. */
using ConstTensorPtr = std::shared_ptr<const Tensor>;

/**
 * @brief Prepare the model inputs for one sample.
 * @param[in] images Decoded RGB `uint8` tensors of shape `[H, W, 3]`, named
 *                   using the ONNX input keys from `sample.json`.
 * @param[in] input_specs Required ONNX input names, concrete shapes, and
 *                        scalar element types.
 * @return One non-null tensor matching each input specification, including
 *         its name, shape, element type, and byte count. The platform binds
 *         tensors by name, so the returned order is unrestricted.
 */
std::vector<TensorPtr> Preprocess(
    const std::vector<ConstTensorPtr>& images,
    const std::vector<TensorSpec>& input_specs);

/**
 * @brief Convert the output tensors of one model invocation to a task prediction.
 * @param[in] outputs Read-only output tensors from the ONNX, FP16 OM, or INT8 OM
 *                    run, each named using its original ONNX output name.
 * @return The prediction variant matching the declared task. Detection and
 *         instance segmentation may return empty vectors.
 */
Prediction Postprocess(const std::vector<ConstTensorPtr>& outputs);

}  // namespace atc::submission::v1
```

- The platform decodes each image to an RGB `uint8` tensor of shape `[H, W, 3]`. Its name comes from the ONNX input key in `sample.json`. The `input_specs` vector supplies concrete shapes and element types for the model inputs. The algorithm returns one tensor per required input. The platform checks for null pointers, missing or duplicate names, and mismatched shapes, element types, or byte counts. Names determine the mapping.
- For ONNX, FP16 OM, and INT8 OM, the platform maps each runtime output unambiguously to its original ONNX output name. `Postprocess` receives only those named output tensors. The same function handles all three runtimes.
- `FromMat` checks the element type and count and copies the logical elements, including when a Mat is non-contiguous. The caller arranges elements in model order before conversion. `ToMat()` copies into a single-channel Mat with the tensor dimensions. `ToMat(3)` copies an `[H, W, 3]` tensor into a two-dimensional, three-channel Mat. Requesting a conversion for a dtype that Mat cannot represent, such as `int64`, reports an error.
- `At<T>` and `Set<T>` check dtype, rank, and index bounds, then read or write one value in the tensor's byte buffer. For an NCHW float32 tensor, `At<float>({0, 2, 100, 150})` reads one element without converting the tensor to a Mat.

`Prediction` is a `std::variant<Classification, std::vector<Detection>, SemanticSegmentation, std::vector<Instance>>`.

| Result type | Fields |
| --- | --- |
| `Classification` | `std::int64_t class_id` |
| `Detection` | `std::int64_t class_id`, `float score`, `std::array<float, 4> box_xyxy` |
| `SemanticSegmentation` | `cv::Mat class_ids` of type `CV_16UC1` |
| `Instance` | `std::int64_t class_id`, `float score`, `cv::Mat mask` of type `CV_8UC1` with pixel values `0` or `1` |

Detection and instance segmentation can return empty vectors. Bounding boxes use model-input pixel coordinates, and masks use the model-input image dimensions. The external scheduler handles sliding-window inference, merging predictions across windows, and projection to the original image. The platform validates each prediction against the declared task type before evaluation.

## C++ execution boundary

Compile and execute uploaded C++ as untrusted code in a dedicated CPU sandbox. The sandbox has a bounded runtime, CPU, memory, process count, disk use, and output size. The callback may create threads within its address space. A syscall filter blocks child processes so the callback stays within its process memory limit. It receives only the current step's inputs and a private writable workspace. Network access, host credentials, service storage, other submissions, and NPU devices are outside its boundary. The platform runs CANN, OM inference, and `msprof` separately. Only the platform evaluator reads golden outputs and decides whether a submission passes.

## Archive and access

Publish a single delivery ZIP per completed revision under a configurable, fixed archive root. The ZIP contains the following files and results.

- A `submission.yaml` with `algorithm_name`, `algorithm_version`, `group`, `contact_name`, and `contact_details`. Older records can omit `algorithm_version`.
- The original ONNX model, C++ source, `calibration.zip`, and `validation.zip`, including all referenced data. Earlier revisions keep their combined `dataset.zip`.
- The FP16 and INT8 OM files for 910B2 and 310B4, identified by chip and precision.
- The agreement report with the golden comparison for each execution, the applied FP16 policy and decision, and the 910B2 profiling summary and raw `msprof` data.
- A manifest with the submission ID and revision, applied toolchain versions, and file checksums.

Archives remain available after the originating browser session ends. Authorized users can download the completed package beside the submission's workflow heading. The archive platform provides a stable link to the completed package. Operators can mount the same archive root for Samba access so recipients can retrieve the same files through either path. Publish only complete packages at their final paths and preserve earlier revisions when publishing a new one. Limit access to authorized submitters and collection recipients because packages contain contact details and original data.

## Acceptance scenarios

| Area | Verification |
| --- | --- |
| Workbench entry | Sign in and open either workbench. Complete an existing debug task and check that submission uses a fixed stage plan. |
| Real toolchains | Produce four OM files, execute both 910B2 models, and collect 910B2 profiling output. Confirm that 310B4 requires compilation only. |
| Golden agreement | Submit valid datasets for classification, detection, semantic segmentation, and instance segmentation. Confirm that only the FP16 result against golden drives the agreement decision, including when FP16 agrees with golden and ONNX does not. |
| INT8 outcome | Confirm that a low INT8 agreement score permits delivery when all required stages pass. Confirm that a failed INT8 build or inference prevents delivery and that a successful retry can complete it. |
| Intake validation | Exercise a multi-input sample and reject an incomplete mapping, a missing mask, and an out-of-directory file reference with actionable messages. |
| C++ submission interface | Verify that a multi-input `Preprocess` can return tensors in a different order from the input specs and that the platform binds them by name. Check Mat conversion, indexed tensor access, and all four prediction types. Confirm that the same `Postprocess` receives the original ONNX output names on all three inference paths. |
| Isolation | Verify that the compiler and runner cannot access golden files, the network, NPU devices, or unrelated files. Verify that over-limit execution is stopped and reported. |
| Archive | Verify the exported YAML, original inputs, complete datasets, target-specific OM files, reports, and checksums. Download through the archive link after a new login and compare the bytes with the Samba copy. Verify that an interrupted publication exposes no partial package at the final path. |

## V1 implementation choices

- The V1 score is the mean of per-sample scores. Classification scores exact class agreement. Semantic segmentation averages IoU over class IDs present in either mask. Detection and instance segmentation greedily match same-class boxes or masks in descending IoU order, then divide the count of matched objects by the count of distinct matched or unmatched objects. Two empty object lists score one. The operator supplies a FP16 threshold for each enabled task type.
- The V1 sandbox uses the C++17 and OpenCV toolchain in a read-only Linux filesystem with Bubblewrap. Check the selected host's namespace support and set the approved compiler and library versions and per-submission limits before rollout. [Deployment instructions](../../deploy/README.md#5-submission-workbench)
- Both 910B2 variants use the same prepared inputs for profiling. The device slot serializes submission inference and profiling with debug jobs using the same device.

## Deployment settings to confirm

- Confirm the CANN and AMCT toolchain and the sandbox readiness probe on the target host.
- Set the archive root and link mapping, recipient permissions, and retention period for complete archives and failed attempts.
