# ATC Tools Submission Workbench Requirements

The submission workbench collects algorithm deliverables and verifies that the uploaded model and its C++ pre- and post-processing reproduce the algorithm team's reference results on Ascend 910B2. A passing submission produces a downloadable archive with the original inputs, deployment models for 910B2 and 310B4, and the verification evidence.

## Workbenches and users

After sign-in, users can open the **Debug Workbench** or the **Submission Workbench**. The Debug Workbench provides the existing conversion presets, optional checks, and independent operations. The Submission Workbench runs a server-defined workflow and shows its stages before the user starts it. Each submission has an ID and a detail page with stage status, elapsed time when available, and actionable errors. [Debug Workbench requirements](web-ui-requirements.md)

Algorithm submitters upload the required files and provide the algorithm name, group, contact person, and contact details. Collection operators configure the FP16 acceptance policy for each task type and retrieve completed deliveries. The service records the applied policy with the submission so the result remains understandable after policy changes.

## Required inputs

- One self-contained ONNX model with embedded weights. Show the model input names, shapes, and data types after inspection.
- One C++ source file implementing the two platform-defined functions for preprocessing and post-processing.
- One dataset ZIP containing the calibration and validation sets.
- The four contact and identification fields. Store contact details as text so formatting such as a country code or leading zeros survives export.

Validate the inputs before starting the workflow. Report the affected field, sample, or file when it can be identified. The submission captures a fixed set of uploaded files and the acceptance policy used for that run.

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

The ZIP contains a versioned dataset description and two directories. Each set groups inputs by sample ID. The dataset description declares the task type and its class mapping where applicable.

```text
dataset.zip
├── dataset.json
├── calibration/
│   └── 000001/
│       ├── image.jpg
│       └── sample.json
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
| Object detection | The class and bounding box for each detected object in original image coordinates. |
| Semantic segmentation | A referenced single-channel mask with class IDs at the original image resolution. |
| Instance segmentation | A referenced annotation file with a class and a mask for each instance at the original image resolution. The representation must support overlapping instances. |

The algorithm team supplies the golden outputs from its original inference pipeline, such as a Torch model with its original preprocessing and post-processing. The platform measures agreement with those final outputs. The comparison primarily verifies the submitted pre- and post-processing as part of the converted inference pipeline. The platform computes agreement under its own evaluation policy. It displays the ONNX and INT8 results for diagnosis and uses only the 910B2 FP16 result for the agreement gate. A valid golden may describe an image with zero detections or instances.

Reject incomplete input mappings, missing or invalid golden data, and references outside the sample directory. Enforce limits on expanded archive size, file count, and individual files before processing the dataset.

## C++ execution boundary

The preprocessing function receives the named sample inputs and returns model-ready tensors and any geometry metadata needed by post-processing. The post-processing function receives the inference outputs and applicable metadata, then returns standardized task results in the coordinates of the original input where relevant. The service validates tensor names, shapes, and data types, and validates returned results before evaluation.

Compile and execute uploaded C++ as untrusted code in a dedicated CPU sandbox. The sandbox has a bounded runtime, CPU, memory, process count, disk use, and output size. It receives only the current step's inputs and a private writable workspace. Network access, host credentials, service storage, other submissions, and NPU devices are outside its boundary. The platform runs CANN, OM inference, and `msprof` separately. Only the platform evaluator reads golden outputs and decides whether a submission passes.

## Archive and access

Publish a single delivery ZIP per completed revision under a configurable, fixed archive root. The ZIP contains the following files and results.

- A `submission.yaml` with `algorithm_name`, `group`, `contact_name`, and `contact_details`.
- The original ONNX model, C++ source, and complete uploaded dataset ZIP with both sets and their referenced files.
- The FP16 and INT8 OM files for 910B2 and 310B4, identified by chip and precision.
- The agreement report with the golden comparison for each execution, the applied FP16 policy and decision, and the 910B2 profiling summary and raw `msprof` data.
- A manifest with the submission ID and revision, applied toolchain versions, and file checksums.

Archives remain available after the originating browser session ends. The archive platform provides a stable link to the completed package for authorized users. Operators can mount the same archive root for Samba access so recipients can retrieve the same files through either path. Publish only complete packages at their final paths and preserve earlier revisions when publishing a new one. Limit access to authorized submitters and collection recipients because packages contain contact details and original data.

## Acceptance scenarios

| Area | Verification |
| --- | --- |
| Workbench entry | Sign in and open either workbench. Complete an existing debug task and check that submission uses a fixed stage plan. |
| Real toolchains | Produce four OM files, execute both 910B2 models, and collect 910B2 profiling output. Confirm that 310B4 requires compilation only. |
| Golden agreement | Submit valid datasets for classification, detection, semantic segmentation, and instance segmentation. Confirm that only the FP16 result against golden drives the agreement decision, including when FP16 agrees with golden and ONNX does not. |
| INT8 outcome | Confirm that a low INT8 agreement score permits delivery when all required stages pass. Confirm that a failed INT8 build or inference prevents delivery and that a successful retry can complete it. |
| Intake validation | Exercise a multi-input sample and reject an incomplete mapping, a missing mask, and an out-of-directory file reference with actionable messages. |
| Isolation | Verify that the compiler and runner cannot access golden files, the network, NPU devices, or unrelated files. Verify that over-limit execution is stopped and reported. |
| Archive | Verify the exported YAML, original inputs, complete datasets, target-specific OM files, reports, and checksums. Download through the archive link after a new login and compare the bytes with the Samba copy. Verify that an interrupted publication exposes no partial package at the final path. |

## Design decisions to confirm

- Define the agreement metric, aggregation, and initial operator-configured threshold for each task type. Specify coordinate conventions, matching rules, ignored pixels or classes, and scoring for empty outputs.
- Finalize the versioned dataset schema and C++ interface, supported compiler dependencies, runtime isolation implementation, and per-submission limits.
- Confirm the CANN and AMCT presets for both targets and the `msprof` preset. The proposed profiling scope is both 910B2 OM variants with the same prepared inputs.
- Set the archive root and link mapping, recipient permissions, and retention period for complete archives and failed attempts.
